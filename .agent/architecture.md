# graphiti — Architecture

## Overview and fork context

Graphiti builds temporal context graphs for AI agents. It turns episodes (messages, text, JSON) into entities,
relations and communities with validity windows, and searches them with semantic, keyword and graph-distance
retrieval.

This tree is the Archolith fork of upstream `getzep/graphiti`. The line on branch `menhir/v1` starts at upstream tag
`v1.0.1` (commit `946db6b`). The fork behaviour that Menhir needs was ported onto it, one commit per unit
(`git log -n 20 --oneline 946db6b..HEAD`). Nothing was merged from the old 0.31/0.32 line; each unit re-read the old
code, kept what 1.0.1 did not already do, and ported its tests.

- Package: `archolith-graphiti-core`, version `1.0.1.post1` (`pyproject.toml`). It imports as `graphiti_core`.
  Do not install it next to upstream `graphiti-core`: both provide the same import package.
- `origin` is `Archolith/graphiti`; `upstream` is `getzep/graphiti`.
- Hooks left unset behave like upstream 1.0.1. Where the fork changed what an upstream test asserts, the test was
  changed and the commit says so (see the `Tests` lines below).
- Upstream's own migration notes for 1.0 are in `MIGRATION.md` (required group ids, removed drivers and methods).

## Tech stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11+ (`requires-python = ">=3.11,<4"`), Pydantic v2 |
| Graph databases | Neo4j, FalkorDB (server or embedded `falkordblite`), Neptune, Relate. There is no Kuzu driver. |
| LLM | `LLMRuntime` (`llm_client/llm_runtime.py`) wraps provider clients: OpenAI, Azure OpenAI, Anthropic, Gemini, GLiNER2, generic OpenAI-compatible |
| Embedders | OpenAI, Azure OpenAI, Voyage, Gemini |
| Rerankers | BGE (local), OpenAI, Gemini |
| Telemetry | PostHog (opt out with `GRAPHITI_TELEMETRY_ENABLED=false`), OpenTelemetry tracing (`tracer.py`) |

## Data flow

1. `Graphiti.add_episode` (`graphiti.py`) resolves the request group (`_resolve_request_scope`), loads context
   episodes, and extracts nodes (and, on the combined route, edges) with prompts from `prompts/`.
2. Extracted nodes are resolved against stored nodes (`utils/maintenance/node_operations.py`), edges are extracted and
   resolved (`utils/maintenance/edge_operations.py`), attributes and summaries are filled in.
3. `_process_episode_data` saves everything through `add_nodes_and_edges_bulk` (`utils/bulk_utils.py`) in one
   `driver.execute_write` call. Embeddings are made inside that call.
4. Search (`search/`) combines vector, fulltext and graph-distance lanes and an optional reranker.
5. Concurrent ingestion (`ingestion/`: `ConcurrentIngestor`, `ResolutionTrace` in `change_set.py`) is an alternative
   path for a group; the fork's hooks are refused there.

## Key components

| Path | Role |
|------|------|
| `graphiti.py` | `Graphiti` class: constructor, `add_episode`, `add_episode_bulk`, `add_triplet`, search, delete |
| `nodes.py`, `edges.py` | Pydantic models, record parsing, the edge save helpers (`save_entity_edge`, `reconcile_edge_copies`) |
| `namespaces/` | `graphiti.nodes` and `graphiti.edges` namespaces; `routing.py` maps a group to a FalkorDB graph |
| `driver/` | `GraphDriver` plus per-entity operation classes in `driver/operations/` (`entity_node_ops`, `entity_edge_ops`, `search_ops`, `graph_ops`, ...) with `neo4j/`, `falkordb/`, `neptune/`, `relate/` implementations |
| `llm_client/` | provider clients, `LLMRuntime`, `request_guard.py`, `errors.py` |
| `prompts/` | typed `ChatPrompt` builders (system + user) per task; `prompt_helpers.py` has `to_prompt_json` |
| `utils/maintenance/` | extraction, node and edge resolution, combined extraction, communities |
| `search/` | recipes, filters, `search_utils.py` |
| Fork modules | `identity_gate.py`, `candidate_filter.py`, `node_pre_resolution.py`, `edge_expiry.py`, `edge_invalidation.py`, `extraction_routing.py`, `publish_fence.py`, `seeded_uuids.py` |
| `mcp_server/`, `server/` | MCP server and REST service, each with its own tests |

## How the fork differs

"Default" says whether the behaviour is active with no configuration. "Hook" means the caller must pass something.

| Behaviour | Main file | Default | Main test file |
|-----------|-----------|---------|----------------|
| Empty group id is a real group | `helpers.py` (`require_group_id`) | on | `tests/test_empty_group_id.py` |
| Malformed replies and stored records tolerated | `nodes.py`, `edges.py`, `prompts/*` response models | on | `tests/test_model_none_hardening.py`, `tests/test_response_model_normalization.py`, `tests/test_entity_record_tolerance.py` |
| Request guard, cut-off replies, too-large errors | `llm_client/request_guard.py`, `openai_generic_client.py` | cut-off check on; guard is a hook | `tests/llm_client/test_request_guard.py` |
| Stable prompts, lineage stripping, sorted attributes | `prompts/*`, `prompt_helpers.py` | on | `tests/prompts/test_prompt_json.py`, `tests/utils/maintenance/test_prompt_attribute_order.py` |
| `prompt_caching` switch | `openai_generic_client.py` | off (upstream behaviour) | `tests/llm_client/test_openai_generic_client.py` |
| Identity gate, candidate filter, node pre-resolution | `node_operations.py` | hook | `tests/test_identity_gate.py`, `tests/test_candidate_filter.py`, `tests/test_node_pre_resolution.py` |
| Dedupe request bisection | `node_operations.py` | on | `tests/utils/maintenance/test_node_hooks_resolution.py` |
| Untyped attribute preservation | `node_operations.py` | on | `tests/utils/maintenance/test_untyped_attribute_preservation.py` |
| Edge save protections (Neo4j, FalkorDB) | `edges.py`, `models/edges/edge_db_queries.py` | on | `tests/test_entity_edge_save_rules.py` |
| Copy reconciliation | `edges.py` (`reconcile_edge_copies`) | on | `tests/test_edge_copy_reconcile.py` |
| Preserved edge attributes | `edge_operations.py`, `graphiti.py` | opt-in (`preserved_edge_attributes`) | `tests/test_preserved_edge_attributes.py` |
| Edge expiry hook | `edge_expiry.py`, `edge_operations.py` | hook | `tests/test_edge_expiry.py` |
| Edge invalidation hook | `edge_invalidation.py`, `edge_operations.py` | hook | `tests/test_edge_invalidation.py` |
| Batched edge dedupe | `edge_operations.py`, `prompts/dedupe_edges.py` | opt-in (`batch_edge_dedupe`) | `tests/utils/maintenance/test_batch_edge_dedupe.py` |
| Single-episode extraction hook | `extraction_routing.py`, `graphiti.py` | hook | `tests/test_extraction_routing.py` |
| Publish fence, `new_episode_uuid` | `publish_fence.py`, `bulk_utils.py` | opt-in per call | `tests/test_publish_fence.py` |
| `uuid_seed`, `prompt_attributes`, `resolution_trace` | `seeded_uuids.py`, `graphiti.py`, `ingestion/change_set.py` | opt-in per call | `tests/test_f12_seams.py`, `tests/test_replay_capture.py` |
| Tie order by `uuid ASC` | `driver/operations/*.py` | on | `tests/test_tie_order_int.py` |
| Refusal of fork options outside serial `add_episode` | `graphiti.py` (`reject_fork_hooks`) | on | `tests/ingestion/test_concurrent_ingestion_fork_guard.py` |

Files named `*_int.py` need a live database and are not part of the offline run. The compatibility workflow
(`.github/workflows/menhir-compatibility.yml`) lists the ones that run against Neo4j 5.26 and `falkordblite==1.0.0`; it also
runs the upstream `test_edge_int` and `test_node_int`, and fails when every upstream database test was skipped. Upstream
database files that call a real model, use stale stubs or need a server on localhost are left out (reasons in the workflow).

## Empty group id

- What: `''` is a valid group id; only `None` is absent. Menhir stores its default silo as `''`.
- Contract: `require_group_id('')` returns `''`. `None`, `[]` and a `None` member still raise
  `GroupIdValidationError`. No code tests a group id for truthiness; it tests `is not None`.
- Search: a Lucene or RediSearch group clause is left out when `''` is in the list (an empty `group_id:""` clause
  matches nothing). The Cypher filter `group_id IN $group_ids` scopes the result. This is in `search_utils_helpers.py`,
  `driver/falkordb/fulltext.py` and `driver/relate/operations/search_ops.py`.
- FalkorDB: `''` is the driver's own graph (`FalkorDriver.clone('')` returns the same driver; `namespaces/routing.py`
  keeps `''` on the current graph). `clear_data(['', ...])` never takes the delete-everything branch.
- Other places that now test `is not None`: `get_by_names`, `retrieve_episodes`, the exact-name node lookup, and the edge
  group fallback in `edge_operations.py`.
- Limits: the FalkorDB exact-name lookup runs on the caller's graph, not a per-group clone. Neptune's search builds
  its query through AOSS and was not changed. The docstring of `search/search.py::search` still says group ids must be
  non-empty (upstream text); the code accepts `''`.
- Tests: `tests/test_empty_group_id.py`, `tests/test_group_id_validation.py`. `tests/test_default_group_search_scope_int.py`
  checks the scope on a real Neo4j and runs in the compatibility workflow. Upstream tests that expected `''` to be
  refused were changed (`tests/test_crud_namespaces.py`, `tests/utils/search/test_search_interface.py`).

## Malformed replies and records

- What: model replies and stored records that are slightly wrong no longer crash an episode.
- Models (`nodes.py`, `edges.py`): an explicit `None` for `EntityNode.summary` becomes `''`; for `EntityEdge` an
  explicit `None` uuid or episodes uses the default, and `None` for `group_id`, `name`, `fact` and the endpoint uuids
  becomes `''`. `generate_embedding` and `generate_name_embedding` treat a `None` fact or name as `''`.
- Response models: `ExtractedEntity` (`prompts/extract_nodes.py`), `NodeResolutions` (`prompts/dedupe_nodes.py`) and
  `CombinedExtraction` (`prompts/extract_nodes_and_edges.py`) have before-validators. They accept alias keys and fill
  defaults. `CombinedExtraction` drops one unusable row (so one bad row does not lose the other facts); `NodeResolutions` and
  `CombinedExtraction` raise `ValidationError` when the top-level array is missing, null or not a list, so a `{}` or
  `{"error": ...}` reply is an error and gets no "no duplicates" result. `NodeResolutions` also raises on a row that is not an
  object, a row without an integer `id`, and a missing or unreadable `duplicate_candidate_id` (an explicit null means -1).
  `ExtractedEntity.episode_indices` defaults to `[0]`.
- Records: `get_entity_node_from_record` (`nodes.py`) copies the record before changing it and repairs a `created_at`
  that ends in `Z[UTC]`. `driver/record_parsers.py::entity_node_from_record` calls it, so there is one implementation.
  `set_entity_record_group_id_resolver(resolver | None)` registers a process-level resolver of type
  `EntityRecordGroupIdResolver = Callable[[Mapping[str, Any]], str | None]`. It takes one argument and is called only when a
  stored `group_id` is `None`. With no resolver, such a record raises as in upstream.
- Limits: a resolver that expects the old `(record, provider)` signature breaks. Log-once state is module-level
  (`_logged_null_group_keys`).
- Tests: the three files in the table row, plus `tests/test_combined_extraction_models.py`.

## Request guard and truncation

- What: `llm_client/request_guard.py` measures a request before it is sent and lets the host cap it; the generic client
  refuses to parse a reply that was cut off.
- Contract: `OpenAIGenericClient(..., request_guard=RequestGuard(...))`. A `RequestGuard` holds four optional members:
  `ceiling_resolver`, `lifecycle_hook`, `failure_listener`, `correlation_provider`. Size is estimated at
  `CHARS_PER_TOKEN = 3`. A request over the ceiling raises `GraphitiRequestTooLargeError` (`errors.py`) before it is
  sent. A provider context-length error is mapped to the same error. A reply with `finish_reason == 'length'` raises
  `OutputTruncatedError` (`llm_client/errors.py`) before any parse, even if the text is valid JSON.
- A reply that wraps its JSON in prose or a code fence is cut down to the JSON (`_extract_json_payload`); a reply that opens as
  JSON and is broken is never salvaged from a nested fragment. The same holds for a document that follows prose: when a
  brace that opens a document (`{"` or `[{`) fails to decode, the text is returned so the caller raises and retries.
- Neither error is retried by the client (`is_server_or_retry_error` does not match them). Callers may retry with a
  higher limit or a smaller request. Node dedupe splits a too-large request (below); batched edge dedupe falls back to
  one call per edge.
- Limits: guard and truncation cover `OpenAIGenericClient` only. `OpenAIClient`, Azure, Anthropic, Gemini and the
  decisions client are not guarded and do not raise `OutputTruncatedError`.
- Tests: `tests/llm_client/test_request_guard.py`, `test_openai_generic_client_guard.py`,
  `test_openai_generic_client_truncation.py`.

## Prompt changes

- JSON serialization: `to_prompt_json(data)` (`prompts/prompt_helpers.py`) copies the payload and drops dict entries
  whose key ends in `_embedding`, entries that look like an embedding vector (a list or tuple longer than 64 whose first
  eight items are numbers, bool excluded), and merge lineage keys `merge_audit`, `merged_from`, `last_merge_op_id` at any
  depth. Dates and other non-JSON values are converted. The input is never changed. Upstream already dropped the
  `ensure_ascii` and `indent` arguments.
- Lineage stripping: only the prompt omits lineage. Stored node attributes keep it, and `_extract_entity_attributes`
  merges results into the complete `prior_attributes`. `attributes_for_prompt` returns a new dict without lineage,
  keys sorted; it is used for dedupe candidates, the attribute prompt, the summary batch and `extract_edges`
  `existing_attributes`.
- Related-location rule: the node dedupe prompt (`prompts/dedupe_nodes.py`) says a relative location ("the suburbs",
  "downtown") is never the same as a named city, and carries an example for it.
- Static-first split: text that does not change between calls sits in the system message so prefix caching can reuse
  it. Done for `dedupe_nodes.nodes`, `dedupe_edges.resolve_edge` and `extract_nodes_and_edges.extract_message`
  (system = persona + instructions + entity and fact type catalogs; user = custom instructions, previous episodes,
  current episode). `_build_extract_user_prompt` is the unsplit builder and is kept because an upstream test uses it.
- `prompt_caching`: `OpenAIGenericClient(..., *, prompt_caching=False)`. False sends the `prompt_cache_options` that
  1.0.1 sends for `gpt-6*`, which turns prefix caching off. True omits it. A host that wants the saving must pass `True`.
- Text ordering: attribute keys and entity labels shown to a prompt are sorted, so the same data gives the same text.
  Stored data is not reordered. Search and lookup ties are broken by `uuid ASC` (see the table).
- Limits: `attributes_for_prompt` sorts top-level keys only. `prompt_caching` exists on `OpenAIGenericClient` only;
  `openai_client.py` and the OpenAI reranker still send `prompt_cache_options` for `gpt-6*`.
  `utils/maintenance/edge_operations.py` has other places where labels reach a prompt unsorted.
- Tests: `tests/prompts/test_prompt_json.py`, `test_dedupe_nodes_prompt.py`, `test_dedupe_prompts_cacheable.py`,
  `test_extract_nodes_and_edges_prompt_cacheable.py`, `tests/utils/maintenance/test_prompt_attribute_order.py`.
  The upstream test `tests/utils/maintenance/test_combined_extraction.py::test_combined_extraction_uses_c2_system_and_instruction_text`
  was changed because the instruction text moved behind the persona in the system message.

## Identity gate, candidate filter, node pre-resolution

All three are constructor arguments of `Graphiti` and run only in serial `add_episode` and the endpoint merge inside it
(`_merge_materialized_endpoint_nodes`). Each call gets its evidence as arguments; there is no module state.

- `node_pre_resolution_hook` (`NodePreResolutionHook.pre_resolve_node(context)`): runs once per extracted node before any
  candidate search. It returns `PreResolutionResult` with `DEFER` (normal path) or `RESOLVE` plus the resolved
  `EntityNode`. A resolved node is left out of every lookup, the filter and the model request, and is committed once
  (a duplicate pair is recorded when its uuid differs).
- `candidate_filter_hook` (`CandidateFilterHook.filter_candidate(context)`): runs once per unique candidate per extracted
  node, after search results and `existing_nodes_override` are merged and before exact or fuzzy matching. It returns
  `INCLUDE` or `EXCLUDE`. If every candidate is excluded, the node is kept as new and the model is not asked. A model pick
  that the filter excluded for that node is refused (`_FilterScope`, `_candidate_allowed_for_node`); a pick the filter never
  saw is evaluated once.
- `identity_gate_hook` (`IdentityGateHook.evaluate_identity_gate(context)`): runs once per valid model-proposed merge,
  before `promote_resolved_node`. `ALLOW` merges; `VETO` keeps the extracted node. It is not asked for deterministic
  matches or for "no duplicate" answers.
- Edge evidence: the edge-evidence arguments `identity_gate_edges` and `node_pre_resolution_edges` of
  `resolve_extracted_nodes` are filled only when the combined route or an extraction hook supplied edges. On the separate
  route they stay unset.
- Dedupe bisection (always on): `_request_dedupe_resolutions` is the only code inside the `try`. On
  `GraphitiRequestTooLargeError` with several nodes, `_resolve_unresolved_indices` splits at the midpoint and retries each
  half. With one node the error propagates. Hooks run after the request, outside the `try`, so a hook never runs twice.
- Limits: a hook that raises stops the episode before anything is saved. A hook-resolved node is trusted as given.
- Tests: `tests/test_identity_gate.py`, `tests/test_candidate_filter.py`, `tests/test_node_pre_resolution.py`,
  `tests/utils/maintenance/test_node_hooks_resolution.py`.

## Untyped attributes and dedupe bisection

- `extract_attributes_only_from_nodes` (`node_operations.py`) gives an untyped node a shallow copy of its attributes
  (`node.attributes = dict(node.attributes or {})`) before skipping it, so the result does not alias the input. This runs
  only when `entity_types` is set; with none, 1.0.1's early return stays. `_extract_entity_attributes` already returns a copy.
- Typed nodes: attributes the model omits keep their stored values (typed overlay), and no model call is made for an
  untyped node.
- Bisection is described in the previous section; it is the same code path with or without hooks.
- Tests: `tests/utils/maintenance/test_untyped_attribute_preservation.py`.

## Edge save protections (Neo4j and FalkorDB)

- What: a stale save never makes a stored expired edge live, never recreates an edge that was deleted, and an expired
  edge keeps its earliest expiry. `EXPIRY_PROVIDERS = (NEO4J, FALKORDB)` in `edges.py`.
- Contract: an edge read from the store is marked loaded (`_loaded_uuid`, property `_loaded_from_store`); the mark is
  bound to the uuid, survives `model_copy` and is lost if the uuid changes. Fresh edges save with MERGE; loaded edges save
  with MATCH only, so a deleted edge is not recreated (logged at INFO). On Neo4j a loaded edge first locks every stored copy
  of its uuid and unlocks them in the same query (`_NEO4J_LOCK_STORED_COPIES`; the lock lasts to the end of the
  transaction), so a delete that is still open makes the save wait; a row with no copy left, or no edge between its own
  endpoints (the edge was moved), is skipped. It then matches the edge, reads the stored expiry, replaces the edge and
  restores the earlier expiry (`_NEO4J_KEEP_STORED_EXPIRY`). FalkorDB does the same in one command
  (`_FALKOR_KEEP_STORED_EXPIRY`), and a batch that mixes fresh and loaded edges uses one mixed command
  (`get_falkor_mixed_edge_save_query`). The query returns `uuid, expired_at, invalid_at`; `apply_saved_expiry` writes the
  stored expiry back onto the caller's edge objects and `report_deleted_edges_not_saved` logs ids that matched nothing.
  `entity_edge_save_row` builds the row for every provider: core fields win over attributes of the same name.
- Paths: `save_entity_edge` and `save_entity_edge_rows` serve `entity_edge_ops.save` and `save_bulk` on Neo4j and
  FalkorDB; `add_nodes_and_edges_bulk` and `update_entity_edges_bulk` (`driver/operations/graph_ops.py`) take
  `loaded_edge_uuids=()` and return the records. FalkorDB `execute_query` and the single-query form of the session
  `run` return `(records, header, None)`.
- Applies to every save, including bulk and `add_triplet` (decision D2).
- Limits: Neptune and Relate keep upstream's blind saves and can still revive an expired edge or recreate a deleted one.
  A third-party `graph_ops` on Neo4j or FalkorDB that lacks the `loaded_edge_uuids` keyword raises `TypeError`.
  The `_int` tests check the Neo4j lock order and the FalkorDB single command on live databases; offline tests check query text only.
- Tests: `tests/test_entity_edge_save_rules.py`, `test_entity_edge_save_rows.py`, `test_entity_edge_saved_expiry.py`,
  `test_entity_edge_save_keeps_expiry.py`, `test_entity_edge_save_after_delete.py`, and the `_int` versions of each plus
  `tests/test_falkor_edge_expiry_int.py` (compatibility workflow).

## Copy reconciliation and preserved edge attributes

- What: several extracted edges can resolve to the same stored edge. Each works on its own copy. `reconcile_edge_copies`
  (`edges.py`) gives every copy the earliest `expired_at` and `invalid_at`, the union of `episodes`, and the attributes of the
  last copy that resolution recomputed or cleared (`_attributes_resolved` mark).
- It runs as the last step of `resolve_extracted_edges`, at the start of `add_nodes_and_edges_bulk_tx` and in `save_bulk` of
  the Neo4j and FalkorDB `entity_edge_ops`. It is idempotent, so a retried transaction gives the same rows.
  In `add_episode_bulk`, copies from different episodes are merged at save time, not before.
- Preserved attributes: `Graphiti(preserved_edge_attributes=[...])` names attribute keys that a duplicate keeps from its
  stored copy when the attribute step recomputes attributes. A name that is a core edge field (`_CORE_EDGE_FIELDS`), is
  not a string, or has surrounding whitespace is rejected (`_preserved_edge_attribute_names`), at construction and on
  assignment. A key present in the recomputed schema fields wins.
- Limits: honoured only by serial `add_episode`; refused elsewhere. Code that reads `_resolve_nodes_and_edges_bulk` output
  before saving sees unmerged copies.
- Tests: `tests/test_edge_copy_reconcile.py`, `tests/test_edge_copy_attributes.py`, `tests/test_preserved_edge_attributes.py`,
  `tests/test_preserved_edge_attributes_validation.py`, `tests/utils/maintenance/test_edge_copy_pipeline.py`.

## Edge expiry hook

- What: upstream expires every resolved edge that has its own `invalid_at`. `Graphiti(edge_expiry_hook=...)` lets a host
  answer `WORLD_END` when `invalid_at` is the end of the fact in world time.
- Contract: `EdgeExpiryHook.decide_edge_expiry(context)` returns `EXPIRE` (upstream) or `WORLD_END`. It is asked once per
  `resolve_extracted_edge` call that reaches the expiry step, only when the resolved edge has `invalid_at` and no
  `expired_at`. The early-return and exact-fact paths never ask. With `WORLD_END` the edge is not expired for its own end;
  a newer contradicted candidate still ends it if the candidate starts before the edge's `invalid_at`.
- Limits: serial `add_episode` only. The decision applies to the resolved edge, not the extracted one.
- Tests: `tests/test_edge_expiry.py`, `tests/test_edge_hooks_pipeline.py`.

## Edge invalidation hook

- What: `Graphiti(edge_invalidation_hook=...)` lets a host veto one cause ending one edge.
- Contract: `EdgeInvalidationHook.decide_edge_invalidation(context)` returns `INVALIDATE` (upstream) or `KEEP`, per
  `EdgeInvalidationReason`: `OWN_END`, `NEWER_CANDIDATE`, `CONTRADICTION`. It is asked at most once per (reason, target,
  cause) in one resolution call, before the write it guards. `KEEP` skips that pair. After any await, writes re-check the
  edge and keep an existing expiry and the earlier `invalid_at`. With neither hook set, the synchronous
  `apply_temporal_invalidation` runs; with a hook, `apply_temporal_invalidation_with_hooks` runs.
- Limits: serial `add_episode` only. Not asked for an extracted edge whose own end expires it on a non-duplicate.
  A hook error or wrong return type raises out of `resolve_extracted_edges` before the save.
- Tests: `tests/test_edge_invalidation.py`, `tests/test_edge_self_candidate.py` (an edge's own stored copy is never its
  invalidation candidate), `tests/test_edge_hooks_pipeline.py`.

## Batched edge dedupe (opt-in)

- What: `Graphiti(batch_edge_dedupe=True)` sends several edges' duplicate and contradiction questions in one model call
  (`dedupe_edges.resolve_edges_batch`). Off, the code is 1.0.1's per-edge call.
- Flow (`resolve_extracted_edges`, `_gather_candidates_for_batching`): related candidates for every edge; the wide search is
  skipped for an edge with a verbatim related match (`find_verbatim_related_edge`); both lists are sorted by
  `(fact, uuid)`; `prefilter_invalidation_candidates` drops candidates that ended before the edge could start; edges still
  needing the model are chunked (`EDGE_DEDUP_BATCH_MAX_ITEMS = 12`, `EDGE_DEDUP_BATCH_MAX_CHARS = 24_000`) and each chunk
  is one call. An answer is used only if every request is covered once and every idx is in range. Parse, shape, empty,
  truncated, refusal and too-large errors (`_BATCH_FALLBACK_ERRORS`) send that chunk's edges to the per-edge call; other errors
  propagate. The batch answer enters through `precomputed_decision`; expiry, hooks and reconcile run as usual.
- Gates (`_can_batch_edge_dedupe`): same model and transport for both prompts, no replaced `resolve_edge` builder, not a
  decisions client (`DecisionsClientBase` accepts only `dedupe_nodes.nodes` and `dedupe_edges.resolve_edge`).
- Limits: serial `add_episode` only; bulk, `add_triplet` and concurrent ingestion refuse a true option. A client that raises a
  plain `Exception` for a bad reply (`gemini_client.py`, `openai_base_client.py`) is not in the fallback list and stops the
  episode. A proxy that wraps the prompt builders can be misjudged as default. The batch prompt was checked for parity
  with the single prompt, never run against a live model, so its answer quality is unmeasured. The trace records the
  sorted, pre-prefilter lists; an edge with a verbatim match has an empty invalidation list.
- Tests: `tests/utils/maintenance/test_batch_edge_dedupe.py`, `test_batch_edge_dedupe_gates.py`,
  `test_batch_edge_dedupe_new.py`, `test_batch_edge_dedupe_review_fixes.py`, `tests/prompts/test_dedupe_edges_batch_prompt.py`,
  `tests/test_batch_edge_dedupe_option.py`.

## Single-episode extraction hook

- What: `Graphiti(single_episode_extraction_hook=...)` picks the extraction route for one episode or supplies the result.
- Without the hook, `add_episode` runs 1.0.1's own route: `extract_nodes`, then `extract_edges` (span attribute
  `extraction.route` = `separate`).
- With the hook (`extraction_routing.py`, `Graphiti._extract_single_episode`): `SingleEpisodeExtractionHook.extract_single_episode(context)`
  returns `None` (use `default_extraction_route(edge_types)`: `COMBINED` unless `edge_types` is non-empty), an
  `ExtractionRoute` (`COMBINED` or `SEPARATE`), or a `SingleEpisodeExtractionResult` (nodes, edges, node episode index map)
  that skips every extraction call (`extraction.route` = `hook`). Anything else raises `TypeError`. Hook errors propagate.
- `COMBINED` calls `utils/maintenance/combined_extraction.py::extract_nodes_and_edges` (one call for nodes and edges). Both
  built-in routes then run `classify_entity_subtypes`; a hook result does not. Edges that exist (even `[]`) skip
  `extract_edges`, are resolved after `resolve_edge_pointers`, and feed the edge-evidence arguments of the node hooks.
- Limits: a hook result whose edges point at uuids not in its nodes is not validated. `_extract_and_resolve_nodes`
  (no in-tree callers), bulk and `add_triplet` do not use the hook; the ones that could be reached refuse it.
- Tests: `tests/test_extraction_routing.py`, `tests/utils/maintenance/test_combined_extraction.py`.

## Publish fence, `new_episode_uuid`, `uuid_seed`, prompt attributes, resolution trace

All are keyword-only arguments of `add_episode`, validated before any read or model call.

- `publish_fence` (`publish_fence.py`, `PublishFence`): `before_write(tx, *, episode_uuid, previous_episode_uuids)` runs after
  embeddings and before the first save; `after_write(tx, *, episode_uuid, entity_node_uuids, entity_edge_uuids,
  previous_episode_uuids)` runs after the last save and after saved records are applied to the caller's edges, on every
  provider. Both run inside `driver.execute_write`. Neo4j rolls back on a raise and may rerun the function, so both hooks must
  be idempotent. FalkorDB has no rollback: a `before_write` raise writes nothing, an `after_write` raise does not undo
  the writes. `publish_fence` with `saga` raises `ValueError`.
- `new_episode_uuid`: names the new episode node. It excludes `uuid` (`ValueError`).
- `uuid_seed` (`seeded_uuids.py`): extracted nodes and edges get `seeded_uuid(seed, kind, index)` (uuid5), where index is the
  extraction list position. `uuid_seed_preserve` lists node uuids that keep theirs (their index is still used up) and needs a
  seed. Episodic edges are seeded in `_process_episode_data`. The source of a resolution decision cannot change a seeded uuid.
  After reseeding, `ensure_seeded_uuids_free` reads the stored entities and entity edges that hold the new uuids (one batch
  read each, none without items; nodes in `uuid_seed_preserve` are skipped) and raises `ValueError` before any write when a
  stored entity has a different name or a stored edge a different fact (`normalize_string_exact`; edges compare by fact only
  because their endpoints are still unresolved). The message names the uuid only.
- `prompt_attributes`: `'all'` (default) or `'declared'`. `'declared'` shows only the attributes that the entity type declares
  in the dedupe candidates, the attribute prompt, the summary prompt and the endpoint merge. Storage is never filtered.
  Any other value raises `ValueError`.
- `resolution_trace` (`ResolutionTrace`, `ingestion/change_set.py`): records context episodes (`record_context_episodes`),
  endpoint lookups (`record_endpoint_lookup`), exact-name lookups (`record_name_lookup`), node and edge candidate pools.
- Limits: a seeded uuid covers nodes from node extraction only; endpoints materialized later cannot be preserved.
  Bulk and `add_triplet` do not accept these arguments. The fence queries and tie-order queries were checked by text;
  `tests/test_tie_order_int.py` needs a database.
- Tests: `tests/test_publish_fence.py`, `tests/test_f12_seams.py`, `tests/test_replay_capture.py`.

## Where fork options are refused

`reject_fork_hooks(graphiti, operation, per_call_options)` and `Graphiti._reject_fork_hooks` raise `ValueError` naming every
hook or option that is set. The message ends "the hooks and options run only in serial add_episode". They run before any read,
write, embedding or model call.

- Hooks (`_FORK_HOOK_NAMES`): `identity_gate_hook`, `candidate_filter_hook`, `node_pre_resolution_hook`,
  `single_episode_extraction_hook`, `edge_expiry_hook`, `edge_invalidation_hook`.
- Options (`_FORK_OPTION_NAMES`): `preserved_edge_attributes`, `batch_edge_dedupe`; they count as set when truthy.
- Refusing entry points: `add_episode_bulk`, `add_triplet`, `add_episode` with concurrent ingestion enabled for the group
  (this one also names set per-call options: `new_episode_uuid`, `publish_fence`, `resolution_trace`, `uuid_seed`,
  `uuid_seed_preserve`, `prompt_attributes`), `ConcurrentIngestor.add_episode` and `ConcurrentIngestor.add_episode_bulk`
  (`ingestion/scheduler.py`).
- Not refused: the edge save protections (they apply to every save), the empty-group rule, prompts, and the request guard.
- Test: `tests/ingestion/test_concurrent_ingestion_fork_guard.py`.

## Not ported and why

- Structured summaries (fork `7de1792`): 1.0.1 removed `summarize_context`, and `summarize_pair` only serves communities,
  which Menhir never builds.
- The `toString()` range patch for FalkorDB (fork `a3df6ee`): engine 6.x compares indexed text correctly (one probe: 48 of 120
  comparisons wrong on falkordblite 0.11.0, none of 120 on 1.0.0). The patch is gone; see the engine rule below.
- The fulltext ranking replay seam (`fulltext_ranking.py`, fork `d7b69a6`, `788c150`): not decided. Menhir's search
  replacement may become a `SearchOperations` subclass that records rankings itself; the seam stays out until that is designed.
- Own-copy rules that only serve `add_triplet` (fork `fe593a3`, `e89c11a`, `9fa129b`, `ece9de0`). The own-copy drop on the
  decision path of `_dedupe_extracted_edge` is ported.
- A two-argument entity-record resolver with a provider default group, and the `dedupe_nodes.node` and `node_list` prompts
  (not in 1.0.1).
- The `httpx` dependency change: upstream has it.

## Known limits

- Hooks, preserved attributes and batched dedupe work in serial `add_episode` only.
- Request guard and truncation cover `OpenAIGenericClient` only; `prompt_caching` exists there only.
- Neptune and Relate have no edge save protections.
- The FalkorDB engine must be 6.x. Nothing in the package checks this: the `falkordblite` extra in `pyproject.toml` is
  `>=0.5.0`, and only CI pins `falkordblite==1.0.0`. Do not run this line on engine 4.22.
- Integration (`_int`) tests, Neo4j lock behaviour and live FalkorDB behaviour are not part of the offline run; they
  run in the compatibility workflow. Prompt text was never run against a live model.
- Hosts that registered a two-argument entity-record resolver, or that rely on the old default combined route, change behaviour.

## Topology and update procedure

- `menhir/main` is the release base. Releases come from it.
- `menhir/v1` is the 1.0.1 port. It is not merged or released yet; its version is `1.0.1.post1` and nothing is tagged.
- A tag `v*.*.*` runs `.github/workflows/release-graphiti-core.yml`: the tag must equal the `pyproject.toml` version, the wheel
  must be named `archolith-graphiti-core` at the version written in that workflow (now `1.0.1.post1`), and it must contain the
  hook modules the workflow lists. A new post release needs both files edited.
- Move to a new upstream tag in a separate worktree branched from the tag, port the units again (read the fork code, check
  what upstream now does, port the rest and its tests), then run the gates. Never merge upstream `main` blindly.
- Label each fork commit exactly one of: `upstream bug fix` | `Menhir policy divergence` | `provider compatibility` |
  `temporary workaround`.
- Gate: offline suite (`uv run pytest tests -m "not integration"`), Ruff, Pyright on `graphiti_core`, and the compatibility
  workflow on Neo4j 5.26 and `falkordblite==1.0.0`.

## Configuration

- `Graphiti(graph_driver, *, embedder, cross_encoder, store_raw_episode_content, max_coroutines, tracer, trace_span_prefix,
  llm_runtime, concurrent_ingestion, identity_gate_hook, candidate_filter_hook, node_pre_resolution_hook,
  single_episode_extraction_hook, edge_expiry_hook, edge_invalidation_hook, preserved_edge_attributes, batch_edge_dedupe)`.
- `add_episode(..., *, group_id, new_episode_uuid, publish_fence, resolution_trace, uuid_seed, uuid_seed_preserve,
  prompt_attributes)`.
- `OpenAIGenericClient(config, client, max_tokens, structured_output_mode, request_guard, *, prompt_caching)`.
- Environment: `GRAPHITI_TELEMETRY_ENABLED=false` turns telemetry off; `DISABLE_NEO4J`, `DISABLE_FALKORDB`, `DISABLE_NEPTUNE`
  skip database tests; `GRAPHITI_SAVE_TEST_NEO4J_URI` gates the `_int` tests that need a disposable Neo4j.
