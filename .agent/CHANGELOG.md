# Changelog — graphiti

## 2026-12-28 — Port to upstream 1.0.1

Branch `menhir/v1` starts at upstream tag `v1.0.1` (`946db6b`); the fork behaviour is ported one unit per commit. Not merged
or released. Entries below this one describe the old 0.31/0.32 line and are cut to the ten most recent.

- F1 (`c464e8a`): package `archolith-graphiti-core` `1.0.1.post1`, fork docs, workflow edits for running outside getzep.
- F2: `''` is a real group id; only `None` is refused. Search, FalkorDB routing and lookups test `is not None`.
- F3: tolerant response models and stored entity records; `None` hardening of `EntityNode` and `EntityEdge`. The record
  group-id resolver takes one argument.
- F4: request guard, `OutputTruncatedError` and `GraphitiRequestTooLargeError` in `OpenAIGenericClient` only.
- F5: prompt JSON without embeddings and merge lineage, sorted attributes and labels, related-location rule, static-first
  prompts, `prompt_caching` switch. Structured summaries not ported.
- F6: identity gate, candidate filter, node pre-resolution hooks, dedupe request bisection, untyped attributes copied.
- F7: edge saves on Neo4j and FalkorDB never revive an expired edge, never recreate a deleted one, keep the earliest expiry;
  FalkorDB session returns records.
- F8: `reconcile_edge_copies` and `preserved_edge_attributes`.
- F9: `edge_expiry_hook` and `edge_invalidation_hook`; an edge's own stored copy is dropped from its candidates.
- F10: opt-in batched edge dedupe (`batch_edge_dedupe`), temporal prefilter, exact pre-search.
- F11: `single_episode_extraction_hook`. With no hook, 1.0.1's separate route runs (the old default was combined).
- F12: `publish_fence`, `new_episode_uuid`, `uuid_seed`, `prompt_attributes`, `resolution_trace`, `uuid ASC` tie order,
  refusal of fork options outside serial `add_episode` (`reject_fork_hooks`).
- F13: FalkorDB session records, `extraction.route` span attribute, MCP `get_status` reads the count with `execute_query`.
- F14 (`1c8ecb6`): `.github/workflows/menhir-compatibility.yml` runs the fork's tests on Neo4j 5.26 and `falkordblite==1.0.0`.
- Review fixes: B1/B2 Neo4j stored saves lock, unlock, then `MATCH` (no `MERGE`); B3 `NodeResolutions` and
  `CombinedExtraction` raise on a missing, null or non-list top-level array and on an unusable dedupe row; B4
  `_extract_json_payload` returns the text when a document that follows prose fails to decode; B5
  `ensure_seeded_uuids_free` refuses a repeated `uuid_seed` over a different stored entity or fact; L1 one
  `enabled_for_group` call per `add_episode`; L10-L12 workflow edits.
- Not ported: `toString()` range patch (engine 6.x is required instead), fulltext ranking seam, add_triplet-only own-copy rules.
- Docs: `architecture.md` and `data_models.md` rewritten for this line; `README.md` and `workflows/code_conventions.md` corrected.

## 2026-12-01 — Fulltext ranking replay seam (menhir#469)

- `fulltext_ranking.py` (new): a `FulltextRanking` hook on a ContextVar records the ranked uuids of
  the BM25 node and edge lanes, or serves them in place of the search (`get_by_uuids`, served order,
  missing uuids reported to `unavailable`). BM25 statistics span the whole index, so a replay into
  another database ranks near-ties differently without it. No hook bound: no change. The live search
  runs with the hook unbound, so a search interface that calls the function again (Menhir's does)
  records once.
- `search/search_utils.py`: `node_fulltext_search` and `edge_fulltext_search` consult the hook; the
  former bodies are `_node_fulltext_search_live` and `_edge_fulltext_search_live`.
- Tests: `tests/test_fulltext_ranking.py`, added to the compatibility workflow.

## 2026-11-26 — Default-group searches stay in the default group

- `search/search.py`: `group_ids=['']` is the default group, not "every group". Upstream turned it
  into `None`, so the duplicate and invalidation candidate searches for a default-group edge (Menhir's
  default namespace) returned other groups' edges, and a default-group episode could expire them. An
  empty list still means no group filter.
- `search/search_utils.py`, `driver/neo4j/operations/search_ops.py`,
  `driver/relate/operations/search_ops.py`: Lucene drops an empty `group_id:""` clause, so a group
  list holding `''` gets no Lucene group clause; the Cypher `group_id IN $group_ids` filter scopes it.
  Before, `['', 'x']` narrowed to `x` alone.
- Not changed: FalkorDB (one graph per group). Edges with a null `group_id` match no group list.
- Tests: `tests/utils/search/test_default_group_scope.py`; `tests/test_default_group_search_scope_int.py`
  (disposable Neo4j) fails before the fix. The unit test joins the compatibility workflow.

## 2026-11-25 — Review fixes for batched edge deduplication (menhir#91 Path B)

- `edge_operations.py`:
  - An edge whose invalidation candidates the 1.6 prefilter empties, with no duplicate candidates,
    gets an empty decision instead of the zero-candidate return. Own-end expiry and
    `edge_expiry_hook` run for it, as before the prefilter.
  - `ResolutionTrace` records the candidates from before the prefilter, so commit repair does not
    decide the dropped ones again.
  - A batch answer with an idx outside its own request's range rejects the chunk.
  - `RateLimitError`, `openai.APIError` and `httpx.HTTPError` propagate from a chunk instead of
    falling back per-edge.
  - The dead `configured_ceiling` cap is removed; a chunk over the request guard's ceiling falls
    back per-edge.
  - `decide_edge_against_candidates` gets `precomputed_decision` only when one exists; replacing
    that function turns batching off.
- `prompts/dedupe_edges.py`: batch items validate like `EdgeDuplicate`; the lenient pre-validator is
  removed. `resolve_edges_batch` is no longer abstract, and `validate_prompt_library` accepts a
  library without it. The batch prompt carries `resolve_edge`'s rules and all eight of its examples
  (the Sam, Priya and payments examples were missing; 1,648 `o200k_base` system tokens), and a
  parity test fails if a `resolve_edge` example fact is absent from it.
- Tests: `test_batch_edge_dedupe_review_fixes.py`; the legacy prompt test context gains
  `edge_requests`. Both batch test files and that test join the compatibility workflow.

## 2026-11-25 — Batched edge deduplication, temporal invalidation prefilter, and exact-edge pre-search bypass (menhir#91 Path B)

- `graphiti_core/prompts/dedupe_edges.py`, `prompts/names.py`, `prompts/lib.py`,
  `llm_client/prompt_config.py`: add `EdgeDuplicateBatchItem`, `EdgeDuplicateBatch`, and static-first
  cacheable `resolve_edges_batch` (`dedupe_edges.resolve_edges_batch`, > 1,024 `o200k_base` system
  tokens) to resolve bounded chunks of independent edge deduplication requests in a single LLM call.
- `graphiti_core/utils/maintenance/edge_operations.py`:
  - Phase 3 batched edge resolution in `resolve_extracted_edges` (`batch_edge_dedupe: bool = True`):
    batches >= 2 semantic edges into bounded chunks (`EDGE_DEDUP_BATCH_MAX_ITEMS = 12`,
    `EDGE_DEDUP_BATCH_MAX_CHARS = 24_000`), validates exact `request_id` bijection
    with per-chunk fallback to `dedupe_edges.resolve_edge`, preserves custom prompt routing /
    overrides untouched, and feeds decisions through `_dedupe_extracted_edge` so all provenance,
    attribute, self-copy, and temporal-invalidation logic stays single-sourced.
  - Item 1.6 deterministic temporal prefilter (`_prefilter_invalidation_candidates`): drops
    invalidation candidates whose validity window provably ended (`candidate.invalid_at <= r.valid_at`)
    for every possible resolved edge in `[extracted_edge, *related_edges]` before the LLM call (never
    filtering duplicate candidates).
  - Item 1.7 exact-edge pre-search bypass: resolves verbatim `existing_edges_override` hits before
    both hybrid searches and skips the unfiltered graph-wide invalidation search when the pair-scoped
    search already returned a verbatim same-direction match.
- Tests: `tests/utils/maintenance/test_batch_edge_dedupe.py`; updated exact-fact search-count
  assertions in `tests/utils/maintenance/test_edge_operations.py` and
  `tests/utils/maintenance/test_edge_dedup_scenarios.py`.
## 2026-11-25 — Cacheable static-first dedupe prompts and default-namespace exact-name lookup (menhir#91, menhir#93)

- `graphiti_core/prompts/dedupe_edges.py`: move all static rules, constraints, and disambiguation
  examples for `resolve_edge` into `Message(role='system')` (1,091 `o200k_base` tokens, clearing
  OpenAI's 1,024-token message-boundary cache floor on GPT-5.6+/GPT-6 Luna), leaving only per-edge
  `<EXISTING FACTS>`, `<FACT INVALIDATION CANDIDATES>`, and `<NEW FACT>` in `role='user'`.
- `graphiti_core/prompts/dedupe_nodes.py`: move all static rules, naming constraints, and
  disambiguation examples for `nodes` (1,102 tokens) and `node` (1,091 tokens) into `role='system'`,
  replacing positional `"Each of the above ENTITIES"` wording and keeping only per-call dynamic
  messages, entities, candidates, and entity-count reminders in `role='user'`.
- `graphiti_core/nodes.py`, `graphiti_core/utils/maintenance/node_operations.py`: preserve empty
  string `group_id == ""` in `EntityNode.get_by_names` and `_collect_exact_name_candidate_nodes`
  (`is not None` instead of truthiness) so exact-name lookup runs for Menhir's `default` namespace.
- Tests: `tests/prompts/test_dedupe_prompts_cacheable.py`,
  `tests/utils/maintenance/test_exact_name_empty_group_id.py`.

## 2026-11-25 — Sync upstream 0.32.1 (`0.32.1.post1`)

- Merged upstream `v0.32.1` (concurrent ingestion #2154, group-checked UUID operations #2178, identity
  merge #2153, Kuzu removal #2151, Relate driver). Every fork seam is kept; where upstream rewrote the
  same code (node resolution split into `resolve_extracted_nodes` / `resolve_nodes_with_candidates`,
  `decide_edge_against_candidates`, `_entity_node_record` / `_entity_edge_record`, `write_timeout`) its
  structure is adopted and the fork seam re-applied. `_entity_edge_record` uses `entity_edge_save_row`.
- `graphiti.py`, `ingestion/scheduler.py`: `Graphiti.add_episode` / `add_episode_bulk` and the public
  `ConcurrentIngestor.add_episode` / `add_episode_bulk` raise `ValueError` before concurrent ingestion
  when a fork seam is in use (`new_episode_uuid`, `publish_fence`, any fork hook,
  `preserved_edge_attributes`); `single_episode_extraction_hook` gets a class-level default.
- `ingestion/phases.py`: the invalidation call uses the fork's async `_apply_temporal_invalidation`.
- `driver/relate/operations/entity_edge_ops.py`: upstream's file, unchanged (no copy reconciliation in
  `save_bulk`; Menhir uses Neo4j only). `.agent/architecture.md` lists what concurrent ingestion lacks.
- `add_episode` always passes `identity_properties` to `resolve_extracted_nodes`, as upstream does.
- Kuzu removed from the fork tests and the compatibility workflow lists (Relate ops added);
  `pyproject.toml` version `0.32.1.post1`, `uv.lock` regenerated, `README.md` version lines.
- Tests: `test_concurrent_ingestion_fork_guard.py` (also in the compatibility workflow); the two resolver
  census tests exempt `graphiti_core/ingestion/`; upstream test stubs gain the fork attributes, and three
  identity-property tests pin the separate extraction route. No assertions changed.

## 2026-11-22 — Release prep for `v0.31.2.post4`

- `pyproject.toml`, `uv.lock` (project entry only), `.github/workflows/release-graphiti-core.yml` (reviewed
  wheel version check), `README.md` (install line and release source), `CHANGELOG.md`: bump the published
  version to `0.31.2.post4`, which carries #28, #29 and #30 (entity-edge save fixes, menhir#251, #256,
  #259-#262, review F8) from `menhir/main`. Tag `v0.31.2.post4` on the merged release-prep commit
  triggers the PyPI release.
- `.github/workflows/menhir-compatibility.yml`: the offline tests from #28-#30
  (`test_entity_edge_save_rows`, `test_entity_edge_saved_expiry`, `test_entity_edge_save_after_delete`,
  `test_add_triplet_self_candidate`, `test_preserved_edge_attributes_validation`) join the fork-contracts
  pytest step; their files, the live `_int` tests and the edited driver ops join ruff, and the driver ops
  and `record_parsers.py` join pyright.

## 2026-11-22 — add_triplet update wins over its own stored copy chosen as duplicate

- `utils/maintenance/edge_operations.py`: `_apply_update_to_own_copy`, called where dedupe picks
  a duplicate, gives the update's fact, name, attributes and validity window (both ends together,
  when it sets either) to the edge's own stored copy, so an update by uuid is no longer replaced by the stale stored fact (PR #28 review F8).
- Tests: `test_add_triplet_self_candidate.py` (LLM duplicate and exact-fact paths),
  `test_add_triplet_self_candidate_int.py` (live, duplicate answer).

## 2026-11-22 — add_triplet update keeps its fact when the stored copy is contradicted

- `utils/maintenance/edge_operations.py`: `_dedupe_extracted_edge` never returns the stored copy
  of the edge being saved (the resolved edge's uuid) as an invalidation candidate. The same-pair search returns
  that copy on an update by uuid; when the LLM marked it contradicted, the save kept the old
  fact and expired the edge (menhir#251, the path PR #28 left open).
- Tests: `test_add_triplet_self_candidate.py` (real resolution, LLM stubbed),
  `test_add_triplet_self_candidate_int.py` (live Neo4j search and save).
