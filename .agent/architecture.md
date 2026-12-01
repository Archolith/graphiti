# graphiti — Architecture

## Overview

Graphiti is a framework for building and querying temporal context graphs for AI agents. It incrementally integrates
episodes (messages, text, JSON) into a graph of entities, relations, and communities with temporal validity windows,
then supports hybrid retrieval (semantic + keyword + graph traversal) without full recomputation.

**Fork context:** this tree is the Archolith soft fork of upstream `getzep/graphiti`, baseline graphiti-core
`0.31.2`: upstream `main` at `3ffc978753a95fb5f363d4f6509b65ac023379cc` (tag `v0.31.2`, `d72407d`, plus six commits
that do not touch `graphiti_core`), branch `menhir/main`. `origin` is `Archolith/graphiti`; `upstream`
is `getzep/graphiti`. Semantic customization migration has begun (see `.agent/CHANGELOG.md`); Menhir's runtime
patches remain installed until Phase F.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| Core models | Pydantic v2 |
| Graph databases | Neo4j, FalkorDB, Neptune Analytics (Kuzu deprecated) |
| LLM clients | OpenAI, Azure OpenAI, Anthropic, Groq, Gemini, GLiNER2 |
| Embedders | OpenAI, Azure OpenAI, Voyage, Gemini |
| Cross-encoders (reranking) | BGE (local), OpenAI, Gemini |
| Telemetry | PostHog (opt-out), OpenTelemetry tracing |

## Data Flow

1. `Graphiti.add_episode` receives raw data (episode) via `graphiti.py`.
2. LLM clients (`llm_client/`) with prompt templates (`prompts/`) extract entities, relations, and edge temporal info.
3. Embedders (`embedder/`) embed node names/summaries for hybrid search.
4. Entities are deduplicated/resolved against existing nodes; edges get validity windows; community structure is
   maintained (`utils/`, `graph_queries.py`).
5. Nodes/edges are persisted through the driver layer (`driver/`).
6. Retrieval (`search/`) combines semantic, BM25/fulltext, and graph-distance searches, optionally reranked by a
   cross-encoder (`cross_encoder/`).

## Key Components

| Module | Role |
|--------|------|
| `graphiti.py` | `Graphiti` orchestration class: add/search/delete, driver + client wiring |
| `nodes.py`, `edges.py` | Core Pydantic node/edge models and save/get helpers |
| `models/` | Extended/derived model definitions (`nodes/`, `edges/` subpackages) |
| `driver/` | `GraphDriver` interface + Neo4j, FalkorDB, Neptune, Kuzu (deprecated) implementations; `operations/` holds per-entity operation ABCs |
| `llm_client/` | Provider LLM clients behind a common interface |
| `embedder/` | Provider embedder clients |
| `cross_encoder/` | Rerankers for search result reranking |
| `search/` | Search recipes/filters and hybrid search config |
| `namespaces/` | Namespace management (bulk ops scoped per node/edge type) |
| `migrations/` | Database migration support |
| `telemetry/` | OpenTelemetry tracing; PostHog event capture |
| `prompts/` | LLM prompt templates |
| `utils/` | Maintenance, dedup, community, and mass operations |

Provider seams: graph database (`GraphDriver`), LLM (`LLMClient`), embedder (`EmbedderClient`), reranker
(`CrossEncoderClient`). Consumers swap implementations at `Graphiti` construction. This maintenance branch started from
the unmodified v0.29.3 source baseline; Menhir still installs runtime Graphiti patches against the fork, and migration
phases are progressively moving that behavior into fork source (see Prompt JSON Serialization below,
Structured Summary Policy below, and `.agent/CHANGELOG.md`). Full removal of runtime symbol rebinding is a later
migration phase and is not yet met on this
branch.

## Prompt JSON Serialization

`graphiti_core/prompts/prompt_helpers.py::to_prompt_json` implements a native prompt-serialization
boundary: before `json.dumps`, the payload is recursively copied and normalized so that (1) dict
entries whose string key ends with `_embedding` are dropped, (2) dict entries whose value structurally
looks like an embedding vector are dropped — a list/tuple of length strictly greater than 64 whose
FIRST EIGHT items are int/float (bool excluded); this intentional sampled-head rule preserves short
numeric lists, bool lists, and string lists — and (3) non-JSON-native values (temporal-like provider
objects) are converted via callable `isoformat`, then `iso_format`, then `to_native`, with a final
`str` fallback; a conversion returning the same object short-circuits to `str`. The caller's input is
never mutated, and `ensure_ascii`/`indent` pass through to `json.dumps` unchanged. This prevents
embedding vectors from bloating prompts and prevents temporal serialization failures during episode
extraction. All prompt modules (and `search/search_helpers.py`) inherit this behavior through the
shared helper import — no runtime rebinding or patching of prompt modules is involved. This replaces
Menhir runtime patch behavior (installer #3, `_patch_graphiti_prompt_json`) at the source level.

The same boundary drops Menhir merge lineage: dict entries keyed `merge_audit`, `merged_from` or
`last_merge_op_id` are omitted at any depth. Entity attributes reach the dedup context
(`**candidate.attributes`) and the batch-summary context (`'attributes': node.attributes`) through
`to_prompt_json`; the typed attribute-extraction context renders its node dict without it, so
`node_operations._extract_entity_attributes` passes `without_merge_lineage(node.attributes)` there.
Only the prompt omits lineage: the node's stored attributes, and the attributes merged back after
extraction, keep it. This replaces Menhir's request-level filter (`_strip_merge_lineage`, Menhir #205).

## Structured Summary Policy

`graphiti_core/prompts/summarize_nodes.py` implements the Menhir structured-summary policy natively in
`summarize_context` and `summarize_pair` (installer #4, `_patch_graphiti_summarize`). Both produce exactly
two messages (system + user) and request output as `key:value` pairs separated by `' | '` with a 150-character
total ceiling, replacing the upstream prose-summary instruction style. `summarize_context` restricts the model
to the provided MESSAGES, focuses on what the entity is, its role/status, and key attributes, and requires a
GOOD/BAD example contrast; `summarize_pair` merges two summaries keeping the most current/specific values and
dropping duplicates. Context values are interpolated with raw f-strings of `context.get(...)` defaults, so
missing keys are tolerated without raising; `to_prompt_json` is deliberately not used in these two functions
(`summary_description` still uses it). The `versions` mapping points directly at the native functions with no
later rebinding, wrappers, or aliases.

Deliberate Menhir policy divergence: `summarize_context` no longer asks the model to extract entity attributes
and does not include `context['attributes']` in the prompt (upstream v0.29.3 instructs attribute extraction and
renders an ATTRIBUTES block). This mirrors the active Menhir patch and narrows the function to summary-only
output; it is an intentional tradeoff of this fork, not an omission.

## Dedup Prompt Anti-Conflation Policy (fork half of installer #11)

`graphiti_core/prompts/dedupe_nodes.py` implements Menhir's anti-conflation node-dedup prompt policy
natively in both active per-entity dedup prompts, `node` and `nodes` (including the corresponding
`versions['node']`/`versions['nodes']` entries, which point directly at the functions — no wrappers or
runtime rebinding). Both prompts' `<EXAMPLE>` blocks carry an additional counterexample: a NEW
ENTITY of `"the suburbs"` against an existing `Chicago` (Location, summary "A city where someone
lives") resolving to `duplicate_candidate_id = -1`, with an explanation that relative/descriptive
locations (the suburbs, downtown, countryside) are never the same object as a specific named city
merely because they are related or appear in movement context. The example is rendered exactly once
per prompt with the same native JSON brace style as the surrounding examples (no escaped-brace
artifacts from the original Menhir runtime patch, `_patch_graphiti_dedup_prompt`). Existing examples
and the response contract are unchanged, and `node_list` (the separate UUID-grouping prompt) is
deliberately outside this policy and untouched. Identity-gate logic remains installer #12 and is not
part of this phase.

## Single-Episode Extraction Routing (native, fork)

`Graphiti.add_episode` routes single-episode extraction through the existing combined extractor
(`graphiti_core/utils/maintenance/combined_extraction.py::extract_nodes_and_edges`) by default — one LLM call
produces both entity nodes and relationship facts, replacing the upstream two-call `extract_nodes` then
`extract_edges` sequence. This implements the fork half of Menhir installer #1 (`_patch_graphiti_combined_extraction`)
natively: the installer previously rebound module symbols (`extract_nodes`/`extract_edges`) and carried edges via a
`ContextVar` cache; the fork now routes through ordinary call arguments. This default route is a deliberate
divergence from upstream v0.29.3, whose hook-absent behavior is always the separate path.
`Graphiti._extract_single_episode` owns route selection, and
`Graphiti._extract_and_resolve_edges` accepts `precomputed_edges` so combined/hook edges skip `extract_edges` and
flow directly into `resolve_extracted_edges`. Edges are carried per-call only — no module-global state, no
`ContextVar`, nothing to reset between requests.

Route policy: `COMBINED` for ordinary schemas; `SEPARATE` fallback when custom edge schemas (`edge_types`) are
supplied. The fallback is a deliberate compatibility boundary, not a functional gap: combined-route edges also pass
through `resolve_extracted_edges` (which performs the downstream typed-attribute work), so the SEPARATE route
exists to keep custom-schema episodes on the exact pre-C1g upstream/installer path rather than to supply missing
machinery. Bulk routing (`extract_nodes_and_edges_bulk`) is unchanged.

Combined-extraction prompt caching: `graphiti_core/prompts/extract_nodes_and_edges.py::extract_message` splits its
output across messages — the system message carries the static persona, upstream's C2 instruction text (`# Goal`
through `# Output`), and the <ENTITY TYPES>/<FACT TYPES> catalogs; the user message carries only per-call content
(custom instructions, <PREVIOUS MESSAGES>, <CURRENT MESSAGES>). The text is upstream 0.31.2's byte for byte: persona +
`\n\n` + static part is the system message, and static part + user message equals upstream's single user message
(SHA-pinned in `tests/test_extract_nodes_and_edges_prompt_cacheable.py`). Upstream's configurable prompt library
(`DefaultExtractNodesAndEdgesPrompts`) delegates to `extract_message`, so routed prompts keep the split. This keeps the
system prefix stable across calls for a deployment so GPT-5.6+ models — which only reuse cached prefixes at message
boundaries — hit the prompt cache (measured 98% cached input tokens vs 0% with everything in the user message).

Neutral extension hook: a `SingleEpisodeExtractionHook` (see `graphiti_core/extraction_routing.py`) may be passed
to `Graphiti(...)` at construction. It is invoked once per `add_episode` call with a frozen
`SingleEpisodeExtractionContext` — borrowed request-local inputs (clients, episode, previous episodes, type maps,
custom instructions); the container is frozen but its contents are shared with the call and hooks must not mutate
them — and returns:

- `None` — default route selection;
- `ExtractionRoute` (`COMBINED`/`SEPARATE`) — force a built-in route; Graphiti still performs extraction;
- `SingleEpisodeExtractionResult` — the hook performed extraction; Graphiti skips its own extraction calls and
  feeds the supplied nodes/edges/index-map into native resolution, attribute extraction, and persistence.

Any other return value raises `TypeError`; hook exceptions (including cancellation) propagate and abort the call,
leaving no state to reset. The hook parameter defaults to absent; with no hook installed, behavior is the fork's
default routing above (combined by default — itself a divergence from upstream). The hook is
policy-free: it carries no Menhir receipt, marker, repair, or telemetry semantics — Phase F will wire Menhir
policy on top of this hook and remove installers #1/#2.

## Identity Gate for LLM-Proposed Node Merges (native, fork)

`node_operations._resolve_with_llm` is the seam where the dedupe LLM selects (or rejects) an existing
candidate for each extracted node. The fork exposes a neutral typed hook at exactly that boundary:
an `IdentityGateHook` (see `graphiti_core/identity_gate.py`) may be passed to `Graphiti(...)` at
construction and is invoked exactly once per *valid* LLM-proposed merge — after normalized
`NodeResolutions` are available and before `_promote_resolved_node` or any resolved-state,
uuid-map, or duplicate-pair mutation. It is never invoked for negative (`duplicate_candidate_id < 0`)
decisions, invalid candidate ids, invalid or duplicate relative ids, deterministic exact/similarity
resolution, or paths with no LLM-proposed merge. This replaces only the Graphiti-side *mechanism* of
Menhir installer #12 (`_patch_graphiti_dedup_identity_gate`, which wrapped
`node_operations._resolve_with_llm` and temporarily replaced `llm_client.generate_response`); the
Menhir policy remains outside the fork and is wired during Phase F.

Hook contract: the hook receives a frozen `IdentityGateContext` — borrowed request-local evidence
(the extracted `EntityNode`, the selected candidate `EntityNode`, the LLM's `candidate_id`, the
episode when resolution is episode-bound, the prior episodes, and the request-local
extracted/precomputed `EntityEdge` evidence available at that boundary); the container is frozen but
its contents are shared with the call and hooks must not mutate them — and must return an
`IdentityGateDecision`: `ALLOW` preserves Graphiti's ordinary promotion of the candidate; `VETO`
gives the extracted node Graphiti's ordinary no-duplicate behavior (kept as a new node). Any other
return value raises `TypeError`; hook exceptions (including cancellation) propagate and abort the
call, leaving no state to reset.

Edge evidence travels through ordinary per-call arguments — `identity_gate_edges` on
`resolve_extracted_nodes` / `_resolve_with_llm`, and an episode-indexed `extracted_edges` list on
`dedupe_nodes_bulk` — never a module global, `ContextVar`, or cache. Availability by flow: single
`add_episode` passes the combined/hook `precomputed_edges` (`None` on the separate route, where
edges do not exist yet at node-resolution time); the bulk path passes each episode's already
extracted edges at both `dedupe_nodes_bulk` and `_resolve_nodes_and_edges_bulk` (the latter's
deduped `edges_by_episode`); `add_triplet` passes the hook with no episode and no edges.
The hook parameter defaults to absent; with no hook installed, resolution behavior is byte-for-byte
the pre-D2 fork behavior (direct promotion of valid merges). Compatibility rule: identity-gate
kwargs are forwarded from `Graphiti`/bulk call paths only when a hook is configured — with no hook,
every call path (`add_episode`, `_extract_and_resolve_nodes`, `_extract_and_dedupe_nodes_bulk`,
`_resolve_nodes_and_edges_bulk`, `add_triplet`, `dedupe_nodes_bulk`'s first pass) invokes
`resolve_extracted_nodes`/`dedupe_nodes_bulk` with the exact legacy positional/keyword shape,
omitting both new kwargs entirely; edge evidence alone never triggers keyword forwarding. The hook is
policy-free: it carries no
identity heuristic (exact/substring/acronym/Jaccard), no edge-fact mention policy, no Menhir
warning text, no receipt or telemetry semantics — Phase F will wire Menhir's positive-identity
policy on top of this hook and remove installer #12.

## Candidate Filter for Node-Dedupe Candidate Pools (native, fork)

`node_operations.resolve_extracted_nodes` builds, per extracted node, a dedupe
candidate pool by running semantic search (`_collect_candidate_nodes`) and merging
those results with `existing_nodes_override` (`_merge_candidate_nodes`, order-preserving,
uuid-deduplicated). The fork exposes a neutral typed hook at exactly that boundary: a
`CandidateFilterHook` (see `graphiti_core/candidate_filter.py`) may be passed to
`Graphiti(...)` at construction and is invoked exactly once per unique merged candidate
per extracted node — after the merge/dedup above and before deterministic
exact/fuzzy resolution or LLM candidate indexing (including the building of the
LLM candidate list for unresolved nodes). It is consulted for every resolution
path because all of them consume the merged pool.

Hook contract: the hook receives a frozen `CandidateFilterContext` — borrowed
request-local inputs (the current extracted `EntityNode` and the unique merged
candidate `EntityNode`); the container is frozen but the node objects are shared with
the in-flight call and are read-only by contract (no runtime copy or immutability
enforcement) — and must return a `CandidateFilterDecision`: `INCLUDE` keeps the
candidate in that extracted node's pool; `EXCLUDE` removes it, so it can never be
resolved to (deterministically or via the LLM) for that node. The same candidate is
evaluated once for each different extracted node. Candidate order is preserved. When
all candidates for an extracted node are excluded, Graphiti's ordinary no-candidate
behavior applies: the node is kept as new, and neither the dedupe LLM nor an installed
identity-gate hook runs for it. Any other return value raises `TypeError`; hook
exceptions (including cancellation) propagate and abort the call, leaving no state to
reset — there is no module-global state, `ContextVar`, or cache, so there is no
cross-call leakage.

Compatibility rule: `resolve_extracted_nodes` gains an optional
`candidate_filter_hook` parameter and `dedupe_nodes_bulk` a matching pass-through.
The hook is forwarded from `Graphiti` at every `resolve_extracted_nodes` call path —
single `add_episode`, `_extract_and_resolve_nodes`, `_extract_and_dedupe_nodes_bulk`/
`dedupe_nodes_bulk`, `_resolve_nodes_and_edges_bulk`, and `add_triplet` — only when
configured; with no hook configured, every call path keeps the exact legacy
positional/keyword shape (the kwarg is omitted entirely, never passed as `None`).
The candidate-filter and identity-gate hooks compose independently: each is
forwarded exactly when its own hook is present, and identity edge evidence
(`identity_gate_edges`) is forwarded only when the identity hook is present. The
pre-resolution hook additionally carries its own `node_pre_resolution_edges` channel
(never reusing `identity_gate_edges`). The candidate-filter hook
is policy-free: it carries no `structure_role`/`is_view`/`view_kind`/`view_class`
predicate, no canonical-self/receipt/telemetry semantics, no logging counts, and no
source policy — this replaces only the Graphiti-side *mechanism* of Menhir installer
#14 (`_patch_graphiti_structural_candidate_isolation`, which wrapped
`node_operations._collect_candidate_nodes`); Menhir's structural/View predicate
remains outside the fork and is wired on top of this hook during Phase F.

## Edge-Expiry Hook for an Edge's Own End (native, fork; Menhir policy divergence)

Upstream temporal invalidation expires every resolved edge that carries
its own `invalid_at` ("path 1"), even with no contradiction, so a finished trip or a past
state reads as a superseded belief. Since upstream 0.31.2 edge resolution is split:
`_dedupe_extracted_edge` (dedupe, attributes, timestamps; returns the invalidation candidates,
or `None` on the early-return and exact-fact fast paths) and `_apply_temporal_invalidation`
(paths 1-3). `resolve_extracted_edges` dedupes every edge concurrently, then applies temporal
invalidation to each edge sequentially; `resolve_extracted_edge` (bulk pass 1, `add_triplet`)
runs both for one edge. The fork's `_apply_temporal_invalidation` is async and carries both
edge hooks; with neither hook it is upstream's logic unchanged. An `EdgeExpiryHook` (see
`graphiti_core/edge_expiry.py`) may be passed to `Graphiti(...)`. It is asked once per
`_apply_temporal_invalidation` call, only when the resolved edge (new, or the existing edge an
extracted edge was resolved to as a duplicate) has `invalid_at` set and `expired_at` unset. The
early-return (no candidates) and exact-fact fast paths never reach it.

The hook gets a frozen `EdgeExpiryContext` (`extracted_edge`, `resolved_edge`,
`is_duplicate`, `episode`; models borrowed, read-only by contract) and returns an
`EdgeExpiryDecision`:

- `EXPIRE`: upstream behavior (same as no hook).
- `WORLD_END`: `invalid_at` is the fact's world-time end. Path 1 is skipped. Path 2 (a
  contradicted candidate newer than the edge) gains an overlap rule: only a candidate whose
  `valid_at` is strictly before the edge's `invalid_at` truncates `invalid_at` to the
  candidate's `valid_at` and expires the edge; a candidate at or after the end is ignored.
  With an undated start the window is open: an in-window contradiction expires the edge
  with `invalid_at` kept (the upstream result). An inverted window (`invalid_at <=
  valid_at`) is expired as upstream. Path 3 (`resolve_edge_contradictions`, older
  contradicted edges) is unchanged.

Any other return value raises `TypeError`; hook exceptions propagate and abort the call. No
module-global state, `ContextVar` or cache. The hook is forwarded only when configured
(`edge_expiry_kwargs`), so with no hook every call keeps the legacy shape: `add_episode`
and `_resolve_nodes_and_edges_bulk` (`resolve_extracted_edges`), `add_episode_bulk`
(`dedupe_edges_bulk`) and `add_triplet` (`resolve_extracted_edge`, which upstream now also
passes `clients=`). `tests/test_edge_expiry.py` has a structural guard that every resolver
call in `graphiti_core`, including both `_apply_temporal_invalidation` calls, threads it; `menhir-compatibility.yml` runs it on every `menhir/**` PR.
The known limitation (bulk pass-1 in-batch duplicates) is listed in the module docstring.

Copies of one stored edge: mentions resolve in parallel, each against its own fetched copy,
and the edge save is a full replace per row, so the last copy saved would win.
`reconcile_edge_copies` gives every copy with the same uuid the earliest `expired_at`, the
earliest `invalid_at`, the union of `episodes` and the `attributes` of the last copy whose
attributes resolution recomputed or cleared, in place, in `resolve_extracted_edges`
(`add_episode`) after every edge's temporal invalidation and before the embeddings, and where
`_resolve_nodes_and_edges_bulk` combines episodes (`add_episode_bulk`). A supersession
found by any mention therefore survives every save order, hook or not
(`tests/test_edge_copy_reconcile.py`). Which copies were recomputed is tracked by the
in-memory, never-saved `EntityEdge._attributes_resolved` mark: `_dedupe_extracted_edge` sets it
where it computes or clears attributes, and `resolve_extracted_edges` resets it on every
candidate before resolving. A copy from the exact-fact fast path, or one that is only an
invalidation candidate, is never the source of the attributes, so its fetched ones never
override a recomputed copy; with no recomputed copy, attributes are left alone
(`tests/test_edge_copy_attributes.py`, including the bulk path). Assumption: concurrent
bulk episodes do not share one candidate object (the drivers here build fresh objects per
search); a shared object could have its mark cleared by another episode's reset.
A uuid group whose edges differ in group, endpoints
or fact is not copies of one edge; it is logged and left alone. The save layer also
reconciles: `add_nodes_and_edges_bulk_tx` and the Neo4j, FalkorDB and Neptune driver ops `save_bulk` run
`reconcile_edge_copies(edges, [])` before building rows (a no-op for reconciled callers), so
a caller that skips reconciliation cannot leave the stored end to row order (menhir#262).
`add_triplet` never offers an edge's own stored copy as an invalidation candidate for its
update, and `_dedupe_extracted_edge` drops any contradicted candidate with the uuid of the edge
being saved (the resolved edge), which covers the stored copy returned by the same-pair search;
an update that resolves to a different edge can still invalidate its own old copy (menhir#251;
`tests/test_add_triplet_self_candidate.py`, live `tests/test_add_triplet_self_candidate_int.py`).
When dedupe resolves an update by uuid to its own stored copy (an LLM duplicate answer or the
exact-fact fast path), `_apply_update_to_own_copy` puts the update's fact, name and attributes
(over the stored ones, preserved keys included: the caller owns them) on the copy. The validity
window is one value: an update that sets either end replaces both, as on the non-duplicate path,
else the stored window stays (mixing them could end the window before it starts);
`reference_time` when set. The copy keeps `created_at`, its expiry and the merged episodes (review F8). It runs before
contradictions and attributes are resolved.

Caller-preserved edge attributes: a fetched stored edge carries every row property in
`attributes` (`properties(e) AS attributes`), and `EntityEdge.save` writes `attributes` back as
a full replace. On the LLM duplicate path `_dedupe_extracted_edge` recomputes attributes from
an edge schema or clears them to `{}` (since upstream 0.31.2 only when a schema map is supplied,
which `resolve_extracted_edges` always does; `add_triplet` omits it and keeps attributes), which
used to drop properties a caller stores outside Graphiti (Menhir's anchored-time contract and
world-end stamp). `Graphiti(preserved_edge_attributes=...)` names such keys;
`_dedupe_extracted_edge(preserved_attributes=...)` captures their values
before the recompute/clear and restores them before the edge-expiry hook runs, so the hook
sees them and the save keeps them. Only on a duplicate (a new edge clears as upstream). Only a
schema field the recomputation produced beats the stored value; any other preserved key keeps
it even if the attribute LLM echoed or nulled it. The stored value also wins over a value the
incoming edge carried. Values are kept verbatim: a preserved stamp survives a later
contradiction that truncates `invalid_at`, so a reader must check it against the edge (Menhir's
hook requires `time_world_end == invalid_at`). The early-return and fast paths are unchanged.
Threaded through `resolve_extracted_edges`, `dedupe_edges_bulk` and every `Graphiti` resolver
call (AST-checked); empty by default, in which case calls keep the legacy shape
(`tests/test_preserved_edge_attributes.py`). Constructor validation runs before any driver is
created. `preserved_edge_attributes` is a property: a later assignment is validated the same way,
a mapping is rejected, and core edge field names are rejected because the save always writes
them from the edge (menhir#256, `tests/test_preserved_edge_attributes_validation.py`). A key a
host writes on an edge outside Graphiti and does not list here is dropped when a later
duplicate resolution recomputes or clears the attributes (menhir#257).

Stored expiry survives a stale save (Neo4j only): the entity-edge save is a full replace of the
copy a writer fetched, so a writer that fetched an edge before another writer expired it used to
save it back live (`expired_at` null, its own `invalid_at`). The Neo4j single and bulk save
queries (`_NEO4J_KEEP_STORED_EXPIRY` in `models/edges/edge_db_queries.py`) first write a lock
property, then read the stored `expired_at`/`invalid_at`, then replace. Once the stored edge is
expired, every save keeps the earliest `expired_at` and the earliest non-null `invalid_at` (the
`reconcile_edge_copies` rule), so a stale live save cannot revive it and a stale expiring save
cannot move a truncated end later. Taking the lock before the read makes the read see a
concurrent expiry that committed while the save waited (read committed). Graphiti never clears
`expired_at` on purpose, so no caller loses an un-expire; `add_triplet` reusing an expired
edge's uuid keeps it expired. A save over a live stored edge is written as given. Copies of
one edge in a batch are reconciled before the rows are built (above). The queries return the
stored `expired_at`/`invalid_at`; `apply_saved_expiry` (`edges.py`) copies them onto the
in-memory edges and logs each restore at INFO, so `AddEpisodeResults`/`AddTripletResults` never
report an edge live that is stored expired (menhir#259). It runs in `EntityEdge.save`, the
Neo4j driver ops and `add_nodes_and_edges_bulk_tx`, Neo4j only. A custom
`graph_operations_interface` bypasses these queries. FalkorDB, Neptune and Kuzu keep the
upstream save (menhir#258: Menhir runs Neo4j only).

A stale save never recreates a deleted edge (Neo4j only, menhir#261): an `EntityEdge` built from
a stored record carries the in-memory, never-saved `_loaded_uuid` mark (both record
builders set it; `model_copy` keeps it). `_loaded_from_store` holds only while `_loaded_uuid`
equals `uuid`: an edge given a new uuid (`add_triplet`'s endpoint-mismatch branch,
`model_copy(update={'uuid': ...})`) or rebuilt from `model_dump()` saves as a new edge. Its save uses the `stored=True` variant of the save queries: after the endpoints
match, it collects every stored relationship with the uuid; with none left another writer
deleted the edge and the row is skipped (logged at INFO by `report_deleted_edges_not_saved`);
otherwise it locks those copies, saves as above, and unlocks them. The bulk callers split each
batch with `save_entity_edge_rows_neo4j` (a uuid counts as loaded when any copy is). A delete
that commits after the copies were read and before they were locked raises a transient error
in the save; the driver retries the transaction function, and the retry skips the deleted edge
instead of recreating it. Accepted limits: the copy check matches the uuid anywhere, not only
between the row's endpoints, so a stale save of an edge another writer moved to new endpoints
(same uuid) recreates it at the old ones; a skipped edge is still listed in the
`AddEpisodeResults`/`AddTripletResults` and `episode.entity_edges` of that call. New edges keep the upstream
`MERGE`. Tests:
`tests/test_entity_edge_save_keeps_expiry.py` (query shape),
`tests/test_entity_edge_save_keeps_expiry_int.py` (live Neo4j, including the concurrent case;
needs `GRAPHITI_SAVE_TEST_NEO4J_URI`), `tests/test_entity_edge_saved_expiry.py` and
`tests/test_entity_edge_saved_expiry_int.py`; for the deleted-edge guard
`tests/test_entity_edge_save_after_delete.py` and `tests/test_entity_edge_save_after_delete_int.py`.

One save row for every path: `entity_edge_save_row` (`edges.py`) builds the full-replace row for
`EntityEdge.save`, `add_nodes_and_edges_bulk_tx` and the Neo4j, FalkorDB and Neptune driver ops:
every core field including `reference_time`, then attributes that do not shadow a core field
(an attribute can hold a stale string copy of a typed field). Upstream driver ops omitted
`reference_time` and let attributes overwrite core fields; Kuzu ops now pass `reference_time`
(menhir#260). Tests: `tests/test_entity_edge_save_rows.py`, `tests/test_entity_edge_save_rows_int.py`.

## Edge-Invalidation Hook: Host Veto on Expiring an Edge (native, fork)

Upstream contradiction handling is tier-blind: in `_apply_temporal_invalidation` a newer edge expires
an older contradicting one using only `valid_at`/`invalid_at`. A host that ranks sources (Menhir:
a user statement must never be expired by an agent-recorded memory) needs a veto. An
`EdgeInvalidationHook` (`graphiti_core/edge_invalidation.py`) may be passed to `Graphiti(...)`.
It is asked before the mutation it guards, only for pairs that would be written as of the ask, and at
most once per (reason, target, cause) in one call, with a frozen `EdgeInvalidationContext`
(`target_edge`, `cause_edge`, `reason`, `target_is_new`, `episode`; models borrowed, read-only).
`KEEP` means "this cause does not end this edge": the result never gains an `expired_at`, an
invalidated edge or a later `invalid_at` that no-hook resolution would not write (an earlier
`invalid_at` is possible when another, allowed cause truncates). Three sites:

- `OWN_END`: a stored duplicate the mention resolved to has its own `invalid_at` and would be
  expired (path 1). The edge-expiry hook is asked first; a `WORLD_END` answer needs no veto,
  and an inverted window is expired unasked, as upstream.
  On `KEEP` the edge stays live and its own `invalid_at` bounds it like a world-time end, so
  path 2 can only move `invalid_at` earlier. Cause: the extracted edge.
- `NEWER_CANDIDATE`: the resolved edge (new or stored) would be expired because a contradicted
  candidate starts later (path 2). `KEEP` skips that candidate; a later one may still expire it.
- `CONTRADICTION`: an older contradicted candidate would be truncated and expired (path 3).
  Only candidates the shared predicate (`_contradiction_invalidates`) selects are asked, and
  only those answered `INVALIDATE` reach `resolve_edge_contradictions`, whose logic is
  extracted into that predicate without behavior change. Cause: the extracted edge, never the
  stored duplicate it matched, so an agent restating a user fact is still the agent's mention.

`target_is_new` is "target is this call's extracted edge"; `False` does not prove it is stored.
For `CONTRADICTION` the truncation date is the resolved edge's `valid_at` (the stored
duplicate's on a match), not `cause_edge.valid_at`. Asks are memoized per object, so one
stored edge loaded twice (`add_triplet` does not dedupe related vs existing) may be asked twice.
Hook awaits can interleave concurrent resolutions of shared edge objects in bulk pass 1
(`dedupe_edges_bulk` runs `resolve_extracted_edge` per edge concurrently; `resolve_extracted_edges`
applies temporal invalidation sequentially since upstream 0.31.2); with a hook installed every
write after an await re-checks the edge, keeping an existing expiry and the earlier `invalid_at`
(no hook: upstream, unchanged). Not covered: an extracted edge's own `invalid_at` on a non-duplicate resolution
(no other cause), including `add_triplet` reusing a caller-supplied uuid.
`INVALIDATE` is upstream behavior; any other return raises `TypeError`; exceptions propagate.
Forwarded only when configured (`edge_invalidation_kwargs`), so with no hook every call keeps
its legacy shape. Copies of one stored edge: `reconcile_edge_copies` spreads the earliest expiry
any copy carries, so a veto holds across copies only if every expiry that reaches a copy was
itself allowed. A host policy that depends only on the target's and the cause's sources gives
the same answer for every copy. Known limits: `add_triplet` passes a synthetic episode (no
source signal), and bulk pass 1 (`dedupe_edges_bulk`) resolves unsaved in-batch edges, whose
source a host can only infer from `target_edge.episodes`. Tests: `tests/test_edge_invalidation.py`.

## Publish Fence: Host Hook Inside the Publish Transaction (native, fork; Menhir policy divergence)

`add_episode` persists the episode and its derived entity nodes and edges in one managed
transaction (`add_nodes_and_edges_bulk_tx`). A neutral `PublishFence` Protocol
(`graphiti_core/publish_fence.py`: `before_write(tx, *, episode_uuid, previous_episode_uuids)` and
`after_write(tx, *, episode_uuid, entity_node_uuids, entity_edge_uuids, previous_episode_uuids)`)
lets the host run its own statements on that same `tx`. `before_write` runs after the embedding
loops and before the first save (one call site ahead of the interface, Kuzu and Neo4j branches);
`after_write` runs after the last save. A raise rolls the whole transaction back, and both must be
idempotent because the driver can retry a managed transaction.

`add_episode(new_episode_uuid=..., publish_fence=...)`: `new_episode_uuid` names the newly created
`EpisodicNode` (`uuid=` still loads an existing one; both together raise `ValueError`).
`previous_episode_uuids` handed to the fence is `[ep.uuid for ep in previous_episodes]` as retrieved,
not the caller's `previous_episode_uuids` request. `publish_fence` with `saga` or
`update_communities` raises `ValueError`: both write outside the transaction. The fence kwargs are
forwarded through `_process_episode_data` and `add_nodes_and_edges_bulk(_tx)` only when a fence is
set (`publish_fence_kwargs`), so with no fence every call and every Cypher statement is unchanged.
Tests: `tests/test_publish_fence.py` (unit with a fake tx; `_int` tests against Neo4j).

## Untyped Attribute Preservation in Attribute Extraction (fork half of installer #15)

`node_operations._extract_entity_attributes` is the single boundary where node attributes
are replaced during extraction. When no typed attribute schema applies — `entity_type is None`
or the schema has no `model_fields` — the function now returns a defensive shallow copy of
`node.attributes` (absent/falsy attributes are treated as empty) instead of `{}`. No LLM call
is made in this path. `extract_attributes_from_nodes` assigns that returned dict back to
`node.attributes`, so externally owned pre-existing properties survive replacement-save
persistence, and the returned mapping never aliases the original node attribute dict.
Typed-schema behavior is unchanged: episode context build, LLM call, capped overlay merge
(`apply_capped_attributes`), shape validation, and return. This is generic and policy-free
(no Menhir predicates or names in runtime code); it replaces the Graphiti-side *mechanism* of
Menhir installer #15 (`_patch_graphiti_untyped_attribute_preservation`, which wrapped
`_extract_entity_attributes`). Menhir-side patch removal is deferred to Phase F.

## Adaptive Dedupe Request Bisection and Node Pre-Resolution (native, fork half of installer #16)

Two independent, policy-free mechanisms now live in `node_operations` and
`graphiti_core/node_pre_resolution.py`, replacing the Graphiti-side mechanics of Menhir
installer #16 (`_patch_graphiti_adaptive_dedupe`):

Adaptive request bisection. `graphiti_core/errors.py` gains a public
`GraphitiRequestTooLargeError` (a `GraphitiError` subclass). Phase D5 only *catches* it —
making real OpenAI-compatible clients raise it is owned by Phase E. When
`resolve_extracted_nodes`' single combined `_resolve_with_llm` call raises
`GraphitiRequestTooLargeError`, the dedicated recursive helper
`_resolve_unresolved_indices` bisects the unresolved index batch at its stable midpoint
and resolves left then right recursively; each retry's dedupe candidate index is rebuilt
only from the candidate pools of that subset (via `_merge_candidate_nodes`, preserving
order and uuid-dedup semantics); a singleton batch that still raises propagates the
exception unchanged. Semantic search, candidate filtering, and deterministic
exact/similarity resolution are never rerun across splits — they complete exactly once
before LLM escalation. Resolved nodes, uuid mappings, and duplicate pairs merge into the
shared batch state (no duplicate promotions), and `identity_gate_hook` /
`identity_gate_edges` are forwarded unchanged to every initial and retry LLM call, so
identity-gate decisions and edge evidence survive every split. Without the exception,
the ordinary one-request path is behavior-identical to the pre-D5 fork.

Node pre-resolution seam. `NodePreResolutionHook` (see
`graphiti_core/node_pre_resolution.py`) may be passed to `Graphiti(...)` at construction
(class-level default included, so `__init__`-bypassing instances observe "no hook") and
runs exactly once per extracted node *before* any semantic candidate search. It
receives a frozen borrowed `NodePreResolutionContext` — the extracted `EntityNode`, the
`GraphitiClients` bundle (driver/LLM/embedder access), the episode when bound, prior
episodes, the entity-type map, and the request-local edge evidence when available — and
must return a frozen `PreResolutionResult` carrying an explicit
`PreResolutionDecision` plus a payload: `DEFER` requires `resolved_node=None` and leaves
ordinary resolution untouched; `RESOLVE` requires `resolved_node` to be an `EntityNode`
and marks the node pre-resolved, excluding it from candidate search, the candidate
filter, deterministic similarity, and the dedupe LLM, committed to the final resolved
state and uuid map exactly once, with a duplicate pair recorded exactly when the
resolved UUID differs from the extracted UUID. Validation is strict: any other return
type (including a bare `EntityNode`, which is NOT an implicit `RESOLVE`), any unknown
decision, and any invalid decision/payload combination raise `TypeError`; hook
exceptions propagate with no state to reset. Edge evidence for this hook travels a
dedicated channel: `node_pre_resolution_edges` on `resolve_extracted_nodes`
(episode-indexed `node_pre_resolution_edges` on `dedupe_nodes_bulk`), forwarded only
when the pre-resolution hook is configured and never sourced from
`identity_gate_edges`; the D2 `identity_gate_edges` channel remains independent.
Ordinary nodes are searched once and realigned to original extracted-node order.

Both mechanisms compose with the D2 identity gate and D3 candidate filter: the filter
still runs once per unique merged candidate for non-pre-resolved nodes only, before
deterministic/LLM resolution; pre-resolved nodes invoke neither the candidate filter nor
the identity gate nor the dedupe LLM. The new `node_pre_resolution_hook` kwarg is
forwarded from `Graphiti` at every `resolve_extracted_nodes` path (`add_episode`,
`_extract_and_resolve_nodes`, `_extract_and_dedupe_nodes_bulk`/`dedupe_nodes_bulk`,
`_resolve_nodes_and_edges_bulk`, `add_triplet`) and through `dedupe_nodes_bulk`'s first
pass only when configured — with no hook, every call path keeps the exact legacy
positional/keyword shape (kwarg omitted, never `None`), and identity edge evidence is
still forwarded only with the identity hook. Both mechanisms are generic and carry no
Menhir canonical-self identity, UUID/namespace derivation, receipts, mode selection,
telemetry/prompt measurement, or candidate predicates: Menhir's canonical-self
pre-resolution policy and installer-#16 patch removal are wired/removed in Phase F; the
exception-raising side is Phase E.

## OpenAI-Compatible Request Guard and Context-Length Normalization (fork half of installer #17)

`graphiti_core/llm_client/request_guard.py` (new in Phase E) and the
`OpenAIGenericClient` implement the fork-native *mechanism* of Menhir installer #17
(`_patch_graphiti_openai_generic_client`): generic request sizing, an optional
pre-send ceiling, and narrow provider context-length classification. The module is
policy-free — no Menhir imports, environment-variable names, scheduler URLs, or
lifecycle policy live in the fork.

Request sizing and ceiling. Every assembled provider request is sized immediately
before send with a documented conservative estimate — char count divided by
`CHARS_PER_TOKEN = 3` (ceiling division, minimum 1), deliberately pessimistic for
code-heavy Graphiti prompts; it is an estimate for a guard, not a tokenizer. The
effective ceiling is resolved per request through a typed
`RequestCeilingResolver` seam (`async resolve_request_ceiling(context) ->
int | None`): `None` means no ceiling is configured, `0` is a deliberate opt-out
(the check stays disabled and derivation policy outside the fork must not re-enable
it), and a positive int is enforced by `enforce_request_ceiling` BEFORE the provider
call — an oversize request raises the public `GraphitiRequestTooLargeError`
(introduced in D5) with structural diagnostics only (message count, total chars,
largest messages as index/role/char-count tuples; never prompt content). Where the
ceiling comes from — endpoint/context-window probing, caching, TTLs, per-endpoint
values — is entirely consumer policy and lives outside the fork.

Context-length normalization. `is_context_length_error` classifies provider
rejections narrowly: a structured `code` attribute equal to
`context_length_exceeded`, OR a dict `body` whose `error.code` equals it — the two
are inspected independently, so a nested `context_length_exceeded` classifies even
when the top-level code is generic (e.g. `invalid_request_error`) — plus the
recognized textual fallbacks `context_length_exceeded` / `maximum context length`.
A provider context-length rejection raises
`GraphitiRequestTooLargeError` (chained `from` the provider error) inside
`_generate_response`; it is not retryable by the tenacity wrapper
(`is_server_or_retry_error` does not match it) and D5's bisection catches it. So a
deterministic oversized payload never enters an unchanged retry loop. Unrelated bad
requests and local parse failures do not match the classifier and keep their normal
behavior.

Typed, request-scoped extension seams (all optional, per Phase F's Menhir halves).
An immutable `RequestGuard` may be passed to `OpenAIGenericClient(...)` at
construction bundling: a `ceiling_resolver` (scheduler/context-window probing or
request-ceiling resolution), a `lifecycle_hook` (`on_request_started` immediately
before send — after ceiling enforcement, so rejected requests never report as
started — and `on_request_completed(context, response)` on success), a
`failure_listener` (`on_request_failed(context, error, phase, response)` with phase
`'ceiling_rejected'` or `'provider_error'`), and a `correlation_provider`
(`resolve_correlation(context) -> str | None`, invoked once per request before any
other hook). Hooks receive a frozen, explicitly bounded `LLMResponseMetadata` —
provider status, response id, raw length, a 240-character raw-response preview, and
duration when built on completion — so a consumer can reproduce its own diagnostic
records (parse failures, empty responses, provider errors) without the fork
implementing logging policy; the full raw response is never retained by the fork.
Every provider/send/parse failure — including translated OpenAI rate limits and
context-length normalization — is observed exactly once through the failure seam;
pre-send ceiling rejections and provider-call failures (rate limit, transport) carry
`response=None`. `group_id` is a partition/namespace and `prompt_name` an operation
name — they are NOT intrinsically a unique per-episode key; consumers needing
per-request correlation supply an opaque id via the `correlation_provider`, a
deliberately narrow seam: it receives the immutable measured context and may return
only a string (or None); the fork itself creates the final context via
`dataclasses.replace(correlation_id=...)`, so consumer code cannot alter the
fork-measured structural sizing facts (model, endpoint, counts, sizes, estimated
tokens, largest messages) before ceiling enforcement. The
fork keeps no module-global mutable request state, no `ContextVar`, and performs no
symbol rebinding. Hook and provider exceptions propagate and abort the request with
no state to reset.

Compatibility. With no guard (or an all-default guard) the client behaves exactly
as before: same `json_schema`/`json_object` handling, code-fence tolerance,
empty-response behavior, tracing, multilingual instructions, attribute-extraction
framing, and retry semantics for genuinely retryable failures (tenacity on
`RateLimitError`/`EmptyResponseError`/`JSONDecodeError`; a subclass retry wrapper
exists only to thread request-scoped `group_id`/`prompt_name` through, mirroring
the base tenacity configuration). Generic response normalization added: responses
with no `choices` raise a clear `EmptyResponseError` instead of an `IndexError`,
and prose-wrapped JSON is normalized by a left-to-right
`json.JSONDecoder.raw_decode` scan that returns the FIRST decodable object/array —
robust against later brace fragments, multiple payload-looking spans, and trailing
malformed braces; unparseable output still raises the original `JSONDecodeError`
so retry classification is unchanged. gpt-5*/o1/o3/o4 models send
`max_completion_tokens` instead of the rejected legacy `max_tokens` parameter. The
Menhir halves of #17 — the ceiling derivation policy, failure diagnostics, and
lifecycle telemetry — are wired through these seams in Phase F, which also removes
the installer; the Menhir-side concise-prompt/truncation-escalation retry loop
remains Menhir-owned retry policy and is not ported.

## Batched Edge Deduplication (native, fork; menhir#91 Path B)

`resolve_extracted_edges` packs edges that need a model decision into chunks of 2 to
`EDGE_DEDUP_BATCH_MAX_ITEMS` requests under `EDGE_DEDUP_BATCH_MAX_CHARS`, asks
`dedupe_edges.resolve_edges_batch` once per chunk, and passes each validated answer to
`_dedupe_extracted_edge` as `precomputed_decision`. From there the per-edge path runs unchanged:
`decide_edge_against_candidates` takes the decision in place of its model call, then provenance,
attributes, the menhir#251 self-copy filter and temporal invalidation with both hooks.

- A chunk is accepted only when every `request_id` appears once and every idx is inside its own
  request's range. Otherwise, or when the response does not validate, the chunk falls back to one
  `resolve_edge` call per edge. Provider, quota and transport errors propagate instead.
- Batching is off under prompt routing (`llm_runtime` or a custom prompt library), when
  `prompt_library.dedupe_edges.resolve_edge` is replaced, and when `_dedupe_extracted_edge` or
  `decide_edge_against_candidates` is replaced.
- The 1.6 prefilter drops invalidation candidates whose window ended before every possible
  resolved edge starts. When it empties an edge's candidates and the edge has no duplicate
  candidates, the edge gets an empty decision, not the zero-candidate return, so own-end expiry
  and `edge_expiry_hook` still run. `ResolutionTrace` records the candidates before the prefilter.
- Concurrent ingestion's commit repair (`ingestion/phases.py`) decides per edge, without batching
  or the prefilter.

## Fulltext Ranking Replay (native, fork; Menhir policy divergence, menhir#469)

`graphiti_core/fulltext_ranking.py` binds a `FulltextRanking` hook on a ContextVar.
`node_fulltext_search` and `edge_fulltext_search` (the BM25 lanes of `search()`) consult it:

- No hook: the search runs as before.
- `ranking(lane, key)` returns None: the search runs, and `observed(lane, key, uuids)` gets the
  uuids it returned, best first.
- `ranking` returns uuids: the search does not run. The items are read with `get_by_uuids` and
  returned in the served order. Served uuids that are not in the graph go to
  `unavailable(lane, key, missing)`, which may raise.
- The live search runs with the hook unbound. A driver `search_interface` that delegates back to
  the same function (Menhir's runs the stock query that way) is therefore recorded once.

The key (`fulltext_ranking_key`) names the lane, query, group ids, limit and search filter.
The reason: BM25 scores use statistics over the whole fulltext index, so other groups' documents and
deleted documents that are not merged away change near-tie rankings. A replay into another
database must use the source's ranking. The cosine lanes compare stored vectors only and are not
hooked; neither are the episode and community fulltext lanes, which ingestion does not use.

## Fork / Upstream Topology

- Canonical clone: `Archolith/graphiti` (`origin`), stays on `main`.
- Maintenance branch: `menhir/main`, the single long-lived fork line (currently upstream graphiti-core `0.31.2`
  plus fork changes, package version `0.31.2.postN`; it began at upstream `v0.29.3`,
  `021d3a57d511f21b10adaf7fa923bd5c1fce5e9d`). Releases are `v*` tags on it.
- Upstream remote: `getzep/graphiti` (`upstream`).
- Consumers pin exact fork commit SHAs; branches and tags are never used as consumption pins.
- Upstream changes are applied via assessed cherry-pick/rebase in a separate worktree, gated, then the pinned SHA is
  updated — never by blind merges of upstream `main`.

## Current Bootstrap State vs Future Migration

Current: upstream `v0.29.3` tree with Phase C migrations landed in fork source (model None-hardening, response
normalization, native prompt JSON serialization, native structured summary prompts, combined-extraction model
sanitization, native single-episode combined-extraction routing with a neutral extraction hook — see
`.agent/CHANGELOG.md`);
Menhir runtime patches remain installed
until Phase F. Menhir remote structural ingest is deferred (known unavailable capability; do not invent
`.agent/project-id`).
Future: Menhir policy divergences and provider compatibility fixes migrate as labeled commits under the four allowed
labels (`upstream bug fix` | `Menhir policy divergence` | `provider compatibility` | `temporary workaround`).

## Configuration / Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` | Neo4j connection in examples/tooling | server example uses `bolt://localhost:7687`, `neo4j`, `password` |
| `FALKORDB_HOST`, `FALKORDB_PORT` | FalkorDB connection | `localhost`, `6379` |
| `OPENAI_API_KEY` | OpenAI LLM/embedder auth | required by default clients |
| `GRAPHITI_TELEMETRY_ENABLED` | Disable PostHog telemetry | `true` |

There is no single repository-wide Neo4j password default: the core library receives configured drivers and has no
password default of its own. The server example uses `password=password`, while the MCP/Docker configuration commonly
uses `demodemo`.

## External Dependencies

- Graph databases: Neo4j 5.26+, FalkorDB, AWS Neptune Analytics; Kuzu is deprecated upstream and slated for removal.
- LLM/embedding APIs: OpenAI (default), Azure OpenAI, Anthropic, Groq, Google Gemini, Voyage.
- Search backends for hybrid fulltext: driver-provided (Neo4j, FalkorDB) or OpenSearch (Neptune/neo4j-opensearch extras).

## Upstream 0.30.2 reconciliation

The maintenance line merges the stable v0.30.2 release, retaining the fork hooks.
Single-episode extraction (hook, combined and separate routes), edge resolution and
bulk deduplication use the upstream request-scoped GraphitiClients bundle. Neither
concurrent tenant changes nor extraction hooks mutate the shared instance driver.
Upstream search reranking, Neo4j routing, saga refetch and untyped attribute fixes
are preserved. The Menhir compatibility workflow tests the merged boundaries.

## Upstream 0.31.2 reconciliation

`menhir/main` merges upstream `main` at `3ffc978` (graphiti-core 0.31.2; merge base
`eaa41286`, 71 upstream commits). Every fork hook, constructor option and prompt change is
kept; where upstream rewrote the same code, upstream's change is adopted and the fork seam
re-applied on top:

- Edge resolution split (`_dedupe_extracted_edge` + `_apply_temporal_invalidation`, temporal
  invalidation sequential after all dedupes, `invalidated_by`, `strict_edge_types` signature
  enforcement): the fork's hook-aware temporal block lives in the async
  `_apply_temporal_invalidation`; preserved attributes and the `_attributes_resolved` mark live
  in `_dedupe_extracted_edge`; `reconcile_edge_copies` runs after the invalidation loop.
- Dangling-endpoint materialization (`extract_edges` returns materialized nodes; Graphiti
  merges them): `_merge_materialized_endpoint_nodes` forwards the identity-gate,
  candidate-filter and pre-resolution hooks when configured. Combined/hook edges
  (`precomputed_edges`) skip `extract_edges`, so they materialize nothing.
- Configurable prompts / `LLMRuntime` (`generate_prompt_response`, `clients=`): fork resolver
  paths (`_resolve_with_llm`, bisection, attribute extraction) pass `clients` through; the
  combined prompt keeps the cache split (see Single-Episode Extraction Routing).
- `OpenAIGenericClient` `model=` override: the request guard sees the effective model.
- Identity-property and exact-name candidate lookups join the semantic search pool after the
  fork's pre-resolution; the candidate filter sees the whole pool, then upstream's
  identity-property resolution, similarity resolution and the identity-gated LLM step run.
- `extract_attributes_only_from_nodes` skips untyped nodes (upstream); the fork keeps the
  untyped defensive attribute copy there.
- `Graphiti.max_coroutines` has a class-level default like the fork hook attributes, for
  instances built without `__init__`.

## Known limitations: concurrent ingestion (upstream 0.32.1)

The concurrent-ingestion path (`graphiti_core/ingestion/`, and `bulk_utils.update_entity_edges_tx` /
`edge_update_bulk`) does not carry the fork's hooks, its combined extraction route, or its in-memory
saved-expiry correction and edge-copy reconciliation. On Neo4j the bulk update query is built from the
keep-stored-expiry save query, so a stored expiry survives in the database, but the results can report
an edge as live that is stored as expired. The path is guarded only when a seam is in use:
`Graphiti.add_episode`, `Graphiti.add_episode_bulk`, `ConcurrentIngestor.add_episode` and
`ConcurrentIngestor.add_episode_bulk` raise `ValueError` when `new_episode_uuid`, `publish_fence`, a fork
hook or `preserved_edge_attributes` is set (`Graphiti._reject_fork_seams_for_concurrent_ingestion`).
Menhir does not enable concurrent ingestion. Threading the seams through `ingestion/` is separate work.
