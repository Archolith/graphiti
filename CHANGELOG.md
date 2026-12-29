# Changelog

This file covers the Archolith maintenance fork published as
[`archolith-graphiti-core`](https://pypi.org/project/archolith-graphiti-core/).
The package still imports as `graphiti_core`. For the upstream project's release
history, see [getzep/graphiti](https://github.com/getzep/graphiti/releases).

## 1.0.1.post1 — 2026-12-29

[Source tag](https://github.com/Archolith/graphiti/tree/v1.0.1.post1) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/1.0.1.post1/)

### Changed

The fork is rebuilt on upstream Graphiti 1.0.1. For what changed in 1.0 itself (required group ids, removed drivers
and methods, new search API) read upstream's
`MIGRATION.md` (in the repository root). Label: `provider compatibility`.

What the fork keeps, each ported with its tests and each off or inert unless you use it, unless noted:

- `''` is a valid group id; only `None` is refused. Search, deletes and FalkorDB routing treat `''` as its own group.
- Tolerance for malformed model replies and stored entity records; cut-off replies raise `OutputTruncatedError` and an
  over-size request raises `GraphitiRequestTooLargeError` (`OpenAIGenericClient` only, with an optional `RequestGuard`).
- Stable prompts: no embeddings or merge lineage in prompt JSON, sorted attributes and labels, static text in the system
  message, `uuid ASC` tie order in search and lookups.
- Hooks on `Graphiti`: `identity_gate_hook`, `candidate_filter_hook`, `node_pre_resolution_hook`,
  `single_episode_extraction_hook`, `edge_expiry_hook`, `edge_invalidation_hook`; the option `preserved_edge_attributes`.
- `add_episode(new_episode_uuid, publish_fence, resolution_trace, uuid_seed, uuid_seed_preserve, prompt_attributes)`.
- Edge saves on Neo4j and FalkorDB never make an expired edge live again, never recreate a deleted edge, and keep the
  earliest expiry. Copies of one edge are reconciled before saving.

Fixes from the code review of this release:

- Neo4j: a stale save of a loaded edge never creates an edge. It locks and unlocks every stored copy of the uuid, then
  `MATCH`es between its own endpoints (no `MERGE`). A delete that ran first, or an edge that was moved and expired, is no
  longer written back live or as a second copy.
- A malformed model reply is an error, not an empty result: a missing, null or non-list `entity_resolutions`,
  `extracted_entities` or `edges`, an unusable dedupe row, or a missing or unreadable `duplicate_candidate_id` raises
  `ValidationError`. One unusable extraction row is still dropped.
- A cut-off JSON document after prose raises (and is retried) instead of returning an inner fragment.
- A repeated `uuid_seed` raises `ValueError` before any write when a seeded uuid is already stored for an entity with a
  different name or an edge with a different fact (nodes in `uuid_seed_preserve` are skipped; edges compare by fact only).
- `add_episode` asks `enabled_for_group` once, so fork options are never silently dropped.
- Compatibility workflow: runs `test_edge_int` and `test_node_int`, and fails when every upstream database test is
  skipped. The release check requires `seeded_uuids.py` in the wheel.

What changed from 0.32.1.post7:

- Batched edge deduplication is opt-in: `Graphiti(batch_edge_dedupe=True)`. It was on before.
- With no `single_episode_extraction_hook`, `add_episode` uses 1.0.1's separate extraction (nodes, then edges). It no longer
  extracts both in one call by default. A hook can choose the combined route.
- Fork hooks and options are refused with `ValueError` in `add_episode_bulk`, `add_triplet` and concurrent ingestion.
  They run in serial `add_episode` only.
- A group id of `None` is refused (`GroupIdValidationError`); `''` is accepted.
- `OpenAIGenericClient(..., prompt_caching=False)` is new. 1.0.1 sends `prompt_cache_options` for `gpt-6*`, which turns off
  prefix caching; pass `prompt_caching=True` to keep the saving from the static-first prompts.
- The entity-record group-id resolver (`set_entity_record_group_id_resolver`) now takes one argument, the record mapping.
  A record with a null group id and no resolver raises, as in upstream.
- FalkorDB needs engine 6.x (`falkordblite` 1.0.0 or a 6.x server). The range-comparison patch of 0.32.1.post7 is gone
  because 6.x does not have the fault. The `falkordblite` extra does not enforce a version, so check what you install.
- Vector similarity scores are rounded to 6 decimals on Neo4j and FalkorDB, so equal matches tie and are ordered by uuid
  on both. FalkorDB 6 otherwise scores them about 1e-8 apart. `min_score` is compared with the rounded score.
- Python 3.11 or newer.

Dropped: structured summaries (`summarize_context` is gone upstream), the `toString()` range patch, the fulltext ranking
replay seam, and the `add_triplet`-only own-copy rules.

## 0.32.1.post7 — 2026-12-27

[Source tag](https://github.com/Archolith/graphiti/tree/v0.32.1.post7) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.32.1.post7/)

### Fixed

FalkorDB range comparisons on range-indexed text properties. Label: `upstream bug fix`.

- On FalkorDB, `<`/`<=` on a range-indexed text property (dates and uuids are stored as text)
  returned extra rows, and `>`/`>=` could return nothing. This affected episode retrieval by
  reference time (so later episodes could reach the model as previous context), date search
  filters, uuid cursor pagination and the saga summary's "since" window.
- These comparisons now use `toString()` on FalkorDB only, so other backends' queries are
  unchanged. No index or data change is needed.

## 0.32.1.post6 — 2026-12-27

[Source tag](https://github.com/Archolith/graphiti/tree/v0.32.1.post6) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.32.1.post6/)

### Fixed

FalkorDB now saves entity edges by the same rules as Neo4j (Archolith/menhir#258, #259, #261).
Label: `upstream bug fix`.

- Saving an edge that was loaded earlier no longer clears an expiry stored since then, and no
  longer recreates an edge that was deleted since then.
- The save returns the expiry it kept, and the caller's edge objects get it.
- A FalkorDB session's `run` returns the records of a query that has any. It returned `None`.
- Full-text search with the empty group in its list returns that group's rows.
- The MCP server's `get_status` works on FalkorDB.

`PublishFence` now documents that FalkorDB sessions run separate commands, so a failure in
`after_write` does not undo earlier writes there.

## 0.32.1.post3 — 2026-12-01

[Source tag](https://github.com/Archolith/graphiti/tree/v0.32.1.post3) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.32.1.post3/)

### Added

Candidate-universe capture for replay (Archolith/menhir#469). Label: `Menhir policy divergence`.
Every default keeps the behavior of today.

- `add_episode(resolution_trace=...)`: a `ResolutionTrace` that gets the candidate pools of node and
  edge resolution (empty pools too), the context episodes (`record_context_episodes`), the endpoint
  lookups of edge resolution (`record_endpoint_lookup`) and the exact-name lookups
  (`record_name_lookup`). Rejected with concurrent ingestion.
- `add_episode(uuid_seed=...)`: new nodes and edges get uuids from the seed and their position in
  the extraction order. `None` keeps `uuid4`. Rejected with concurrent ingestion.
- `add_episode(prompt_attributes='declared')`: the dedupe candidates and the summary and attribute
  prompts show only the attributes that the entity type declares. `'all'` (the default) is the
  upstream behavior. Rejected with concurrent ingestion.
- A `uuid` tie-break (`ASC`) after the existing order in node and edge similarity and fulltext
  search, relevant-edge and invalidation-candidate queries, `EntityNode.get_by_names`,
  `EntityNode.get_by_attribute_values` and `retrieve_episodes` (after `created_at`).

## 0.31.2.post4 — 2026-11-22

[Source tag](https://github.com/Archolith/graphiti/tree/v0.31.2.post4) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.31.2.post4/)

### Fixed

Entity-edge saves (Archolith/menhir#251, #256, #259-#262). Label: `upstream bug fix` unless noted.

- One save row for every path (`entity_edge_save_row`): every core field, including
  `reference_time`, is written, and an attribute never replaces a core field (#260).
- Copies of one edge in a save batch are reconciled before the rows are built, so the stored
  result no longer depends on row order (#262).
- The Neo4j save returns the expiry it kept, and the caller's edge objects get it, so an edge
  stored expired is not reported live (#259).
- On Neo4j, a stale save of an edge loaded from the store no longer recreates an edge another
  writer deleted; the skip is logged at INFO (#261). The mark is bound to the uuid the edge was
  loaded under, so an edge given a new uuid is saved as a new edge.
- `add_triplet` updating an edge by its uuid: the edge's own stored copy is never an
  invalidation candidate (#251), and when dedupe picks that copy as the duplicate, the update's
  fact, name, attributes and validity window win over the stored ones.
- `Graphiti.preserved_edge_attributes` validates on assignment: a mapping, a core edge field name
  or a name with surrounding whitespace is rejected (#256). Label: `Menhir policy divergence`.

## 0.31.2.post3 — 2026-11-11

[Source tag](https://github.com/Archolith/graphiti/tree/v0.31.2.post3) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.31.2.post3/)

### Added

- `PublishFence` hook (`graphiti_core/publish_fence.py`) and `add_episode(new_episode_uuid=...,
  publish_fence=...)`. The fence's `before_write` and `after_write` run inside the single publish
  transaction, so a raise rolls the episode back. `new_episode_uuid` names the new
  `EpisodicNode`. The fence receives the context episode uuids actually retrieved. Combining
  `publish_fence` with `saga` or `update_communities` raises `ValueError`. With no fence, behavior
  and Cypher are unchanged. Label: `Menhir policy divergence`.

## 0.31.2.post2 — 2026-11-02

[Source tag](https://github.com/Archolith/graphiti/tree/v0.31.2.post2) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.31.2.post2/)

### Added

- `OutputTruncatedError` (`graphiti_core/llm_client/errors.py`, exported from
  `graphiti_core.llm_client`). `OpenAIGenericClient` raises it when a reply stops at the
  output token limit (`finish_reason=length`). It isn't retried at the same limit; callers
  can retry with a higher one ([#20](https://github.com/Archolith/graphiti/pull/20)).

### Changed

- A reply with `finish_reason=length` and an empty body now raises `OutputTruncatedError`
  instead of `EmptyResponseError`, so `OpenAIGenericClient.generate_response` no longer
  retries it at the same limit.

### Fixed

- `OpenAIGenericClient` no longer returns a nested fragment of a broken or cut-off JSON
  document as the payload. A reply that opens as a JSON document is decoded only from its
  start. Prose-wrapped replies are still scanned, so one that is also cut off can still
  return a fragment if the provider doesn't report `length`.

## 0.31.2.post1 — 2026-10-23

Rebased onto upstream Graphiti 0.31.2 (`getzep/graphiti` main at `3ffc978`); every fork
hook is carried over ([#17](https://github.com/Archolith/graphiti/pull/17)).
[Source tag](https://github.com/Archolith/graphiti/tree/v0.31.2.post1) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.31.2.post1/)

### Added

- `EdgeInvalidationHook` (`graphiti_core/edge_invalidation.py`): an optional policy hook
  asked before an edge is expired or invalidated by its own end, a newer candidate, or
  a contradiction. `KEEP` never adds an expiry or an invalidation compared with no hook
  ([#16](https://github.com/Archolith/graphiti/pull/16)).

### Changed

- Upstream moved temporal invalidation into a separate pass that runs one edge at a
  time. With a hook installed in `add_episode`, expiry and invalidation hooks are now
  awaited serially instead of concurrently; with no hook, behaviour is upstream's. The
  bulk path still resolves edges concurrently.
- `Graphiti` has a class-level `max_coroutines` default.

## 0.30.2.post7 — 2026-10-11

Maintenance release on the same upstream Graphiti 0.30.2 base.
[Source tag](https://github.com/Archolith/graphiti/tree/v0.30.2.post7) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.30.2.post7/)

### Fixed

- Neo4j: saving an entity edge never undoes a stored expiry. A writer that fetched an
  edge before another writer expired it used to save it back live (or with a later
  end). Once the stored edge is expired, a save keeps the earliest `expired_at` and
  the earliest non-null `invalid_at`. Other providers are unchanged
  ([#13](https://github.com/Archolith/graphiti/pull/13)).

## 0.30.2.post6 — 2026-10-10

Maintenance release on the same upstream Graphiti 0.30.2 base.
[Source tag](https://github.com/Archolith/graphiti/tree/v0.30.2.post6) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.30.2.post6/)

### Added

- `Graphiti(preserved_edge_attributes=...)`: edge property names a caller keeps on
  stored edges. When a paraphrased fact resolves to a stored edge, the named values
  survive the attribute recomputation (or clearing) and are visible to the
  edge-expiry hook. A schema field the recomputation produced still wins. Default
  is empty, which keeps current behavior
  ([#11](https://github.com/Archolith/graphiti/pull/11)).

## 0.30.2.post5 — 2026-10-10

Maintenance release on the same upstream Graphiti 0.30.2 base.
[Source tag](https://github.com/Archolith/graphiti/tree/v0.30.2.post5) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.30.2.post5/)

### Fixed

- When copies of one stored edge are reconciled, `attributes` now come from the last
  copy whose attributes resolution recomputed (or cleared). Previously the first
  copy's attributes won, so an exact-fact mention that kept the stored attributes
  could overwrite a paraphrase's recomputed ones. With no recomputed copy the
  attributes are left alone ([#9](https://github.com/Archolith/graphiti/pull/9)).

## 0.30.2.post4 — 2026-10-08

Maintenance release on the same upstream Graphiti 0.30.2 base.
[Source tag](https://github.com/Archolith/graphiti/tree/v0.30.2.post4) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.30.2.post4/)

### Fixed

- When several extracted edges of one episode (or one bulk batch) resolve to the
  same stored edge, every copy now saves with the earliest `expired_at` and
  `invalid_at`, the merged episode list and the attributes resolution computed.
  Previously the last copy saved won, so
  a copy that restated the fact could overwrite a supersession another copy found
  ([#7](https://github.com/Archolith/graphiti/pull/7)).

## 0.30.2.post3 — 2026-10-08

Maintenance release on the same upstream Graphiti 0.30.2 base.
[Source tag](https://github.com/Archolith/graphiti/tree/v0.30.2.post3) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.30.2.post3/)

### Changed

- New optional `Graphiti(edge_expiry_hook=...)`. Without a hook, or when it answers
  `EXPIRE`, edge expiry is unchanged. A hook that answers `WORLD_END` keeps an edge
  whose own `invalid_at` is the fact's world-time end (a finished trip, a past state)
  from being expired for that end alone; a contradiction that starts inside the
  fact's window still supersedes it
  ([#5](https://github.com/Archolith/graphiti/pull/5)).

## 0.30.2.post2 — 2026-10-01

Maintenance release on the same upstream Graphiti 0.30.2 base.
[Source tag](https://github.com/Archolith/graphiti/tree/v0.30.2.post2) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.30.2.post2/)

### Changed

- The combined node/edge extraction prompt now places all static instruction text
  (rules, examples, entity and fact type catalogs) in the system message and only
  per-call content in the user message. The instruction text is byte-identical to
  the previous layout; only the split point moved, so providers that cache at
  message boundaries can reuse the static prefix
  ([#3](https://github.com/Archolith/graphiti/pull/3)).
- Menhir merge-lineage attributes (`merge_audit`, `merged_from`,
  `last_merge_op_id`) are kept out of deduplication-candidate, batch-summary and
  typed attribute-extraction prompts; stored node attributes are unchanged
  ([#2](https://github.com/Archolith/graphiti/pull/2)).

## 0.30.2.post1 — 2026-09-27

First public release of the Archolith fork, based on upstream Graphiti 0.30.2.
[Source tag](https://github.com/Archolith/graphiti/tree/v0.30.2.post1) ·
[PyPI files](https://pypi.org/project/archolith-graphiti-core/0.30.2.post1/)

### Added

- Native extension hooks for extraction, deduplication candidate filtering,
  identity gating, node pre-resolution, and OpenAI-compatible request guarding.
  Menhir supplies policy through these hooks instead of replacing Graphiti
  symbols at runtime.
- Adaptive deduplication request splitting when a request exceeds the configured
  context ceiling; request-scoped lifecycle and failure metadata for the LLM
  guard.

### Changed

- Single-episode ingestion uses the combined node-and-edge extraction path.
  Request-scoped clients and edge evidence remain attached throughout extraction
  and deduplication.
- The fork is distributed under its own PyPI name with an exact version. Its
  wheel build explicitly includes `graphiti_core`, and the publishing workflow
  verifies the package identity and native hook files before upload.

### Fixed

- Preserve untyped and previously stored node attributes during updates;
  tolerate malformed entity records during extraction.
- Avoid conflating related locations during deduplication and preserve
  concurrent group/database routing. The upstream 0.30.2 search, Saga cleanup,
  and database-routing fixes are retained.

Do not install this distribution alongside upstream `graphiti-core`: both
provide the `graphiti_core` import package.
