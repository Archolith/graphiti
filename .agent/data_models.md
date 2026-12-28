# graphiti — Data Models

All models are Pydantic v2 (BaseModel) definitions in `graphiti_core`. Fields below were read from the code at upstream
1.0.1 plus the fork changes; do not add fields that are not in the source.

## Entities (Nodes)

Canonical definitions live in `graphiti_core/nodes.py`.

| Model | Fields beyond base |
|-------|--------------------|
| `EpisodicNode` | `source` (`EpisodeType`), `source_description`, `content`, `valid_at`, `entity_edges`, `episode_metadata` |
| `EntityNode` | `name_embedding`, `summary`, `attributes` |
| `CommunityNode` | `name_embedding`, `summary` |
| `SagaNode` | `summary`, `first_episode_uuid`, `last_episode_uuid`, `last_summarized_at`, `last_summarized_episode_valid_at` |

Base class `Node` carries `uuid`, `name`, `group_id`, `labels`, `created_at`.

## Edges

Canonical definitions live in `graphiti_core/edges.py`. The query text for entity-edge saves is in
`graphiti_core/models/edges/edge_db_queries.py`.

| Model | Fields beyond base |
|-------|--------------------|
| `EntityEdge` | `name`, `fact`, `fact_embedding`, `episodes`, `expired_at`, `valid_at`, `invalid_at`, `reference_time`, `attributes` |
| `EpisodicEdge`, `CommunityEdge`, `HasEpisodeEdge`, `NextEpisodeEdge` | none |

Base class `Edge` carries `uuid`, `group_id`, `source_node_uuid`, `target_node_uuid`, `created_at`.

`EntityEdge` has two private attributes the fork added (not fields, not stored):

- `_loaded_uuid` (read through the property `_loaded_from_store`): set when the edge is read from the store, bound to the uuid
  it had then. It decides whether a save is update-only (loaded) or may create (fresh). It survives `model_copy`.
- `_attributes_resolved`: set during edge resolution on a copy whose attributes were recomputed or cleared; read by
  `reconcile_edge_copies`.

## Enums

| Enum | Location | Values |
|------|----------|--------|
| `EpisodeType` | `nodes.py` | `message`, `json`, `text`, `fact_triple` |
| `ExtractionRoute` | `extraction_routing.py` | `combined`, `separate` |
| `IdentityGateDecision` | `identity_gate.py` | `allow`, `veto` |
| `CandidateFilterDecision` | `candidate_filter.py` | `include`, `exclude` |
| `PreResolutionDecision` | `node_pre_resolution.py` | `defer`, `resolve` |
| `EdgeExpiryDecision` | `edge_expiry.py` | `expire`, `world_end` |
| `EdgeInvalidationDecision`, `EdgeInvalidationReason` | `edge_invalidation.py` | `invalidate`, `keep`; `own_end`, `newer_candidate`, `contradiction` |

## Community and saga models

`CommunityNode` and `CommunityEdge` represent entity clusters; the logic is in `graphiti_core/utils/maintenance/` and the
operations in `graphiti_core/driver/operations/community_*_ops.py`. `SagaNode` with `HasEpisodeEdge` and `NextEpisodeEdge`
chain episodes (`saga_utils.py`, `saga_node_ops.py`). Menhir uses neither.

## DTOs and hook types

- `graphiti_core/graphiti_types.py`: `GraphitiClients`. `graphiti_core/models/` holds node and edge query text.
- Hook contexts and results, all in the fork modules named above: `IdentityGateContext`, `CandidateFilterContext`,
  `NodePreResolutionContext`, `PreResolutionResult`, `EdgeExpiryContext`, `EdgeInvalidationContext`,
  `SingleEpisodeExtractionContext`, `SingleEpisodeExtractionResult`. Each hook is a runtime-checkable `Protocol`.
- `PublishFence` (`publish_fence.py`): `before_write` and `after_write`.
- `RequestGuard`, `LLMRequestContext`, `LLMResponseMetadata`, `MessageSize` (`llm_client/request_guard.py`).
- `ResolutionTrace` (`ingestion/change_set.py`), `PromptAttributes` (`utils/maintenance/node_operations.py`, `'all'` or
  `'declared'`).

## Persistence reference

- Storage is behind `GraphDriver` (`driver/driver.py`) with per-entity operation classes in `driver/operations/`
  (`EntityNodeOperations`, `EntityEdgeOperations`, `EpisodicEdgeOperations`, `CommunityNodeOperations`,
  `CommunityEdgeOperations`, `SagaNodeOperations`, `SearchOperations`, `GraphMaintenanceOperations`, and others).
- Implementations: `neo4j/`, `falkordb/`, `neptune/`, `relate/` under `graphiti_core/driver/`. There is no Kuzu driver.
- Namespace accessors: `graphiti_core/namespaces/` (`NodeNamespace`, `EdgeNamespace` and per-type namespaces).
- A FalkorDB group id selects a graph; `''` is the driver's own graph.

## None-hardening

Explicit `None` is repaired at construction, in `nodes.py` and `edges.py`:

- `EntityNode.summary=None` becomes `''` (`coerce_none_summary`).
- `EntityEdge` (`coerce_none_fields`): `None` for `uuid` or `episodes` is dropped so the default factory runs; `None` for
  `group_id`, `name`, `fact`, `source_node_uuid`, `target_node_uuid` becomes `''`. `episodes` uses `default_factory=list`.
- `EntityEdge.generate_embedding` treats `fact=None` as `''`; `EntityNode` and `CommunityNode` `generate_name_embedding`
  treat `name=None` as `''`.

## Response normalization

Before-validators on response models turn malformed model output into usable data. Test file in brackets.

- `ExtractedEntity` (`prompts/extract_nodes.py`; `tests/test_response_model_normalization.py`): when `name` is absent, accepts
  `entity_name` or a string `entity` as the name, tolerates key typos (case, trailing `-`, `_`, space), accepts the single-pair
  `{<name>: <type id>}` shape, and recovers a missing `entity_type_id` from `type_id`, `type`, `type_name`, `entity_type` or
  `entity`, else 0. A missing name still raises `ValidationError`. `episode_indices` defaults to `[0]`.
- `NodeResolutions` (`prompts/dedupe_nodes.py`): missing or malformed `entity_resolutions` becomes `[]`; entries that are not
  dicts or have no integer `id` are dropped (bool is never an id); a missing `name` becomes `''` and a missing or bad
  `duplicate_candidate_id` becomes `-1`.
- `CombinedExtraction` (`prompts/extract_nodes_and_edges.py`; `tests/test_combined_extraction_models.py`): a non-dict payload
  is left to normal validation. Missing arrays become `[]` but stay required in the JSON schema. Entity rows without a usable
  name are dropped; `entity_type_id` falls back to `-1`. Edge rows missing `source_entity_name`, `target_entity_name`,
  `relation_type` or `fact` as nonblank strings are dropped; `episode_indices` keeps non-bool ints or becomes `[0]`.

## Entity record tolerance

`get_entity_node_from_record` (`nodes.py`; `tests/test_entity_record_tolerance.py`):

- Copies the record, its `attributes` and its `labels` before changing them; the caller's data is never mutated.
- Repairs a `created_at` string that ends in `Z[UTC]` by replacing that suffix with `+00:00`.
- Null group id: if `group_id` is `None` and a resolver is registered with `set_entity_record_group_id_resolver`, the resolver
  is called with ONE argument, a read-only mapping over a snapshot of the record. Its type is
  `EntityRecordGroupIdResolver = Callable[[Mapping[str, Any]], str | None]`. A `str` result (including `''`) is used; `None`
  falls through; another type raises `TypeError`. With no resolver, a null group id raises `AttributeError` as in upstream.
  There is no provider default and no `get_default_group_id` fallback. A stored group id, including `''`, never reaches the resolver.
- Repairs are logged once per record key, with a cap of 512 keys per kind.

## Single-episode extraction

Defined in `graphiti_core/extraction_routing.py`; used by `Graphiti._extract_single_episode`.

- With no hook, `add_episode` runs the separate route (`extract_nodes`, then `extract_edges`).
- `SingleEpisodeExtractionContext` (frozen dataclass): `clients`, `episode`, `previous_episodes`, `entity_types`,
  `excluded_entity_types`, `edge_type_map`, `edge_types`, `custom_extraction_instructions`. The contents are shared with the
  running call; a hook must treat them as read-only.
- `SingleEpisodeExtractionResult` (frozen dataclass): `nodes`, `edges`, `node_episode_index_map` (node uuid to episode positions,
  `{uuid: [0]}` for one episode).
- `SingleEpisodeExtractionHook.extract_single_episode(context)` returns `ExtractionRoute`, `SingleEpisodeExtractionResult` or
  `None`. `None` means `default_extraction_route(edge_types)`: `SEPARATE` when `edge_types` is non-empty, else `COMBINED`. Any
  other value raises `TypeError`; hook errors propagate.
- State travels as call arguments only. The `add_episode` span gets the attribute `extraction.route`: `combined`, `separate`
  or `hook`.
