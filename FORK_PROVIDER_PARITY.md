# Graphiti provider parity

Baseline for Menhir #1197 | 2026-12-12

Compare upstream `b22ae9e` with fork `a46a2edd` plus the local #258 change `4044411`. To refresh the inventory during an upstream merge, run `git diff --name-only b22ae9e 4044411 -- graphiti_core` with the corresponding new revisions. The list below uses paths relative to `graphiti_core/`.

## Contract and ownership

| Area | Shared behavior | Provider-specific work and verification |
| --- | --- | --- |
| Save | A loaded UUID remains update-only even when a fresh copy shares the batch. A newly assigned UUID is eligible for creation. Reconcile duplicate copies, let core fields override attributes and reflect effective dates on caller objects. | Neo4j locks stored copies. Falkor matches loaded relationships and guards mixed writes within one command. A missing or changed endpoint pair will skip a loaded Falkor edge. Exercise single, operations, batch and update in the compatibility workflow. |
| Time | Once expired, keep the earliest expiry and invalidation independently. A live edge's planned end can move. | Neo4j uses temporal values, Falkor uses serialized dates. Check UTC round trips and a live control in the same batch. Preserve vectors on full replacement. |
| Search | Keep explicit group scopes through search. Capture and replay ordered UUIDs at the shared search boundary. | Keep provider defaults (Neo4j empty string, Falkor underscore). When an empty group is requested, omit the unsearchable token and enforce the entire scope in Cypher before the limit. The ranking hook tests check order and missing UUIDs. They do not establish identical relevance scores or cross-database portability of a capture. |
| Ingestion | Keep candidate, identity, expiry, invalidation, seeded ID and pre-resolution hooks in Graphiti. Preserve the guard rejecting unsupported concurrent ingestion combinations. | Test routing, request isolation, duplicate reconciliation and concurrent-ingestor rejection offline. The model request and prompt modules have no graph dialect to port. |
| Publication | Keep the caller's before/after hooks on the write session. Menhir owns admission, namespace locks and recovery. | A Neo4j transaction can roll back. A native Falkor session cannot roll back multiple commands. Test refusal, failure after write, restart and recovery in Menhir #1197 before claiming application parity. |

## Review rules

For each new provider conditional in a fork modification, document the capability and add a paired observable test. Use the existing GraphDriver and operations classes. Keep query syntax and return conversion inside the driver or query builder. Avoid implicit fallback to a different engine. Recheck other providers when shared helpers change.

## Baseline inventory

### Save, expiry and invalidation (9)

`driver/falkordb/operations/entity_edge_ops.py`, `driver/neo4j/operations/entity_edge_ops.py`, `driver/neptune/operations/entity_edge_ops.py`, `driver/record_parsers.py`, `edge_expiry.py`, `edge_invalidation.py`, `edges.py`, `models/edges/edge_db_queries.py`, `utils/maintenance/edge_operations.py`.

### Scope and ranking (5)

`driver/neo4j/operations/search_ops.py`, `driver/relate/operations/search_ops.py`, `fulltext_ranking.py`, `search/search.py`, `search/search_utils.py`.

### Ingestion and publication (8)

`graphiti.py`, `ingestion/change_set.py`, `ingestion/phases.py`, `ingestion/scheduler.py`, `publish_fence.py`, `seeded_uuids.py`, `utils/bulk_utils.py`, `utils/maintenance/graph_data_operations.py`.

### Resolution and extraction (7)

`candidate_filter.py`, `errors.py`, `extraction_routing.py`, `identity_gate.py`, `node_pre_resolution.py`, `nodes.py`, `utils/maintenance/node_operations.py`.

### Model requests and prompts (13)

`llm_client/__init__.py`, `llm_client/errors.py`, `llm_client/openai_generic_client.py`, `llm_client/prompt_config.py`, `llm_client/request_guard.py`, `prompts/dedupe_edges.py`, `prompts/dedupe_nodes.py`, `prompts/extract_nodes.py`, `prompts/extract_nodes_and_edges.py`, `prompts/lib.py`, `prompts/names.py`, `prompts/prompt_helpers.py`, `prompts/summarize_nodes.py`.
