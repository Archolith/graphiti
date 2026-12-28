"""Unit-F7 entity-edge save rules (offline).

Every test pins one rule of the F7 edge save contract using fake ``run`` callables, mock
drivers and mock executors: no database is touched.
"""

import copy
import logging
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.falkordb.operations.entity_edge_ops import FalkorEntityEdgeOperations
from graphiti_core.driver.falkordb_driver import FalkorDriver, FalkorDriverSession
from graphiti_core.driver.neo4j.operations.entity_edge_ops import Neo4jEntityEdgeOperations
from graphiti_core.driver.neptune.operations.entity_edge_ops import NeptuneEntityEdgeOperations
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.record_parsers import entity_edge_from_record
from graphiti_core.driver.relate.operations.entity_edge_ops import RelateEntityEdgeOperations
from graphiti_core.edges import (
    EntityEdge,
    entity_edge_save_row,
    get_entity_edge_from_record,
    save_entity_edge,
    save_entity_edge_row_records,
    save_entity_edge_rows,
)
from graphiti_core.models.edges.edge_db_queries import (
    get_entity_edge_save_bulk_query,
    get_entity_edge_save_query,
    get_entity_edge_update_bulk_query,
    get_falkor_mixed_edge_save_query,
)
from graphiti_core.utils.bulk_utils import add_nodes_and_edges_bulk_tx, update_entity_edges_tx

NOW = datetime(2024, 3, 1, tzinfo=UTC)
STORED_EXPIRED = datetime(2024, 4, 5, tzinfo=UTC)
STORED_INVALID = datetime(2024, 4, 1, tzinfo=UTC)
REPO_ROOT = Path(__file__).resolve().parents[1]

EXPIRY_PROVIDER_PARAMS = [
    pytest.param(GraphProvider.NEO4J, id='neo4j'),
    pytest.param(GraphProvider.FALKORDB, id='falkordb'),
]
QUERY_BUILDER_PARAMS = [
    pytest.param(get_entity_edge_save_query, False, id='single'),
    pytest.param(get_entity_edge_save_bulk_query, True, id='bulk'),
]
STORED_PARAMS = [pytest.param(False, id='fresh'), pytest.param(True, id='stored')]
EDGE_OPS_PARAMS = [
    pytest.param(Neo4jEntityEdgeOperations, id='neo4j'),
    pytest.param(FalkorEntityEdgeOperations, id='falkordb'),
    pytest.param(NeptuneEntityEdgeOperations, id='neptune'),
    pytest.param(RelateEntityEdgeOperations, id='relate'),
]
HOSTILE_ATTRIBUTES: dict[str, Any] = {
    'expired_at': 'x',
    'name': 'y',
    'uuid': 'z',
    'source_uuid': 'a',
    'reference_time': 'r',
    'custom': 1,
}


# --------------------------------------------------------------------------- helpers


def _edge(uuid: str = 'e1', *, loaded: bool = False, **overrides: Any) -> EntityEdge:
    fields: dict[str, Any] = {
        'uuid': uuid,
        'group_id': 'g',
        'source_node_uuid': 'src',
        'target_node_uuid': 'tgt',
        'created_at': NOW,
        'name': 'VISITED',
        'fact': 'The user was in Rome.',
        'fact_embedding': [0.1, 0.2],
        'episodes': ['ep-1'],
        'valid_at': NOW,
        'reference_time': NOW,
        'attributes': {},
    }
    fields.update(overrides)
    edge = EntityEdge(**fields)
    edge._loaded_from_store = loaded
    return edge


def _record() -> dict[str, Any]:
    return {
        'uuid': 'e1',
        'source_node_uuid': 'src',
        'target_node_uuid': 'tgt',
        'fact': 'The user was in Rome.',
        'fact_embedding': [0.1, 0.2],
        'name': 'VISITED',
        'group_id': 'g',
        'episodes': ['ep-1'],
        'created_at': NOW,
        'expired_at': None,
        'valid_at': NOW,
        'invalid_at': None,
        'reference_time': NOW,
        'attributes': {'uuid': 'e1', 'custom': 1},
    }


def _squash(query: str) -> str:
    """Collapse the query's whitespace so substring assertions ignore layout."""
    return ' '.join(query.split())


def _row_token(bulk: bool) -> str:
    return 'edge' if bulk else '$edge_data'


def _rel_token(bulk: bool) -> str:
    return 'r' if bulk else 'e'


class _Records:
    """A save result carrying a ``records`` list, like Neo4j's EagerResult."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records


def _session_result(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], None]:
    """A FalkorDB session-style result tuple."""
    return records, ['uuid', 'expired_at', 'invalid_at'], None


class _Run:
    """A fake ``run`` callable recording each (query, kwargs) and returning a fixed result."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, query: str, **kwargs: Any) -> Any:
        self.calls.append((query, kwargs))
        return self.result


def _mock_tx(result: Any) -> MagicMock:
    tx = MagicMock()
    tx.run = AsyncMock(return_value=result)
    return tx


def _mock_driver(provider: GraphProvider, graph_ops: Any = None) -> MagicMock:
    driver = MagicMock()
    driver.provider = provider
    driver.graph_ops = graph_ops if graph_ops is not None else GraphMaintenanceOperations()
    return driver


def _mock_tx_per_row(records: list[dict[str, Any]]) -> MagicMock:
    """A fake tx whose entity-edge save returns the records of the rows it is given."""

    async def run(query: str, **kwargs: Any) -> Any:
        rows = kwargs.get('entity_edges')
        if not isinstance(rows, list):
            return _Records([])
        uuids = {row['uuid'] for row in rows}
        return _Records([record for record in records if record['uuid'] in uuids])

    tx = MagicMock()
    tx.run = AsyncMock(side_effect=run)
    return tx


def _mock_executor(result: Any = None) -> MagicMock:
    executor = MagicMock()
    executor.execute_query = AsyncMock(return_value=result)
    return executor


def _stored_records(uuid: str = 'e1') -> list[dict[str, Any]]:
    return [
        {
            'uuid': uuid,
            'expired_at': STORED_EXPIRED.isoformat(),
            'invalid_at': STORED_INVALID.isoformat(),
        }
    ]


class _QueryResult:
    """A fake FalkorDB result object: rows keyed by the header's column aliases."""

    def __init__(self, header: list[tuple[str, str]], result_set: list[list[Any]]) -> None:
        self.header = header
        self.result_set = result_set


class _FakeGraph:
    """A fake FalkorDB graph returning one fixed result object."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.queries: list[tuple[str, dict[str, Any]]] = []

    async def query(self, cypher: str, params: dict[str, Any], **kwargs: Any) -> Any:
        self.queries.append((cypher, params))
        return self.result


# ------------------------------------------------------------------ Rule 1: stored expiry


@pytest.mark.parametrize('stored', STORED_PARAMS)
@pytest.mark.parametrize(('builder', 'bulk'), QUERY_BUILDER_PARAMS)
@pytest.mark.parametrize('provider', EXPIRY_PROVIDER_PARAMS)
def test_rule1_save_queries_return_stored_expiry_columns(
    provider: GraphProvider,
    builder: Callable[..., str],
    bulk: bool,
    stored: bool,
) -> None:
    """Rule 1: every expiry-provider save query returns uuid, expired_at and invalid_at."""
    query = builder(provider, stored=stored)
    returned = query.rsplit('RETURN', 1)[1]
    assert ' AS uuid' in returned
    assert ' AS expired_at' in returned
    assert ' AS invalid_at' in returned


@pytest.mark.parametrize(('builder', 'bulk'), QUERY_BUILDER_PARAMS)
@pytest.mark.parametrize('provider', EXPIRY_PROVIDER_PARAMS)
def test_rule1_save_query_restores_earlier_stored_expiry(
    provider: GraphProvider, builder: Callable[..., str], bulk: bool
) -> None:
    """Rule 1: the save reads the stored expiry and keeps the earlier one over the row's."""
    row = _row_token(bulk)
    rel = _rel_token(bulk)
    for stored in (False, True):
        text = _squash(builder(provider, stored=stored))
        assert 'AS stored_expired_at' in text
        assert 'AS stored_invalid_at' in text
        if provider == GraphProvider.NEO4J:
            assert (
                'WHEN '
                f'{row}.expired_at IS NULL OR stored_expired_at < {row}.expired_at '
                f'THEN stored_expired_at ELSE {row}.expired_at END'
            ) in text
            assert (
                'WHEN '
                f'{row}.invalid_at IS NULL OR (stored_invalid_at IS NOT NULL AND '
                f'stored_invalid_at < {row}.invalid_at) '
                f'THEN stored_invalid_at ELSE {row}.invalid_at END'
            ) in text
        else:
            assert (
                f'{rel}.expired_at = CASE WHEN stored_expired_at IS NOT NULL AND '
                f'({row}.expired_at IS NULL OR stored_expired_at < {row}.expired_at) '
                f'THEN stored_expired_at ELSE {row}.expired_at END'
            ) in text
            assert (
                f'{rel}.invalid_at = CASE WHEN stored_expired_at IS NOT NULL AND '
                f'stored_invalid_at IS NOT NULL AND '
                f'({row}.invalid_at IS NULL OR stored_invalid_at < {row}.invalid_at) '
                f'THEN stored_invalid_at ELSE {row}.invalid_at END'
            ) in text


# ------------------------------------------------- Rule 2: invalid_at needs an expired edge


@pytest.mark.parametrize('stored', STORED_PARAMS)
@pytest.mark.parametrize(('builder', 'bulk'), QUERY_BUILDER_PARAMS)
def test_rule2_falkor_cases_guarded_by_stored_expiry(
    builder: Callable[..., str], bulk: bool, stored: bool
) -> None:
    """Rule 2: FalkorDB guards both the expired_at and the invalid_at CASE on stored expiry."""
    row = _row_token(bulk)
    rel = _rel_token(bulk)
    text = _squash(builder(GraphProvider.FALKORDB, stored=stored))
    assert text.count('stored_expired_at IS NOT NULL') == 2
    assert f'{rel}.expired_at = CASE WHEN stored_expired_at IS NOT NULL' in text
    assert (
        f'{rel}.invalid_at = CASE WHEN stored_expired_at IS NOT NULL '
        'AND stored_invalid_at IS NOT NULL'
    ) in text
    assert f'({row}.invalid_at IS NULL OR stored_invalid_at < {row}.invalid_at)' in text


@pytest.mark.parametrize('stored', STORED_PARAMS)
@pytest.mark.parametrize(('builder', 'bulk'), QUERY_BUILDER_PARAMS)
def test_rule2_neo4j_keep_clause_guarded_by_stored_expiry(
    builder: Callable[..., str], bulk: bool, stored: bool
) -> None:
    """Rule 2: the Neo4j FOREACH restoring the stored expiry only runs for an expired edge."""
    text = _squash(builder(GraphProvider.NEO4J, stored=stored))
    guard = 'FOREACH (keep IN CASE WHEN stored_expired_at IS NOT NULL THEN [1] ELSE [] END |'
    assert guard in text
    assert text.count('stored_expired_at IS NOT NULL') == 1
    assert text.index(guard) < text.index('e.expired_at = CASE')
    assert text.index(guard) < text.index('e.invalid_at = CASE')


# ---------------------------------------------------------- Rule 3: loaded edges are MATCHed


@pytest.mark.parametrize(('builder', 'bulk'), QUERY_BUILDER_PARAMS)
def test_rule3_falkor_stored_query_matches_never_merges(
    builder: Callable[..., str], bulk: bool
) -> None:
    """Rule 3: a stored FalkorDB save MATCHes the relationship and never MERGEs one."""
    rel = _rel_token(bulk)
    stored_query = builder(GraphProvider.FALKORDB, stored=True)
    assert 'MERGE' not in stored_query
    assert f'MATCH (source)-[{rel}:RELATES_TO' in _squash(stored_query)


@pytest.mark.parametrize(('builder', 'bulk'), QUERY_BUILDER_PARAMS)
def test_rule3_neo4j_stored_query_locks_stored_copies(
    builder: Callable[..., str], bulk: bool
) -> None:
    """Rule 3: a stored Neo4j save locks the stored copies and skips when none is left."""
    row = _row_token(bulk)
    text = _squash(builder(GraphProvider.NEO4J, stored=True))
    assert f'[()-[stored:RELATES_TO {{uuid: {row}.uuid}}]->() | stored] AS stored_copies' in text
    assert 'WHERE size(stored_copies) > 0' in text
    assert 'FOREACH (stored IN stored_copies | SET stored._graphiti_save_lock = true)' in text
    assert text.index('SET stored._graphiti_save_lock = true') < text.index('MATCH (source)-[')
    assert 'MERGE' not in text  # a stored save never creates the edge


@pytest.mark.parametrize(('builder', 'bulk'), QUERY_BUILDER_PARAMS)
@pytest.mark.parametrize('provider', EXPIRY_PROVIDER_PARAMS)
def test_rule3_fresh_edge_uses_merge_query(
    provider: GraphProvider, builder: Callable[..., str], bulk: bool
) -> None:
    """Rule 3: a fresh (not loaded) edge is saved with the plain MERGE query."""
    text = _squash(builder(provider, stored=False))
    assert text.count('MERGE (source)-[') == 1
    assert 'stored_copies' not in text
    assert 'loaded_uuids' not in text
    assert 'OPTIONAL MATCH' not in text


@pytest.mark.parametrize(
    'loaded', [pytest.param(True, id='loaded'), pytest.param(False, id='fresh')]
)
@pytest.mark.parametrize('provider', EXPIRY_PROVIDER_PARAMS)
@pytest.mark.asyncio
async def test_rule3_save_entity_edge_picks_query_by_loaded_mark(
    provider: GraphProvider, loaded: bool
) -> None:
    """Rule 3: save_entity_edge sends the stored query for a loaded edge, else the plain one."""
    edge = _edge('e1', loaded=loaded)
    run = _Run(None)
    await save_entity_edge(run, edge, provider)
    assert [query for query, _ in run.calls] == [
        get_entity_edge_save_query(provider, stored=loaded)
    ]


def test_rule3_record_parsers_mark_loaded_from_store() -> None:
    """Rule 3: both record parsers mark the edge they build as loaded from the store."""
    assert entity_edge_from_record(_record())._loaded_from_store is True
    assert get_entity_edge_from_record(_record())._loaded_from_store is True


# ---------------------------------------------------- Rule 4: the mark is bound to the uuid


def test_rule4_direct_construction_is_not_loaded() -> None:
    """Rule 4: a directly constructed edge carries no loaded-from-store mark."""
    edge = _edge()
    assert edge._loaded_from_store is False
    assert edge._loaded_uuid is None


def test_rule4_copies_keep_the_loaded_mark() -> None:
    """Rule 4: model_copy and copy.deepcopy keep the loaded-from-store mark."""
    loaded = entity_edge_from_record(_record())
    assert loaded.model_copy()._loaded_from_store is True
    assert loaded.model_copy(update={'fact': 'changed'})._loaded_from_store is True
    assert copy.deepcopy(loaded)._loaded_from_store is True


def test_rule4_model_dump_rebuild_is_not_loaded() -> None:
    """Rule 4: rebuilding an edge from model_dump() drops the in-memory mark."""
    loaded = entity_edge_from_record(_record())
    assert EntityEdge(**loaded.model_dump())._loaded_from_store is False


def test_rule4_uuid_change_unloads_and_restoring_uuid_reloads() -> None:
    """Rule 4: the mark is bound to the uuid, so a new uuid is a new edge."""
    loaded = entity_edge_from_record(_record())
    assert loaded._loaded_uuid == 'e1'
    loaded.uuid = 'other'
    assert loaded._loaded_from_store is False
    loaded.uuid = 'e1'
    assert loaded._loaded_from_store is True


@pytest.mark.asyncio
async def test_rule4_save_after_uuid_change_sends_plain_query() -> None:
    """Rule 4: save_entity_edge saves an edge with a reassigned uuid with the plain query."""
    loaded = entity_edge_from_record(_record())
    loaded.uuid = 'other'
    run = _Run(None)
    await save_entity_edge(run, loaded, GraphProvider.NEO4J)
    assert [query for query, _ in run.calls] == [get_entity_edge_save_query(GraphProvider.NEO4J)]


# -------------------------------------------------------------- Rule 5: row split by uuid


@pytest.mark.asyncio
async def test_rule5_loaded_uuid_sends_both_copies_to_stored_query_neo4j() -> None:
    """Rule 5: a uuid in loaded_uuids makes every row with it update-only on Neo4j."""
    fresh_copy = entity_edge_save_row(_edge('dup'))
    loaded_copy = entity_edge_save_row(_edge('dup', loaded=True))
    run = _Run(_Records([]))
    records = await save_entity_edge_row_records(
        run, [fresh_copy, loaded_copy], ['dup'], GraphProvider.NEO4J
    )
    assert records == []
    assert [query for query, _ in run.calls] == [
        get_entity_edge_save_bulk_query(GraphProvider.NEO4J, stored=True)
    ]
    assert run.calls[0][1]['entity_edges'] == [fresh_copy, loaded_copy]


@pytest.mark.asyncio
async def test_rule5_falkor_mixed_batch_sends_one_mixed_command() -> None:
    """Rule 5: a mixed fresh/loaded FalkorDB batch is one mixed command with all rows."""
    rows = [entity_edge_save_row(_edge('fresh')), entity_edge_save_row(_edge('zeta', loaded=True))]
    run = _Run(_Records([]))
    await save_entity_edge_row_records(run, rows, ['zeta', 'alpha'], GraphProvider.FALKORDB)
    assert len(run.calls) == 1
    query, params = run.calls[0]
    assert query == get_falkor_mixed_edge_save_query()
    assert params['entity_edges'] == rows
    assert params['loaded_uuids'] == ['alpha', 'zeta']


@pytest.mark.parametrize(
    'loaded', [pytest.param(True, id='loaded'), pytest.param(False, id='fresh')]
)
@pytest.mark.asyncio
async def test_rule5_falkor_batch_of_one_kind_uses_bulk_query(loaded: bool) -> None:
    """Rule 5: an all-loaded or all-fresh FalkorDB batch uses the stored or plain bulk query."""
    rows = [entity_edge_save_row(_edge('a', loaded=loaded))]
    run = _Run(_Records([]))
    loaded_uuids = {'a'} if loaded else set()
    await save_entity_edge_row_records(run, rows, loaded_uuids, GraphProvider.FALKORDB)
    assert [query for query, _ in run.calls] == [
        get_entity_edge_save_bulk_query(GraphProvider.FALKORDB, stored=loaded)
    ]
    assert run.calls[0][1]['entity_edges'] == rows
    assert 'loaded_uuids' not in run.calls[0][1]


@pytest.mark.parametrize('provider', EXPIRY_PROVIDER_PARAMS)
@pytest.mark.asyncio
async def test_rule5_empty_rows_send_no_query_and_return_empty(provider: GraphProvider) -> None:
    """Rule 5: zero rows send no query at all and return an empty record list."""
    run = _Run(_Records([{'uuid': 'unexpected', 'expired_at': None, 'invalid_at': None}]))
    assert await save_entity_edge_row_records(run, [], [], provider) == []
    assert run.calls == []


# ------------------------------------------------ Rule 6: stored expiry reaches the caller


@pytest.mark.asyncio
async def test_rule6_save_entity_edge_applies_stored_expiry() -> None:
    """Rule 6: save_entity_edge gives the caller's edge the expiry the save stored."""
    edge = _edge()
    run = _Run(_Records(_stored_records()))
    await save_entity_edge(run, edge, GraphProvider.NEO4J)
    assert edge.expired_at == STORED_EXPIRED
    assert edge.invalid_at == STORED_INVALID


@pytest.mark.asyncio
async def test_rule6_save_entity_edge_reads_falkor_session_tuple_result() -> None:
    """Rule 6: a FalkorDB session-style (records, header, None) result applies too."""
    edge = _edge()
    run = _Run(_session_result(_stored_records()))
    await save_entity_edge(run, edge, GraphProvider.FALKORDB)
    assert edge.expired_at == STORED_EXPIRED
    assert edge.invalid_at == STORED_INVALID


@pytest.mark.asyncio
async def test_rule6_save_entity_edge_rows_applies_stored_expiry() -> None:
    """Rule 6: save_entity_edge_rows gives the caller's edges the stored expiry."""
    edge = _edge('e1', loaded=True)
    run = _Run(_Records(_stored_records()))
    await save_entity_edge_rows(run, [edge], [entity_edge_save_row(edge)], GraphProvider.NEO4J)
    assert edge.expired_at == STORED_EXPIRED
    assert edge.invalid_at == STORED_INVALID


@pytest.mark.parametrize('provider', EXPIRY_PROVIDER_PARAMS)
@pytest.mark.asyncio
async def test_rule6_bulk_tx_applies_stored_expiry(provider: GraphProvider) -> None:
    """Rule 6: add_nodes_and_edges_bulk_tx applies the expiry its save returned."""
    edge = _edge('e1', loaded=True)
    tx = _mock_tx(_Records(_stored_records()))
    await add_nodes_and_edges_bulk_tx(tx, [], [], [], [edge], MagicMock(), _mock_driver(provider))
    assert edge.expired_at == STORED_EXPIRED
    assert edge.invalid_at == STORED_INVALID


@pytest.mark.asyncio
async def test_rule6_bulk_tx_reads_falkor_session_tuple_result() -> None:
    """Rule 6: a FalkorDB session-style result reaches the bulk tx caller's edges."""
    edge = _edge('e1', loaded=True)
    tx = _mock_tx(_session_result(_stored_records()))
    driver = _mock_driver(GraphProvider.FALKORDB)
    await add_nodes_and_edges_bulk_tx(tx, [], [], [], [edge], MagicMock(), driver)
    assert edge.expired_at == STORED_EXPIRED
    assert edge.invalid_at == STORED_INVALID


@pytest.mark.parametrize('provider', EXPIRY_PROVIDER_PARAMS)
@pytest.mark.asyncio
async def test_rule6_update_entity_edges_tx_applies_stored_expiry(provider: GraphProvider) -> None:
    """Rule 6: update_entity_edges_tx applies the expiry the update returned."""
    edge = _edge('e1')
    tx = _mock_tx(_Records(_stored_records()))
    await update_entity_edges_tx(tx, [edge], MagicMock(), _mock_driver(provider))
    assert edge.expired_at == STORED_EXPIRED
    assert edge.invalid_at == STORED_INVALID


@pytest.mark.asyncio
async def test_rule6_missing_result_leaves_edges_unchanged_and_silent(caplog) -> None:
    """Rule 6: a save with no result changes nothing and logs no 'was not saved' message."""
    single = _edge('single', loaded=True)
    bulk = _edge('bulk', loaded=True)
    batched = _edge('batched', loaded=True)
    with caplog.at_level(logging.INFO, logger='graphiti_core.edges'):
        await save_entity_edge(_Run(None), single, GraphProvider.NEO4J)
        await save_entity_edge_rows(
            _Run(None), [bulk], [entity_edge_save_row(bulk)], GraphProvider.NEO4J
        )
        await add_nodes_and_edges_bulk_tx(
            _mock_tx(None), [], [], [], [batched], MagicMock(), _mock_driver(GraphProvider.NEO4J)
        )
    for edge in (single, bulk, batched):
        assert edge.expired_at is None
        assert edge.invalid_at is None
    assert [r.getMessage() for r in caplog.records if 'was not saved' in r.getMessage()] == []


# -------------------------------------------------------- Rule 7: one row builder, core wins


@pytest.mark.parametrize(
    ('endpoint_kwargs', 'source_key', 'target_key'),
    [
        pytest.param({}, 'source_node_uuid', 'target_node_uuid', id='node-uuid-keys'),
        pytest.param(
            {'source_key': 'source_uuid', 'target_key': 'target_uuid'},
            'source_uuid',
            'target_uuid',
            id='uuid-keys',
        ),
    ],
)
def test_rule7_row_drops_stale_attribute_copies(
    endpoint_kwargs: dict[str, str], source_key: str, target_key: str
) -> None:
    """Rule 7: a core field always wins over a same-named attribute, whatever the key."""
    edge = _edge(expired_at=STORED_EXPIRED, attributes=dict(HOSTILE_ATTRIBUTES))
    row = entity_edge_save_row(edge, **endpoint_kwargs)
    assert row['uuid'] == 'e1'
    assert row['name'] == 'VISITED'
    assert row['expired_at'] == STORED_EXPIRED
    assert row['reference_time'] == NOW
    assert row[source_key] == 'src'
    assert row[target_key] == 'tgt'
    assert row['custom'] == 1
    for stale in ('x', 'y', 'z', 'a', 'r'):
        assert stale not in row.values()
    if source_key == 'source_node_uuid':
        assert 'source_uuid' not in row
        assert 'target_uuid' not in row


@pytest.mark.parametrize(
    'save_bulk', [pytest.param(False, id='save'), pytest.param(True, id='save_bulk')]
)
@pytest.mark.parametrize('ops_cls', EDGE_OPS_PARAMS)
@pytest.mark.asyncio
async def test_rule7_ops_rows_drop_stale_attribute_copies(ops_cls: type, save_bulk: bool) -> None:
    """Rule 7: every driver's save and save_bulk build their rows with entity_edge_save_row."""
    edge = _edge(expired_at=STORED_EXPIRED, attributes=dict(HOSTILE_ATTRIBUTES))
    executor = _mock_executor(_Records([]))
    ops = ops_cls()
    if save_bulk:
        await ops.save_bulk(executor, [edge])
        (row,) = executor.execute_query.call_args.kwargs['entity_edges']
        assert row['source_node_uuid'] == 'src'
        assert row['target_node_uuid'] == 'tgt'
        assert 'source_uuid' not in row
        assert 'target_uuid' not in row
    else:
        await ops.save(executor, edge)
        row = executor.execute_query.call_args.kwargs['edge_data']
        assert row['source_uuid'] == 'src'
        assert row['target_uuid'] == 'tgt'
        assert 'source_node_uuid' not in row
        assert 'target_node_uuid' not in row
    assert row['uuid'] == 'e1'
    assert row['name'] == 'VISITED'
    assert row['expired_at'] == STORED_EXPIRED
    assert row['reference_time'] == NOW
    assert row['custom'] == 1
    for stale in ('x', 'y', 'z', 'a', 'r'):
        assert stale not in row.values()


# ---------------------------------------------------- Rule 8: statement order and one command


@pytest.mark.parametrize(('builder', 'bulk'), QUERY_BUILDER_PARAMS)
def test_rule8_neo4j_plain_query_locks_before_read_and_replaces_after(
    builder: Callable[..., str], bulk: bool
) -> None:
    """Rule 8: the plain Neo4j save writes the lock, reads the stored values, then replaces."""
    row = _row_token(bulk)
    text = _squash(builder(GraphProvider.NEO4J, stored=False))
    lock = text.index('SET e._graphiti_save_lock = true')
    read = text.index('e.expired_at AS stored_expired_at')
    replace = text.index(f'SET e = {row}')
    assert lock < read < replace


@pytest.mark.parametrize(('builder', 'bulk'), QUERY_BUILDER_PARAMS)
def test_rule8_neo4j_stored_query_locks_and_unlocks_copies_before_its_match(
    builder: Callable[..., str], bulk: bool
) -> None:
    """Rule 8: the stored Neo4j save locks and unlocks the copies, then MATCHes the edge.

    The unlock comes before the MATCH: a row the MATCH drops (the edge was moved) never reaches
    a later unlock and would keep the lock property for good. There is no MERGE.
    """
    text = _squash(builder(GraphProvider.NEO4J, stored=True))
    lock = text.index('SET stored._graphiti_save_lock = true')
    unlock = text.index('REMOVE stored._graphiti_save_lock')
    match = text.index('MATCH (source)-[')
    returned = text.rindex('RETURN')
    assert lock < unlock < match < returned
    assert 'MERGE' not in text


@pytest.mark.parametrize('stored', STORED_PARAMS)
@pytest.mark.parametrize(('builder', 'bulk'), QUERY_BUILDER_PARAMS)
def test_rule8_falkor_query_is_one_command_with_one_return(
    builder: Callable[..., str], bulk: bool, stored: bool
) -> None:
    """Rule 8: a FalkorDB save reads, sets and restores in one query string with one RETURN."""
    _assert_one_falkor_command(builder(GraphProvider.FALKORDB, stored=stored), bulk=bulk)


def test_rule8_falkor_mixed_query_is_one_command_with_one_return() -> None:
    """Rule 8: the FalkorDB mixed save is also one query string with exactly one RETURN."""
    _assert_one_falkor_command(get_falkor_mixed_edge_save_query(), bulk=True)


def _assert_one_falkor_command(query: str, *, bulk: bool) -> None:
    text = _squash(query)
    row = _row_token(bulk)
    rel = _rel_token(bulk)
    assert query.count('RETURN') == 1
    read = text.index('AS stored_expired_at')
    set_row = text.index(f'SET {rel} = {row}')
    restore = text.index(f'{rel}.expired_at = CASE')
    returned = text.index('RETURN')
    assert read < set_row < restore < returned


# ------------------------------------------------------------------- Other (a) - (f)


def _upstream_query_namespace() -> dict[str, Any]:
    """Execute the upstream v1.0.1 edge query module out of git in a private namespace."""
    try:
        shown = subprocess.run(
            ['git', 'show', 'v1.0.1:graphiti_core/models/edges/edge_db_queries.py'],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        pytest.skip('git is not available')
    if shown.returncode != 0 or not shown.stdout.strip():
        pytest.skip('the upstream v1.0.1 query module is not available from git')
    namespace: dict[str, Any] = {}
    exec(compile(shown.stdout, '<v1.0.1 edge_db_queries>', 'exec'), namespace)
    return namespace


UPSTREAM_BUILDERS = [
    pytest.param(
        GraphProvider.NEPTUNE,
        get_entity_edge_save_query,
        'get_entity_edge_save_query',
        id='neptune-single',
    ),
    pytest.param(
        GraphProvider.NEPTUNE,
        get_entity_edge_save_bulk_query,
        'get_entity_edge_save_bulk_query',
        id='neptune-bulk',
    ),
    pytest.param(
        GraphProvider.RELATE,
        get_entity_edge_save_query,
        'get_entity_edge_save_query',
        id='relate-single',
    ),
    pytest.param(
        GraphProvider.RELATE,
        get_entity_edge_save_bulk_query,
        'get_entity_edge_save_bulk_query',
        id='relate-bulk',
    ),
]


@pytest.mark.parametrize(('provider', 'builder', 'builder_name'), UPSTREAM_BUILDERS)
def test_other_a_neptune_and_relate_queries_match_upstream_v101(
    provider: GraphProvider, builder: Callable[..., str], builder_name: str
) -> None:
    """Other (a): Neptune and Relate save query text is unchanged from upstream v1.0.1."""
    upstream = _upstream_query_namespace()
    assert builder(provider) == upstream[builder_name](provider)


@pytest.mark.parametrize('provider', list(GraphProvider), ids=lambda provider: provider.value)
def test_other_b_every_provider_has_one_merge_and_an_update_query(provider: GraphProvider) -> None:
    """Other (b): every provider's bulk save has one MERGE and a MATCH-only update query."""
    save = get_entity_edge_save_bulk_query(provider)
    assert save.count('MERGE (source)-[') == 1
    update = get_entity_edge_update_bulk_query(provider)
    assert update.count('MATCH (source)-[') == 1
    assert 'MERGE (source)-[' not in update
    assert update == save.replace('MERGE (source)-[', 'MATCH (source)-[')


class _OldSignatureGraphOps(GraphMaintenanceOperations):
    """A third-party graph_ops override written before loaded_edge_uuids existed."""

    def __init__(self) -> None:
        self.saved_edges: list[list[dict[str, Any]]] = []

    async def add_nodes_and_edges_bulk(
        self,
        driver: Any,
        tx: Any,
        episodes: list[dict],
        episodic_edges: list[Any],
        nodes: list[dict],
        edges: list[dict],
    ) -> None:
        self.saved_edges.append(edges)


class _LoadedUuidGraphOps(GraphMaintenanceOperations):
    """A graph_ops override that accepts loaded_edge_uuids and returns save records."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.loaded_edge_uuids: list[Any] = []

    async def add_nodes_and_edges_bulk(
        self,
        driver: Any,
        tx: Any,
        episodes: list[dict],
        episodic_edges: list[Any],
        nodes: list[dict],
        edges: list[dict],
        *,
        loaded_edge_uuids: Any = (),
    ) -> list[Any] | None:
        self.loaded_edge_uuids.append(loaded_edge_uuids)
        return self.records


@pytest.mark.parametrize(
    'provider',
    [
        pytest.param(GraphProvider.NEPTUNE, id='neptune'),
        pytest.param(GraphProvider.RELATE, id='relate'),
    ],
)
@pytest.mark.asyncio
async def test_other_c_old_signature_graph_ops_gets_no_keyword_on_non_expiry_provider(
    provider: GraphProvider,
) -> None:
    """Other (c): a non-expiry provider calls an old-signature graph_ops without the keyword."""
    ops = _OldSignatureGraphOps()
    tx = _mock_tx(_Records([]))
    edge = _edge('e1', loaded=True)
    await add_nodes_and_edges_bulk_tx(
        tx, [], [], [], [edge], MagicMock(), _mock_driver(provider, ops)
    )
    assert [[row['uuid'] for row in edges] for edges in ops.saved_edges] == [['e1']]
    assert tx.run.await_count == 0


@pytest.mark.parametrize('provider', EXPIRY_PROVIDER_PARAMS)
@pytest.mark.asyncio
async def test_other_c_expiry_provider_passes_loaded_uuids_and_applies_records(
    provider: GraphProvider,
) -> None:
    """Other (c): an expiry provider passes loaded_edge_uuids and applies the records."""
    ops = _LoadedUuidGraphOps(_stored_records())
    edge = _edge('e1', loaded=True)
    await add_nodes_and_edges_bulk_tx(
        _mock_tx(None), [], [], [], [edge], MagicMock(), _mock_driver(provider, ops)
    )
    assert [set(loaded) for loaded in ops.loaded_edge_uuids] == [{'e1'}]
    assert edge.expired_at == STORED_EXPIRED
    assert edge.invalid_at == STORED_INVALID


@pytest.mark.asyncio
async def test_other_d_base_bulk_on_neo4j_returns_records_and_uses_stored_query() -> None:
    """Other (d): the base bulk save returns records and saves loaded rows update-only."""
    rows = [
        entity_edge_save_row(_edge('fresh')),
        entity_edge_save_row(_edge('loaded', loaded=True)),
    ]
    records = [
        {'uuid': 'fresh', 'expired_at': None, 'invalid_at': None},
        {'uuid': 'loaded', 'expired_at': STORED_EXPIRED.isoformat(), 'invalid_at': None},
    ]
    tx = _mock_tx_per_row(records)
    result = await GraphMaintenanceOperations().add_nodes_and_edges_bulk(
        _mock_driver(GraphProvider.NEO4J), tx, [], [], [], rows, loaded_edge_uuids={'loaded'}
    )
    assert result == records
    edge_calls = [call for call in tx.run.call_args_list if 'entity_edges' in call.kwargs]
    assert [call.args[0] for call in edge_calls] == [
        get_entity_edge_save_bulk_query(GraphProvider.NEO4J),
        get_entity_edge_save_bulk_query(GraphProvider.NEO4J, stored=True),
    ]
    assert [[row['uuid'] for row in call.kwargs['entity_edges']] for call in edge_calls] == [
        ['fresh'],
        ['loaded'],
    ]


@pytest.mark.asyncio
async def test_other_d_base_bulk_on_neptune_returns_none_and_sends_upstream_query() -> None:
    """Other (d): on Neptune the base bulk save returns None and sends the upstream query."""
    rows = [entity_edge_save_row(_edge('e1'))]
    tx = _mock_tx(_Records([]))
    result = await GraphMaintenanceOperations().add_nodes_and_edges_bulk(
        _mock_driver(GraphProvider.NEPTUNE), tx, [], [], [], rows, loaded_edge_uuids={'e1'}
    )
    assert result is None
    edge_calls = [call for call in tx.run.call_args_list if 'entity_edges' in call.kwargs]
    assert len(edge_calls) == 1
    assert edge_calls[0].args[0] == get_entity_edge_save_bulk_query(GraphProvider.NEPTUNE)
    assert edge_calls[0].kwargs['entity_edges'] == rows


@pytest.mark.asyncio
async def test_other_e_falkor_session_run_returns_records_tuple() -> None:
    """Other (e): FalkorDriverSession.run returns (records, header, None) for a header result."""
    graph = _FakeGraph(
        _QueryResult([('e.uuid', 'uuid'), ('e.expired_at', 'expired_at')], [['e1', None]])
    )
    session = FalkorDriverSession(graph)
    result = await session.run('MATCH (n) RETURN n', uuid='e1')
    assert result == ([{'uuid': 'e1', 'expired_at': None}], ['uuid', 'expired_at'], None)
    assert graph.queries == [('MATCH (n) RETURN n', {'uuid': 'e1'})]


@pytest.mark.asyncio
async def test_other_e_falkor_session_run_returns_none_without_single_header() -> None:
    """Other (e): FalkorDriverSession.run returns None for list queries and header-less results."""
    list_graph = _FakeGraph(_QueryResult([('n', 'uuid')], [['e1']]))
    assert await FalkorDriverSession(list_graph).run([('CREATE (n:Node)', {'a': 1})]) is None
    assert list_graph.queries == [('CREATE (n:Node)', {'a': 1})]

    headerless_graph = _FakeGraph(_QueryResult([], [['e1']]))
    assert await FalkorDriverSession(headerless_graph).run('CREATE (n:Node)') is None
    assert len(headerless_graph.queries) == 1


@pytest.fixture
def falkor_driver_and_graph() -> tuple[FalkorDriver, _FakeGraph]:
    """Build a FalkorDB driver around a fake graph, outside any running event loop."""
    result = _QueryResult([('e.uuid', 'uuid'), ('e.expired_at', 'expired_at')], [['e1', None]])
    graph = _FakeGraph(result)
    client = MagicMock()
    client.select_graph.return_value = graph
    return FalkorDriver(falkor_db=client), graph


@pytest.mark.asyncio
async def test_other_f_falkor_execute_query_returns_the_same_tuple(
    falkor_driver_and_graph: tuple[FalkorDriver, _FakeGraph],
) -> None:
    """Other (f): FalkorDriver.execute_query still returns (records, header, None)."""
    driver, graph = falkor_driver_and_graph
    result = await driver.execute_query('MATCH (n) RETURN n', group_id='g')
    assert result == ([{'uuid': 'e1', 'expired_at': None}], ['uuid', 'expired_at'], None)
    assert graph.queries == [('MATCH (n) RETURN n', {'group_id': 'g'})]
