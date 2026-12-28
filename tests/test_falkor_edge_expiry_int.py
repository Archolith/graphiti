"""Stale entity-edge saves on FalkorDB and Neo4j: expired, deleted and batch cases (menhir #258).

A save never turns a stored expired edge live, never recreates a deleted edge from a copy
loaded from the store, and never lets an attribute replace a core field. Each scenario runs
over the save paths that make sense for it, and is asserted on the store and on the caller's
own edge objects.

The providers are parametrized: an embedded FalkorDBLite graph (the `falkordblite` extra,
module `redislite`) and a disposable Neo4j when GRAPHITI_SAVE_TEST_NEO4J_URI is set
(optional GRAPHITI_SAVE_TEST_NEO4J_USER / _PASSWORD). A provider whose prerequisite is
missing is skipped.
"""

import os
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.nodes import EntityNode
from graphiti_core.utils.bulk_utils import add_nodes_and_edges_bulk, update_entity_edges_tx

pytestmark = pytest.mark.integration

NEO4J_URI = os.getenv('GRAPHITI_SAVE_TEST_NEO4J_URI')
CREATED = datetime(2026, 1, 1, tzinfo=UTC)
EARLY = CREATED + timedelta(days=1)
MIDDLE = CREATED + timedelta(days=2)
LATE = CREATED + timedelta(days=3)
EMBEDDING = [0.1, 0.2]

Graph = tuple[str, EntityNode, EntityNode]
SavePath = Callable[[list[EntityEdge], GraphDriver, EmbedderClient], Awaitable[None]]


@pytest.fixture(params=['falkordb', 'neo4j'])
async def driver(request, tmp_path):
    """A disposable graph; a provider whose prerequisite is missing is skipped."""
    if request.param == 'neo4j':
        if not NEO4J_URI:
            pytest.skip('GRAPHITI_SAVE_TEST_NEO4J_URI not set')
        from graphiti_core.driver.neo4j_driver import Neo4jDriver

        drv = Neo4jDriver(
            uri=NEO4J_URI,
            user=os.getenv('GRAPHITI_SAVE_TEST_NEO4J_USER', 'neo4j'),
            password=os.getenv('GRAPHITI_SAVE_TEST_NEO4J_PASSWORD', 'testpassword'),
        )
    else:
        # FalkorDBLite, the embedded FalkorDB of the `falkordblite` extra (module `redislite`).
        pytest.importorskip('redislite.async_falkordb_client')
        from redislite.async_falkordb_client import AsyncFalkorDB

        from graphiti_core.driver.falkordb_driver import FalkorDriver

        drv = FalkorDriver(
            falkor_db=AsyncFalkorDB(dbfilename=str(tmp_path / 'expiry.rdb')), database='_'
        )
    try:
        yield drv
    finally:
        await drv.close()


@pytest.fixture
async def graph(driver: GraphDriver):
    """A unique group with two stored Entity nodes, detached and deleted after the test."""
    group = f'edge-expiry-{uuid4().hex}'
    source = EntityNode(name='Alice', group_id=group, labels=['Entity'], created_at=CREATED)
    target = EntityNode(name='Bob', group_id=group, labels=['Entity'], created_at=CREATED)
    for node in (source, target):
        node.name_embedding = EMBEDDING
        await driver.entity_node_ops.save(driver, node)
    try:
        yield group, source, target
    finally:
        await driver.execute_query(
            'MATCH (n:Entity) WHERE n.uuid IN $uuids DETACH DELETE n',
            uuids=[source.uuid, target.uuid],
        )


def _edge(source: EntityNode, target: EntityNode, **overrides: Any) -> EntityEdge:
    fields: dict[str, Any] = dict(
        uuid='edge-' + uuid4().hex,
        group_id=source.group_id,
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        created_at=CREATED,
        name='KNOWS',
        fact='Alice knows Bob',
        fact_embedding=EMBEDDING,
        episodes=['ep-1'],
        valid_at=EARLY,
        invalid_at=None,
        expired_at=None,
    )
    fields.update(overrides)
    return EntityEdge(**fields)


async def _loaded(driver: GraphDriver, edge: EntityEdge) -> EntityEdge:
    """Save the edge and return the copy a reader loads from the store; it is stale from now."""
    await driver.entity_edge_ops.save(driver, edge)
    loaded = await driver.entity_edge_ops.get_by_uuid(driver, edge.uuid, group_id=edge.group_id)
    assert loaded._loaded_from_store
    loaded.fact_embedding = edge.fact_embedding  # a read omits the embedding
    return loaded


async def _stored(driver: GraphDriver, uuid: str, group: str) -> EntityEdge:
    stored = await driver.entity_edge_ops.get_by_uuid(driver, uuid, group_id=group)
    assert stored._loaded_from_store
    return stored


async def _count(driver: GraphDriver, uuid: str) -> int:
    records, _, _ = await driver.execute_query(
        'MATCH ()-[e:RELATES_TO {uuid: $uuid}]->() RETURN count(e) AS n', uuid=uuid
    )
    return int(records[0]['n'])


async def _delete(driver: GraphDriver, uuid: str) -> None:
    await driver.execute_query('MATCH ()-[e:RELATES_TO {uuid: $uuid}]->() DELETE e', uuid=uuid)


async def _ops_save(edges: list[EntityEdge], driver: GraphDriver, embedder: EmbedderClient):
    for edge in edges:
        await driver.entity_edge_ops.save(driver, edge)


async def _ops_save_bulk(edges: list[EntityEdge], driver: GraphDriver, embedder: EmbedderClient):
    await driver.entity_edge_ops.save_bulk(driver, edges)


async def _add_nodes_and_edges_bulk(
    edges: list[EntityEdge], driver: GraphDriver, embedder: EmbedderClient
):
    await add_nodes_and_edges_bulk(driver, [], [], [], edges, embedder)


async def _update_entity_edges_tx(
    edges: list[EntityEdge], driver: GraphDriver, embedder: EmbedderClient
):
    await driver.execute_write(update_entity_edges_tx, edges, embedder, driver)


# Every save path; update_entity_edges_tx is update-only, so it only suits the scenarios
# below that never need an edge created.
SAVES = pytest.mark.parametrize(
    'save',
    [_ops_save, _ops_save_bulk, _add_nodes_and_edges_bulk, _update_entity_edges_tx],
    ids=['ops.save', 'ops.save_bulk', 'add_nodes_and_edges_bulk', 'update_entity_edges_tx'],
)

# Save paths that can write an edge that is not stored yet.
CREATING_SAVES = pytest.mark.parametrize(
    'save',
    [_ops_save, _ops_save_bulk, _add_nodes_and_edges_bulk],
    ids=['ops.save', 'ops.save_bulk', 'add_nodes_and_edges_bulk'],
)

BATCH_SAVES = pytest.mark.parametrize(
    'save',
    [_ops_save_bulk, _add_nodes_and_edges_bulk],
    ids=['ops.save_bulk', 'add_nodes_and_edges_bulk'],
)


@SAVES
async def test_stale_save_keeps_an_expiry_written_meanwhile(
    driver: GraphDriver, graph: Graph, save: SavePath, mock_embedder: EmbedderClient
):
    group, source, target = graph
    live = _edge(source, target, invalid_at=LATE)
    stale = await _loaded(driver, live)
    # Another writer expires the stored edge after the read.
    await driver.entity_edge_ops.save(
        driver, live.model_copy(update={'expired_at': MIDDLE, 'invalid_at': MIDDLE})
    )
    assert stale.expired_at is None

    stale.episodes = ['ep-1', 'ep-2']
    await save([stale], driver, mock_embedder)

    stored = await _stored(driver, stale.uuid, group)
    assert (stored.expired_at, stored.invalid_at) == (MIDDLE, MIDDLE)
    assert (stale.expired_at, stale.invalid_at) == (MIDDLE, MIDDLE)
    assert stored.episodes == ['ep-1', 'ep-2']  # the rest of the save still applies


@SAVES
async def test_stale_save_after_a_delete_leaves_the_edge_absent(
    driver: GraphDriver, graph: Graph, save: SavePath, mock_embedder: EmbedderClient
):
    _group, source, target = graph
    stale = await _loaded(driver, _edge(source, target))
    await _delete(driver, stale.uuid)

    await save([stale], driver, mock_embedder)

    assert await _count(driver, stale.uuid) == 0
    assert (stale.expired_at, stale.invalid_at) == (None, None)  # nothing was applied


@BATCH_SAVES
async def test_batch_saves_the_fresh_and_the_loaded_edge_and_skips_the_deleted_one(
    driver: GraphDriver, graph: Graph, save: SavePath, mock_embedder: EmbedderClient
):
    group, source, target = graph
    fresh = _edge(source, target)
    kept = await _loaded(driver, _edge(source, target))
    removed = await _loaded(driver, _edge(source, target))
    kept.fact = 'Alice knows Bob well'
    await _delete(driver, removed.uuid)

    await save([fresh, kept, removed], driver, mock_embedder)

    assert await _count(driver, fresh.uuid) == 1
    assert await _count(driver, kept.uuid) == 1
    assert await _count(driver, removed.uuid) == 0
    assert (await _stored(driver, fresh.uuid, group)).uuid == fresh.uuid
    assert (await _stored(driver, kept.uuid, group)).fact == 'Alice knows Bob well'
    assert removed.fact == 'Alice knows Bob'


@BATCH_SAVES
async def test_batch_of_a_loaded_and_a_fresh_copy_of_one_uuid_is_update_only(
    driver: GraphDriver, graph: Graph, save: SavePath, mock_embedder: EmbedderClient
):
    group, source, target = graph
    gone = await _loaded(driver, _edge(source, target))
    fresh_copy = EntityEdge(**gone.model_dump())  # a rebuild from a dump is not marked loaded
    await _delete(driver, gone.uuid)

    await save([gone, fresh_copy], driver, mock_embedder)

    assert await _count(driver, gone.uuid) == 0

    kept = await _loaded(driver, _edge(source, target))
    kept.fact = 'Alice knows Bob well'
    await save([kept, EntityEdge(**kept.model_dump())], driver, mock_embedder)

    stored = await _stored(driver, kept.uuid, group)
    assert stored.uuid == kept.uuid
    assert stored.fact == 'Alice knows Bob well'


@SAVES
@pytest.mark.parametrize(
    ('incoming_expiry', 'incoming_end', 'kept_expiry', 'kept_end'),
    [
        (EARLY, LATE, EARLY, MIDDLE),  # an earlier expiry wins, a later end loses
        (EARLY, EARLY, EARLY, EARLY),  # an earlier expiry and an earlier end both win
        (LATE, LATE, MIDDLE, MIDDLE),  # a later expiry and end: the stored ones stay
        (None, None, MIDDLE, MIDDLE),  # no expiry and no end: the stored ones stay
        (None, EARLY, MIDDLE, EARLY),  # an earlier end wins, a missing expiry loses
    ],
    ids=['earlier-expiry', 'earlier-both', 'later-both', 'none', 'earlier-end'],
)
async def test_the_earlier_stored_or_incoming_expiry_and_end_stay(
    driver: GraphDriver,
    graph: Graph,
    save: SavePath,
    mock_embedder: EmbedderClient,
    incoming_expiry: datetime | None,
    incoming_end: datetime | None,
    kept_expiry: datetime,
    kept_end: datetime,
):
    group, source, target = graph
    base = _edge(source, target)
    await driver.entity_edge_ops.save(
        driver, base.model_copy(update={'expired_at': MIDDLE, 'invalid_at': MIDDLE})
    )
    stale = await _stored(driver, base.uuid, group)
    stale.fact_embedding = EMBEDDING

    incoming = stale.model_copy(
        update={
            'expired_at': incoming_expiry,
            'invalid_at': incoming_end,
            'episodes': ['ep-1', 'ep-2'],
        }
    )
    await save([incoming], driver, mock_embedder)

    stored = await _stored(driver, base.uuid, group)
    assert (stored.expired_at, stored.invalid_at) == (kept_expiry, kept_end)
    assert (incoming.expired_at, incoming.invalid_at) == (kept_expiry, kept_end)
    assert stored.episodes == ['ep-1', 'ep-2']  # the rest of the save still applies


@SAVES
async def test_a_live_stored_edge_takes_a_later_planned_end(
    driver: GraphDriver, graph: Graph, save: SavePath, mock_embedder: EmbedderClient
):
    group, source, target = graph
    stale = await _loaded(driver, _edge(source, target, invalid_at=EARLY))
    assert stale.expired_at is None

    stale.invalid_at = LATE
    await save([stale], driver, mock_embedder)

    stored = await _stored(driver, stale.uuid, group)
    assert stored.expired_at is None
    assert stored.invalid_at == LATE
    assert stale.expired_at is None
    assert stale.invalid_at == LATE


@CREATING_SAVES
async def test_loaded_edge_given_a_new_uuid_is_saved_as_a_new_edge(
    driver: GraphDriver, graph: Graph, save: SavePath, mock_embedder: EmbedderClient
):
    group, source, target = graph
    original = _edge(source, target)
    loaded = await _loaded(driver, original)
    await _delete(driver, original.uuid)
    loaded.uuid = 'edge-' + uuid4().hex  # the loaded mark is bound to the old uuid

    await save([loaded], driver, mock_embedder)

    assert await _count(driver, original.uuid) == 0  # the deleted edge is not recreated
    assert await _count(driver, loaded.uuid) == 1
    stored = await _stored(driver, loaded.uuid, group)
    assert stored.uuid == loaded.uuid


@CREATING_SAVES
@pytest.mark.parametrize(
    ('attributes', 'field', 'expected'),
    [
        ({'expired_at': LATE.isoformat()}, 'expired_at', None),
        ({'name': 'LIVES_IN'}, 'name', 'KNOWS'),
    ],
    ids=['expired_at', 'name'],
)
async def test_an_attribute_named_like_a_core_field_does_not_reach_the_edge(
    driver: GraphDriver,
    graph: Graph,
    save: SavePath,
    mock_embedder: EmbedderClient,
    attributes: dict[str, Any],
    field: str,
    expected: Any,
):
    group, source, target = graph
    edge = _edge(source, target, invalid_at=EARLY, attributes=attributes)

    await save([edge], driver, mock_embedder)

    stored = await _stored(driver, edge.uuid, group)
    assert getattr(stored, field) == expected
    assert getattr(edge, field) == expected
