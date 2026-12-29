"""Rows with equal scores or times come back in uuid order on a live FalkorDB and Neo4j.

The providers are parametrized: an embedded FalkorDBLite graph (the `falkordblite` extra) and a
disposable Neo4j when GRAPHITI_SAVE_TEST_NEO4J_URI is set (optional
GRAPHITI_SAVE_TEST_NEO4J_USER / _PASSWORD). A provider whose prerequisite is missing is skipped.
"""

import asyncio
import os
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodeType, EpisodicNode
from graphiti_core.search.search_filters import SearchFilters

pytestmark = pytest.mark.integration

NEO4J_URI = os.getenv('GRAPHITI_SAVE_TEST_NEO4J_URI')
NOW = datetime(2026, 1, 1, tzinfo=UTC)
EMBEDDING = [0.1, 0.2, 0.3]
WORD = 'zebra'
# The store order (the insert order) is neither ascending nor descending.
INSERT_ORDER = [3, 0, 5, 1, 4, 2]
LIMIT = 4


@pytest.fixture(params=['falkordb', 'neo4j'])
async def driver(request, tmp_path):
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
        pytest.importorskip('redislite.async_falkordb_client')
        from redislite.async_falkordb_client import AsyncFalkorDB

        from graphiti_core.driver.falkordb_driver import FalkorDriver

        drv = FalkorDriver(
            falkor_db=AsyncFalkorDB(dbfilename=str(tmp_path / 'ties.rdb')), database='_'
        )
    try:
        await drv.build_indices_and_constraints()
        if drv.provider == GraphProvider.NEO4J:
            await drv.execute_query('CALL db.awaitIndexes(60)')
        yield drv
    finally:
        await drv.close()


class _Data:
    def __init__(self, group: str) -> None:
        self.group = group
        self.nodes = [f'{group}-n{i}' for i in range(6)]
        self.edges = [f'{group}-e{i}' for i in range(6)]
        self.episodes = [f'{group}-p{i}' for i in range(6)]
        self.communities = [f'{group}-c{i}' for i in range(6)]


@pytest.fixture
async def data(driver: GraphDriver):
    """Six equal rows of each kind, saved one by one in a mixed order."""
    group = f'ties{uuid4().hex}'
    data = _Data(group)
    try:
        for i in INSERT_ORDER:
            node = EntityNode(
                uuid=data.nodes[i], name=WORD, group_id=group, labels=['Entity'], created_at=NOW
            )
            node.name_embedding = EMBEDDING
            await driver.entity_node_ops.save(driver, node)
        for i in INSERT_ORDER:
            await driver.entity_edge_ops.save(
                driver,
                EntityEdge(
                    uuid=data.edges[i],
                    group_id=group,
                    source_node_uuid=data.nodes[i],
                    target_node_uuid=data.nodes[(i + 1) % 6],
                    created_at=NOW,
                    name='KNOWS',
                    fact=WORD,
                    fact_embedding=EMBEDDING,
                    episodes=[],
                ),
            )
            await driver.episode_node_ops.save(
                driver,
                EpisodicNode(
                    uuid=data.episodes[i],
                    name=WORD,
                    group_id=group,
                    source=EpisodeType.message,
                    source_description=WORD,
                    content=WORD,
                    created_at=NOW,
                    valid_at=NOW,
                ),
            )
            community = CommunityNode(
                uuid=data.communities[i], name=WORD, group_id=group, created_at=NOW
            )
            community.name_embedding = EMBEDDING
            await driver.community_node_ops.save(driver, community)
        await driver.execute_query(
            """
            CREATE (s:Saga {uuid: $uuid, name: 'saga', group_id: $group})
            WITH s
            MATCH (e:Episodic {group_id: $group})
            CREATE (s)-[:HAS_EPISODE {group_id: $group}]->(e)
            """,
            uuid=f'{group}-saga',
            group=group,
        )
        yield data
    finally:
        await driver.execute_query('MATCH (n {group_id: $group}) DETACH DELETE n', group=group)


async def _uuids(read: Callable[[], Awaitable[list[Any]]]) -> list[str]:
    """Return the uuids of all six rows; wait for a full-text index that is still filling."""
    rows: list[Any] = []
    for _ in range(50):
        rows = await read()
        if len(rows) == len(INSERT_ORDER):
            break
        await asyncio.sleep(0.1)
    return [row.uuid for row in rows]


async def test_searches_return_equal_scores_in_uuid_order(driver, data):
    ops, groups, filters = driver.search_ops, [data.group], SearchFilters()
    # With a group clause in the text query, FalkorDB 6.4 gives identical rows different scores
    # (2.0 and 1.0), so there is no tie to order. The embedded graph holds only this group.
    text_groups = None if driver.provider == GraphProvider.FALKORDB else groups

    for read, expected in (
        (lambda n: ops.node_fulltext_search(driver, WORD, filters, text_groups, n), data.nodes),
        (lambda n: ops.edge_fulltext_search(driver, WORD, filters, text_groups, n), data.edges),
        (lambda n: ops.episode_fulltext_search(driver, WORD, text_groups, n), data.episodes),
        (lambda n: ops.community_fulltext_search(driver, WORD, text_groups, n), data.communities),
        (
            lambda n: ops.node_similarity_search(driver, EMBEDDING, filters, groups, n, 0.5),
            data.nodes,
        ),
        (
            lambda n: ops.edge_similarity_search(driver, EMBEDDING, filters, groups, n, 0.5),
            data.edges,
        ),
        (
            lambda n: ops.community_similarity_search(driver, EMBEDDING, groups, n, 0.5),
            data.communities,
        ),
    ):
        assert await _uuids(lambda read=read: read(100)) == expected


async def test_similarity_limit_keeps_the_lowest_uuids(driver, data):
    ops, groups, filters = driver.search_ops, [data.group], SearchFilters()
    nodes = await ops.node_similarity_search(driver, EMBEDDING, filters, groups, LIMIT, 0.5)
    edges = await ops.edge_similarity_search(driver, EMBEDDING, filters, groups, LIMIT, 0.5)
    assert [n.uuid for n in nodes] == data.nodes[:LIMIT]
    assert [e.uuid for e in edges] == data.edges[:LIMIT]


async def test_vectors_pointing_the_same_way_tie(driver, data):
    # Scaled copies of one vector have the same similarity to any query, but FalkorDB 6 computes
    # scores about 1e-8 apart. Unrounded, the rows come back in that order and not in uuid order.
    scales = [1.0, 0.37, 2.9, 0.011, 7.3, 0.59]
    vec = 'vecf32(row.v)' if driver.provider == GraphProvider.FALKORDB else 'row.v'
    for match, field, uuids in (
        ('(x:Entity {uuid: row.uuid})', 'name_embedding', data.nodes),
        ('()-[x:RELATES_TO {uuid: row.uuid}]->()', 'fact_embedding', data.edges),
        ('(x:Community {uuid: row.uuid})', 'name_embedding', data.communities),
    ):
        await driver.execute_query(
            f'UNWIND $rows AS row MATCH {match} SET x.{field} = {vec}',
            rows=[
                {'uuid': uuid, 'v': [value * scale for value in EMBEDDING]}
                for uuid, scale in zip(uuids, scales, strict=True)
            ],
        )
    # A row without a vector is left out; it must not break the search.
    await driver.execute_query(
        "CREATE (:Entity {uuid: $uuid, name: 'no vector', group_id: $group})",
        uuid=f'{data.group}-n9',
        group=data.group,
    )

    ops, groups, filters, query = driver.search_ops, [data.group], SearchFilters(), [0.3, 0.1, 0.2]
    nodes = await ops.node_similarity_search(driver, query, filters, groups, 100, 0.5)
    edges = await ops.edge_similarity_search(driver, query, filters, groups, 100, 0.5)
    communities = await ops.community_similarity_search(driver, query, groups, 100, 0.5)
    assert [n.uuid for n in nodes] == data.nodes
    assert [e.uuid for e in edges] == data.edges
    assert [c.uuid for c in communities] == data.communities


async def test_name_lookup_returns_uuid_order(driver, data):
    found = await driver.entity_node_ops.get_by_names(driver, [WORD], [data.group])
    assert [n.uuid for n in found] == data.nodes


@pytest.mark.parametrize('saga', [None, 'saga'])
@pytest.mark.parametrize('source', [None, EpisodeType.message.name])
async def test_context_episodes_with_equal_times_keep_the_lowest_uuids(driver, data, saga, source):
    found = await driver.episode_node_ops.retrieve_episodes(
        driver, NOW, LIMIT, source, saga, group_ids=[data.group]
    )
    assert sorted(e.uuid for e in found) == data.episodes[:LIMIT]
    # The driver may return the page oldest first; both directions are deterministic.
    assert [e.uuid for e in found] in (data.episodes[:LIMIT], data.episodes[:LIMIT][::-1])


@pytest.mark.parametrize('saga', [None, 'saga'])
@pytest.mark.parametrize('source', [None, EpisodeType.message])
async def test_the_context_read_of_add_episode_keeps_the_lowest_uuids(driver, data, saga, source):
    # `add_episode` reads its context through `graph_ops`, not through `episode_node_ops`.
    found = await driver.graph_ops.retrieve_episodes(driver, NOW, LIMIT, [data.group], source, saga)
    assert sorted(e.uuid for e in found) == data.episodes[:LIMIT]
    assert [e.uuid for e in found] in (data.episodes[:LIMIT], data.episodes[:LIMIT][::-1])
