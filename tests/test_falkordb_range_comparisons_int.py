"""Integration tests for FalkorDB range comparisons on indexed text properties.

The embedded database setup mirrors tests/test_falkor_edge_expiry_int.py, but
this file is FalkorDB-only and creates the real range indexes before querying.
"""

import asyncio
import re
from datetime import datetime, timedelta, timezone
from functools import partial

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import GroupsEdgesNotFoundError
from graphiti_core.graph_queries import get_range_indices
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.search.search_filters import (
    ComparisonOperator,
    DateFilter,
    SearchFilters,
    edge_search_filter_query_constructor,
)
from graphiti_core.utils.maintenance.graph_data_operations import retrieve_episodes

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

GROUP = '_'
PAGE_SIZE = 2
NODE_UUIDS = ['Alpha', 'bravo', 'Charlie', 'delta', 'Echo', 'foxtrot']
EDGE_UUIDS = ['Aura', 'breeze', 'Cedar', 'dusk', 'Ember', 'frost']


def _expected_range_indexes() -> set[tuple[str, str]]:
    expected: set[tuple[str, str]] = set()
    for statement in get_range_indices(GraphProvider.FALKORDB):
        label_match = re.search(r'FOR \([^)]*:([A-Za-z_]\w*)\)', statement)
        if label_match is None:
            label_match = re.search(r'\[e:([A-Za-z_]\w*)\]', statement)
        properties_match = re.search(r'\bON\s*\(([^)]*)\)', statement)
        assert label_match is not None and properties_match is not None, statement
        label = label_match.group(1)
        for prop in re.findall(r'\.([A-Za-z_]\w*)', properties_match.group(1)):
            expected.add((label, prop))
    assert expected
    return expected


def _indexes_operational(records: list[dict], expected: set[tuple[str, str]]) -> bool:
    found: dict[tuple[str, str], object] = {}
    for record in records:
        label = record.get('label')
        types = record.get('types') or {}
        for prop, kind in types.items():
            if 'RANGE' in str(kind):
                found[(label, prop)] = record.get('status')
    if expected - set(found):
        return False
    return all(
        found[pair] is None or str(found[pair]).upper() == 'OPERATIONAL' for pair in expected
    )


async def _create_range_indexes(driver) -> None:
    for statement in get_range_indices(GraphProvider.FALKORDB):
        await driver.execute_query(statement)

    expected = _expected_range_indexes()
    for _ in range(200):
        records, _, _ = await driver.execute_query('CALL db.indexes()')
        if _indexes_operational(records, expected):
            return
        await asyncio.sleep(0.05)
    raise AssertionError('FalkorDB range indexes did not become operational')


@pytest.fixture
async def driver(tmp_path):
    pytest.importorskip('redislite')
    from redislite.async_falkordb_client import AsyncFalkorDB

    from graphiti_core.driver.falkordb_driver import FalkorDriver

    db = AsyncFalkorDB(dbfilename=str(tmp_path / 'range.rdb'))
    falkor_driver = FalkorDriver(falkor_db=db, database=GROUP)
    try:
        await _create_range_indexes(falkor_driver)
        yield falkor_driver
    finally:
        await falkor_driver.close()


def _episode(uuid: str, valid_at: datetime) -> EpisodicNode:
    return EpisodicNode(
        uuid=uuid,
        name=uuid,
        group_id=GROUP,
        source=EpisodeType.text,
        source_description='range comparison test',
        content=f'content for {uuid}',
        created_at=valid_at,
        valid_at=valid_at,
    )


def _entity_node(uuid: str, created_at: datetime) -> EntityNode:
    return EntityNode(
        uuid=uuid,
        name=f'Node {uuid}',
        group_id=GROUP,
        created_at=created_at,
        name_embedding=[0.1, 0.2],
    )


def _entity_edge(uuid: str, source: str, target: str, valid_at: datetime) -> EntityEdge:
    return EntityEdge(
        uuid=uuid,
        group_id=GROUP,
        source_node_uuid=source,
        target_node_uuid=target,
        name='RELATES',
        fact=f'fact for {uuid}',
        fact_embedding=[0.1, 0.2],
        episodes=[],
        created_at=valid_at,
        valid_at=valid_at,
    )


async def _fetch_page(method, driver, cursor: str | None):
    return await method(driver, [GROUP], limit=PAGE_SIZE, uuid_cursor=cursor)


async def _collect_by_cursor(fetch_page, expected_count: int) -> tuple[list[str], int]:
    seen: list[str] = []
    pages = 0
    cursor: str | None = None
    while len(seen) < expected_count:
        try:
            items = await fetch_page(cursor)
        except GroupsEdgesNotFoundError:
            break
        if not items:
            break
        page_uuids = [item.uuid for item in items]
        seen.extend(page_uuids)
        pages += 1
        cursor = page_uuids[-1]
        if len(page_uuids) < PAGE_SIZE:
            break
    return seen, pages


async def test_retrieve_episodes_returns_only_up_to_reference_time(driver):
    reference_time = datetime(2025, 3, 1, 12, 0, tzinfo=timezone.utc)
    episodes = [
        _episode('EpisodeBefore', reference_time - timedelta(hours=1)),
        _episode('EpisodeAt', reference_time),
        _episode('EpisodeAfter', reference_time + timedelta(hours=1)),
    ]
    for episode in episodes:
        await episode.save(driver)

    expected = {'EpisodeBefore', 'EpisodeAt'}
    result = await retrieve_episodes(driver, reference_time, last_n=10, group_ids=[GROUP])
    assert {episode.uuid for episode in result} == expected

    ops_result = await driver.episode_node_ops.retrieve_episodes(
        driver, reference_time, last_n=10, group_ids=[GROUP]
    )
    assert {episode.uuid for episode in ops_result} == expected


async def test_entity_nodes_page_by_uuid_cursor(driver):
    created_at = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for uuid in NODE_UUIDS:
        await _entity_node(uuid, created_at).save(driver)

    expected = sorted(NODE_UUIDS, reverse=True)
    seen_class, pages_class = await _collect_by_cursor(
        partial(_fetch_page, EntityNode.get_by_group_ids, driver), len(expected)
    )
    assert seen_class == expected
    assert pages_class == len(expected) // PAGE_SIZE

    seen_ops, pages_ops = await _collect_by_cursor(
        partial(_fetch_page, driver.entity_node_ops.get_by_group_ids, driver),
        len(expected),
    )
    assert seen_ops == expected
    assert pages_ops == len(expected) // PAGE_SIZE


async def test_entity_edges_page_by_uuid_cursor(driver):
    created_at = datetime(2025, 1, 1, tzinfo=timezone.utc)
    source = _entity_node('SourceNode', created_at)
    target = _entity_node('TargetNode', created_at)
    await source.save(driver)
    await target.save(driver)
    for uuid in EDGE_UUIDS:
        await _entity_edge(uuid, source.uuid, target.uuid, created_at).save(driver)

    expected = sorted(EDGE_UUIDS, reverse=True)
    seen_class, pages_class = await _collect_by_cursor(
        partial(_fetch_page, EntityEdge.get_by_group_ids, driver), len(expected)
    )
    assert seen_class == expected
    assert pages_class == len(expected) // PAGE_SIZE

    seen_ops, pages_ops = await _collect_by_cursor(
        partial(_fetch_page, driver.entity_edge_ops.get_by_group_ids, driver),
        len(expected),
    )
    assert seen_ops == expected
    assert pages_ops == len(expected) // PAGE_SIZE


async def _edge_uuids_for_valid_at_filter(
    driver, operator: ComparisonOperator, when: datetime
) -> set[str]:
    filters = SearchFilters(valid_at=[[DateFilter(date=when, comparison_operator=operator)]])
    filter_queries, filter_params = edge_search_filter_query_constructor(
        filters, GraphProvider.FALKORDB
    )
    query = (
        'MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity) '
        'WHERE e.group_id = $group_id AND '
        + ' AND '.join(filter_queries)
        + ' RETURN e.uuid AS uuid'
    )
    records, _, _ = await driver.execute_query(query, group_id=GROUP, **filter_params)
    return {record['uuid'] for record in records}


@pytest.mark.parametrize(
    'operator,expected',
    [
        (ComparisonOperator.less_than_equal, {'Apex', 'below', 'Center'}),
        (ComparisonOperator.greater_than_equal, {'Center', 'Drift', 'Epoch'}),
    ],
)
async def test_edge_search_filter_valid_at_ranges(driver, operator, expected):
    reference_time = datetime(2025, 4, 1, tzinfo=timezone.utc)
    source = _entity_node('FilterSource', reference_time)
    target = _entity_node('FilterTarget', reference_time)
    await source.save(driver)
    await target.save(driver)

    rows = [
        ('Apex', reference_time - timedelta(days=2)),
        ('below', reference_time - timedelta(days=1)),
        ('Center', reference_time),
        ('Drift', reference_time + timedelta(days=1)),
        ('Epoch', reference_time + timedelta(days=2)),
    ]
    for uuid, valid_at in rows:
        await _entity_edge(uuid, source.uuid, target.uuid, valid_at).save(driver)

    assert await _edge_uuids_for_valid_at_filter(driver, operator, reference_time) == expected
