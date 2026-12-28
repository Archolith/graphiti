"""The empty string is a real group id (a host's default group); only None is absent.

Offline tests with fakes that record queries and parameters.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.falkordb.fulltext import build_falkor_fulltext_query
from graphiti_core.driver.falkordb.operations.graph_ops import FalkorGraphMaintenanceOperations
from graphiti_core.driver.falkordb_driver import FalkorDriver
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.errors import GroupIdValidationError
from graphiti_core.namespaces.routing import _validate_transaction_group, route_grouped_namespace
from graphiti_core.nodes import EntityNode
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils_helpers import fulltext_query
from graphiti_core.utils.maintenance.node_operations import _collect_exact_name_candidate_nodes


class FakeFalkorDriver:
    provider = GraphProvider.FALKORDB

    def __init__(self, database: str = 'default_db'):
        self._database = database
        self.cloned: list[str] = []

    @property
    def database(self) -> str:
        return self._database

    def clone(self, database: str):
        self.cloned.append(database)
        return FakeFalkorDriver(database)


@route_grouped_namespace
class GroupedNamespace:
    def __init__(self, driver: FakeFalkorDriver):
        self._driver = driver

    async def delete_by_group_id(self, group_id: str, tx=None):
        return [(self._driver.database, group_id)]

    async def get_by_group_ids(self, group_ids: list[str], tx=None):
        return [(self._driver.database, group_ids)]


# --- routing (FalkorDB: one graph per group; '' is the driver's own graph) ---


@pytest.mark.asyncio
async def test_namespace_group_id_empty_runs_on_the_current_graph():
    driver = FakeFalkorDriver()
    result = await GroupedNamespace(driver).delete_by_group_id('')

    assert result == [('default_db', '')]
    assert driver.cloned == []


@pytest.mark.asyncio
async def test_namespace_group_id_none_is_refused():
    with pytest.raises(GroupIdValidationError):
        await GroupedNamespace(FakeFalkorDriver()).delete_by_group_id(None)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_namespace_mixed_group_ids_run_once_on_each_graph():
    driver = FakeFalkorDriver()
    result = await GroupedNamespace(driver).get_by_group_ids(['', 'a'])

    assert result == [('default_db', ['']), ('a', ['a'])]
    assert driver.cloned == ['a']


@pytest.mark.asyncio
async def test_namespace_empty_group_ids_still_refused():
    with pytest.raises(GroupIdValidationError):
        await GroupedNamespace(FakeFalkorDriver()).get_by_group_ids([])


def test_transaction_group_empty_is_valid_only_on_the_drivers_own_graph():
    driver = FakeFalkorDriver('main')
    own = SimpleNamespace(graph=SimpleNamespace(name='main'))
    other = SimpleNamespace(graph=SimpleNamespace(name='other'))

    _validate_transaction_group(driver, own, '')
    _validate_transaction_group(driver, None, '')
    with pytest.raises(ValueError):
        _validate_transaction_group(driver, other, '')
    with pytest.raises(ValueError):
        _validate_transaction_group(driver, own, 'a')


def test_falkor_driver_clone_of_empty_group_is_self():
    with patch('graphiti_core.driver.falkordb_driver.FalkorDB'):
        driver = FalkorDriver(falkor_db=MagicMock(), database='main')
    assert driver.clone('') is driver
    assert driver.clone('main') is driver


# --- clear_data ---


class RecordingDriver:
    provider = GraphProvider.FALKORDB
    database = 'main'

    def __init__(self):
        self.queries: list[tuple[str, dict]] = []
        self._init_task = None
        self.client = SimpleNamespace(list_graphs=AsyncMock(return_value=['main', 'a']))
        self.cloned: list[str] = []

    async def execute_write(self, func, *args, **kwargs):
        return await func(self, *args, **kwargs)

    async def run(self, query, **kwargs):
        self.queries.append((query, kwargs))

    def clone(self, database: str):
        self.cloned.append(database)
        child = RecordingDriver()
        child.database = database
        child.queries = self.queries  # one shared log
        return child


@pytest.mark.asyncio
async def test_clear_data_empty_group_never_deletes_everything():
    driver = RecordingDriver()
    await FalkorGraphMaintenanceOperations().clear_data(driver, group_ids=[''])  # type: ignore[arg-type]

    assert driver.queries
    assert all('IN $group_ids' in q and kw['group_ids'] == [''] for q, kw in driver.queries)
    assert not any(q.strip() == 'MATCH (n) DETACH DELETE n' for q, _ in driver.queries)
    assert driver.cloned == []


@pytest.mark.asyncio
async def test_clear_data_mixed_groups_current_graph_and_group_graph():
    driver = RecordingDriver()
    await FalkorGraphMaintenanceOperations().clear_data(driver, group_ids=['', 'a'])  # type: ignore[arg-type]

    assert driver.cloned == ['a']
    assert not any(q.strip() == 'MATCH (n) DETACH DELETE n' for q, _ in driver.queries)
    # The caller's graph is cleared of both groups; graph 'a' keeps its own '' group.
    cleared = [kw['group_ids'] for _, kw in driver.queries]
    half = len(cleared) // 2
    assert half > 0
    assert cleared == [['', 'a']] * half + [['a']] * half


@pytest.mark.asyncio
async def test_clear_data_none_still_deletes_everything():
    driver = RecordingDriver()
    await GraphMaintenanceOperations().clear_data(driver, None)  # type: ignore[arg-type]

    assert [q.strip() for q, _ in driver.queries] == ['MATCH (n) DETACH DELETE n']


# --- retrieve_episodes: the empty group is a filter, an empty list is not ---


@pytest.mark.asyncio
async def test_retrieve_episodes_empty_group_keeps_the_group_filter():
    from datetime import UTC, datetime

    driver = MagicMock()
    driver.provider = GraphProvider.NEO4J
    driver.execute_query = AsyncMock(return_value=([], None, None))
    ops = GraphMaintenanceOperations()
    now = datetime.now(UTC)

    await ops.retrieve_episodes(driver, now, group_ids=[''])
    query = driver.execute_query.await_args.args[0]
    assert 'e.group_id IN $group_ids' in query
    assert driver.execute_query.await_args.kwargs['group_ids'] == ['']

    driver.execute_query.reset_mock()
    await ops.retrieve_episodes(driver, now, group_ids=[])
    assert 'group_id IN' not in driver.execute_query.await_args.args[0]


# --- exact-name lookup ---


@pytest.mark.asyncio
async def test_exact_name_candidates_work_for_empty_group_id():
    stored = EntityNode(name='Alice', group_id='', labels=['Entity'])
    extracted = EntityNode(name='Alice', group_id='', labels=['Entity'])
    get_by_names = AsyncMock(return_value=[stored])
    driver = MagicMock()
    driver.entity_node_ops.get_by_names = get_by_names
    clients = SimpleNamespace(driver=driver)

    result = await _collect_exact_name_candidate_nodes(clients, [extracted])  # type: ignore[arg-type]

    get_by_names.assert_awaited_once_with(driver, ['Alice'], [''])
    assert result == [[stored]]


@pytest.mark.asyncio
async def test_get_by_names_keeps_empty_group_and_skips_none_only():
    from graphiti_core.driver.falkordb.operations.entity_node_ops import (
        FalkorEntityNodeOperations as EntityNodeOperations,
    )

    driver = MagicMock()
    driver.provider = GraphProvider.NEO4J
    driver.execute_query = AsyncMock(return_value=([], None, None))
    ops = EntityNodeOperations()

    await ops.get_by_names(driver, ['Alice'], [''])
    assert driver.execute_query.await_args.kwargs['group_ids'] == ['']

    driver.execute_query.reset_mock()
    assert await ops.get_by_names(driver, ['Alice'], [None]) == []  # type: ignore[list-item]
    driver.execute_query.assert_not_awaited()


# --- full-text: no group_id:"" clause, Cypher filter stays ---


def _driver(provider: GraphProvider):
    driver = MagicMock()
    driver.provider = provider
    driver.fulltext_syntax = ''
    driver.build_fulltext_query = build_falkor_fulltext_query
    driver.execute_query = AsyncMock(return_value=([], [], None))
    return driver


def test_lucene_group_clause_omitted_when_default_group_present():
    driver = _driver(GraphProvider.NEO4J)
    assert fulltext_query('redis', [''], driver) == '(redis)'
    assert fulltext_query('redis', ['', 'other'], driver) == '(redis)'
    assert fulltext_query('redis', ['other'], driver) == '(group_id:"other") AND (redis)'
    assert fulltext_query('redis', None, driver) == '(redis)'


def test_relate_lucene_group_clause_omitted_when_default_group_present():
    pytest.importorskip('relate')
    from graphiti_core.driver.relate.operations.search_ops import _build_relate_fulltext_query

    assert _build_relate_fulltext_query('redis', ['']) == '(redis)'
    assert _build_relate_fulltext_query('redis', ['', 'other']) == '(redis)'
    assert _build_relate_fulltext_query('redis', ['other']) == 'group_id:"other" AND (redis)'


def test_falkor_fulltext_group_clause_omitted_when_default_group_present():
    assert '@group_id' not in build_falkor_fulltext_query('redis', [''])
    assert '@group_id' not in build_falkor_fulltext_query('redis', ['', 'other'])
    assert '@group_id' in build_falkor_fulltext_query('redis', ['other'])


@pytest.mark.parametrize('provider', [GraphProvider.NEO4J, GraphProvider.FALKORDB])
@pytest.mark.parametrize('group_ids', [[''], ['', 'other'], ['other']])
@pytest.mark.parametrize('kind', ['edge', 'node', 'episode', 'community'])
@pytest.mark.asyncio
async def test_fulltext_search_keeps_cypher_group_filter(provider, group_ids, kind):
    driver = _driver(provider)
    search = getattr(SearchOperations(), f'{kind}_fulltext_search')
    kwargs = {} if kind in ('community', 'episode') else {'search_filter': SearchFilters()}
    await search(driver, 'redis', group_ids=group_ids, **kwargs)

    call = driver.execute_query.await_args
    cypher = call.args[0]
    assert call.kwargs['group_ids'] == group_ids
    assert '.group_id IN $group_ids' in cypher
    assert 'group_id:""' not in call.kwargs['query']
    assert '@group_id:""' not in call.kwargs['query']
    assert ('group_id' in call.kwargs['query']) == ('' not in group_ids)
