"""The fulltext ranking seam records and serves the ranked uuids of the BM25 lanes."""

from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from graphiti_core.edges import EntityEdge
from graphiti_core.fulltext_ranking import (
    active_fulltext_ranking,
    fulltext_ranking,
    fulltext_ranking_key,
)
from graphiti_core.nodes import EntityNode
from graphiti_core.search import search_utils
from graphiti_core.search.search_filters import SearchFilters


class Hook:
    def __init__(self, served: dict[str, list[str]] | None = None, fail_on_missing=False):
        self.served = served or {}
        self.fail_on_missing = fail_on_missing
        self.calls: list[tuple[str, str, dict[str, Any], Any]] = []

    def ranking(self, lane, key):
        self.calls.append(('ranking', lane, key, None))
        return self.served.get(lane)

    def observed(self, lane, key, uuids):
        self.calls.append(('observed', lane, key, list(uuids)))

    def unavailable(self, lane, key, missing):
        self.calls.append(('unavailable', lane, key, list(missing)))
        if self.fail_on_missing:
            raise LookupError(missing)


def item(uuid: str) -> Mock:
    return Mock(uuid=uuid)


LANES = [
    ('node', search_utils.node_fulltext_search, '_node_fulltext_search_live', EntityNode),
    ('edge', search_utils.edge_fulltext_search, '_edge_fulltext_search_live', EntityEdge),
]


@pytest.fixture
def driver():
    return Mock()


@pytest.mark.asyncio
@pytest.mark.parametrize(('lane', 'search', 'live_name', 'cls'), LANES)
async def test_without_a_hook_the_search_runs_unchanged(
    monkeypatch, driver, lane, search, live_name, cls
):
    live = AsyncMock(return_value=[item('a'), item('b')])
    monkeypatch.setattr(search_utils, live_name, live)
    by_uuids = AsyncMock()
    monkeypatch.setattr(cls, 'get_by_uuids', by_uuids)

    found = await search(driver, 'q', SearchFilters(), ['g'], 7)

    assert [f.uuid for f in found] == ['a', 'b']
    live.assert_awaited_once_with(driver, 'q', SearchFilters(), ['g'], 7)
    by_uuids.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(('lane', 'search', 'live_name', 'cls'), LANES)
async def test_a_hook_that_serves_nothing_records_the_live_ranking(
    monkeypatch, driver, lane, search, live_name, cls
):
    monkeypatch.setattr(search_utils, live_name, AsyncMock(return_value=[item('b'), item('a')]))
    hook = Hook()

    with fulltext_ranking(hook):
        found = await search(driver, 'q', SearchFilters(), ['g'], 7)

    key = fulltext_ranking_key(lane, 'q', SearchFilters(), ['g'], 7)
    assert [f.uuid for f in found] == ['b', 'a']
    assert hook.calls == [('ranking', lane, key, None), ('observed', lane, key, ['b', 'a'])]


@pytest.mark.asyncio
@pytest.mark.parametrize(('lane', 'search', 'live_name', 'cls'), LANES)
async def test_a_served_ranking_replaces_the_search_and_keeps_its_order(
    monkeypatch, driver, lane, search, live_name, cls
):
    live = AsyncMock()
    monkeypatch.setattr(search_utils, live_name, live)
    # The graph returns the items in another order than the ranking.
    by_uuids = AsyncMock(return_value=[item('a'), item('c'), item('b')])
    monkeypatch.setattr(cls, 'get_by_uuids', by_uuids)
    hook = Hook({lane: ['c', 'a', 'b']})

    with fulltext_ranking(hook):
        found = await search(driver, 'q', SearchFilters(), ['g'], 7)

    assert [f.uuid for f in found] == ['c', 'a', 'b']
    live.assert_not_called()
    by_uuids.assert_awaited_once_with(driver, ['c', 'a', 'b'])
    assert [c[0] for c in hook.calls] == ['ranking']


@pytest.mark.asyncio
@pytest.mark.parametrize(('lane', 'search', 'live_name', 'cls'), LANES)
async def test_served_uuids_missing_from_the_graph_are_reported(
    monkeypatch, driver, lane, search, live_name, cls
):
    monkeypatch.setattr(search_utils, live_name, AsyncMock())
    monkeypatch.setattr(cls, 'get_by_uuids', AsyncMock(return_value=[item('a')]))
    hook = Hook({lane: ['x', 'a', 'y']})

    with fulltext_ranking(hook):
        found = await search(driver, 'q', SearchFilters(), ['g'], 7)

    assert [f.uuid for f in found] == ['a']
    assert hook.calls[-1][0] == 'unavailable'
    assert hook.calls[-1][3] == ['x', 'y']

    strict = Hook({lane: ['x', 'a']}, fail_on_missing=True)
    with fulltext_ranking(strict), pytest.raises(LookupError):
        await search(driver, 'q', SearchFilters(), ['g'], 7)


@pytest.mark.asyncio
@pytest.mark.parametrize(('lane', 'search', 'live_name', 'cls'), LANES)
async def test_an_empty_served_ranking_reads_nothing(
    monkeypatch, driver, lane, search, live_name, cls
):
    live = AsyncMock()
    monkeypatch.setattr(search_utils, live_name, live)
    by_uuids = AsyncMock()
    monkeypatch.setattr(cls, 'get_by_uuids', by_uuids)

    with fulltext_ranking(Hook({lane: []})):
        assert await search(driver, 'q', SearchFilters(), ['g'], 7) == []
    live.assert_not_called()
    by_uuids.assert_not_called()


def test_the_key_names_every_input_that_changes_the_result():
    base = fulltext_ranking_key('node', 'q', SearchFilters(), ['g1', 'g2'], 10)
    assert base == {
        'lane': 'node',
        'query': 'q',
        'group_ids': ['g1', 'g2'],
        'limit': 10,
        'filter': SearchFilters().model_dump(mode='json'),
    }
    assert fulltext_ranking_key('node', 'q', SearchFilters(), None, 10)['group_ids'] is None
    others = [
        fulltext_ranking_key('edge', 'q', SearchFilters(), ['g1', 'g2'], 10),
        fulltext_ranking_key('node', 'r', SearchFilters(), ['g1', 'g2'], 10),
        fulltext_ranking_key('node', 'q', SearchFilters(), ['g1'], 10),
        fulltext_ranking_key('node', 'q', SearchFilters(), ['g1', 'g2'], 20),
        fulltext_ranking_key('node', 'q', SearchFilters(node_labels=['X']), ['g1', 'g2'], 10),
    ]
    assert all(other != base for other in others)


def test_the_binding_is_scoped_to_the_block():
    hook = Hook()
    assert active_fulltext_ranking() is None
    with fulltext_ranking(hook):
        assert active_fulltext_ranking() is hook
        with fulltext_ranking(None):
            assert active_fulltext_ranking() is None
        assert active_fulltext_ranking() is hook
    assert active_fulltext_ranking() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(('lane', 'search', 'live_name', 'cls'), LANES)
async def test_a_search_interface_that_delegates_back_is_recorded_once(
    monkeypatch, lane, search, live_name, cls
):
    """A driver's search interface may call this same function again for the stock query."""
    stock_driver = Mock(search_interface=None)

    async def stock_query(driver, query, search_filter, group_ids, limit):
        assert driver is stock_driver
        return [item('a')]

    class DelegatingInterface:
        async def node_fulltext_search(self, driver, *args):
            return await search_utils.node_fulltext_search(stock_driver, *args)

        async def edge_fulltext_search(self, driver, *args):
            return await search_utils.edge_fulltext_search(stock_driver, *args)

    real_live = getattr(search_utils, live_name)

    async def live(driver, *args):
        if driver is stock_driver:
            return await stock_query(driver, *args)
        return await real_live(driver, *args)

    monkeypatch.setattr(search_utils, live_name, live)
    hook = Hook()
    with fulltext_ranking(hook):
        found = await search(Mock(search_interface=DelegatingInterface()), 'q', SearchFilters())

    assert [f.uuid for f in found] == ['a']
    assert [c[0] for c in hook.calls] == ['ranking', 'observed']
    assert active_fulltext_ranking() is None
