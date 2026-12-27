"""get_status must read a healthy FalkorDB connection, whose sessions return plain records."""

from __future__ import annotations

from types import SimpleNamespace

from graphiti_core.driver.falkordb_driver import FalkorDriver, FalkorDriverSession

import graphiti_mcp_server as server


class FakeGraph:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.queries: list[str] = []

    async def query(self, cypher, params=None, **_kwargs):
        self.queries.append(cypher)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(header=[[1, 'count']], result_set=[[3]])


class FakeFalkorDriver:
    """The production FalkorDB query and session code over a fake graph."""

    _database = 'default_db'
    execute_query = FalkorDriver.execute_query

    def __init__(self, graph: FakeGraph):
        self.graph = graph

    def _get_graph(self, _name):
        return self.graph

    def session(self, database=None):
        return FalkorDriverSession(self.graph)


def _install(monkeypatch, graph: FakeGraph) -> None:
    client = SimpleNamespace(driver=FakeFalkorDriver(graph))

    async def get_client():
        return client

    config = SimpleNamespace(database=SimpleNamespace(provider='falkordb'))
    monkeypatch.setattr(
        server, 'graphiti_service', SimpleNamespace(get_client=get_client, config=config)
    )


async def test_get_status_reports_a_healthy_falkordb(monkeypatch):
    graph = FakeGraph()
    _install(monkeypatch, graph)

    response = await server.get_status()

    assert response['status'] == 'ok', response['message']
    assert len(graph.queries) == 1


async def test_get_status_reports_a_failed_query(monkeypatch):
    _install(monkeypatch, FakeGraph(error=ConnectionError('refused')))

    response = await server.get_status()

    assert response['status'] == 'error'
    assert 'refused' in response['message']
