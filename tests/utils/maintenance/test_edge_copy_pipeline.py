"""Edge-copy reconciliation through resolution, the bulk save and edge extraction."""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from pydantic import BaseModel

import graphiti_core.graphiti as graphiti_module
from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.ingestion.change_set import AddEpisodesToEdge, EndEdge, ResolutionTrace
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.prompts.extract_edges import ExtractedEdges
from graphiti_core.search.search_config import SearchResults
from graphiti_core.utils.bulk_utils import RawEpisode, add_nodes_and_edges_bulk_tx
from graphiti_core.utils.maintenance import edge_operations as edge_ops
from graphiti_core.utils.maintenance.edge_operations import extract_edges, resolve_extracted_edges
from tests.graphiti_test_helpers import make_bare_graphiti
from tests.llm_runtime_helpers import make_llm_runtime

GROUP = 'g'
STORED = 'stored-ana-acme'
T0 = datetime(2026, 1, 1, tzinfo=UTC)
T1 = T0 + timedelta(days=10)
NOW = T1 + timedelta(hours=1)

STORED_FACT = 'Ana works at Acme'
RESTATE_FACT = 'Ana is employed by Acme'
CONTRADICT_FACT = 'Ana moved to Bolt'
RESTATE_CONTENT = 'Ana is employed by Acme.'
CONTRADICT_CONTENT = 'Ana moved to Bolt.'


def _stored_edge() -> EntityEdge:
    """One fresh fetch of the stored, open-ended edge."""
    return EntityEdge(
        uuid=STORED,
        group_id=GROUP,
        source_node_uuid='a',
        target_node_uuid='b',
        name='RELATES',
        fact=STORED_FACT,
        created_at=T0,
        valid_at=T0,
        fact_embedding=[0.1, 0.2],
        episodes=['ep0'],
    )


def _mention(uuid: str, fact: str, episode_uuid: str, valid_at: datetime) -> EntityEdge:
    return EntityEdge(
        uuid=uuid,
        group_id=GROUP,
        source_node_uuid='a',
        target_node_uuid='b',
        name='RELATES',
        fact=fact,
        created_at=T0,
        valid_at=valid_at,
        fact_embedding=[0.1, 0.2],
        episodes=[episode_uuid],
    )


def _restating_mention(episode_uuid: str) -> EntityEdge:
    return _mention('restating', RESTATE_FACT, episode_uuid, T0)


def _contradicting_mention(episode_uuid: str) -> EntityEdge:
    return _mention('contradicting', CONTRADICT_FACT, episode_uuid, T1)


def _episode(uuid: str) -> EpisodicNode:
    return EpisodicNode(
        uuid=uuid,
        name=uuid,
        group_id=GROUP,
        source=EpisodeType.text,
        source_description='test',
        content='content',
        valid_at=T1,
        created_at=T1,
    )


def _nodes() -> list[EntityNode]:
    return [
        EntityNode(uuid='a', name='Ana', group_id=GROUP),
        EntityNode(uuid='b', name='Acme', group_id=GROUP),
    ]


def _clients(llm_client: MagicMock, driver: MagicMock | None = None) -> GraphitiClients:
    return GraphitiClients.model_construct(
        driver=driver or MagicMock(),
        llm_runtime=make_llm_runtime(llm_client),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        tracer=MagicMock(),
    )


def _state(edge: EntityEdge) -> tuple[datetime | None, datetime | None, tuple[str, ...]]:
    return edge.expired_at, edge.invalid_at, tuple(edge.episodes)


async def _immediate_gather(*aws, max_coroutines=None):
    return [await aw for aw in aws]


def _patch_edge_resolution(monkeypatch, decisions: dict[str, dict[str, list[int]]]) -> MagicMock:
    """Make every search return a fresh copy of the stored edge and route the dedupe answer."""
    monkeypatch.setattr(edge_ops, 'create_entity_edge_embeddings', AsyncMock(return_value=None))
    monkeypatch.setattr(edge_ops, 'semaphore_gather', _immediate_gather)
    monkeypatch.setattr(edge_ops, '_extract_edge_timestamps', AsyncMock(return_value=None))

    async def fake_search(*args: Any, **kwargs: Any) -> SearchResults:
        return SearchResults(edges=[_stored_edge()])

    monkeypatch.setattr(edge_ops, 'search', fake_search)

    async def generate_response(messages: Any, **kwargs: Any) -> dict[str, list[int]]:
        text = str(messages)
        for fact, decision in decisions.items():
            if fact in text:
                return dict(decision)
        raise AssertionError(f'unexpected model call: {kwargs.get("prompt_name")}')

    llm_client = MagicMock()
    llm_client.generate_response = AsyncMock(side_effect=generate_response)
    return llm_client


async def _bulk_tx_edge_rows(edges: list[EntityEdge]) -> list[dict[str, Any]]:
    driver = MagicMock()
    driver.provider = GraphProvider.NEO4J
    driver.graph_ops = GraphMaintenanceOperations()
    tx = MagicMock()
    tx.run = AsyncMock(return_value=None)

    await add_nodes_and_edges_bulk_tx(tx, [], [], [], edges, Mock(), driver=driver)

    batches = [
        call.kwargs['entity_edges']
        for call in tx.run.call_args_list
        if call.kwargs.get('entity_edges')
    ]
    assert len(batches) == 1
    return batches[0]


def _recording_driver() -> tuple[MagicMock, list[list[dict[str, Any]]]]:
    """A mock driver whose writes run the bulk tx and keep the entity-edge rows."""
    driver = MagicMock()
    driver.provider = GraphProvider.NEO4J
    driver.graph_ops = GraphMaintenanceOperations()
    driver.entity_node_ops = MagicMock()
    driver.entity_node_ops.get_by_uuids = AsyncMock(return_value=[])
    saved_batches: list[list[dict[str, Any]]] = []

    async def execute_write(func, /, *args, timeout=None, **kwargs):
        tx = MagicMock()
        tx.run = AsyncMock(return_value=None)
        await func(tx, *args, **kwargs)
        for call in tx.run.call_args_list:
            rows = call.kwargs.get('entity_edges')
            if rows:
                saved_batches.append(rows)

    driver.execute_write = AsyncMock(side_effect=execute_write)
    return driver, saved_batches


def _resolve_plans() -> dict[str, dict[str, list[int]]]:
    return {
        RESTATE_FACT: {'duplicate_facts': [0], 'contradicted_facts': []},
        CONTRADICT_FACT: {'duplicate_facts': [], 'contradicted_facts': [0]},
    }


@pytest.mark.parametrize('episode_order', ['restate-first', 'contradict-first'])
@pytest.mark.parametrize('row_order', ['expired-first', 'live-first'])
@pytest.mark.asyncio
async def test_parallel_resolves_save_agreeing_rows(monkeypatch, episode_order, row_order):
    """Two episodes resolve separately fetched copies; the bulk tx writes one merged state."""
    monkeypatch.setattr(edge_ops, 'utc_now', lambda: NOW)
    llm_client = _patch_edge_resolution(monkeypatch, _resolve_plans())
    clients = _clients(llm_client)

    plans = [
        (_restating_mention('ep_rest'), _episode('ep_rest')),
        (_contradicting_mention('ep_con'), _episode('ep_con')),
    ]
    if episode_order == 'contradict-first':
        plans.reverse()

    async def resolve(plan):
        mention, episode = plan
        return await resolve_extracted_edges(clients, [mention], episode, _nodes(), {}, {})

    results = await asyncio.gather(*(resolve(plan) for plan in plans))
    copies = [
        edge
        for resolved, invalidated, _ in results
        for edge in (*resolved, *invalidated)
        if edge.uuid == STORED
    ]
    assert len(copies) == 2
    assert len({id(edge) for edge in copies}) == 2
    # The separately fetched copies disagree until one save reconciles them.
    assert {_state(edge) for edge in copies} == {
        (NOW, T1, ('ep0',)),
        (None, None, ('ep0', 'ep_rest')),
    }

    expired = next(edge for edge in copies if edge.invalid_at is not None)
    live = next(edge for edge in copies if edge.invalid_at is None)
    ordered = [expired, live] if row_order == 'expired-first' else [live, expired]

    rows = await _bulk_tx_edge_rows(ordered)

    assert len(rows) == 2
    assert rows[0] == rows[1]
    for row in rows:
        assert row['invalid_at'] == T1
        assert row['expired_at'] == NOW
        assert set(row['episodes']) == {'ep0', 'ep_rest'}
    assert _state(expired) == _state(live) == (NOW, T1, ('ep0', 'ep_rest'))


@pytest.mark.parametrize('episode_order', ['restate-first', 'contradict-first'])
@pytest.mark.asyncio
async def test_add_episode_bulk_saves_agreeing_rows(monkeypatch, episode_order):
    """add_episode_bulk resolves both episodes and one bulk tx writes agreeing rows."""
    monkeypatch.setattr(edge_ops, 'utc_now', lambda: NOW)
    llm_client = _patch_edge_resolution(monkeypatch, _resolve_plans())
    driver, saved_batches = _recording_driver()
    clients = _clients(llm_client, driver=driver)

    graphiti = make_bare_graphiti()
    graphiti.driver = driver
    graphiti.clients = clients
    graphiti.tracer = MagicMock()
    graphiti.max_coroutines = None
    graphiti._resolve_request_scope = MagicMock(return_value=(GROUP, driver, clients))

    def raw_episode(name: str, content: str) -> RawEpisode:
        return RawEpisode(
            name=name,
            content=content,
            source_description='test',
            source=EpisodeType.message,
            reference_time=T1,
        )

    restating_raw = raw_episode('restate', RESTATE_CONTENT)
    contradicting_raw = raw_episode('contradict', CONTRADICT_CONTENT)
    raw_episodes = (
        [restating_raw, contradicting_raw]
        if episode_order == 'restate-first'
        else [contradicting_raw, restating_raw]
    )

    async def extract_and_dedupe(episode_context, *args, **kwargs):
        nodes_by_episode = {episode.uuid: [] for episode, _ in episode_context}
        edges_bulk = []
        for episode, _ in episode_context:
            if episode.content == RESTATE_CONTENT:
                edges_bulk.append([_restating_mention(episode.uuid)])
            else:
                edges_bulk.append([_contradicting_mention(episode.uuid)])
        return nodes_by_episode, {}, edges_bulk

    async def dedupe_edges(clients_arg, extracted_edges_bulk, episode_context, edge_types):
        return {
            episode.uuid: edges
            for (episode, _), edges in zip(episode_context, extracted_edges_bulk, strict=True)
        }

    async def retrieve_previous(driver_arg, episodes, max_coroutines=None):
        return [(episode, []) for episode in episodes]

    graphiti._extract_and_dedupe_nodes_bulk = extract_and_dedupe
    monkeypatch.setattr(graphiti_module, 'dedupe_edges_bulk', dedupe_edges)
    monkeypatch.setattr(graphiti_module, 'retrieve_previous_episodes_bulk', retrieve_previous)
    monkeypatch.setattr(
        graphiti_module, 'resolve_extracted_nodes', AsyncMock(return_value=([], {}))
    )
    monkeypatch.setattr(
        graphiti_module, 'extract_attributes_from_nodes', AsyncMock(return_value=[])
    )

    result = await graphiti.add_episode_bulk(raw_episodes, group_id=GROUP)

    restate_uuid = next(
        episode.uuid for episode in result.episodes if episode.content == RESTATE_CONTENT
    )
    stored_copies = [edge for edge in result.edges if edge.uuid == STORED]
    assert len(stored_copies) == 2
    assert len({id(edge) for edge in stored_copies}) == 2
    for edge in stored_copies:
        assert _state(edge) == (NOW, T1, ('ep0', restate_uuid))

    stored_rows = [row for row in saved_batches[-1] if row['uuid'] == STORED]
    assert len(stored_rows) == 2
    assert stored_rows[0] == stored_rows[1]
    assert stored_rows[0]['invalid_at'] == T1
    assert stored_rows[0]['expired_at'] == NOW
    assert set(stored_rows[0]['episodes']) == {'ep0', restate_uuid}


async def _run_trace_resolution(
    monkeypatch,
    *,
    reconcile: bool,
    contradicting_first: bool = False,
    events: list[str] | None = None,
) -> tuple[ResolutionTrace, list[EntityEdge], list[EntityEdge]]:
    monkeypatch.setattr(edge_ops, 'utc_now', lambda: NOW)
    if not reconcile:
        monkeypatch.setattr(edge_ops, 'reconcile_edge_copies', lambda _resolved, _invalidated: None)
    llm_client = _patch_edge_resolution(monkeypatch, _resolve_plans())
    clients = _clients(llm_client)

    trace = ResolutionTrace()
    if events is not None:
        collect = trace.collect_edge_operations

        def record_collect(edges=None):
            events.append('collect')
            return collect(edges)

        real_reconcile = edge_ops.reconcile_edge_copies

        def record_reconcile(resolved, invalidated):
            events.append('reconcile')
            return real_reconcile(resolved, invalidated)

        monkeypatch.setattr(trace, 'collect_edge_operations', record_collect)
        monkeypatch.setattr(edge_ops, 'reconcile_edge_copies', record_reconcile)

    restating = _restating_mention('ep_rest')
    contradicting = _contradicting_mention('ep_con')
    mentions = [contradicting, restating] if contradicting_first else [restating, contradicting]
    resolved, invalidated, _ = await resolve_extracted_edges(
        clients, mentions, _episode('ep_rest'), _nodes(), {}, {}, trace=trace
    )
    return trace, resolved, invalidated


@pytest.mark.parametrize('contradicting_first', [True, False])
@pytest.mark.asyncio
async def test_trace_operations_do_not_depend_on_reconcile(monkeypatch, contradicting_first):
    events: list[str] = []
    traced, resolved, invalidated = await _run_trace_resolution(
        monkeypatch, reconcile=True, contradicting_first=contradicting_first, events=events
    )
    plain, _, _ = await _run_trace_resolution(
        monkeypatch, reconcile=False, contradicting_first=contradicting_first
    )

    assert traced.operations == plain.operations
    assert sorted(operation.op for operation in traced.operations) == [
        'add_episodes_to_edge',
        'end_edge',
    ]
    assert events == ['collect', 'reconcile']
    copies = [edge for edge in (*resolved, *invalidated) if edge.uuid == STORED]
    assert len(copies) == 2
    for edge in copies:
        assert _state(edge) == (NOW, T1, ('ep0', 'ep_rest'))


@pytest.mark.asyncio
async def test_resolve_collects_trace_operations_before_reconciling(monkeypatch):
    events: list[str] = []
    trace, resolved, invalidated = await _run_trace_resolution(
        monkeypatch, reconcile=True, events=events
    )

    assert events == ['collect', 'reconcile']
    assert trace.operations == [
        AddEpisodesToEdge(edge_uuid=STORED, episode_uuids=['ep_rest']),
        EndEdge(edge_uuid=STORED, invalid_at=T1, expired_at=NOW, only_if_open=False),
    ]
    copies = [edge for edge in (*resolved, *invalidated) if edge.uuid == STORED]
    assert len(copies) == 2
    for edge in copies:
        assert _state(edge) == (NOW, T1, ('ep0', 'ep_rest'))


def _extract_node(uuid: str, name: str, labels: list[str]) -> EntityNode:
    return EntityNode(uuid=uuid, name=name, group_id=GROUP, labels=labels)


@pytest.mark.asyncio
async def test_extract_edges_prompt_is_independent_of_label_order():
    async def messages_for(source_labels: list[str], target_labels: list[str]):
        llm_client = MagicMock()
        llm_client.generate_response = AsyncMock(return_value=ExtractedEdges(edges=[]).model_dump())
        clients = _clients(llm_client)
        nodes = [
            _extract_node('ana', 'Ana', source_labels),
            _extract_node('acme', 'Acme', target_labels),
        ]
        await extract_edges(clients, _episode('ep1'), nodes, [], {}, group_id=GROUP)
        return llm_client.generate_response.await_args.args[0]

    first = await messages_for(['Entity', 'Person'], ['Entity', 'Organization'])
    second = await messages_for(['Person', 'Entity'], ['Organization', 'Entity'])

    assert first == second


def test_edge_types_for_endpoints_order_does_not_depend_on_label_order():
    class WorksIn(BaseModel):
        """Works in a domain."""

    class RelatesTo(BaseModel):
        """Relates to a domain."""

    edge_types: dict[str, type[BaseModel]] = {'WORKS_IN': WorksIn, 'RELATES_TO': RelatesTo}
    edge_type_map: dict[tuple[str, str], list[str]] = {
        ('Person', 'Domain'): ['WORKS_IN'],
        ('Entity', 'Domain'): ['RELATES_TO'],
    }

    def types_for(source_labels: list[str], target_labels: list[str]) -> list[str]:
        source = _extract_node('ana', 'Ana', source_labels)
        target = _extract_node('acme', 'Acme', target_labels)
        edge = EntityEdge(
            uuid='e',
            group_id=GROUP,
            source_node_uuid='ana',
            target_node_uuid='acme',
            name='RELATES',
            fact=STORED_FACT,
            created_at=T0,
        )
        matching = edge_ops._edge_types_for_endpoints(
            edge, {'ana': source, 'acme': target}, edge_types, edge_type_map
        )
        return list(matching)

    first = types_for(['Entity', 'Person'], ['Entity', 'Domain'])
    second = types_for(['Person', 'Entity'], ['Domain', 'Entity'])

    assert first == second
    assert first == ['RELATES_TO', 'WORKS_IN']
