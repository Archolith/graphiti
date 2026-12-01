"""Candidate-universe capture seams (menhir fork): the trace hooks, deterministic tie-breaks,
seeded uuids and the `prompt_attributes` policy. No database and no model call."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from pydantic import BaseModel

import graphiti_core.graphiti as graphiti_module
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.driver import GraphProvider
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder import EmbedderClient
from graphiti_core.graphiti import Graphiti
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.ingestion import ConcurrentIngestionConfig
from graphiti_core.ingestion.change_set import ResolutionTrace
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.search import search_utils
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.seeded_uuids import reseed_extraction, seeded_uuid
from graphiti_core.tracer import NoOpTracer
from graphiti_core.utils.maintenance import edge_operations as edge_ops
from graphiti_core.utils.maintenance import node_operations as node_ops
from graphiti_core.utils.maintenance.dedup_helpers import (
    DedupResolutionState,
    _build_candidate_indexes,
)
from graphiti_core.utils.maintenance.graph_data_operations import retrieve_episodes

GROUP = 'replay_group'
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
T1 = T0 + timedelta(days=3)


class Person(BaseModel):
    """A person."""

    role: str | None = None


class StopLookup(Exception):
    pass


def make_episode(uuid: str = 'ep1') -> EpisodicNode:
    return EpisodicNode(
        uuid=uuid,
        name='episode',
        group_id=GROUP,
        source=EpisodeType.text,
        source_description='test',
        content='content',
        valid_at=T1,
        created_at=T1,
    )


# ---------------------------------------------------------------------------
# Trace hooks
# ---------------------------------------------------------------------------


def test_trace_records_context_episodes_endpoint_and_name_lookups_even_when_empty():
    trace = ResolutionTrace()
    trace.record_context_episodes([])
    assert trace.context_episode_uuids == []
    trace.record_context_episodes([make_episode('a'), make_episode('b')])
    assert trace.context_episode_uuids == ['a', 'b']

    trace.record_endpoint_lookup(['n2', 'n1'], [])
    trace.record_endpoint_lookup(['n1'], [EntityNode(uuid='n1', name='n1', group_id=GROUP)])
    assert trace.endpoint_lookups == [(['n2', 'n1'], []), (['n1'], ['n1'])]

    trace.record_name_lookup(['Ana'], [GROUP], [])
    assert trace.name_lookups == [(['Ana'], [GROUP], [])]


async def test_exact_name_lookup_is_reported_to_the_trace_with_empty_pools(monkeypatch):
    found = EntityNode(uuid='stored', name='Ana', group_id=GROUP)
    lookup = AsyncMock(side_effect=[[found], []])
    monkeypatch.setattr(EntityNode, 'get_by_names', lookup)
    clients = SimpleNamespace(driver=MagicMock())
    nodes = [EntityNode(uuid='x1', name='Ana', group_id=GROUP)]

    trace = ResolutionTrace()
    pools = await node_ops._collect_exact_name_candidate_nodes(clients, nodes, trace=trace)
    assert [[n.uuid for n in pool] for pool in pools] == [['stored']]
    pools = await node_ops._collect_exact_name_candidate_nodes(clients, nodes, trace=trace)
    assert pools == [[]]
    assert trace.name_lookups == [(['Ana'], [GROUP], ['stored']), (['Ana'], [GROUP], [])]

    # Without a trace the result is the same.
    lookup.side_effect = [[found]]
    plain = await node_ops._collect_exact_name_candidate_nodes(clients, nodes)
    assert [[n.uuid for n in pool] for pool in plain] == [['stored']]


async def test_collect_candidate_nodes_forwards_trace_only_when_set(monkeypatch):
    seen: list[dict] = []

    async def fake_exact(clients, nodes, **kwargs):
        seen.append(kwargs)
        return [[] for _ in nodes]

    monkeypatch.setattr(node_ops, '_collect_exact_name_candidate_nodes', fake_exact)
    monkeypatch.setattr(node_ops, '_semantic_candidate_search', AsyncMock(return_value=[[]]))
    clients = SimpleNamespace(driver=MagicMock())
    nodes = [EntityNode(uuid='x1', name='Ana', group_id=GROUP)]

    await node_ops._collect_candidate_nodes(clients, nodes)
    trace = ResolutionTrace()
    await node_ops._collect_candidate_nodes(clients, nodes, trace=trace)
    assert seen == [{}, {'trace': trace}]


async def test_edge_resolution_reports_endpoint_lookup_with_and_without_result(monkeypatch):
    stored = EntityNode(uuid='b', name='b', group_id=GROUP)
    get_by_uuids = AsyncMock(side_effect=[[stored], []])
    monkeypatch.setattr(EntityNode, 'get_by_uuids', get_by_uuids)
    # Stop after the lookup: the rest of resolution is not under test.
    monkeypatch.setattr(edge_ops, 'enforce_edge_type_signatures', Mock(side_effect=StopLookup))
    edge = EntityEdge(
        uuid='e1',
        group_id=GROUP,
        source_node_uuid='a',
        target_node_uuid='b',
        name='RELATES',
        fact='f',
        created_at=T0,
    )
    clients = SimpleNamespace(
        driver=MagicMock(), llm_client=MagicMock(), embedder=MagicMock(), cross_encoder=MagicMock()
    )
    nodes = [EntityNode(uuid='a', name='a', group_id=GROUP)]
    trace = ResolutionTrace()
    for _ in range(2):
        with pytest.raises(StopLookup):
            await edge_ops.resolve_extracted_edges(
                clients, [edge], make_episode(), nodes, {}, {('Entity', 'Entity'): []}, trace=trace
            )
    assert trace.endpoint_lookups == [(['b'], ['b']), (['b'], [])]


# ---------------------------------------------------------------------------
# add_episode: guard, trace forwarding, uuid_seed
# ---------------------------------------------------------------------------


def make_graphiti(concurrent: bool = False) -> tuple[Graphiti, Mock]:
    driver = Mock()
    driver._database = GROUP
    graphiti = Graphiti.__new__(Graphiti)
    graphiti.driver = driver
    graphiti.tracer = NoOpTracer()
    graphiti.clients = GraphitiClients.model_construct(
        driver=driver,
        llm_client=Mock(spec=LLMClient),
        embedder=Mock(spec=EmbedderClient),
        cross_encoder=Mock(spec=CrossEncoderClient),
        tracer=graphiti.tracer,
    )
    for name in (
        'single_episode_extraction_hook',
        'identity_gate_hook',
        'candidate_filter_hook',
        'node_pre_resolution_hook',
        'edge_expiry_hook',
        'edge_invalidation_hook',
    ):
        setattr(graphiti, name, None)
    graphiti.preserved_edge_attributes = frozenset()
    graphiti.max_coroutines = None
    graphiti.store_raw_episode_content = True
    if concurrent:
        graphiti.concurrent_ingestion = ConcurrentIngestionConfig(window=4)
    ingestor = Mock()
    ingestor.add_episode = AsyncMock(return_value=object())
    graphiti._concurrent_ingestor = ingestor
    return graphiti, driver


async def call_add_episode(graphiti: Graphiti, **kwargs):
    return await graphiti.add_episode(
        name='episode',
        episode_body='content',
        source_description='test',
        reference_time=T0,
        group_id=GROUP,
        **kwargs,
    )


@pytest.mark.parametrize(
    'kwargs',
    [
        {'resolution_trace': ResolutionTrace()},
        {'uuid_seed': 'seed'},
        {'prompt_attributes': 'declared'},
    ],
    ids=['resolution_trace', 'uuid_seed', 'prompt_attributes'],
)
async def test_concurrent_path_rejects_the_replay_seams(kwargs):
    graphiti, _ = make_graphiti(concurrent=True)
    with pytest.raises(ValueError, match='not supported with concurrent ingestion'):
        await call_add_episode(graphiti, **kwargs)
    graphiti._concurrent_ingestor.add_episode.assert_not_awaited()


async def test_concurrent_path_still_routes_with_default_replay_seams():
    graphiti, _ = make_graphiti(concurrent=True)
    await call_add_episode(graphiti)
    await call_add_episode(graphiti, prompt_attributes='all')
    assert graphiti._concurrent_ingestor.add_episode.await_count == 2


async def test_unknown_prompt_attributes_policy_is_rejected():
    graphiti, _ = make_graphiti()
    with pytest.raises(ValueError, match='prompt_attributes'):
        await call_add_episode(graphiti, prompt_attributes='everything')


def stub_pipeline(
    monkeypatch,
    graphiti: Graphiti,
    driver: Mock,
    previous: list[EpisodicNode],
    middle_uuid: str | None = None,
):
    """Replace every I/O stage of add_episode. Returns the record of what each stage got.

    `middle_uuid` gives the second extracted node that uuid, as an extraction hook that binds a
    reserved identity would."""
    record: dict[str, Any] = {}
    clients = graphiti.clients

    monkeypatch.setattr(graphiti, '_resolve_request_scope', lambda gid: (gid, driver, clients))
    monkeypatch.setattr(graphiti_module, '_validate_saga_scope', AsyncMock())
    monkeypatch.setattr(graphiti, 'retrieve_episodes', AsyncMock(return_value=previous))

    def extraction(episode, *_args, **_kwargs):
        nodes = [EntityNode(name=name, group_id=GROUP, labels=['Entity']) for name in 'ABC']
        if middle_uuid is not None:
            nodes[1].uuid = middle_uuid
        edges = [
            EntityEdge(
                group_id=GROUP,
                source_node_uuid=nodes[i].uuid,
                target_node_uuid=nodes[i + 1].uuid,
                name='RELATES',
                fact=f'fact {i}',
                created_at=T0,
            )
            for i in range(2)
        ]
        index_map = {node.uuid: [0] for node in nodes}
        return nodes, edges, index_map, None

    monkeypatch.setattr(graphiti, '_extract_single_episode', AsyncMock(side_effect=extraction))

    async def fake_resolve_nodes(clients, extracted, episode, previous_episodes, *a, **kwargs):
        record['resolve_nodes_kwargs'] = kwargs
        record['extracted_nodes'] = [(n.uuid, n.name) for n in extracted]
        return list(extracted), {n.uuid: n.uuid for n in extracted}, []

    monkeypatch.setattr(graphiti_module, 'resolve_extracted_nodes', fake_resolve_nodes)

    async def fake_edges(episode, extracted, *a, **kwargs):
        record['edges_kwargs'] = kwargs
        edges = kwargs['precomputed_edges']
        record['edges'] = [(e.uuid, e.source_node_uuid, e.target_node_uuid) for e in edges]
        return edges, [], edges

    monkeypatch.setattr(graphiti, '_extract_and_resolve_edges', fake_edges)

    async def fake_attrs(clients, nodes, *a, **kwargs):
        record['attrs_kwargs'] = kwargs
        return nodes

    monkeypatch.setattr(graphiti_module, 'extract_attributes_from_nodes', fake_attrs)

    async def fake_process(
        episode, nodes, entity_edges, now, group_id, saga, prev, index_map, **kw
    ):
        record['process_kwargs'] = kw
        record['node_index_map'] = dict(index_map)
        from graphiti_core.utils.maintenance.edge_operations import build_episodic_edges

        episodic_edges = build_episodic_edges(nodes, [episode.uuid], now, index_map)
        if kw.get('uuid_seed') is not None:
            for index, edge in enumerate(episodic_edges):
                edge.uuid = seeded_uuid(kw['uuid_seed'], 'episodic_edge', index)
        record['episodic_edges'] = [e.uuid for e in episodic_edges]
        return episodic_edges, episode

    monkeypatch.setattr(graphiti, '_process_episode_data', fake_process)
    return record


async def test_add_episode_forwards_trace_and_records_context_episodes(monkeypatch):
    graphiti, driver = make_graphiti()
    previous = [make_episode('p1'), make_episode('p2')]
    record = stub_pipeline(monkeypatch, graphiti, driver, previous)
    trace = ResolutionTrace()

    await call_add_episode(graphiti, resolution_trace=trace)

    assert trace.context_episode_uuids == ['p1', 'p2']
    assert record['resolve_nodes_kwargs']['trace'] is trace
    assert record['edges_kwargs']['trace'] is trace
    assert 'prompt_attributes' not in record['resolve_nodes_kwargs']
    assert 'prompt_attributes' not in record['attrs_kwargs']


async def test_add_episode_default_call_has_no_replay_kwargs(monkeypatch):
    graphiti, driver = make_graphiti()
    record = stub_pipeline(monkeypatch, graphiti, driver, [])

    await call_add_episode(graphiti)

    assert 'trace' not in record['resolve_nodes_kwargs']
    assert 'trace' not in record['edges_kwargs']
    assert 'uuid_seed' not in record['edges_kwargs']
    assert 'uuid_seed' not in record['process_kwargs']
    assert 'prompt_attributes' not in record['attrs_kwargs']


async def test_add_episode_forwards_the_declared_policy(monkeypatch):
    graphiti, driver = make_graphiti()
    record = stub_pipeline(monkeypatch, graphiti, driver, [])

    await call_add_episode(graphiti, prompt_attributes='declared')

    assert record['resolve_nodes_kwargs']['prompt_attributes'] == 'declared'
    assert record['edges_kwargs']['prompt_attributes'] == 'declared'
    assert record['attrs_kwargs']['prompt_attributes'] == 'declared'


async def test_uuid_seed_gives_the_same_uuids_twice_and_none_gives_random(monkeypatch):
    runs = []
    for seed in ('seed-1', 'seed-1', 'seed-2', None, None):
        graphiti, driver = make_graphiti()
        record = stub_pipeline(monkeypatch, graphiti, driver, [])
        await call_add_episode(graphiti, uuid_seed=seed)
        runs.append(record)

    first, second, other, plain_a, plain_b = runs
    assert first['extracted_nodes'] == second['extracted_nodes']
    assert first['edges'] == second['edges']
    assert first['episodic_edges'] == second['episodic_edges']
    assert first['extracted_nodes'] != other['extracted_nodes']

    # Edge endpoints and the episode index map follow the new node uuids.
    node_uuids = [uuid for uuid, _ in first['extracted_nodes']]
    assert node_uuids == [seeded_uuid('seed-1', 'node', i) for i in range(3)]
    assert [(s, t) for _, s, t in first['edges']] == [
        (node_uuids[0], node_uuids[1]),
        (node_uuids[1], node_uuids[2]),
    ]
    assert sorted(first['node_index_map']) == sorted(node_uuids)

    # Without a seed the uuids are random uuid4 values.
    from uuid import UUID

    for record in (plain_a, plain_b):
        for uuid, _ in record['extracted_nodes']:
            assert UUID(uuid).version == 4
    assert plain_a['extracted_nodes'] != plain_b['extracted_nodes']


async def test_uuid_seed_preserve_keeps_a_reserved_uuid_and_the_other_seeded_uuids(monkeypatch):
    runs = []
    for preserve in (None, {'reserved-self'}, {'reserved-self'}):
        graphiti, driver = make_graphiti()
        record = stub_pipeline(monkeypatch, graphiti, driver, [], middle_uuid='reserved-self')
        await call_add_episode(graphiti, uuid_seed='seed-1', uuid_seed_preserve=preserve)
        runs.append(record)

    unpreserved, first, second = runs
    assert first['extracted_nodes'] == second['extracted_nodes']
    assert first['edges'] == second['edges']
    assert [u for u, _ in unpreserved['extracted_nodes']][1] == seeded_uuid('seed-1', 'node', 1)

    node_uuids = [uuid for uuid, _ in first['extracted_nodes']]
    assert node_uuids == [
        seeded_uuid('seed-1', 'node', 0),
        'reserved-self',
        seeded_uuid('seed-1', 'node', 2),
    ]
    assert [(s, t) for _, s, t in first['edges']] == [
        (node_uuids[0], 'reserved-self'),
        ('reserved-self', node_uuids[2]),
    ]
    assert [u for u, _, _ in first['edges']] == [u for u, _, _ in unpreserved['edges']]
    assert sorted(first['node_index_map']) == sorted(node_uuids)


async def test_uuid_seed_preserve_needs_a_seed():
    graphiti, _ = make_graphiti()
    with pytest.raises(ValueError, match='uuid_seed_preserve needs uuid_seed'):
        await call_add_episode(graphiti, uuid_seed_preserve={'x'})


def test_reseed_preserve_does_not_move_the_other_uuids():
    def build():
        return [EntityNode(uuid=old, name=old, group_id=GROUP) for old in ('a', 'keep', 'c')]

    plain, kept = build(), build()
    reseed_extraction('s', plain)
    node_map = reseed_extraction('s', kept, preserve={'keep', 'absent'})
    assert [n.uuid for n in kept] == [plain[0].uuid, 'keep', plain[2].uuid]
    assert 'keep' not in node_map


def test_seeded_uuids_follow_input_order_not_the_old_uuids():
    def build(old_uuids):
        return [
            EntityNode(uuid=old, name=name, group_id=GROUP)
            for old, name in zip(old_uuids, 'AB', strict=True)
        ]

    first = build(['u1', 'u2'])
    second = build(['z9', 'z8'])  # a different completion order gives different old uuids
    reseed_extraction('s', first)
    reseed_extraction('s', second)
    assert [n.uuid for n in first] == [n.uuid for n in second]

    swapped = list(reversed(build(['u1', 'u2'])))
    reseed_extraction('s', swapped)
    assert [n.name for n in swapped] == ['B', 'A']
    assert [n.uuid for n in swapped] == [n.uuid for n in first]  # position, not content

    assert seeded_uuid('s', 'node', 0) != seeded_uuid('s', 'edge', 0)
    assert seeded_uuid('s', 'node', 0) != seeded_uuid('t', 'node', 0)
    assert seeded_uuid('s', 'node', 0) != seeded_uuid('s', 'node', 1)


# ---------------------------------------------------------------------------
# prompt_attributes
# ---------------------------------------------------------------------------


def candidate(**attributes: Any) -> EntityNode:
    return EntityNode(
        uuid='cand',
        name='Ana Lopez',
        group_id=GROUP,
        labels=['Entity', 'Person'],
        summary='A person',
        attributes={'role': 'engineer', **attributes},
    )


async def capture_dedupe_context(monkeypatch, node: EntityNode, policy: str | None) -> str:
    captured: dict = {}

    async def fake_generate(llm_client, name, legacy_prompt, context, **kwargs):
        captured['context'] = context
        return {'entity_resolutions': [{'id': 0, 'name': 'Ana', 'duplicate_candidate_id': -1}]}

    monkeypatch.setattr(node_ops, 'generate_prompt_response', fake_generate)
    indexes = _build_candidate_indexes([node])
    extracted = [EntityNode(uuid='x1', name='Ana', group_id=GROUP, labels=['Entity', 'Person'])]
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])
    kwargs: dict = {} if policy is None else {'prompt_attributes': policy}
    await node_ops._resolve_with_llm(
        MagicMock(max_tokens=1000),
        extracted,
        indexes,
        state,
        make_episode(),
        [],
        {'Person': Person},
        **kwargs,
    )
    return json.dumps(captured['context'], sort_keys=True, default=str)


async def test_declared_policy_makes_dedupe_prompt_ignore_undeclared_properties(monkeypatch):
    old = await capture_dedupe_context(
        monkeypatch, candidate(last_accessed='2026-01-01T00:00:00'), 'declared'
    )
    new = await capture_dedupe_context(
        monkeypatch, candidate(last_accessed='2026-02-02T09:09:09', access_count=7), 'declared'
    )
    assert old == new
    assert 'engineer' in old
    assert 'last_accessed' not in old


async def test_all_policy_keeps_the_dedupe_prompt_of_upstream(monkeypatch):
    old = await capture_dedupe_context(
        monkeypatch, candidate(last_accessed='2026-01-01T00:00:00'), None
    )
    explicit = await capture_dedupe_context(
        monkeypatch, candidate(last_accessed='2026-01-01T00:00:00'), 'all'
    )
    new = await capture_dedupe_context(
        monkeypatch, candidate(last_accessed='2026-02-02T09:09:09'), None
    )
    assert old == explicit
    assert old != new
    assert 'last_accessed' in old


async def test_declared_policy_gives_no_attributes_to_an_untyped_node(monkeypatch):
    untyped = EntityNode(
        uuid='cand',
        name='Ana Lopez',
        group_id=GROUP,
        labels=['Entity'],
        attributes={'role': 'engineer'},
    )
    declared = await capture_dedupe_context(monkeypatch, untyped, 'declared')
    assert 'engineer' not in declared
    assert 'engineer' in await capture_dedupe_context(monkeypatch, untyped, 'all')


async def capture_summary_context(monkeypatch, node: EntityNode, policy: str | None) -> str:
    captured: dict = {}

    async def fake_generate(llm_client, name, legacy_prompt, context, **kwargs):
        captured['context'] = context
        return {'summaries': []}

    monkeypatch.setattr(node_ops, 'generate_prompt_response', fake_generate)
    kwargs: dict = {}
    if policy is not None:
        kwargs = {'prompt_attributes': policy, 'declared_entity_types': {'Person': Person}}
    await node_ops._process_summary_flight(
        MagicMock(), [node], make_episode(), [], entity_types={'Person': Person}, **kwargs
    )
    return json.dumps(captured['context'], sort_keys=True, default=str)


async def test_declared_policy_makes_summary_prompt_ignore_undeclared_properties(monkeypatch):
    old = await capture_summary_context(
        monkeypatch, candidate(last_accessed='2026-01-01T00:00:00'), 'declared'
    )
    new = await capture_summary_context(
        monkeypatch, candidate(last_accessed='2026-02-02T09:09:09'), 'declared'
    )
    assert old == new
    assert 'engineer' in old
    assert 'last_accessed' not in old


async def test_all_policy_keeps_the_summary_prompt_of_upstream(monkeypatch):
    old = await capture_summary_context(
        monkeypatch, candidate(last_accessed='2026-01-01T00:00:00'), None
    )
    explicit = await capture_summary_context(
        monkeypatch, candidate(last_accessed='2026-01-01T00:00:00'), 'all'
    )
    new = await capture_summary_context(
        monkeypatch, candidate(last_accessed='2026-02-02T09:09:09'), None
    )
    assert old == explicit
    assert old != new


# ---------------------------------------------------------------------------
# Deterministic tie-breaks (query text only; no database)
# ---------------------------------------------------------------------------


def fake_driver(provider: GraphProvider) -> Mock:
    driver = Mock()
    driver.provider = provider
    driver.search_interface = None
    driver.graph_operations_interface = None
    driver.execute_query = AsyncMock(return_value=([], None, None))
    driver.build_fulltext_query = Mock(return_value='query')
    driver.fulltext_syntax = ''
    return driver


def queries_of(driver: Mock) -> list[str]:
    return [' '.join(call.args[0].split()) for call in driver.execute_query.await_args_list]


def assert_tied_scores_break_on_uuid(queries: list[str], alias: str) -> None:
    assert queries
    for query in queries:
        order = query.split('ORDER BY', 1)[1]
        assert order.lstrip().startswith(('score DESC, ', 'i.score DESC, ', 'edge.score DESC, ')), (
            order
        )
        assert f'{alias}.uuid ASC' in order.split('LIMIT')[0]


@pytest.mark.parametrize('provider', [GraphProvider.NEO4J, GraphProvider.FALKORDB])
async def test_node_searches_break_score_ties_on_uuid(provider):
    driver = fake_driver(provider)
    await search_utils.node_similarity_search(driver, [0.1, 0.2], SearchFilters(), [GROUP], 5)
    await search_utils.node_fulltext_search(driver, 'ana', SearchFilters(), [GROUP], 5)
    assert_tied_scores_break_on_uuid(queries_of(driver), 'n')


@pytest.mark.parametrize('provider', [GraphProvider.NEO4J, GraphProvider.FALKORDB])
async def test_edge_searches_break_score_ties_on_uuid(provider):
    driver = fake_driver(provider)
    await search_utils.edge_similarity_search(
        driver, [0.1, 0.2], None, None, SearchFilters(), [GROUP], 5
    )
    await search_utils.edge_fulltext_search(driver, 'ana', SearchFilters(), [GROUP], 5)
    assert_tied_scores_break_on_uuid(queries_of(driver), 'e')


async def test_get_by_names_and_attribute_lookup_have_a_uuid_order():
    driver = fake_driver(GraphProvider.NEO4J)
    await EntityNode.get_by_names(driver, ['Ana'], [GROUP])
    await EntityNode.get_by_attribute_values(driver, GROUP, {'email': 'a@b.c'}, ['Person'], 5)
    queries = queries_of(driver)
    assert len(queries) == 2
    for query in queries:
        assert 'ORDER BY n.uuid ASC' in query


@pytest.mark.parametrize('provider', [GraphProvider.NEO4J, GraphProvider.NEPTUNE])
@pytest.mark.parametrize('saga', [None, 'saga-1'])
async def test_retrieve_episodes_breaks_created_at_ties_on_uuid(provider, saga):
    driver = fake_driver(provider)
    await retrieve_episodes(driver, T1, 3, [GROUP], None, saga)
    (query,) = queries_of(driver)
    assert 'ORDER BY e.valid_at DESC, e.created_at DESC, e.uuid ASC' in query
