"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# Tests for the F12 seams of the serial add_episode: seeded uuids, the trace wiring, the
# prompt attribute policy, the refusals and the unchanged defaults. Database-free: every
# extraction, resolution and save step is a stub.

import contextlib
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

import graphiti_core.graphiti as graphiti_module
import graphiti_core.utils.maintenance.node_operations as node_ops
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import GraphitiRequestTooLargeError
from graphiti_core.extraction_routing import ExtractionRoute
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.ingestion import ConcurrentIngestionConfig
from graphiti_core.ingestion.change_set import ResolutionTrace
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.seeded_uuids import reseed_extraction, seeded_uuid
from tests.graphiti_test_helpers import make_bare_graphiti
from tests.ingestion import test_concurrent_ingestion_fork_guard as guard
from tests.llm_runtime_helpers import make_llm_runtime

GROUP_ID = 'f12_group'
NOW = datetime(2026, 9, 14)


class Person(BaseModel):
    role: str | None = None


def _node(name: str, **attributes: Any) -> EntityNode:
    return EntityNode(
        name=name, group_id=GROUP_ID, labels=['Entity'], created_at=NOW, attributes=attributes
    )


def _edge(source: EntityNode, target: EntityNode) -> EntityEdge:
    return EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        group_id=GROUP_ID,
        name='LIKES',
        fact=f'{source.name} likes {target.name}',
        episodes=[],
        created_at=NOW,
    )


def _episode() -> EpisodicNode:
    return EpisodicNode(
        name='ep',
        group_id=GROUP_ID,
        labels=[],
        source=EpisodeType.message,
        source_description='test',
        content='Alice likes Bob',
        created_at=NOW,
        valid_at=NOW,
        entity_edges=[],
    )


def _clients() -> GraphitiClients:
    return GraphitiClients.model_construct(
        driver=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        llm_runtime=make_llm_runtime(MagicMock()),
        max_coroutines=1,
    )


# ---------------------------------------------------------------------------
# Seeded uuids: literals computed with the fork's `uuid5(NAMESPACE_URL, ...)`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('kind', 'expected'),
    [
        ('node', 'c8058000-9de5-5c6d-a5c1-852d5cd959a5'),
        ('edge', '42a925d5-ff39-5619-8976-8fe4a12bf01f'),
        ('endpoint', '33c16bb7-9504-5af2-9ba5-dba51f2c5fc6'),
        ('episodic_edge', '89aaceb9-eda3-543a-9b0a-db3997694aba'),
    ],
)
def test_seeded_uuid_literals(kind: str, expected: str):
    assert seeded_uuid('seed-1', kind, 2) == expected


def test_reseed_preserve_keeps_uuid_and_uses_up_its_index():
    a, b = _node('A'), _node('B')
    kept = a.uuid
    mapping = reseed_extraction('seed-1', [a, b], preserve={kept})
    assert a.uuid == kept
    assert b.uuid == seeded_uuid('seed-1', 'node', 1)
    assert kept not in mapping


# ---------------------------------------------------------------------------
# add_episode harness
# ---------------------------------------------------------------------------


class _Stubs:
    def __init__(self, monkeypatch, *, separate: bool):
        self.separate = separate
        self.calls: dict[str, list[Any]] = {}
        self.a, self.b = _node('Alice'), _node('Bob')
        self.edge = _edge(self.a, self.b)
        self.endpoint = _node('Carol')
        self.sep_edge: EntityEdge | None = None
        self.index_map = {self.a.uuid: [0], self.b.uuid: [0]}
        self.extract_nodes_and_edges = AsyncMock(
            side_effect=lambda *a, **k: ([self.a, self.b], [self.edge], self.index_map)
        )
        self.extract_nodes = AsyncMock(
            side_effect=lambda *a, **k: ([self.a, self.b], self.index_map)
        )
        # Built at call time, from the nodes the route hands over, as the real function does.
        self.extract_edges = AsyncMock(side_effect=self._separate_edges)
        self.classify = AsyncMock(return_value=None)
        self.resolve_nodes = AsyncMock(
            side_effect=lambda clients, nodes, *a, **k: (list(nodes), {}, [])
        )
        self.resolve_edges = AsyncMock(
            side_effect=lambda clients, edges, *a, **k: (edges, [], list(edges))
        )
        self.attributes = AsyncMock(side_effect=lambda clients, nodes, *a, **k: nodes)
        for name in (
            'extract_nodes_and_edges',
            'extract_nodes',
            'extract_edges',
            'classify',
            'resolve_nodes',
            'resolve_edges',
            'attributes',
        ):
            target = {
                'classify': 'classify_entity_subtypes',
                'resolve_nodes': 'resolve_extracted_nodes',
                'resolve_edges': 'resolve_extracted_edges',
                'attributes': 'extract_attributes_from_nodes',
            }.get(name, name)
            monkeypatch.setattr(graphiti_module, target, getattr(self, name))

    async def _separate_edges(self, clients, episode, nodes, *args, **kwargs):
        self.sep_edge = _edge(nodes[0], self.endpoint)
        return [self.sep_edge], [self.endpoint]


class _ForceCombined:
    async def extract_single_episode(self, context):
        return ExtractionRoute.COMBINED


async def _add_episode(monkeypatch, *, separate: bool = False, **options: Any) -> SimpleNamespace:
    stubs = _Stubs(monkeypatch, separate=separate)
    graphiti = make_bare_graphiti()
    clients = _clients()
    graphiti.clients = clients
    # Without a hook the default route is the separate one.
    graphiti.single_episode_extraction_hook = None if separate else _ForceCombined()
    graphiti.driver = clients.driver
    graphiti.tracer = MagicMock()
    graphiti._resolve_request_scope = MagicMock(return_value=(GROUP_ID, clients.driver, clients))
    graphiti.retrieve_episodes = AsyncMock(return_value=options.pop('context', []))
    graphiti._merge_materialized_endpoint_nodes = AsyncMock()
    graphiti._process_episode_data = AsyncMock(side_effect=lambda ep, *a, **k: ([], ep))
    edge_types = None
    result = await graphiti.add_episode(
        name='episode',
        episode_body='Alice likes Bob',
        source_description='test',
        reference_time=NOW,
        group_id=GROUP_ID,
        edge_types=edge_types,
        **options,
    )
    return SimpleNamespace(stubs=stubs, graphiti=graphiti, result=result)


def _process_args(run: SimpleNamespace):
    call = run.graphiti._process_episode_data.await_args
    return call.args, call.kwargs


@pytest.mark.parametrize('separate', [False, True])
async def test_same_seed_gives_same_uuids_on_both_routes(monkeypatch, separate):
    runs = [await _add_episode(monkeypatch, separate=separate, uuid_seed='s') for _ in range(2)]
    seen = []
    for run in runs:
        args, kwargs = _process_args(run)
        nodes, edges, index_map = args[1], args[2], args[7]
        assert kwargs['uuid_seed'] == 's'
        seen.append(
            (
                [n.uuid for n in nodes],
                [e.uuid for e in edges],
                list(index_map),
                [(e.source_node_uuid, e.target_node_uuid) for e in edges],
            )
        )
        assert [n.uuid for n in nodes] == [seeded_uuid('s', 'node', i) for i in range(2)]
        assert list(index_map) == [n.uuid for n in nodes]
        assert edges[0].uuid == seeded_uuid('s', 'edge', 0)
        assert edges[0].source_node_uuid == nodes[0].uuid
    assert seen[0] == seen[1]
    if separate:
        # Endpoints materialized by extract_edges are seeded with kind 'endpoint'.
        for run in runs:
            endpoint = run.stubs.endpoint
            assert endpoint.uuid == seeded_uuid('s', 'endpoint', 0)
            assert run.stubs.sep_edge.target_node_uuid == endpoint.uuid


async def test_without_seed_uuids_are_random(monkeypatch):
    run = await _add_episode(monkeypatch)
    args, kwargs = _process_args(run)
    assert 'uuid_seed' not in kwargs
    assert args[1][0].uuid != seeded_uuid('s', 'node', 0)


async def test_episodic_edges_are_seeded_in_process_episode_data(monkeypatch):
    graphiti = make_bare_graphiti()
    graphiti.store_raw_episode_content = True
    clients = _clients()
    bulk = AsyncMock()
    monkeypatch.setattr(graphiti_module, 'add_nodes_and_edges_bulk', bulk)
    graphiti._update_communities = AsyncMock()
    nodes = [_node('A'), _node('B')]
    episode = _episode()
    # The part after the bulk call needs a driver; the bulk call is what matters here.
    with contextlib.suppress(Exception):
        await graphiti._process_episode_data(
            episode, nodes, [], NOW, GROUP_ID, clients=clients, uuid_seed='s'
        )
    assert bulk.await_args is not None
    episodic = bulk.await_args.args[2]
    assert [e.uuid for e in episodic] == [seeded_uuid('s', 'episodic_edge', i) for i in range(2)]


# ---------------------------------------------------------------------------
# Trace wiring and new_episode_uuid
# ---------------------------------------------------------------------------


async def test_resolution_trace_is_passed_and_context_recorded(monkeypatch):
    trace = ResolutionTrace()
    context = [_episode()]
    run = await _add_episode(monkeypatch, resolution_trace=trace, context=context)
    assert run.stubs.resolve_nodes.await_args.kwargs['trace'] is trace
    assert run.stubs.resolve_edges.await_args.kwargs.get('trace') is trace
    assert trace.context_episode_uuids == [context[0].uuid]


async def test_new_episode_uuid_is_used(monkeypatch):
    run = await _add_episode(monkeypatch, new_episode_uuid='fixed-uuid')
    assert _process_args(run)[0][0].uuid == 'fixed-uuid'


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

_SIX = {
    'new_episode_uuid': 'x',
    'publish_fence': MagicMock(),
    'resolution_trace': ResolutionTrace(),
    'uuid_seed': 's',
    'uuid_seed_preserve': ['u'],
    'prompt_attributes': 'declared',
}


@pytest.mark.parametrize('name', list(_SIX))
async def test_each_parameter_is_refused_with_concurrent_ingestion(name):
    graphiti = guard.make_graphiti(ConcurrentIngestionConfig(window=4))
    options = {name: _SIX[name]}
    if name == 'uuid_seed_preserve':
        options['uuid_seed'] = 's'

    with pytest.raises(ValueError, match=f'does not support .*{name}') as caught:
        await guard.add_episode(graphiti, **options)

    assert 'add_episode with concurrent ingestion' in str(caught.value)
    guard.assert_untouched(graphiti)
    graphiti._concurrent_ingestor.add_episode.assert_not_awaited()


async def test_concurrent_refusal_names_every_parameter():
    graphiti = guard.make_graphiti(ConcurrentIngestionConfig(window=4))
    with pytest.raises(ValueError) as caught:
        await guard.add_episode(graphiti, uuid_seed='s', new_episode_uuid='x')
    assert 'uuid_seed' in str(caught.value)
    assert 'new_episode_uuid' in str(caught.value)


async def test_unset_parameters_route_to_the_concurrent_ingestor():
    graphiti = guard.make_graphiti(ConcurrentIngestionConfig(window=4))
    await guard.add_episode(graphiti)
    graphiti._concurrent_ingestor.add_episode.assert_awaited_once()


@pytest.mark.parametrize(
    'options',
    [
        {'uuid': 'a', 'new_episode_uuid': 'b'},
        {'publish_fence': MagicMock(), 'saga': 'saga'},
        {'prompt_attributes': 'bogus'},
        {'uuid_seed_preserve': ['u']},
    ],
)
async def test_invalid_combinations_raise_before_any_call(monkeypatch, options):
    stubs = _Stubs(monkeypatch, separate=False)
    graphiti = make_bare_graphiti()
    graphiti.clients = _clients()
    graphiti.retrieve_episodes = AsyncMock()
    graphiti._resolve_request_scope = MagicMock()
    with pytest.raises(ValueError):
        await graphiti.add_episode(
            name='e',
            episode_body='b',
            source_description='t',
            reference_time=NOW,
            group_id=GROUP_ID,
            **options,
        )
    graphiti.retrieve_episodes.assert_not_awaited()
    graphiti._resolve_request_scope.assert_not_called()
    stubs.extract_nodes.assert_not_awaited()


# ---------------------------------------------------------------------------
# Defaults: the same calls as upstream when the new options are unset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('separate', [False, True])
async def test_defaults_make_the_calls_of_head_4500eb0(monkeypatch, separate):
    """Exact keyword sets of the calls at head 4500eb0, so any new keyword shows up."""
    run = await _add_episode(monkeypatch, separate=separate)
    stubs = run.stubs
    assert set(stubs.resolve_nodes.await_args.kwargs) == {'identity_properties'}
    assert set(stubs.resolve_edges.await_args.kwargs) == {'custom_extraction_instructions'}
    assert set(stubs.attributes.await_args.kwargs) == {'edges'}
    assert set(_process_args(run)[1]) == {'clients'}
    if separate:
        merge = run.graphiti._merge_materialized_endpoint_nodes.await_args
        assert set(merge.kwargs) == {'identity_properties', 'clients', 'trace'}


async def test_defaults_call_the_bulk_write_without_fence_keywords(monkeypatch):
    graphiti = make_bare_graphiti()
    graphiti.store_raw_episode_content = True
    bulk = AsyncMock()
    monkeypatch.setattr(graphiti_module, 'add_nodes_and_edges_bulk', bulk)
    with contextlib.suppress(Exception):  # the part after the bulk call needs a driver
        await graphiti._process_episode_data(
            _episode(), [_node('A')], [], NOW, GROUP_ID, clients=_clients()
        )
    assert bulk.await_args is not None
    assert len(bulk.await_args.args) == 6
    assert bulk.await_args.kwargs == {}


async def test_fence_reaches_the_bulk_write_with_the_episode_and_context_uuids(monkeypatch):
    graphiti = make_bare_graphiti()
    graphiti.store_raw_episode_content = True
    bulk = AsyncMock()
    monkeypatch.setattr(graphiti_module, 'add_nodes_and_edges_bulk', bulk)
    fence = MagicMock()
    episode = _episode()
    with contextlib.suppress(Exception):
        await graphiti._process_episode_data(
            episode,
            [_node('A')],
            [],
            NOW,
            GROUP_ID,
            clients=_clients(),
            publish_fence=fence,
            previous_episode_uuids=['p1'],
        )
    assert bulk.await_args is not None
    assert bulk.await_args.kwargs == {
        'publish_fence': fence,
        'fence_episode_uuid': episode.uuid,
        'previous_episode_uuids': ['p1'],
    }


async def test_separate_route_gives_the_endpoint_merge_the_trace_and_the_policy(monkeypatch):
    trace = ResolutionTrace()
    run = await _add_episode(
        monkeypatch, separate=True, resolution_trace=trace, prompt_attributes='declared'
    )
    merge = run.graphiti._merge_materialized_endpoint_nodes.await_args
    assert merge.kwargs['trace'] is trace
    assert merge.kwargs['prompt_attributes'] == 'declared'
    edges_call = run.stubs.extract_edges
    edges_call.assert_awaited_once()


async def test_prompt_attributes_declared_reaches_every_step(monkeypatch):
    run = await _add_episode(monkeypatch, prompt_attributes='declared')
    assert run.stubs.resolve_nodes.await_args.kwargs['prompt_attributes'] == 'declared'
    assert run.stubs.attributes.await_args.kwargs['prompt_attributes'] == 'declared'


# ---------------------------------------------------------------------------
# prompt_attributes='declared' in the model-facing helpers
# ---------------------------------------------------------------------------


async def test_declared_policy_survives_the_split_retry(monkeypatch):
    nodes = [_node('A'), _node('B'), _node('C')]
    state = node_ops.DedupResolutionState(
        resolved_nodes=[None] * 3, uuid_map={}, unresolved_indices=[0, 1, 2], duplicate_pairs=[]
    )
    calls: list[str] = []

    async def request(*args, **kwargs):
        calls.append(kwargs.get('prompt_attributes', 'all'))
        if len(calls) == 1:
            raise GraphitiRequestTooLargeError('too large')
        return []

    monkeypatch.setattr(node_ops, '_request_dedupe_resolutions', request)
    monkeypatch.setattr(node_ops, '_apply_dedupe_resolutions', AsyncMock())
    await node_ops._resolve_unresolved_indices(
        nodes,
        [[], [], []],
        state,
        None,
        None,
        None,
        None,
        None,
        clients=_clients(),
        prompt_attributes='declared',
    )
    assert len(calls) == 3
    assert calls == ['declared'] * 3


async def test_endpoint_merge_uses_declared_policy():
    graphiti = make_bare_graphiti()
    graphiti.identity_gate_hook = None
    graphiti.node_pre_resolution_hook = None
    seen: dict[str, Any] = {}

    async def fake(clients, unresolved, *a, **k):
        seen.update(k)
        return list(unresolved), {}, []

    original = graphiti_module.resolve_extracted_nodes
    graphiti_module.resolve_extracted_nodes = fake  # type: ignore[assignment]
    try:
        await graphiti._merge_materialized_endpoint_nodes(
            [_node('Zed')],
            _episode(),
            [],
            None,
            [],
            {},
            clients=_clients(),
            prompt_attributes='declared',
        )
    finally:
        graphiti_module.resolve_extracted_nodes = original  # type: ignore[assignment]
    assert seen['prompt_attributes'] == 'declared'


@pytest.mark.parametrize(('policy', 'shown'), [('all', True), ('declared', False)])
async def test_undeclared_attribute_hidden_from_prompt_but_stored(monkeypatch, policy, shown):
    node = _node('Alice', role='boss', secret='undeclared-value')
    captured: dict[str, Any] = {}

    async def fake(clients, prompt_name, context, **kwargs):
        captured['context'] = context
        return {'role': 'chief'}

    monkeypatch.setattr(node_ops, 'generate_prompt_response', fake)
    merged = await node_ops._extract_entity_attributes(
        node, _episode(), [], Person, clients=_clients(), prompt_attributes=policy
    )
    assert ('undeclared-value' in str(captured['context'])) is shown
    assert merged['secret'] == 'undeclared-value'
    assert merged['role'] == 'chief'
