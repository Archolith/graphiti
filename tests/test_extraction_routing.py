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

# Tests for the single-episode extraction hook and the combined route of the serial
# add_episode. They are database-free: every extraction and resolution step is a stub.
#
# Covers:
# - no hook: exactly upstream (extract_nodes, then extract_edges), with and without edge types
# - the default route when a hook returns None, route forcing, full results, invalid returns
# - subtype classification on both built-in routes and not on a hook result
# - edges that are already extracted skip extract_edges (`[]` too) and reach the F6 hooks
# - endpoints resolved to stored nodes, request scope, errors and cancellation

import ast
import asyncio
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from pydantic import BaseModel

import graphiti_core.graphiti as graphiti_module
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder import EmbedderClient
from graphiti_core.extraction_routing import (
    ExtractionRoute,
    SingleEpisodeExtractionContext,
    SingleEpisodeExtractionHook,
    SingleEpisodeExtractionResult,
    default_extraction_route,
)
from graphiti_core.graphiti import Graphiti
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from tests.graphiti_test_helpers import make_bare_graphiti
from tests.llm_runtime_helpers import make_llm_runtime

GROUP_ID = 'routing_test_group'
NOW = datetime(2026, 9, 14)


class _FakeEdgeType(BaseModel):
    strength: int


def _make_episode(name: str = 'test_episode') -> EpisodicNode:
    return EpisodicNode(
        name=name,
        group_id=GROUP_ID,
        labels=[],
        source=EpisodeType.message,
        source_description='test',
        content='Alice likes Bob',
        created_at=NOW,
        valid_at=NOW,
        entity_edges=[],
    )


def _make_node(name: str) -> EntityNode:
    return EntityNode(name=name, group_id=GROUP_ID, labels=['Entity'], created_at=NOW, summary='')


def _make_edge(source: EntityNode, target: EntityNode, fact: str) -> EntityEdge:
    return EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        group_id=GROUP_ID,
        name='LIKES',
        fact=fact,
        episodes=[],
        created_at=NOW,
    )


def _make_clients() -> GraphitiClients:
    return GraphitiClients.model_construct(
        driver=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        llm_runtime=make_llm_runtime(MagicMock()),
        max_coroutines=1,
    )


def _make_graphiti(hook=None) -> Graphiti:
    """A Graphiti without constructor side effects (no database, no network)."""
    graphiti = make_bare_graphiti()
    graphiti.clients = _make_clients()
    graphiti.single_episode_extraction_hook = hook
    return graphiti


class _Stubs:
    """The extraction functions of `graphiti_module`, replaced and counted."""

    def __init__(self, monkeypatch):
        self.node_a = _make_node('Alice')
        self.node_b = _make_node('Bob')
        self.edge = _make_edge(self.node_a, self.node_b, 'Alice likes Bob')
        self.index_map = {self.node_a.uuid: [0], self.node_b.uuid: [0]}
        self.combined_edges = [self.edge]
        self.extract_nodes_and_edges = AsyncMock(side_effect=self._combined)
        self.extract_nodes = AsyncMock(side_effect=self._separate)
        self.classify = AsyncMock(return_value=None)
        monkeypatch.setattr(
            graphiti_module, 'extract_nodes_and_edges', self.extract_nodes_and_edges
        )
        monkeypatch.setattr(graphiti_module, 'extract_nodes', self.extract_nodes)
        monkeypatch.setattr(graphiti_module, 'classify_entity_subtypes', self.classify)

    async def _combined(self, *_args, **_kwargs):
        return [self.node_a, self.node_b], self.combined_edges, self.index_map

    async def _separate(self, *_args, **_kwargs):
        return [self.node_a, self.node_b], self.index_map


async def _route(graphiti: Graphiti, *, edge_types=None, edge_type_map=None, clients=None):
    return await graphiti._extract_single_episode(
        _make_episode(),
        [],
        None,
        None,
        edge_type_map if edge_type_map is not None else {('Entity', 'Entity'): []},
        edge_types,
        None,
        clients if clients is not None else graphiti.clients,
    )


def test_default_route_combined_without_edge_types():
    assert default_extraction_route(None) is ExtractionRoute.COMBINED
    assert default_extraction_route({}) is ExtractionRoute.COMBINED


def test_default_route_separate_with_custom_edge_types():
    assert default_extraction_route({'WEAK': _FakeEdgeType}) is ExtractionRoute.SEPARATE


# ---------------------------------------------------------------------------
# _extract_single_episode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('edge_types', [None, {}, {'WEAK': _FakeEdgeType}])
async def test_no_hook_is_upstream_separate_route(monkeypatch, edge_types):
    stubs = _Stubs(monkeypatch)
    graphiti = _make_graphiti()

    nodes, edges, index_map, route = await _route(graphiti, edge_types=edge_types)

    assert route is ExtractionRoute.SEPARATE
    assert edges is None
    assert nodes == [stubs.node_a, stubs.node_b]
    assert index_map == stubs.index_map
    stubs.extract_nodes.assert_awaited_once()
    stubs.extract_nodes_and_edges.assert_not_awaited()


async def test_hook_returning_none_uses_combined_without_edge_types(monkeypatch):
    stubs = _Stubs(monkeypatch)

    class Pass:
        async def extract_single_episode(self, context):
            return None

    nodes, edges, index_map, route = await _route(_make_graphiti(hook=Pass()))

    assert route is ExtractionRoute.COMBINED
    assert edges == [stubs.edge]
    assert index_map == stubs.index_map
    stubs.extract_nodes_and_edges.assert_awaited_once()
    stubs.extract_nodes.assert_not_awaited()
    assert stubs.extract_nodes_and_edges.await_args.kwargs['edge_type_map'] == {
        ('Entity', 'Entity'): []
    }


async def test_hook_returning_none_uses_separate_with_edge_types(monkeypatch):
    stubs = _Stubs(monkeypatch)

    class Pass:
        async def extract_single_episode(self, context):
            return None

    _, edges, _, route = await _route(
        _make_graphiti(hook=Pass()), edge_types={'WEAK': _FakeEdgeType}
    )

    assert route is ExtractionRoute.SEPARATE
    assert edges is None
    stubs.extract_nodes.assert_awaited_once()
    stubs.extract_nodes_and_edges.assert_not_awaited()


async def test_hook_can_force_separate_route(monkeypatch):
    stubs = _Stubs(monkeypatch)

    class ForceSeparate:
        async def extract_single_episode(self, context):
            return ExtractionRoute.SEPARATE

    _, edges, _, route = await _route(_make_graphiti(hook=ForceSeparate()))

    assert route is ExtractionRoute.SEPARATE
    assert edges is None
    stubs.extract_nodes.assert_awaited_once()
    stubs.extract_nodes_and_edges.assert_not_awaited()


async def test_hook_can_force_combined_route_despite_custom_edge_types(monkeypatch):
    stubs = _Stubs(monkeypatch)

    class ForceCombined:
        async def extract_single_episode(self, context):
            return ExtractionRoute.COMBINED

    _, edges, _, route = await _route(
        _make_graphiti(hook=ForceCombined()), edge_types={'WEAK': _FakeEdgeType}
    )

    assert route is ExtractionRoute.COMBINED
    assert edges is not None
    stubs.extract_nodes_and_edges.assert_awaited_once()
    stubs.extract_nodes.assert_not_awaited()


async def test_hook_result_makes_no_extraction_call(monkeypatch):
    stubs = _Stubs(monkeypatch)
    node_a, node_b = _make_node('Carol'), _make_node('Dave')
    edge = _make_edge(node_a, node_b, 'Carol likes Dave')
    hook_result = SingleEpisodeExtractionResult(
        nodes=[node_a, node_b],
        edges=[edge],
        node_episode_index_map={node_a.uuid: [0], node_b.uuid: [0]},
    )

    class Provider:
        async def extract_single_episode(self, context):
            return hook_result

    nodes, edges, index_map, route = await _route(_make_graphiti(hook=Provider()))

    assert route is None
    assert nodes == hook_result.nodes
    assert edges == [edge]
    assert index_map == hook_result.node_episode_index_map
    stubs.extract_nodes.assert_not_awaited()
    stubs.extract_nodes_and_edges.assert_not_awaited()


async def test_hook_result_with_no_edges_stays_an_empty_list(monkeypatch):
    _Stubs(monkeypatch)
    node = _make_node('Carol')

    class Provider:
        async def extract_single_episode(self, context):
            return SingleEpisodeExtractionResult(
                nodes=[node], edges=[], node_episode_index_map={node.uuid: [0]}
            )

    _, edges, _, route = await _route(_make_graphiti(hook=Provider()))

    assert route is None
    assert edges == []  # `[]` is "already extracted", never None


async def test_subtype_classification_runs_once_on_each_builtin_route(monkeypatch):
    stubs = _Stubs(monkeypatch)
    clients = _make_clients()
    entity_types = {'Thing': _FakeEdgeType}

    class Force:
        def __init__(self, route):
            self.route = route

        async def extract_single_episode(self, context):
            return self.route

    for hook, route in (
        (None, ExtractionRoute.SEPARATE),
        (Force(ExtractionRoute.SEPARATE), ExtractionRoute.SEPARATE),
        (Force(ExtractionRoute.COMBINED), ExtractionRoute.COMBINED),
    ):
        stubs.classify.reset_mock()
        episode = _make_episode()
        nodes, _, index_map, used = await _make_graphiti(hook)._extract_single_episode(
            episode, [], entity_types, ['Excluded'], {}, None, 'be brief', clients
        )

        assert used is route
        stubs.classify.assert_awaited_once()
        assert stubs.classify.await_args.args == (
            clients,
            nodes,
            [episode],
            index_map,
            entity_types,
            'be brief',
        )
        assert stubs.classify.await_args.kwargs == {'excluded_entity_types': ['Excluded']}


async def test_subtype_classification_does_not_run_on_a_hook_result(monkeypatch):
    stubs = _Stubs(monkeypatch)
    node = _make_node('Carol')

    class Provider:
        async def extract_single_episode(self, context):
            return SingleEpisodeExtractionResult(
                nodes=[node], edges=[], node_episode_index_map={node.uuid: [0]}
            )

    await _route(_make_graphiti(hook=Provider()))

    stubs.classify.assert_not_awaited()


async def test_hook_receives_request_local_context(monkeypatch):
    _Stubs(monkeypatch)
    captured: list[SingleEpisodeExtractionContext] = []
    edge_type_map = {('Entity', 'Entity'): []}
    request_clients = _make_clients()

    class Recorder:
        async def extract_single_episode(self, context):
            captured.append(context)
            return None

    graphiti = _make_graphiti(hook=Recorder())
    await _route(
        graphiti,
        edge_types={'WEAK': _FakeEdgeType},
        edge_type_map=edge_type_map,
        clients=request_clients,
    )

    assert len(captured) == 1
    context = captured[0]
    assert context.clients is request_clients
    assert context.clients is not graphiti.clients
    assert context.episode.group_id == GROUP_ID
    assert context.previous_episodes == []
    assert context.entity_types is None
    assert context.excluded_entity_types is None
    assert context.edge_type_map is edge_type_map
    assert context.edge_types == {'WEAK': _FakeEdgeType}
    assert context.custom_extraction_instructions is None


async def test_hook_invalid_return_raises_type_error_before_any_extraction(monkeypatch):
    stubs = _Stubs(monkeypatch)

    class BadHook:
        async def extract_single_episode(self, context):
            return 'combined'

    with pytest.raises(TypeError, match='single_episode_extraction_hook'):
        await _route(_make_graphiti(hook=BadHook()))

    stubs.extract_nodes.assert_not_awaited()
    stubs.extract_nodes_and_edges.assert_not_awaited()
    stubs.classify.assert_not_awaited()


async def test_hook_exception_propagates_and_state_is_clean(monkeypatch):
    stubs = _Stubs(monkeypatch)

    class ExplodingHook:
        async def extract_single_episode(self, context):
            raise RuntimeError('hook exploded')

    graphiti = _make_graphiti(hook=ExplodingHook())
    with pytest.raises(RuntimeError, match='hook exploded'):
        await _route(graphiti)

    # After the failure, the same instance routes normally (nothing to reset).
    graphiti.single_episode_extraction_hook = None
    _, _, _, route = await _route(graphiti)
    assert route is ExtractionRoute.SEPARATE
    stubs.extract_nodes.assert_awaited_once()


async def test_cancellation_propagates_and_instance_remains_usable(monkeypatch):
    _Stubs(monkeypatch)

    class CancellingHook:
        async def extract_single_episode(self, context):
            raise asyncio.CancelledError()

    graphiti = _make_graphiti(hook=CancellingHook())
    with pytest.raises(asyncio.CancelledError):
        await _route(graphiti)

    graphiti.single_episode_extraction_hook = None
    _, _, _, route = await _route(graphiti)
    assert route is ExtractionRoute.SEPARATE


async def test_concurrent_routing_calls_do_not_leak_state(monkeypatch):
    _Stubs(monkeypatch)
    node_a, node_b = _make_node('Carol'), _make_node('Dave')

    class ScopedHook:
        def __init__(self, result):
            self.result = result
            self.saw_episode = None

        async def extract_single_episode(self, context):
            self.saw_episode = context.episode.name
            await asyncio.sleep(0)
            return self.result

    hook_a = ScopedHook(
        SingleEpisodeExtractionResult(nodes=[node_a], edges=[], node_episode_index_map={})
    )
    hook_b = ScopedHook(
        SingleEpisodeExtractionResult(nodes=[node_b], edges=[], node_episode_index_map={})
    )

    first, second = await asyncio.gather(
        _route(_make_graphiti(hook=hook_a)),
        _route(_make_graphiti(hook=hook_b), edge_types={'WEAK': _FakeEdgeType}),
    )

    assert hook_a.saw_episode == hook_b.saw_episode == 'test_episode'
    assert first[0] == [node_a] and second[0] == [node_b]
    assert first[3] is None and second[3] is None


def test_hook_protocol_is_runtime_checkable():
    class Hook:
        async def extract_single_episode(self, context):
            return None

    assert isinstance(Hook(), SingleEpisodeExtractionHook)
    assert not isinstance(object(), SingleEpisodeExtractionHook)


def test_hook_defaults_to_none_and_is_stored_by_the_constructor():
    assert Graphiti.__new__(Graphiti).single_episode_extraction_hook is None
    hook = Mock()
    graphiti = Graphiti(
        graph_driver=Mock(spec=GraphDriver),
        embedder=Mock(spec=EmbedderClient),
        cross_encoder=Mock(spec=CrossEncoderClient),
        llm_runtime=make_llm_runtime(MagicMock()),
        single_episode_extraction_hook=hook,
    )
    assert graphiti.single_episode_extraction_hook is hook


# ---------------------------------------------------------------------------
# _extract_and_resolve_edges with edges that are already extracted
# ---------------------------------------------------------------------------


def _patch_edge_resolution(monkeypatch, extract_edges):
    resolve = AsyncMock(side_effect=lambda clients, edges, *a, **k: (edges, [], list(edges)))
    monkeypatch.setattr(graphiti_module, 'extract_edges', extract_edges)
    monkeypatch.setattr(graphiti_module, 'resolve_extracted_edges', resolve)
    return resolve


@pytest.mark.parametrize('precomputed', ['edges', 'empty'])
async def test_precomputed_edges_skip_extract_edges(monkeypatch, precomputed):
    node_a, node_b = _make_node('Alice'), _make_node('Bob')
    edge = _make_edge(node_a, node_b, 'Alice likes Bob')
    edges = [edge] if precomputed == 'edges' else []
    extract_edges = AsyncMock()
    resolve = _patch_edge_resolution(monkeypatch, extract_edges)

    graphiti = _make_graphiti()
    resolved, invalidated, new_edges = await graphiti._extract_and_resolve_edges(
        _make_episode(),
        [node_a, node_b],
        [],
        {('Entity', 'Entity'): []},
        GROUP_ID,
        None,
        [node_a, node_b],
        {},
        clients=graphiti.clients,
        precomputed_edges=edges,
    )

    extract_edges.assert_not_awaited()
    resolve.assert_awaited_once()
    assert resolved == edges
    assert invalidated == []
    assert new_edges == edges


async def test_without_precomputed_edges_extract_edges_runs(monkeypatch):
    node_a, node_b = _make_node('Alice'), _make_node('Bob')
    edge = _make_edge(node_a, node_b, 'Alice likes Bob')
    extract_edges = AsyncMock(return_value=([edge], []))
    _patch_edge_resolution(monkeypatch, extract_edges)

    graphiti = _make_graphiti()
    resolved, _, new_edges = await graphiti._extract_and_resolve_edges(
        _make_episode(),
        [node_a, node_b],
        [],
        {('Entity', 'Entity'): []},
        GROUP_ID,
        None,
        [node_a, node_b],
        {},
        clients=graphiti.clients,
    )

    extract_edges.assert_awaited_once()
    assert extract_edges.await_args.args[2] == [node_a, node_b]
    assert resolved == [edge]
    assert new_edges == [edge]


# ---------------------------------------------------------------------------
# Public add_episode wiring
# ---------------------------------------------------------------------------


class _Run(SimpleNamespace):
    """What `_add_episode` observed."""


async def _add_episode(
    monkeypatch,
    hook=None,
    *,
    edge_types=None,
    combined_edges=None,
    stored_source: EntityNode | None = None,
    node_hooks: bool = False,
) -> _Run:
    """Run the public add_episode with every extraction and resolution step stubbed."""
    stubs = _Stubs(monkeypatch)
    if combined_edges is not None:
        stubs.combined_edges = combined_edges
    extract_edges = AsyncMock(return_value=([stubs.edge], []))

    async def resolve_nodes(clients, extracted_nodes, ep, previous, entity_types, **kwargs):
        resolved = [stubs.node_a, stubs.node_b]
        uuid_map: dict[str, str] = {}
        if stored_source is not None:
            resolved = [stored_source, stubs.node_b]
            uuid_map = {stubs.node_a.uuid: stored_source.uuid}
        return resolved, uuid_map, []

    resolve_nodes_mock = AsyncMock(side_effect=resolve_nodes)
    resolve_edges = AsyncMock(side_effect=lambda clients, edges, *a, **k: (edges, [], list(edges)))
    attributes = AsyncMock(side_effect=lambda clients, nodes, *a, **k: nodes)
    monkeypatch.setattr(graphiti_module, 'extract_edges', extract_edges)
    monkeypatch.setattr(graphiti_module, 'resolve_extracted_nodes', resolve_nodes_mock)
    monkeypatch.setattr(graphiti_module, 'resolve_extracted_edges', resolve_edges)
    monkeypatch.setattr(graphiti_module, 'extract_attributes_from_nodes', attributes)

    graphiti = _make_graphiti(hook)
    clients = graphiti.clients
    graphiti.driver = clients.driver
    graphiti.tracer = MagicMock()
    span = graphiti.tracer.start_span.return_value.__enter__.return_value
    graphiti._resolve_request_scope = MagicMock(return_value=(GROUP_ID, clients.driver, clients))
    graphiti.retrieve_episodes = AsyncMock(return_value=[])

    async def process(episode, nodes, entity_edges, *_args, **_kwargs):
        return [], episode

    graphiti._process_episode_data = AsyncMock(side_effect=process)
    if node_hooks:
        graphiti.identity_gate_hook = Mock()
        graphiti.node_pre_resolution_hook = Mock()

    result = await graphiti.add_episode(
        name='episode',
        episode_body='Alice likes Bob',
        source_description='test',
        reference_time=NOW,
        group_id=GROUP_ID,
        edge_types=edge_types,
    )
    return _Run(
        stubs=stubs,
        extract_edges=extract_edges,
        resolve_nodes=resolve_nodes_mock,
        resolve_edges=resolve_edges,
        process=graphiti._process_episode_data,
        span=span,
        result=result,
        clients=clients,
    )


def _route_attribute(run: _Run) -> str:
    return run.span.add_attributes.call_args[0][0]['extraction.route']


@pytest.mark.parametrize('edge_types', [None, {'WEAK': _FakeEdgeType}])
async def test_add_episode_without_hook_runs_extract_nodes_then_extract_edges(
    monkeypatch, edge_types
):
    run = await _add_episode(monkeypatch, edge_types=edge_types)

    run.stubs.extract_nodes.assert_awaited_once()
    run.extract_edges.assert_awaited_once()
    run.stubs.extract_nodes_and_edges.assert_not_awaited()
    assert run.extract_edges.await_args.args[0] is run.clients
    assert run.stubs.extract_nodes.await_args.args[0] is run.clients
    assert _route_attribute(run) == 'separate'
    assert run.result.edges == [run.stubs.edge]


async def test_add_episode_combined_route_skips_extract_edges(monkeypatch):
    class Combined:
        async def extract_single_episode(self, context):
            return ExtractionRoute.COMBINED

    run = await _add_episode(monkeypatch, Combined())

    run.stubs.extract_nodes_and_edges.assert_awaited_once()
    run.stubs.extract_nodes.assert_not_awaited()
    run.extract_edges.assert_not_awaited()
    run.stubs.classify.assert_awaited_once()
    assert run.resolve_edges.await_args.args[1] == [run.stubs.edge]
    assert run.result.edges == [run.stubs.edge]
    assert _route_attribute(run) == 'combined'


async def test_add_episode_combined_route_with_no_edges_does_not_call_extract_edges(monkeypatch):
    class Combined:
        async def extract_single_episode(self, context):
            return ExtractionRoute.COMBINED

    run = await _add_episode(monkeypatch, Combined(), combined_edges=[])

    run.extract_edges.assert_not_awaited()
    run.resolve_edges.assert_awaited_once()
    assert run.resolve_edges.await_args.args[1] == []
    assert run.result.edges == []


async def test_add_episode_hook_result_is_recorded_as_hook_route(monkeypatch):
    node = _make_node('Carol')

    class Provider:
        async def extract_single_episode(self, context):
            return SingleEpisodeExtractionResult(
                nodes=[node], edges=[], node_episode_index_map={node.uuid: [0]}
            )

    run = await _add_episode(monkeypatch, Provider())

    run.stubs.extract_nodes.assert_not_awaited()
    run.stubs.extract_nodes_and_edges.assert_not_awaited()
    run.extract_edges.assert_not_awaited()
    run.stubs.classify.assert_not_awaited()
    assert run.resolve_nodes.await_args.args[1] == [node]
    assert _route_attribute(run) == 'hook'


async def test_add_episode_hook_error_saves_nothing(monkeypatch):
    class Exploding:
        async def extract_single_episode(self, context):
            raise RuntimeError('hook exploded')

    with pytest.raises(RuntimeError, match='hook exploded'):
        await _add_episode(monkeypatch, Exploding())


async def test_add_episode_node_hooks_receive_the_combined_edges(monkeypatch):
    class Combined:
        async def extract_single_episode(self, context):
            return ExtractionRoute.COMBINED

    run = await _add_episode(monkeypatch, Combined(), node_hooks=True)

    kwargs = run.resolve_nodes.await_args.kwargs
    # The very list the combined extractor made, not a copy.
    assert kwargs['identity_gate_edges'] is run.stubs.combined_edges
    assert kwargs['node_pre_resolution_edges'] is run.stubs.combined_edges
    assert kwargs['identity_gate_hook'] is not None
    assert kwargs['node_pre_resolution_hook'] is not None


async def test_add_episode_node_hooks_receive_empty_edge_evidence_as_a_list(monkeypatch):
    class Combined:
        async def extract_single_episode(self, context):
            return ExtractionRoute.COMBINED

    run = await _add_episode(monkeypatch, Combined(), combined_edges=[], node_hooks=True)

    assert run.resolve_nodes.await_args.kwargs['identity_gate_edges'] == []
    assert run.resolve_nodes.await_args.kwargs['node_pre_resolution_edges'] == []


@pytest.mark.parametrize('hook_kind', ['none', 'separate'])
async def test_add_episode_node_hooks_get_no_edges_on_the_separate_route(monkeypatch, hook_kind):
    class Separate:
        async def extract_single_episode(self, context):
            return ExtractionRoute.SEPARATE

    run = await _add_episode(
        monkeypatch, Separate() if hook_kind == 'separate' else None, node_hooks=True
    )

    kwargs = run.resolve_nodes.await_args.kwargs
    assert 'identity_gate_edges' not in kwargs
    assert 'node_pre_resolution_edges' not in kwargs
    assert kwargs['identity_gate_hook'] is not None
    assert kwargs['node_pre_resolution_hook'] is not None


async def test_add_episode_without_node_hooks_passes_only_identity_properties(monkeypatch):
    class Combined:
        async def extract_single_episode(self, context):
            return ExtractionRoute.COMBINED

    run = await _add_episode(monkeypatch, Combined())

    assert run.resolve_nodes.await_args.kwargs == {'identity_properties': None}


async def test_combined_edge_endpoint_resolved_to_stored_node_is_saved_with_its_uuid(monkeypatch):
    stored = EntityNode(name='Alice Smith', group_id=GROUP_ID, labels=['Entity'])

    class Combined:
        async def extract_single_episode(self, context):
            return ExtractionRoute.COMBINED

    run = await _add_episode(monkeypatch, Combined(), stored_source=stored)

    saved_edges = run.process.await_args.args[2]
    assert len(saved_edges) == 1
    assert saved_edges[0].source_node_uuid == stored.uuid
    assert saved_edges[0].target_node_uuid == run.stubs.node_b.uuid
    # The uuid map reached resolution through the edges, not through a second extraction.
    assert run.resolve_edges.await_args.args[1][0].source_node_uuid == stored.uuid
    run.extract_edges.assert_not_awaited()


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------


def test_routing_mechanism_imports_no_menhir_modules():
    """Structural check: routing code must not import any menhir package/module."""
    repo_root = Path(__file__).resolve().parents[1]
    targets = [
        repo_root / 'graphiti_core' / 'extraction_routing.py',
        repo_root / 'graphiti_core' / 'graphiti.py',
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                module_names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                module_names = [node.module] if node.module else []
            else:
                continue
            for module_name in module_names:
                assert module_name.split('.')[0].lower() != 'menhir', (
                    f'{path.name} imports Menhir module: {module_name}'
                )
