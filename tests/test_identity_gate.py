"""Focused no-DB tests for the fork-native identity-gate hook (Phase D2).

Covers:
- absent-hook compatibility (ordinary promotion behavior unchanged)
- allow/veto decisions for valid LLM-proposed merges
- exactly-once invocation, only for valid proposed merges (never for -1,
  invalid/duplicate/skipped ids, or deterministic resolution paths)
- context evidence carried through ordinary arguments (nodes, ids, episode,
  previous episodes, request-local edge evidence) with no cross-call leakage
- strict invalid-return handling (TypeError) and exception propagation
- Graphiti constructor/call-site wiring: single add_episode; add_triplet and
  add_episode_bulk refuse a configured hook before reading or writing anything
"""

import ast
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

import graphiti_core.graphiti as graphiti_module
from graphiti_core.cross_encoder import CrossEncoderClient
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder import EmbedderClient
from graphiti_core.graphiti import Graphiti
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.identity_gate import (
    IdentityGateContext,
    IdentityGateDecision,
    IdentityGateHook,
)
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.prompts import default_chat_prompt_library
from graphiti_core.utils.bulk_utils import RawEpisode
from graphiti_core.utils.maintenance.node_operations import resolve_extracted_nodes
from tests.llm_runtime_helpers import make_llm_runtime

GROUP_ID = 'gate_test_group'
NOW = datetime(2026, 9, 14)


def _make_clients():
    driver = MagicMock()
    driver.execute_query = AsyncMock(return_value=([], None, None))
    driver.entity_node_ops = MagicMock()
    driver.entity_node_ops.get_by_attribute_values = AsyncMock(return_value=[])
    driver.entity_node_ops.get_by_names = AsyncMock(return_value=[])
    embedder = MagicMock()
    cross_encoder = MagicMock()
    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_generate = AsyncMock()
    llm_client.generate_response = llm_generate

    clients = GraphitiClients.model_construct(
        driver=driver,
        embedder=embedder,
        cross_encoder=cross_encoder,
        llm_runtime=make_llm_runtime(llm_client, library=default_chat_prompt_library),
    )
    return clients, llm_generate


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
    return EntityNode(
        name=name,
        group_id=GROUP_ID,
        labels=['Entity'],
        created_at=NOW,
        summary='',
    )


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


def _make_full_graphiti(identity_gate_hook=None) -> Graphiti:
    """Build a fully-constructed Graphiti without touching DB/network defaults.

    Spec'd mocks satisfy GraphitiClients' runtime type validation; every
    required attribute (including ``identity_gate_hook``) is therefore
    initialized exactly as production does.
    """
    llm_client = Mock(spec=LLMClient)
    llm_client.max_tokens = 32768
    llm_client.generate_response = AsyncMock()
    return Graphiti(
        graph_driver=Mock(spec=GraphDriver),
        embedder=Mock(spec=EmbedderClient),
        cross_encoder=Mock(spec=CrossEncoderClient),
        llm_runtime=make_llm_runtime(llm_client, library=default_chat_prompt_library),
        identity_gate_hook=identity_gate_hook,
    )


class RecordingHook:
    """Deterministic identity-gate hook that records invocation contexts."""

    def __init__(self, decision: IdentityGateDecision = IdentityGateDecision.ALLOW):
        self.decision = decision
        self.calls: list[IdentityGateContext] = []

    async def evaluate_identity_gate(self, context: IdentityGateContext) -> IdentityGateDecision:
        self.calls.append(context)
        return self.decision


def _semantic_candidates(candidate_groups):
    async def fake_search(*_, **__):
        return candidate_groups

    return fake_search


def _llm_resolution(relative_id: int, candidate_id: int, name: str = 'Joseph'):
    return {'id': relative_id, 'name': name, 'duplicate_candidate_id': candidate_id}


async def _resolve_with_merge(
    monkeypatch, hook=None, edges=None, extracted='Joe', candidate='Joseph'
):
    """Drive a full resolution where the LLM proposes a merge for one node.

    Returns ((resolved, uuid_map, duplicates), extracted_node, candidate_node, episode).
    """
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {'entity_resolutions': [_llm_resolution(0, 0)]}

    candidate_node = _make_node(candidate)
    extracted_node = _make_node(extracted)
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate_node]]),
    )

    episode = _make_episode()
    result = await resolve_extracted_nodes(
        clients,
        [extracted_node],
        episode=episode,
        previous_episodes=[],
        identity_gate_hook=hook,
        identity_gate_edges=edges,
    )
    return result, extracted_node, candidate_node, episode


async def test_no_hook_compatibility_preserves_promotion(monkeypatch):
    result, extracted, candidate, _ = await _resolve_with_merge(monkeypatch)
    resolved, uuid_map, duplicates = result

    assert resolved[0].uuid == candidate.uuid
    assert uuid_map[extracted.uuid] == candidate.uuid
    assert duplicates == [(extracted, candidate)]


async def test_hook_allow_preserves_promotion(monkeypatch):
    hook = RecordingHook(IdentityGateDecision.ALLOW)
    result, extracted, candidate, _ = await _resolve_with_merge(monkeypatch, hook=hook)
    resolved, uuid_map, duplicates = result

    assert resolved[0].uuid == candidate.uuid
    assert uuid_map[extracted.uuid] == candidate.uuid
    assert duplicates == [(extracted, candidate)]
    assert len(hook.calls) == 1


async def test_hook_veto_preserves_no_duplicate_behavior(monkeypatch):
    hook = RecordingHook(IdentityGateDecision.VETO)
    result, extracted, candidate, _ = await _resolve_with_merge(monkeypatch, hook=hook)
    resolved, uuid_map, duplicates = result

    assert resolved[0].uuid == extracted.uuid
    assert uuid_map[extracted.uuid] == extracted.uuid
    assert duplicates == []
    assert len(hook.calls) == 1


async def test_hook_invoked_exactly_once_per_merge(monkeypatch):
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {
        'entity_resolutions': [
            _llm_resolution(0, 0, 'Joe'),
            # the Java node must reference the FLATTENED candidate index:
            # [Joseph, Java candidate 1, Java candidate 2] -> Java candidate 1 is id 1
            _llm_resolution(1, 1, 'Java'),
        ]
    }

    candidate_joe = _make_node('Joseph')
    java_candidate_1 = _make_node('Java')
    java_candidate_2 = _make_node('Java')
    extracted_nodes = [_make_node('Joe'), _make_node('Java')]
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate_joe], [java_candidate_1, java_candidate_2]]),
    )

    hook = RecordingHook(IdentityGateDecision.ALLOW)
    resolved, uuid_map, _ = await resolve_extracted_nodes(
        clients,
        extracted_nodes,
        episode=_make_episode(),
        previous_episodes=[],
        identity_gate_hook=hook,
    )

    assert len(hook.calls) == 2
    # first call: Joe -> Joseph (flattened candidate id 0)
    assert hook.calls[0].extracted_node is extracted_nodes[0]
    assert hook.calls[0].candidate_node is candidate_joe
    assert hook.calls[0].candidate_id == 0
    # second call: Java -> Java candidate 1 (flattened candidate id 1, not Joseph)
    assert hook.calls[1].extracted_node is extracted_nodes[1]
    assert hook.calls[1].candidate_node is java_candidate_1
    assert hook.calls[1].candidate_id == 1
    assert resolved[0].uuid == candidate_joe.uuid
    assert resolved[1].uuid == java_candidate_1.uuid
    assert uuid_map[extracted_nodes[0].uuid] == candidate_joe.uuid
    assert uuid_map[extracted_nodes[1].uuid] == java_candidate_1.uuid


async def test_hook_not_invoked_for_negative_or_invalid_or_skipped_resolutions(monkeypatch):
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {
        'entity_resolutions': [
            _llm_resolution(0, -1, 'Joe'),  # negative decision
            _llm_resolution(1, 999, 'Java'),  # invalid candidate id
            _llm_resolution(5, 0, 'Bob'),  # out-of-range relative id -> skipped
        ]
    }

    extracted_nodes = [_make_node('Joe'), _make_node('Java'), _make_node('Bob')]
    candidates = [[_make_node('Joseph')], [_make_node('Jav')], [_make_node('Bobby')]]
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates(candidates),
    )

    hook = RecordingHook(IdentityGateDecision.ALLOW)
    await resolve_extracted_nodes(
        clients,
        extracted_nodes,
        episode=_make_episode(),
        previous_episodes=[],
        identity_gate_hook=hook,
    )

    assert hook.calls == []


async def test_hook_not_invoked_for_duplicate_relative_ids(monkeypatch):
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {
        'entity_resolutions': [
            _llm_resolution(0, 0),
            _llm_resolution(0, -1),  # duplicate relative id -> second ignored
        ]
    }

    candidate = _make_node('Joseph')
    extracted = _make_node('Joe')
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate]]),
    )

    hook = RecordingHook(IdentityGateDecision.ALLOW)
    await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
        identity_gate_hook=hook,
    )

    assert len(hook.calls) == 1


async def test_hook_not_invoked_for_deterministic_exact_match(monkeypatch):
    clients, llm_generate = _make_clients()

    candidate = _make_node('Joe Michaels')
    extracted = _make_node('Joe Michaels')
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate]]),
    )

    hook = RecordingHook(IdentityGateDecision.ALLOW)
    await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
        identity_gate_hook=hook,
    )

    llm_generate.assert_not_awaited()
    assert hook.calls == []


async def test_hook_not_invoked_for_deterministic_fuzzy_match(monkeypatch):
    clients, llm_generate = _make_clients()

    candidate = _make_node('Joe-Michaels')
    extracted = _make_node('Joe Michaels')
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate]]),
    )

    hook = RecordingHook(IdentityGateDecision.ALLOW)
    await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
        identity_gate_hook=hook,
    )

    llm_generate.assert_not_awaited()
    assert hook.calls == []


async def test_hook_not_invoked_for_no_candidates(monkeypatch):
    clients, llm_generate = _make_clients()

    extracted = _make_node('Completely New Thing')
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[]]),
    )

    hook = RecordingHook(IdentityGateDecision.ALLOW)
    await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
        identity_gate_hook=hook,
    )

    llm_generate.assert_not_awaited()
    assert hook.calls == []


async def test_context_carries_full_evidence(monkeypatch):
    hook = RecordingHook(IdentityGateDecision.ALLOW)
    edge_a = _make_edge(_make_node('Alice'), _make_node('Bob'), 'Alice likes Bob')
    edge_b = _make_edge(_make_node('Bob'), _make_node('Carol'), 'Bob knows Carol')
    edges = [edge_a, edge_b]

    result, extracted, candidate, episode = await _resolve_with_merge(
        monkeypatch, hook=hook, edges=edges
    )

    call = hook.calls[0]
    assert isinstance(call, IdentityGateContext)
    assert call.extracted_node is extracted
    assert call.candidate_node is candidate
    assert call.candidate_id == 0
    assert call.episode is episode
    assert call.previous_episodes == []
    assert call.edges == edges


async def test_context_with_previous_episodes(monkeypatch):
    hook = RecordingHook(IdentityGateDecision.ALLOW)
    prev = [_make_episode('previous')]
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {'entity_resolutions': [_llm_resolution(0, 0)]}

    candidate = _make_node('Joseph')
    extracted = _make_node('Joe')
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate]]),
    )

    await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=prev,
        identity_gate_hook=hook,
    )

    assert hook.calls[0].previous_episodes == prev


async def test_no_cross_call_leakage(monkeypatch):
    hook = RecordingHook(IdentityGateDecision.ALLOW)
    edges_first = [_make_edge(_make_node('Alice'), _make_node('Bob'), 'first')]
    edges_second = [_make_edge(_make_node('Carol'), _make_node('Dave'), 'second')]

    await _resolve_with_merge(monkeypatch, hook=hook, edges=edges_first)
    await _resolve_with_merge(monkeypatch, hook=hook, edges=edges_second)

    assert len(hook.calls) == 2
    assert hook.calls[0].edges == edges_first
    assert hook.calls[1].edges == edges_second


async def test_invalid_hook_return_raises_typeerror(monkeypatch):
    class BadHook:
        async def evaluate_identity_gate(self, context):
            return 'allow'

    with pytest.raises(TypeError):
        await _resolve_with_merge(monkeypatch, hook=BadHook())


async def test_hook_exception_propagates(monkeypatch):
    class ExplodingHook:
        async def evaluate_identity_gate(self, context):
            raise RuntimeError('hook failure')

    with pytest.raises(RuntimeError, match='hook failure'):
        await _resolve_with_merge(monkeypatch, hook=ExplodingHook())


def test_identity_gate_hook_is_runtime_checkable_protocol():
    hook = RecordingHook()
    assert isinstance(hook, IdentityGateHook)


def test_frozen_context_rejects_reassignment():
    context = IdentityGateContext(
        extracted_node=_make_node('Joe'),
        candidate_node=_make_node('Joseph'),
        candidate_id=0,
        episode=None,
        previous_episodes=[],
        edges=[],
    )
    # cast-through-Any keeps the type checker clean; the frozen dataclass still raises
    with pytest.raises(AttributeError):
        cast(Any, context).candidate_id = 5


# ---------------------------------------------------------------------------
# Graphiti wiring
# ---------------------------------------------------------------------------


def test_graphiti_constructor_stores_identity_gate_hook():
    hook = RecordingHook()
    graphiti = _make_full_graphiti(hook)
    assert graphiti.identity_gate_hook is hook

    default_graphiti = _make_full_graphiti()
    assert default_graphiti.identity_gate_hook is None


def test_graphiti_bypassing_init_defaults_to_no_hook():
    """Regression: __new__-style doubles/subclasses must observe 'no hook configured'."""
    bare = Graphiti.__new__(Graphiti)
    assert bare.identity_gate_hook is None


async def _run_add_episode_wiring(monkeypatch, graphiti: Graphiti) -> dict:
    """Run public add_episode with extraction/resolution stubbed; capture resolver kwargs."""
    node_a, node_b = _make_node('Alice'), _make_node('Bob')
    edge = _make_edge(node_a, node_b, 'Alice likes Bob')
    episode = _make_episode()
    captured: dict = {}

    async def fake_extract_nodes(*args, **kwargs):
        return [node_a, node_b], {node_a.uuid: [0], node_b.uuid: [0]}

    async def fake_resolve_nodes(
        clients, extracted_nodes, ep, previous_episodes, entity_types, **kwargs
    ):
        captured['kwargs'] = kwargs
        return [node_a, node_b], {}, []

    async def fake_extract_edges(*args, **kwargs):
        return [edge], []

    async def fake_resolve_edges(clients, edges, ep, nodes, edge_types, edge_type_map, **kwargs):
        return edges, [], list(edges)

    async def fake_extract_attributes(
        clients, nodes, ep, previous_episodes, entity_types, edges=None
    ):
        return nodes

    monkeypatch.setattr(graphiti_module, 'extract_nodes', fake_extract_nodes)
    monkeypatch.setattr(graphiti_module, 'resolve_extracted_nodes', fake_resolve_nodes)
    monkeypatch.setattr(graphiti_module, 'extract_edges', fake_extract_edges)
    monkeypatch.setattr(graphiti_module, 'resolve_edge_pointers', lambda edges, uuid_map: edges)
    monkeypatch.setattr(graphiti_module, 'resolve_extracted_edges', fake_resolve_edges)
    monkeypatch.setattr(graphiti_module, 'extract_attributes_from_nodes', fake_extract_attributes)
    monkeypatch.setattr(graphiti_module, 'add_nodes_and_edges_bulk', AsyncMock())

    graphiti.driver._database = GROUP_ID
    monkeypatch.setattr(graphiti, 'retrieve_episodes', AsyncMock(return_value=[]))

    # configure a local Mock tracer fully before installing it, so the instance
    # attribute keeps its declared Tracer type while still exposing span assertions.
    # raising=False: bare __new__-style instances have no tracer attribute at all.
    span = Mock()
    span_cm = Mock()
    span_cm.__enter__ = Mock(return_value=span)
    span_cm.__exit__ = Mock(return_value=False)
    tracer = Mock()
    tracer.start_span.return_value = span_cm
    monkeypatch.setattr(graphiti, 'tracer', tracer, raising=False)

    await graphiti.add_episode(
        name=episode.name,
        episode_body=episode.content,
        source_description='test',
        reference_time=NOW,
        group_id=GROUP_ID,
    )
    return captured


async def test_add_episode_wiring_passes_hook_without_edges(monkeypatch):
    graphiti = _make_full_graphiti(RecordingHook())
    captured = await _run_add_episode_wiring(monkeypatch, graphiti)

    assert captured['kwargs'] == {
        'identity_properties': None,
        'identity_gate_hook': graphiti.identity_gate_hook,
    }
    assert 'identity_gate_edges' not in captured['kwargs']


async def test_add_episode_no_hook_uses_legacy_resolver_signature(monkeypatch):
    graphiti = _make_full_graphiti()
    captured = await _run_add_episode_wiring(monkeypatch, graphiti)

    assert captured['kwargs'] == {'identity_properties': None}
    assert 'identity_gate_hook' not in captured['kwargs']
    assert 'identity_gate_edges' not in captured['kwargs']


def _assert_no_side_effects(graphiti: Graphiti) -> None:
    assert graphiti.driver.mock_calls == []
    assert graphiti.embedder.mock_calls == []
    assert graphiti.cross_encoder.mock_calls == []
    graphiti.llm_runtime.client.generate_response.assert_not_called()


async def test_add_triplet_refuses_identity_gate_hook_without_side_effects():
    graphiti = _make_full_graphiti(RecordingHook())
    source = _make_node('Alice')
    target = _make_node('Bob')
    edge = _make_edge(source, target, 'Alice likes Bob')

    with pytest.raises(ValueError) as exc_info:
        await graphiti.add_triplet(source, edge, target)

    message = str(exc_info.value)
    assert 'add_triplet' in message
    assert 'identity_gate_hook' in message
    _assert_no_side_effects(graphiti)


async def test_add_episode_bulk_refuses_identity_gate_hook_without_side_effects():
    graphiti = _make_full_graphiti(RecordingHook())
    raw_episode = RawEpisode(
        name='test_episode',
        content='Alice likes Bob',
        source_description='test',
        source=EpisodeType.message,
        reference_time=NOW,
    )

    with pytest.raises(ValueError) as exc_info:
        await graphiti.add_episode_bulk([raw_episode], group_id=GROUP_ID)

    message = str(exc_info.value)
    assert 'add_episode_bulk' in message
    assert 'identity_gate_hook' in message
    _assert_no_side_effects(graphiti)


def test_no_menhir_imports_in_identity_gate_mechanism():
    """Structural check: identity-gate code must not import any Menhir module."""
    repo_root = Path(__file__).resolve().parents[1]
    targets = [
        repo_root / 'graphiti_core' / 'identity_gate.py',
        repo_root / 'graphiti_core' / 'graphiti.py',
        repo_root / 'graphiti_core' / 'utils' / 'maintenance' / 'node_operations.py',
        repo_root / 'graphiti_core' / 'utils' / 'bulk_utils.py',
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
