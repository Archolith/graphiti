"""Focused no-DB tests for adaptive dedupe-request bisection plus the neutral
node pre-resolution seam, ported to the 1.0.1 client/runtime APIs.

Covered:
- GraphitiRequestTooLargeError raised by the model call itself (through
  ``GraphitiClients.complete_prompt``) bisects the dedupe request (4 -> 2+2,
  recursive 4 -> 2 -> 1, singleton rethrow identity) with subset candidate
  isolation and preserved order
- semantic search, candidate filtering and deterministic resolution run once
  per batch, before any bisection
- identity-gate edge evidence reaches every split batch
- node pre-resolution hook: DEFER/RESOLVE, strict result contract, exception
  propagation, withholding from search/filter/LLM and from the identity and
  exact-name candidate lookups, different-UUID duplicate bookkeeping
- Graphiti constructor/class-level hook storage and serial add_episode wiring,
  with the exact 1.0.1 resolver call when no hook is configured
- add_triplet and add_episode_bulk refuse a configured pre-resolution hook with
  ValueError before any read, write, embedding or model request
- no Menhir imports or policy strings in the mechanism
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

import graphiti_core.graphiti as graphiti_module
from graphiti_core.candidate_filter import CandidateFilterDecision
from graphiti_core.cross_encoder import CrossEncoderClient
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder import EmbedderClient
from graphiti_core.errors import GraphitiRequestTooLargeError
from graphiti_core.graphiti import Graphiti
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.identity_gate import IdentityGateContext, IdentityGateDecision
from graphiti_core.llm_client import LLMClient
from graphiti_core.node_pre_resolution import (
    NodePreResolutionContext,
    NodePreResolutionHook,
    PreResolutionDecision,
    PreResolutionResult,
)
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.prompts import default_chat_prompt_library
from graphiti_core.utils.bulk_utils import RawEpisode
from graphiti_core.utils.maintenance import node_operations
from graphiti_core.utils.maintenance.node_operations import resolve_extracted_nodes
from tests.llm_runtime_helpers import make_llm_runtime

GROUP_ID = 'd5_test_group'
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

    clients = GraphitiClients.model_construct(  # bypass validation to allow test doubles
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


def _make_full_graphiti(**hooks) -> Graphiti:
    """Build a fully-constructed Graphiti without touching DB/network defaults."""
    llm_client = Mock(spec=LLMClient)
    llm_client.max_tokens = 32768
    llm_client.generate_response = AsyncMock()
    return Graphiti(
        graph_driver=Mock(spec=GraphDriver),
        embedder=Mock(spec=EmbedderClient),
        cross_encoder=Mock(spec=CrossEncoderClient),
        llm_runtime=make_llm_runtime(llm_client, library=default_chat_prompt_library),
        **hooks,
    )


class RecordingIdentityGate:
    """Recording identity-gate hook stand-in (ALLOW always, unless veto_names match)."""

    def __init__(self, veto_names=()):
        self.veto_names = veto_names
        self.calls: list[IdentityGateContext] = []

    async def evaluate_identity_gate(self, context: IdentityGateContext) -> IdentityGateDecision:
        self.calls.append(context)
        if context.candidate_node.name in self.veto_names:
            return IdentityGateDecision.VETO
        return IdentityGateDecision.ALLOW


class RecordingCandidateFilter:
    """Recording candidate-filter hook stand-in (INCLUDE always)."""

    def __init__(self):
        self.calls: list[Any] = []

    async def filter_candidate(self, context) -> Any:
        self.calls.append(context)
        return CandidateFilterDecision.INCLUDE


class RecordingPreResolution:
    """Pre-resolution hook returning configured results per extracted-node name.

    ``results`` maps node name -> PreResolutionResult. Unlisted names defer.
    """

    def __init__(self, results=None):
        self.results = results or {}
        self.calls: list[NodePreResolutionContext] = []

    async def pre_resolve_node(self, context: NodePreResolutionContext) -> PreResolutionResult:
        self.calls.append(context)
        return self.results.get(
            context.extracted_node.name,
            PreResolutionResult(decision=PreResolutionDecision.DEFER),
        )


def _prompt_block(messages, tag: str) -> str:
    """Return the raw text of one `<tag>...</tag>` block of the user message."""
    content = next(message.content for message in messages if message.role == 'user')
    return content[content.index(f'<{tag}>') + len(tag) + 2 : content.index(f'</{tag}>')]


class _BisectingLLM:
    """``generate_response`` side effect that size-gates the dedupe request.

    The dedupe prompt is rendered before the model call, so the request's entity
    list and candidate list are read back from the prompt messages: they are exactly
    the subset and the candidate pool of the current (possibly bisected) request.
    Every attempt whose subset size satisfies ``raise_if`` raises a fresh
    GraphitiRequestTooLargeError where a provider's own size limit would raise it,
    so the error travels unwrapped through ``GraphitiClients.complete_prompt`` into
    ``node_operations._resolve_unresolved_indices``. Otherwise each relative entity
    id ``i`` selects candidate id ``i`` (truthful for tests whose subsets have one
    candidate per extracted node); an explicit ``candidate_id`` override maps every
    relative id to that single merged candidate id.
    """

    def __init__(self, extracted, raise_if, error_name='too-large', candidate_id=None):
        self.extracted = extracted
        self.raise_if = raise_if
        self.error_name = error_name
        self.candidate_id = candidate_id
        self.calls: list[dict] = []
        self.errors: list[GraphitiRequestTooLargeError] = []

    async def respond(self, messages, **kwargs):
        entities = json.loads(_prompt_block(messages, 'ENTITIES'))
        candidates = json.loads(_prompt_block(messages, 'EXISTING ENTITIES'))
        indices_by_name = {node.name: index for index, node in enumerate(self.extracted)}
        subset = tuple(indices_by_name[entity['name']] for entity in entities)
        self.calls.append(
            {
                'subset': subset,
                'size': len(subset),
                'candidates': [candidate['name'] for candidate in candidates],
            }
        )
        if self.raise_if(len(subset)):
            error = GraphitiRequestTooLargeError(self.error_name)
            self.errors.append(error)
            raise error
        return {
            'entity_resolutions': [
                {
                    'id': i,
                    'name': entity['name'],
                    'duplicate_candidate_id': (
                        self.candidate_id if self.candidate_id is not None else i
                    ),
                }
                for i, entity in enumerate(entities)
            ]
        }

    def install(self, llm_generate) -> None:
        llm_generate.side_effect = self.respond


def _stub_candidate_pools(
    clients: GraphitiClients,
    pools_by_name: dict[str, list[EntityNode]],
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    """Serve one semantic-search candidate pool per extracted name.

    Returns the names the embedder was asked about, in order: a node that never
    reaches semantic search never appears in it.
    """
    queries: list[str] = []
    vectors = {name: [float(index + 1)] for index, name in enumerate(pools_by_name)}

    async def create_batch(names: list[str]) -> list[list[float]]:
        queries.extend(names)
        return [vectors[name] for name in names]

    async def fake_similarity_search(driver, search_vector, *args, **kwargs):
        name = next(name for name, vector in vectors.items() if vector == search_vector)
        return list(pools_by_name[name])

    clients.embedder.create_batch = AsyncMock(side_effect=create_batch)
    monkeypatch.setattr(node_operations, 'node_similarity_search', fake_similarity_search)
    return queries


def _node_names(nodes: list[EntityNode]) -> list[str]:
    return [node.name for node in nodes]


# ---------------------------------------------------------------------------
# Bisection mechanics (direct resolve_extracted_nodes path)
# ---------------------------------------------------------------------------


async def test_no_error_single_llm_call(monkeypatch):
    clients, llm_generate = _make_clients()
    pools = [[_make_node('Joseph')], [_make_node('Joey1')]]
    extracted = [_make_node('Joe'), _make_node('Joey')]
    _stub_candidate_pools(clients, {'Joe': pools[0], 'Joey': pools[1]}, monkeypatch)
    bisector = _BisectingLLM(extracted, raise_if=lambda size: False)
    bisector.install(llm_generate)

    resolved, uuid_map, _ = await resolve_extracted_nodes(clients, extracted)

    # one combined LLM request over the whole unresolved batch, no splits
    assert [call['size'] for call in bisector.calls] == [2]
    assert bisector.calls[0]['subset'] == (0, 1)
    assert bisector.calls[0]['candidates'] == ['Joseph', 'Joey1']
    assert bisector.errors == []
    assert [node.uuid for node in resolved] == [pools[0][0].uuid, pools[1][0].uuid]
    assert uuid_map[extracted[0].uuid] == pools[0][0].uuid
    assert uuid_map[extracted[1].uuid] == pools[1][0].uuid


async def test_four_way_batch_fails_then_stable_two_plus_two(monkeypatch):
    clients, llm_generate = _make_clients()
    candidates_by_name = {
        'Joseph': _make_node('Joseph'),
        'Josepha': _make_node('Josepha'),
        'Joey1': _make_node('Joey1'),
        'Joey2': _make_node('Joey2'),
    }
    pools = [
        [candidates_by_name['Joseph']],
        [candidates_by_name['Josepha']],
        [candidates_by_name['Joey1']],
        [candidates_by_name['Joey2']],
    ]
    extracted = [_make_node('Joe'), _make_node('Jo'), _make_node('Joey'), _make_node('JoeH')]
    _stub_candidate_pools(
        clients, dict(zip([node.name for node in extracted], pools, strict=True)), monkeypatch
    )
    bisector = _BisectingLLM(extracted, raise_if=lambda size: size > 2)
    bisector.install(llm_generate)

    resolved, uuid_map, duplicates = await resolve_extracted_nodes(clients, extracted)

    # initial size-4 request fails; two stable size-2 retries succeed
    assert [call['size'] for call in bisector.calls] == [4, 2, 2]
    assert [call['subset'] for call in bisector.calls] == [
        (0, 1, 2, 3),
        (0, 1),
        (2, 3),
    ]
    assert len(bisector.errors) == 1
    for i, extracted_node in enumerate(extracted):
        assert uuid_map[extracted_node.uuid] == pools[i][0].uuid
    assert [node.uuid for node in resolved] == [pool[0].uuid for pool in pools]
    assert duplicates == list(zip(extracted, [pool[0] for pool in pools], strict=True))


async def test_recursive_split_down_to_singletons(monkeypatch):
    clients, llm_generate = _make_clients()
    candidates_by_name = {f'cand{i}': _make_node(f'cand{i}') for i in range(4)}
    pools = [[candidates_by_name[f'cand{i}']] for i in range(4)]
    extracted = [_make_node('Joe'), _make_node('Jo'), _make_node('Joey'), _make_node('JoeH')]
    _stub_candidate_pools(
        clients, dict(zip([node.name for node in extracted], pools, strict=True)), monkeypatch
    )
    bisector = _BisectingLLM(extracted, raise_if=lambda size: size > 1)
    bisector.install(llm_generate)

    resolved, uuid_map, _ = await resolve_extracted_nodes(clients, extracted)

    # 4 fails -> [0,1] fails -> 0, 1; then [2,3] fails -> 2, 3
    assert [call['subset'] for call in bisector.calls] == [
        (0, 1, 2, 3),
        (0, 1),
        (0,),
        (1,),
        (2, 3),
        (2,),
        (3,),
    ]
    for i, extracted_node in enumerate(extracted):
        assert uuid_map[extracted_node.uuid] == pools[i][0].uuid
    assert [node.uuid for node in resolved] == [pool[0].uuid for pool in pools]


async def test_singleton_rethrow_preserves_exception_identity(monkeypatch):
    clients, llm_generate = _make_clients()
    candidate = _make_node('Joseph')
    extracted = [_make_node('Joe')]
    _stub_candidate_pools(clients, {'Joe': [candidate]}, monkeypatch)
    sentinel = GraphitiRequestTooLargeError('singleton-only')

    async def always_too_large(messages, **kwargs):
        raise sentinel

    llm_generate.side_effect = always_too_large

    with pytest.raises(GraphitiRequestTooLargeError) as exc_info:
        await resolve_extracted_nodes(clients, extracted)

    # the model call's own error reaches the bisection unwrapped and a singleton
    # request re-raises that very exception object
    assert exc_info.value is sentinel


async def test_split_batches_use_subset_candidate_pools_in_order(monkeypatch):
    clients, llm_generate = _make_clients()
    candidates_by_name = {f'cand{i}': _make_node(f'cand{i}') for i in range(4)}
    pools = [[candidates_by_name[f'cand{i}'], _make_node(f'extra{i}')] for i in range(4)]
    extracted = [_make_node('Joe'), _make_node('Jo'), _make_node('Joey'), _make_node('JoeH')]
    _stub_candidate_pools(
        clients, dict(zip([node.name for node in extracted], pools, strict=True)), monkeypatch
    )
    bisector = _BisectingLLM(extracted, raise_if=lambda size: size > 1)
    bisector.install(llm_generate)

    await resolve_extracted_nodes(clients, extracted)

    # initial call merges all subset pools in order; retries carry only their
    # own subset's candidates, preserving pool order
    initial = bisector.calls[0]
    assert initial['candidates'] == [name for pool in pools for name in _node_names(pool)]
    singleton_calls = {call['subset']: call for call in bisector.calls if call['size'] == 1}
    for i in range(4):
        assert singleton_calls[(i,)]['candidates'] == _node_names(pools[i])
    pair_calls = {call['subset']: call for call in bisector.calls if call['size'] == 2}
    assert pair_calls[(0, 1)]['candidates'] == _node_names(pools[0] + pools[1])
    assert pair_calls[(2, 3)]['candidates'] == _node_names(pools[2] + pools[3])


async def test_search_filter_deterministic_run_exactly_once_across_splits(monkeypatch):
    clients, llm_generate = _make_clients()
    candidate_exact = _make_node('Joe')  # exact-name match resolves deterministically
    candidate_llm = _make_node('Joseph')
    extracted = [_make_node('Joe'), _make_node('Jo')]
    queries = _stub_candidate_pools(
        clients,
        {'Joe': [candidate_exact, candidate_llm], 'Jo': [candidate_exact, candidate_llm]},
        monkeypatch,
    )
    candidate_filter = RecordingCandidateFilter()
    bisector = _BisectingLLM(extracted, raise_if=lambda size: size > 1, candidate_id=1)
    bisector.install(llm_generate)

    resolved, uuid_map, duplicates = await resolve_extracted_nodes(
        clients, extracted, candidate_filter_hook=cast(Any, candidate_filter)
    )

    # semantic search issued exactly once for the whole batch (one embedding call,
    # one query per node), never repeated for the LLM stage
    assert queries == ['Joe', 'Jo']
    assert clients.embedder.create_batch.await_count == 1
    # candidate filter ran exactly once per unique merged candidate per node
    # (before any splitting) and never again
    assert len(candidate_filter.calls) == 4
    # only the node without a deterministic match reached the dedupe model
    assert [call['subset'] for call in bisector.calls] == [(1,)]
    # deterministic exact match resolved node 0 without LLM involvement;
    # node 1 went through the LLM path to candidate_llm
    assert uuid_map[extracted[0].uuid] == candidate_exact.uuid
    assert uuid_map[extracted[1].uuid] == candidate_llm.uuid
    assert duplicates == [(extracted[0], candidate_exact), (extracted[1], candidate_llm)]
    assert resolved[0] is candidate_exact and resolved[1] is candidate_llm


async def test_identity_gate_forwarded_to_every_split_batch(monkeypatch):
    clients, llm_generate = _make_clients()
    candidates_by_name = {f'cand{i}': _make_node(f'cand{i}') for i in range(4)}
    pools = [[candidates_by_name[f'cand{i}']] for i in range(4)]
    extracted = [_make_node('Joe'), _make_node('Jo'), _make_node('Joey'), _make_node('JoeH')]
    _stub_candidate_pools(
        clients, dict(zip([node.name for node in extracted], pools, strict=True)), monkeypatch
    )
    identity_gate = RecordingIdentityGate()
    edges = [_make_edge(_make_node('Alice'), _make_node('Bob'), 'Alice likes Bob')]
    bisector = _BisectingLLM(extracted, raise_if=lambda size: size > 1)
    bisector.install(llm_generate)

    resolved, uuid_map, _ = await resolve_extracted_nodes(
        clients,
        extracted,
        identity_gate_hook=cast(Any, identity_gate),
        identity_gate_edges=edges,
    )

    # the LLM stage did split the 4-way request into pairs and singletons
    assert [call['size'] for call in bisector.calls] == [4, 2, 1, 1, 2, 1, 1]
    # the gate itself was consulted once per LLM-proposed merge, across splits,
    # and every one of those merges carried the same edge evidence unchanged
    assert len(identity_gate.calls) == 4
    for i, call in enumerate(identity_gate.calls):
        assert call.extracted_node is extracted[i]
        assert call.edges is edges
    for i, extracted_node in enumerate(extracted):
        assert uuid_map[extracted_node.uuid] == pools[i][0].uuid
    assert [node.uuid for node in resolved] == [pool[0].uuid for pool in pools]


# ---------------------------------------------------------------------------
# Pre-resolution hook
# ---------------------------------------------------------------------------


async def test_pre_resolution_defer_leaves_ordinary_resolution(monkeypatch):
    clients, llm_generate = _make_clients()
    candidate = _make_node('Joseph')
    extracted = _make_node('Joe')
    _stub_candidate_pools(clients, {'Joe': [candidate]}, monkeypatch)
    llm_generate.return_value = {
        'entity_resolutions': [{'id': 0, 'name': 'Joe', 'duplicate_candidate_id': 0}]
    }
    hook = RecordingPreResolution()

    resolved, uuid_map, duplicates = await resolve_extracted_nodes(
        clients, [extracted], node_pre_resolution_hook=cast(Any, hook)
    )

    # DEFER: exactly one hook call, ordinary search + LLM path still ran
    assert len(hook.calls) == 1
    assert llm_generate.await_count == 1
    assert uuid_map[extracted.uuid] == candidate.uuid
    assert duplicates == [(extracted, candidate)]
    assert resolved == [candidate]


async def test_pre_resolution_resolve_bypasses_search_filter_and_llm(monkeypatch):
    clients, llm_generate = _make_clients()
    extracted = [_make_node('Joe'), _make_node('Jo')]
    canonical = _make_node('Canonical Joe')
    # genuinely same-UUID pre-resolution: no duplicate pair may be recorded
    canonical.uuid = extracted[0].uuid
    joseph = _make_node('Joseph')
    queries = _stub_candidate_pools(clients, {'Jo': [joseph]}, monkeypatch)
    llm_generate.return_value = {
        'entity_resolutions': [{'id': 0, 'name': 'Jo', 'duplicate_candidate_id': 0}]
    }
    candidate_filter = RecordingCandidateFilter()
    identity_gate = RecordingIdentityGate()
    hook = RecordingPreResolution(
        results={
            'Joe': PreResolutionResult(
                decision=PreResolutionDecision.RESOLVE, resolved_node=canonical
            )
        }
    )

    resolved, uuid_map, duplicates = await resolve_extracted_nodes(
        clients,
        extracted,
        identity_gate_hook=cast(Any, identity_gate),
        candidate_filter_hook=cast(Any, candidate_filter),
        node_pre_resolution_hook=cast(Any, hook),
    )

    # pre-resolved node never reached search, the candidate filter, the
    # identity gate, or the dedupe LLM (the LLM only saw the deferred node)
    assert resolved[0] is canonical
    assert uuid_map[extracted[0].uuid] == canonical.uuid
    assert queries == ['Jo']
    # same-UUID pre-resolution records no duplicate pair; only the deferred
    # node's ordinary merge is recorded
    assert duplicates == [(extracted[1], joseph)]
    assert [call.extracted_node.name for call in candidate_filter.calls] == ['Jo']
    assert [call.extracted_node.name for call in identity_gate.calls] == ['Jo']
    assert uuid_map[extracted[1].uuid] == joseph.uuid


async def test_pre_resolution_different_uuid_records_duplicate_pair_once(monkeypatch):
    clients, llm_generate = _make_clients()
    canonical = _make_node('Canonical Joe')
    hook = RecordingPreResolution(
        results={
            'Joe': PreResolutionResult(
                decision=PreResolutionDecision.RESOLVE, resolved_node=canonical
            )
        }
    )

    extracted = _make_node('Joe')
    resolved, uuid_map, duplicates = await resolve_extracted_nodes(
        clients, [extracted], node_pre_resolution_hook=cast(Any, hook)
    )

    assert resolved == [canonical]
    # the resolution contract maps extracted UUID -> resolved UUID, with no
    # redundant resolved_uuid -> resolved_uuid entry
    assert uuid_map == {extracted.uuid: canonical.uuid}
    assert duplicates == [(extracted, canonical)]
    # nothing was searched, embedded or sent to a model for a RESOLVE node
    assert clients.embedder.mock_calls == []
    assert llm_generate.await_count == 0


async def test_pre_resolution_invalid_return_shape_raises_type_error():
    clients, _ = _make_clients()

    class BareEntityNodeHook:
        """A bare EntityNode is NOT an implicit RESOLVE."""

        async def pre_resolve_node(self, context):
            return _make_node('Joseph')

    class DeferWithNodeHook:
        """DEFER combined with a payload node is invalid."""

        async def pre_resolve_node(self, context):
            return PreResolutionResult(
                decision=PreResolutionDecision.DEFER, resolved_node=_make_node('Joseph')
            )

    class ResolveWithoutNodeHook:
        """RESOLVE without an EntityNode payload is invalid."""

        async def pre_resolve_node(self, context):
            return PreResolutionResult(decision=PreResolutionDecision.RESOLVE, resolved_node=None)

    class PlainStringHook:
        async def pre_resolve_node(self, context):
            return 'Joseph'

    for bad_hook in (
        BareEntityNodeHook(),
        DeferWithNodeHook(),
        ResolveWithoutNodeHook(),
        PlainStringHook(),
    ):
        with pytest.raises(TypeError, match='node_pre_resolution_hook'):
            await resolve_extracted_nodes(
                clients,
                [_make_node('Joe')],
                node_pre_resolution_hook=cast(Any, bad_hook),
            )


async def test_pre_resolution_exception_propagates():
    clients, _ = _make_clients()
    sentinel = RuntimeError('hook exploded')

    class ExplodingHook:
        async def pre_resolve_node(self, context):
            raise sentinel

    with pytest.raises(RuntimeError) as exc_info:
        await resolve_extracted_nodes(
            clients, [_make_node('Joe')], node_pre_resolution_hook=cast(Any, ExplodingHook())
        )
    assert exc_info.value is sentinel


async def test_pre_resolution_context_carries_request_local_inputs(monkeypatch):
    clients, _ = _make_clients()
    episode = _make_episode()
    previous_episodes = [_make_episode('prev')]
    entity_types = {'Person': type('Person', (), {})}
    pre_res_edges = [_make_edge(_make_node('Alice'), _make_node('Bob'), 'Alice likes Bob')]
    extracted = _make_node('Joe')
    _stub_candidate_pools(clients, {'Joe': []}, monkeypatch)
    hook = RecordingPreResolution()

    await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=episode,
        previous_episodes=previous_episodes,
        entity_types=entity_types,
        node_pre_resolution_edges=pre_res_edges,
        node_pre_resolution_hook=cast(Any, hook),
    )

    context = hook.calls[0]
    assert context.extracted_node is extracted
    assert context.clients is clients
    assert context.episode is episode
    assert context.previous_episodes is previous_episodes
    assert context.entity_types is entity_types
    # edge evidence comes from the dedicated pre-resolution channel only
    assert context.edges is pre_res_edges


async def test_pre_resolution_edges_independent_of_identity_gate_edges(monkeypatch):
    clients, llm_generate = _make_clients()
    identity_edges = [_make_edge(_make_node('Alice'), _make_node('Bob'), 'Alice likes Bob')]
    pre_res_edges = [_make_edge(_make_node('Alice'), _make_node('Bob'), 'Alice knows Bob')]
    candidate = _make_node('Joseph')
    extracted = _make_node('Joe')
    _stub_candidate_pools(clients, {'Joe': [candidate]}, monkeypatch)
    llm_generate.return_value = {
        'entity_resolutions': [{'id': 0, 'name': 'Joe', 'duplicate_candidate_id': 0}]
    }
    identity_gate = RecordingIdentityGate()
    hook = RecordingPreResolution()

    await resolve_extracted_nodes(
        clients,
        [extracted],
        identity_gate_hook=cast(Any, identity_gate),
        identity_gate_edges=identity_edges,
        node_pre_resolution_hook=cast(Any, hook),
        node_pre_resolution_edges=pre_res_edges,
    )

    # pre-resolution context saw only its own channel
    assert hook.calls[0].edges is pre_res_edges
    # the identity-gate channel still received identity_gate_edges unchanged
    assert identity_gate.calls[0].edges is identity_edges


async def test_pre_resolved_node_left_out_of_identity_and_exact_name_lookups(monkeypatch):
    clients, llm_generate = _make_clients()
    pre_resolved_extracted, ordinary_extracted = _make_node('Joe'), _make_node('Jo')
    pre_resolved_extracted.labels = ['Entity', 'Company']
    pre_resolved_extracted.attributes = {'company_id': 'c1'}
    ordinary_extracted.labels = ['Entity', 'Company']
    ordinary_extracted.attributes = {'company_id': 'c2'}
    canonical = _make_node('Canonical Joe')
    joseph = _make_node('Joseph')
    queries = _stub_candidate_pools(clients, {'Jo': [joseph]}, monkeypatch)
    llm_generate.return_value = {
        'entity_resolutions': [{'id': 0, 'name': 'Jo', 'duplicate_candidate_id': 0}]
    }
    hook = RecordingPreResolution(
        results={
            'Joe': PreResolutionResult(
                decision=PreResolutionDecision.RESOLVE, resolved_node=canonical
            )
        }
    )

    resolved, uuid_map, _ = await resolve_extracted_nodes(
        clients,
        [pre_resolved_extracted, ordinary_extracted],
        identity_properties={'Company': ['company_id']},
        node_pre_resolution_hook=cast(Any, hook),
    )

    # neither the identity-property lookup nor the exact-name lookup ever sees
    # the pre-resolved node
    attribute_calls = clients.driver.entity_node_ops.get_by_attribute_values.await_args_list
    assert [call.args[2] for call in attribute_calls] == [{'company_id': 'c2'}]
    name_calls = clients.driver.entity_node_ops.get_by_names.await_args_list
    assert [call.args[1] for call in name_calls] == [['Jo']]
    # semantic search saw the deferred node only
    assert queries == ['Jo']
    assert resolved[0] is canonical
    assert uuid_map[pre_resolved_extracted.uuid] == canonical.uuid
    assert uuid_map[ordinary_extracted.uuid] == joseph.uuid


def test_frozen_pre_resolution_context_rejects_reassignment():
    context = NodePreResolutionContext(
        extracted_node=_make_node('Joe'),
        clients=GraphitiClients.model_construct(),
        episode=None,
        previous_episodes=[],
        entity_types=None,
        edges=[],
    )
    with pytest.raises(AttributeError):
        cast(Any, context).extracted_node = _make_node('Bob')


def test_pre_resolution_hook_is_runtime_checkable_protocol():
    assert isinstance(RecordingPreResolution(), NodePreResolutionHook)


# ---------------------------------------------------------------------------
# Constructor / class-level storage
# ---------------------------------------------------------------------------


def test_graphiti_constructor_stores_node_pre_resolution_hook():
    hook = RecordingPreResolution()
    graphiti = _make_full_graphiti(node_pre_resolution_hook=hook)
    assert graphiti.node_pre_resolution_hook is hook


def test_graphiti_defaults_have_no_node_pre_resolution_hook():
    default_graphiti = _make_full_graphiti()
    assert default_graphiti.node_pre_resolution_hook is None
    assert default_graphiti.identity_gate_hook is None
    assert default_graphiti.candidate_filter_hook is None
    bare = Graphiti.__new__(Graphiti)
    assert bare.node_pre_resolution_hook is None


# ---------------------------------------------------------------------------
# Public wiring: serial add_episode
# ---------------------------------------------------------------------------


async def _run_add_episode_wiring(monkeypatch, graphiti: Graphiti) -> dict:
    """Run public add_episode with all extraction/resolution stubbed; capture resolver kwargs."""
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


async def test_add_episode_wiring_passes_node_pre_resolution_hook(monkeypatch):
    graphiti = _make_full_graphiti(node_pre_resolution_hook=RecordingPreResolution())
    captured = await _run_add_episode_wiring(monkeypatch, graphiti)

    # the set hook reaches the resolver as its keyword; 1.0.1 add_episode passes
    # no edge evidence yet, and the identity channel stays inactive
    assert captured['kwargs'] == {
        'identity_properties': None,
        'node_pre_resolution_hook': graphiti.node_pre_resolution_hook,
    }
    assert 'node_pre_resolution_edges' not in captured['kwargs']
    assert 'identity_gate_hook' not in captured['kwargs']
    assert 'identity_gate_edges' not in captured['kwargs']
    assert 'candidate_filter_hook' not in captured['kwargs']


async def test_add_episode_no_hook_uses_legacy_resolver_signature(monkeypatch):
    graphiti = _make_full_graphiti()
    captured = await _run_add_episode_wiring(monkeypatch, graphiti)

    # the exact 1.0.1 resolver call when no hook is configured
    assert captured['kwargs'] == {'identity_properties': None}
    assert 'node_pre_resolution_hook' not in captured['kwargs']
    assert 'node_pre_resolution_edges' not in captured['kwargs']
    assert 'identity_gate_hook' not in captured['kwargs']
    assert 'candidate_filter_hook' not in captured['kwargs']


async def test_add_episode_composes_all_three_hooks(monkeypatch):
    graphiti = _make_full_graphiti(
        node_pre_resolution_hook=RecordingPreResolution(),
        identity_gate_hook=RecordingIdentityGate(),
        candidate_filter_hook=RecordingCandidateFilter(),
    )
    captured = await _run_add_episode_wiring(monkeypatch, graphiti)

    assert captured['kwargs'] == {
        'identity_properties': None,
        'identity_gate_hook': graphiti.identity_gate_hook,
        'candidate_filter_hook': graphiti.candidate_filter_hook,
        'node_pre_resolution_hook': graphiti.node_pre_resolution_hook,
    }
    # both edge-evidence channels are still unwired in 1.0.1 serial add_episode
    assert 'identity_gate_edges' not in captured['kwargs']
    assert 'node_pre_resolution_edges' not in captured['kwargs']


# ---------------------------------------------------------------------------
# Refused entry points: the hook runs only in serial add_episode
# ---------------------------------------------------------------------------


def _assert_no_side_effects(graphiti: Graphiti) -> None:
    assert graphiti.driver.mock_calls == []
    assert graphiti.embedder.mock_calls == []
    assert graphiti.cross_encoder.mock_calls == []
    graphiti.llm_runtime.client.generate_response.assert_not_called()


async def test_add_triplet_refuses_node_pre_resolution_hook_without_side_effects():
    graphiti = _make_full_graphiti(node_pre_resolution_hook=RecordingPreResolution())
    source, target = _make_node('Alice'), _make_node('Bob')
    edge = _make_edge(source, target, 'Alice likes Bob')

    with pytest.raises(ValueError) as exc_info:
        await graphiti.add_triplet(source, edge, target)

    message = str(exc_info.value)
    assert 'add_triplet' in message
    assert 'node_pre_resolution_hook' in message
    _assert_no_side_effects(graphiti)


async def test_add_episode_bulk_refuses_node_pre_resolution_hook_without_side_effects():
    graphiti = _make_full_graphiti(node_pre_resolution_hook=RecordingPreResolution())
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
    assert 'node_pre_resolution_hook' in message
    _assert_no_side_effects(graphiti)


# ---------------------------------------------------------------------------
# Mechanism hygiene
# ---------------------------------------------------------------------------


def test_no_menhir_imports_in_d5_mechanism():
    """Structural check: bisection/pre-resolution code must not import Menhir."""
    repo_root = Path(__file__).resolve().parents[1]
    for module_file in (
        repo_root / 'graphiti_core' / 'node_pre_resolution.py',
        repo_root / 'graphiti_core' / 'errors.py',
    ):
        source = module_file.read_text(encoding='utf-8')
        assert 'menhir' not in source.lower()
    node_operations_path = (
        repo_root / 'graphiti_core' / 'utils' / 'maintenance' / 'node_operations.py'
    )
    source = node_operations_path.read_text(encoding='utf-8')
    assert 'menhir' not in source.lower()


def test_exception_is_public_graphiti_error():
    from graphiti_core.errors import GraphitiError

    assert issubclass(GraphitiRequestTooLargeError, GraphitiError)
