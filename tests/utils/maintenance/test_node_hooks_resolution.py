"""Node-resolution hooks: candidate filter, identity gate, pre-resolution, bisection.

These tests cover what the ported fork suites do not: a candidate that the filter excluded for
one node can never be chosen for it (also when the merged dedupe list shows it for another
node), a hook error is never retried by the bisection, and the real runtime delivers the
oversize error unwrapped.
"""

import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, create_model

import graphiti_core.graphiti as graphiti_module
from graphiti_core.candidate_filter import CandidateFilterContext, CandidateFilterDecision
from graphiti_core.errors import GraphitiRequestTooLargeError
from graphiti_core.graphiti import Graphiti
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.identity_gate import IdentityGateContext, IdentityGateDecision
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.llm_runtime import LLMRuntime
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.llm_client.prompt_config import LLMTransport
from graphiti_core.llm_client.request_guard import LLMRequestContext, RequestGuard
from graphiti_core.node_pre_resolution import (
    NodePreResolutionContext,
    PreResolutionDecision,
    PreResolutionResult,
)
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.prompts import default_chat_prompt_library
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance import node_operations
from graphiti_core.utils.maintenance.entity_type_hierarchy import PARENT_ENTITY_TYPE_ATTR
from tests.llm_runtime_helpers import make_clients_for

TOO_LARGE = GraphitiRequestTooLargeError('too large')


def _node(name: str, *specific: str) -> EntityNode:
    return EntityNode(name=name, group_id='group', labels=['Entity', *specific])


def _episode() -> EpisodicNode:
    return EpisodicNode(
        name='episode',
        group_id='group',
        source=EpisodeType.message,
        source_description='test',
        content='content',
        valid_at=utc_now(),
    )


def _make_clients() -> tuple[GraphitiClients, AsyncMock]:
    driver = MagicMock()
    driver.entity_node_ops = MagicMock()
    driver.entity_node_ops.get_by_attribute_values = AsyncMock(return_value=[])
    driver.entity_node_ops.get_by_names = AsyncMock(return_value=[])
    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    generate = AsyncMock()
    llm_client.generate_response = generate
    clients = make_clients_for(
        llm_client,
        library=default_chat_prompt_library,
        driver=driver,
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
    )
    return clients, generate


def _answer(*picks: tuple[str, int]) -> dict[str, Any]:
    """A dedupe answer: `(name, duplicate_candidate_id)` for relative ids 0, 1, ..."""
    return {
        'entity_resolutions': [
            {'id': index, 'name': name, 'duplicate_candidate_id': candidate_id}
            for index, (name, candidate_id) in enumerate(picks)
        ]
    }


def _pools(monkeypatch, pools_by_name: dict[str, list[EntityNode]]) -> None:
    """Make the candidate search return fixed pools; the lookup is not under test."""

    async def collect(clients, extracted_nodes, **kwargs):
        return [list(pools_by_name[node.name]) for node in extracted_nodes]

    monkeypatch.setattr(node_operations, 'collect_candidate_nodes', collect)


class Filter:
    """Excludes the `(extracted name, candidate name)` pairs in `excluded`."""

    def __init__(self, excluded: set[tuple[str, str]] | None = None):
        self.excluded = excluded or set()
        self.calls: list[tuple[str, str]] = []
        self.raise_on: tuple[str, str] | None = None

    async def filter_candidate(self, context: CandidateFilterContext) -> CandidateFilterDecision:
        pair = (context.extracted_node.name, context.candidate_node.name)
        self.calls.append(pair)
        if pair == self.raise_on:
            raise TOO_LARGE
        if pair in self.excluded:
            return CandidateFilterDecision.EXCLUDE
        return CandidateFilterDecision.INCLUDE


class Gate:
    def __init__(self, decision: IdentityGateDecision = IdentityGateDecision.ALLOW):
        self.decision = decision
        self.calls: list[tuple[str, str]] = []
        self.raises = False

    async def evaluate_identity_gate(self, context: IdentityGateContext) -> IdentityGateDecision:
        self.calls.append((context.extracted_node.name, context.candidate_node.name))
        if self.raises:
            raise TOO_LARGE
        return self.decision


class PreResolution:
    def __init__(self):
        self.calls: list[str] = []

    async def pre_resolve_node(self, context: NodePreResolutionContext) -> PreResolutionResult:
        self.calls.append(context.extracted_node.name)
        return PreResolutionResult(PreResolutionDecision.DEFER)


# --- U3: an excluded candidate can never be chosen ----------------------------------------


@pytest.mark.asyncio
async def test_candidate_excluded_for_a_node_is_not_chosen_when_shown_for_another(
    monkeypatch, caplog
):
    clients, generate = _make_clients()
    alpha, bravo = _node('Alpha', 'Person'), _node('Bravo')
    cand_a, cand_b = _node('Cand A'), _node('Cand B')
    _pools(monkeypatch, {'Alpha': [cand_a, cand_b], 'Bravo': [cand_b]})
    filter_hook, gate = Filter({('Alpha', 'Cand B')}), Gate()
    # The prompt lists [Cand A, Cand B]; the model answers 'Alpha is Cand B' (id 1).
    generate.return_value = _answer(('Alpha', 1), ('Bravo', -1))

    with caplog.at_level(logging.INFO, logger=node_operations.logger.name):
        nodes, uuid_map, pairs = await node_operations.resolve_extracted_nodes(
            clients,
            [alpha, bravo],
            _episode(),
            [],
            candidate_filter_hook=filter_hook,
            identity_gate_hook=gate,
        )

    assert nodes == [alpha, bravo]
    assert uuid_map[alpha.uuid] == alpha.uuid
    assert pairs == []
    assert gate.calls == []
    assert len(filter_hook.calls) == 3  # one per pool entry; no new call for the model's pick
    assert cand_b.labels == ['Entity']  # not promoted to ['Entity', 'Person']
    logged = '\n'.join(record.getMessage() for record in caplog.records)
    assert cand_b.uuid in logged and alpha.uuid in logged
    assert 'Alpha' not in logged and 'Cand B' not in logged


@pytest.mark.asyncio
@pytest.mark.parametrize('include', [True, False])
async def test_pick_never_evaluated_for_the_node_is_judged_once(monkeypatch, include):
    clients, generate = _make_clients()
    alpha, bravo = _node('Alpha', 'Person'), _node('Bravo')
    cand_a, cand_b = _node('Cand A'), _node('Cand B')
    _pools(monkeypatch, {'Alpha': [cand_a], 'Bravo': [cand_b]})
    filter_hook = Filter(set() if include else {('Alpha', 'Cand B')})
    gate = Gate()
    generate.return_value = _answer(('Alpha', 1), ('Bravo', -1))

    nodes, _, pairs = await node_operations.resolve_extracted_nodes(
        clients,
        [alpha, bravo],
        _episode(),
        [],
        candidate_filter_hook=filter_hook,
        identity_gate_hook=gate,
    )

    assert filter_hook.calls.count(('Alpha', 'Cand B')) == 1
    if include:
        assert nodes[0] is cand_b
        assert pairs == [(alpha, cand_b)]
        assert gate.calls == [('Alpha', 'Cand B')]
        assert cand_b.labels == ['Entity', 'Person']
    else:
        assert nodes[0] is alpha
        assert pairs == []
        assert gate.calls == []
        assert cand_b.labels == ['Entity']


@pytest.mark.asyncio
@pytest.mark.parametrize('include', [True, False])
async def test_the_same_holds_in_both_halves_after_a_bisection(monkeypatch, include):
    clients, generate = _make_clients()
    alpha, bravo = _node('Alpha', 'Person'), _node('Bravo')
    charlie, delta = _node('Charlie', 'Person'), _node('Delta')
    cand_a, cand_b = _node('Cand A'), _node('Cand B')
    cand_c, cand_d = _node('Cand C'), _node('Cand D')
    _pools(
        monkeypatch,
        {
            'Alpha': [cand_a, cand_b],
            'Bravo': [cand_b],
            'Charlie': [cand_c],
            'Delta': [cand_d],
        },
    )
    excluded = {('Alpha', 'Cand B')} | (set() if include else {('Charlie', 'Cand D')})
    filter_hook, gate = Filter(excluded), Gate()
    generate.side_effect = [
        TOO_LARGE,  # all four nodes in one request
        _answer(('Alpha', 1), ('Bravo', -1)),  # half 1 lists [Cand A, Cand B]
        _answer(('Charlie', 1), ('Delta', -1)),  # half 2 lists [Cand C, Cand D]
    ]

    nodes, _, pairs = await node_operations.resolve_extracted_nodes(
        clients,
        [alpha, bravo, charlie, delta],
        _episode(),
        [],
        candidate_filter_hook=filter_hook,
        identity_gate_hook=gate,
    )

    assert generate.await_count == 3
    assert nodes[0] is alpha  # excluded for Alpha in the first half
    assert cand_b.labels == ['Entity']
    assert filter_hook.calls.count(('Charlie', 'Cand D')) == 1
    if include:
        assert nodes[2] is cand_d
        assert pairs == [(charlie, cand_d)]
        assert gate.calls == [('Charlie', 'Cand D')]
        assert cand_d.labels == ['Entity', 'Person']
    else:
        assert nodes[2] is charlie
        assert pairs == []
        assert gate.calls == []
        assert cand_d.labels == ['Entity']


@pytest.mark.asyncio
async def test_without_a_filter_a_pick_from_another_nodes_pool_resolves_as_in_upstream(
    monkeypatch,
):
    clients, generate = _make_clients()
    alpha, bravo = _node('Alpha', 'Person'), _node('Bravo')
    cand_a, cand_b = _node('Cand A'), _node('Cand B')
    _pools(monkeypatch, {'Alpha': [cand_a], 'Bravo': [cand_b]})
    generate.return_value = _answer(('Alpha', 1), ('Bravo', -1))

    nodes, _, _ = await node_operations.resolve_extracted_nodes(
        clients, [alpha, bravo], _episode(), []
    )

    assert nodes[0] is cand_b
    assert cand_b.labels == ['Entity', 'Person']


# --- VETO ---------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('decision', 'merged'),
    [(IdentityGateDecision.VETO, False), (IdentityGateDecision.ALLOW, True)],
)
async def test_veto_leaves_the_candidate_unchanged(monkeypatch, decision, merged):
    clients, generate = _make_clients()
    alpha = _node('Alpha', 'Person')
    alpha.attributes = {'age': 3}
    candidate = _node('Cand A')
    _pools(monkeypatch, {'Alpha': [candidate]})
    generate.return_value = _answer(('Alpha', 0))

    nodes, uuid_map, pairs = await node_operations.resolve_extracted_nodes(
        clients, [alpha], _episode(), [], identity_gate_hook=Gate(decision)
    )

    if merged:
        assert nodes == [candidate]
        assert candidate.labels == ['Entity', 'Person']
        assert candidate.attributes == {'age': 3}
    else:
        assert nodes == [alpha]
        assert uuid_map == {alpha.uuid: alpha.uuid}
        assert pairs == []
        assert candidate.labels == ['Entity']
        assert not candidate.attributes


# --- U4: a hook error is not retried by the bisection --------------------------------------


@pytest.mark.asyncio
async def test_identity_gate_that_raises_too_large_propagates_and_runs_once(monkeypatch):
    clients, generate = _make_clients()
    alpha, bravo = _node('Alpha'), _node('Bravo')
    cand_a, cand_b = _node('Cand A'), _node('Cand B')
    _pools(monkeypatch, {'Alpha': [cand_a], 'Bravo': [cand_b]})
    filter_hook, gate = Filter(), Gate()
    gate.raises = True
    generate.return_value = _answer(('Alpha', 0), ('Bravo', 1))

    with pytest.raises(GraphitiRequestTooLargeError) as error:
        await node_operations.resolve_extracted_nodes(
            clients,
            [alpha, bravo],
            _episode(),
            [],
            candidate_filter_hook=filter_hook,
            identity_gate_hook=gate,
        )

    assert error.value is TOO_LARGE
    assert generate.await_count == 1  # no bisection retry
    assert gate.calls == [('Alpha', 'Cand A')]
    assert filter_hook.calls == [('Alpha', 'Cand A'), ('Bravo', 'Cand B')]
    assert cand_a.labels == ['Entity']


@pytest.mark.asyncio
async def test_filter_that_raises_too_large_for_a_pick_propagates_and_runs_once(monkeypatch):
    clients, generate = _make_clients()
    alpha, bravo = _node('Alpha'), _node('Bravo')
    cand_a, cand_b = _node('Cand A'), _node('Cand B')
    _pools(monkeypatch, {'Alpha': [cand_a], 'Bravo': [cand_b]})
    filter_hook, gate = Filter(), Gate()
    filter_hook.raise_on = ('Alpha', 'Cand B')  # only the late judgement of the pick raises
    generate.return_value = _answer(('Alpha', 1), ('Bravo', -1))

    with pytest.raises(GraphitiRequestTooLargeError):
        await node_operations.resolve_extracted_nodes(
            clients,
            [alpha, bravo],
            _episode(),
            [],
            candidate_filter_hook=filter_hook,
            identity_gate_hook=gate,
        )

    assert generate.await_count == 1
    assert filter_hook.calls.count(('Alpha', 'Cand B')) == 1
    assert gate.calls == []


@pytest.mark.asyncio
async def test_each_hook_runs_once_per_node_when_the_request_is_bisected(monkeypatch):
    clients, generate = _make_clients()
    nodes = [_node('Alpha'), _node('Bravo')]
    cands = [_node('Cand A'), _node('Cand B')]
    _pools(monkeypatch, {'Alpha': [cands[0]], 'Bravo': [cands[1]]})
    filter_hook, gate, pre = Filter(), Gate(), PreResolution()
    generate.side_effect = [TOO_LARGE, _answer(('Alpha', 0)), _answer(('Bravo', 0))]

    await node_operations.resolve_extracted_nodes(
        clients,
        nodes,
        _episode(),
        [],
        candidate_filter_hook=filter_hook,
        identity_gate_hook=gate,
        node_pre_resolution_hook=pre,
    )

    assert pre.calls == ['Alpha', 'Bravo']
    assert filter_hook.calls == [('Alpha', 'Cand A'), ('Bravo', 'Cand B')]
    assert gate.calls == [('Alpha', 'Cand A'), ('Bravo', 'Cand B')]


class _Completions:
    """The provider side of a real `OpenAIGenericClient`: replies from a queue."""

    def __init__(self, contents: list[str]):
        self.contents = list(contents)
        self.create_calls: list[dict] = []

    async def create(self, **kwargs):
        self.create_calls.append(kwargs)
        content = self.contents.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class _Ceiling:
    """A request ceiling that is tiny for the first `tiny_calls` requests, then none."""

    def __init__(self, tiny_calls: int | None):
        self.tiny_calls = tiny_calls
        self.contexts: list[LLMRequestContext] = []

    async def resolve_request_ceiling(self, context: LLMRequestContext) -> int | None:
        self.contexts.append(context)
        if self.tiny_calls is None or len(self.contexts) <= self.tiny_calls:
            return 10
        return None


def _real_runtime_clients(ceiling: _Ceiling, contents: list[str]):
    completions = _Completions(contents)
    client = OpenAIGenericClient(
        config=LLMConfig(api_key='test', model='test-model'),
        client=SimpleNamespace(
            chat=SimpleNamespace(completions=completions), base_url='http://127.0.0.1:8080/v1'
        ),
        request_guard=RequestGuard(ceiling_resolver=ceiling),
    )
    runtime = LLMRuntime(model=LLMTransport(client).model('test-model'))
    clients = GraphitiClients.model_construct(
        llm_runtime=runtime, driver=MagicMock(), embedder=MagicMock(), cross_encoder=MagicMock()
    )
    return clients, completions


@pytest.mark.asyncio
async def test_real_runtime_oversize_error_reaches_the_bisection_unwrapped(monkeypatch):
    ceiling = _Ceiling(tiny_calls=1)
    clients, completions = _real_runtime_clients(
        ceiling,
        [
            '{"entity_resolutions": [{"id": 0, "name": "Alpha", "duplicate_candidate_id": 0}]}',
            '{"entity_resolutions": [{"id": 0, "name": "Bravo", "duplicate_candidate_id": -1}]}',
        ],
    )
    alpha, bravo = _node('Alpha'), _node('Bravo')
    cand_a, cand_b = _node('Cand A'), _node('Cand B')
    _pools(monkeypatch, {'Alpha': [cand_a], 'Bravo': [cand_b]})

    nodes, _, _ = await node_operations.resolve_extracted_nodes(
        clients, [alpha, bravo], _episode(), []
    )

    assert len(ceiling.contexts) == 3  # the full request, then one for each half
    assert len(completions.create_calls) == 2  # the rejected one never left the process
    assert nodes == [cand_a, bravo]


@pytest.mark.asyncio
async def test_real_runtime_singleton_still_too_large_raises_the_public_error(monkeypatch):
    ceiling = _Ceiling(tiny_calls=None)
    clients, completions = _real_runtime_clients(ceiling, [])
    alpha, bravo = _node('Alpha'), _node('Bravo')
    _pools(monkeypatch, {'Alpha': [_node('Cand A')], 'Bravo': [_node('Cand B')]})

    with pytest.raises(GraphitiRequestTooLargeError) as error:
        await node_operations.resolve_extracted_nodes(clients, [alpha, bravo], _episode(), [])

    assert type(error.value) is GraphitiRequestTooLargeError
    assert len(ceiling.contexts) == 2  # full, then the first singleton half
    assert completions.create_calls == []


# --- U5: a materialized endpoint node goes through all three hooks ----------------------------


@pytest.mark.asyncio
async def test_materialized_endpoint_node_goes_through_all_three_hooks(monkeypatch):
    clients, generate = _make_clients()
    endpoint = _node('Endpoint')
    cand = _node('Cand E')
    _pools(monkeypatch, {'Endpoint': [cand]})
    filter_hook, gate, pre = Filter(), Gate(), PreResolution()
    generate.return_value = _answer(('Endpoint', 0))

    graphiti = Graphiti.__new__(Graphiti)
    graphiti.identity_gate_hook = gate
    graphiti.candidate_filter_hook = filter_hook
    graphiti.node_pre_resolution_hook = pre
    monkeypatch.setattr(graphiti_module, 'extract_edges', AsyncMock(return_value=([], [endpoint])))
    monkeypatch.setattr(
        graphiti_module, 'resolve_extracted_edges', AsyncMock(return_value=([], [], []))
    )
    nodes: list[EntityNode] = []
    uuid_map: dict[str, str] = {}

    await graphiti._extract_and_resolve_edges(
        _episode(), [], [], {}, 'group', None, nodes, uuid_map, clients=clients
    )

    assert pre.calls == ['Endpoint']
    assert filter_hook.calls == [('Endpoint', 'Cand E')]
    assert gate.calls == [('Endpoint', 'Cand E')]
    assert nodes == [cand]
    assert uuid_map[endpoint.uuid] == cand.uuid


# --- subtyped entity types ------------------------------------------------------------------


def _typed(name: str, parent: str | None) -> type[BaseModel]:
    model = create_model(name)
    setattr(model, PARENT_ENTITY_TYPE_ATTR, parent)
    return model


@pytest.mark.asyncio
async def test_allowed_merge_promotes_labels_as_without_hooks(monkeypatch):
    entity_types = {'Person': _typed('Person', None), 'Employee': _typed('Employee', 'Person')}
    promoted: list[Any] = []
    real_promote = node_operations.promote_resolved_node

    def spy(extracted, resolved, types=None, **kwargs):
        promoted.append(types)
        return real_promote(extracted, resolved, types, **kwargs)

    monkeypatch.setattr(node_operations, 'promote_resolved_node', spy)

    async def run(**hooks):
        clients, generate = _make_clients()
        alpha = _node('Alpha', 'Person', 'Employee')
        candidate = _node('Cand A', 'Person')
        _pools(monkeypatch, {'Alpha': [candidate]})
        generate.return_value = _answer(('Alpha', 0))
        nodes, _, _ = await node_operations.resolve_extracted_nodes(
            clients, [alpha], _episode(), [], entity_types, **hooks
        )
        assert nodes == [candidate]
        return candidate.labels

    plain = await run()
    gated = await run(identity_gate_hook=Gate(), candidate_filter_hook=Filter())

    assert plain == gated == ['Entity', 'Person', 'Employee']
    assert promoted == [entity_types, entity_types]
