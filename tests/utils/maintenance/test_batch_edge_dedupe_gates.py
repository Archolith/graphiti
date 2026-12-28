"""New F10 tests for the batch gate and the precomputed-decision plumbing (U3).

Every gate test drives ``resolve_extracted_edges(..., batch_edge_dedupe=True)`` with two
edges that both need the model, then checks which prompt was used. A positive control shows
the batch prompt is used once when nothing special is set. Each test states in a comment how
it fails without the unit it covers. Offline: search, embeddings, subtype classification and
timestamps are stubbed by the shared helpers.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import graphiti_core.graphiti as graphiti_module
from graphiti_core.edges import EntityEdge
from graphiti_core.llm_client.decisions_client_base import DecisionsClientBase
from graphiti_core.llm_client.llm_runtime import LLMRuntime
from graphiti_core.llm_client.prompt_config import (
    LLMModel,
    LLMPromptOverrides,
    LLMTransport,
    PromptRoutes,
)
from graphiti_core.nodes import EntityNode
from graphiti_core.prompts.dedupe_edges import DefaultDedupeEdgesPrompts, EdgeDuplicate
from graphiti_core.prompts.lib import DefaultChatPromptLibrary, create_prompt_library
from graphiti_core.prompts.models import ChatPrompt, Message
from graphiti_core.utils.maintenance import edge_operations as edge_ops
from graphiti_core.utils.maintenance.edge_operations import (
    EdgeDecision,
    decide_edge_against_candidates,
    resolve_extracted_edges,
)
from tests.graphiti_test_helpers import make_bare_graphiti
from tests.utils.maintenance.batch_edge_dedupe_helpers import (
    BATCH,
    GROUP,
    SINGLE,
    RecordingLLM,
    SearchStub,
    install,
    install_runtime,
    make_edge,
    make_episode,
    make_nodes,
    transport_for,
    ts,
)


def _static_prompt(label: str) -> ChatPrompt:
    return ChatPrompt.from_messages(
        [
            Message(role='system', content=f'system {label}'),
            Message(role='user', content=f'user {label}'),
        ]
    )


class _RecordingBuilder:
    """Prompt override builder: records its calls and returns a fixed prompt."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.calls: list[str] = []

    def __call__(self, context: dict[str, Any]) -> ChatPrompt:
        self.calls.append(self.label)
        return _static_prompt(self.label)


def _two_empty_answers(_messages: list[Any]) -> dict[str, Any]:
    """A valid batch answer for a chunk of two requests."""
    return {
        'edge_resolutions': [
            {'request_id': 0, 'duplicate_facts': [], 'contradicted_facts': []},
            {'request_id': 1, 'duplicate_facts': [], 'contradicted_facts': []},
        ]
    }


def _model(
    llm: Any,
    *,
    model_id: str = 'test-model',
    transport: LLMTransport[Any] | None = None,
    prompt_overrides: LLMPromptOverrides | None = None,
) -> LLMModel:
    return LLMModel(
        id=model_id,
        transport=transport if transport is not None else transport_for(llm),
        prompt_overrides=prompt_overrides,
    )


def _runtime(
    llm: Any,
    *,
    model: LLMModel | None = None,
    routes: PromptRoutes | None = None,
    prompt_overrides: LLMPromptOverrides | None = None,
    library: Any = None,
) -> LLMRuntime:
    return LLMRuntime(
        model=model if model is not None else _model(llm),
        routes=routes,
        prompt_overrides=prompt_overrides,
        library=library,
    )


async def _resolve_gated(
    monkeypatch: pytest.MonkeyPatch,
    llm: RecordingLLM,
    *,
    runtime: LLMRuntime | None = None,
    library: Any = None,
) -> Any:
    """Resolve two edges that both need the model, with the option on."""
    e0 = make_edge('e0', 'a', 'b', 'NEW ZERO', valid_at=ts(2026, 6, 1))
    e1 = make_edge('e1', 'c', 'd', 'NEW ONE', valid_at=ts(2026, 6, 1))
    c0 = make_edge('c0', 'a', 'b', 'OLD ZERO', valid_at=ts(2025, 1, 1))
    c1 = make_edge('c1', 'c', 'd', 'OLD ONE', valid_at=ts(2025, 1, 1))
    search = SearchStub(pair={e0.fact: [c0], e1.fact: [c1]})
    if runtime is None:
        clients = install(monkeypatch, search, llm, library=library)
    else:
        clients = install_runtime(monkeypatch, search, runtime)
    resolved, _invalidated, _new = await resolve_extracted_edges(
        clients,
        [e0, e1],
        make_episode(),
        make_nodes('a', 'b', 'c', 'd'),
        {},
        {},
        batch_edge_dedupe=True,
    )
    return resolved


def _assert_per_edge_used(llm: RecordingLLM, resolved: Any) -> None:
    assert llm.names == [SINGLE, SINGLE]
    assert BATCH not in llm.names
    assert [edge.uuid for edge in resolved] == ['e0', 'e1']


def _assert_batch_used_once(llm: RecordingLLM, resolved: Any) -> None:
    assert llm.names == [BATCH]
    assert SINGLE not in llm.names
    assert [edge.uuid for edge in resolved] == ['e0', 'e1']


class _GroupLibrary:
    """Duck-typed library: the default groups, except a custom ``dedupe_edges`` group."""

    def __init__(self, dedupe_edges: Any) -> None:
        self._defaults = DefaultChatPromptLibrary()
        self._group = dedupe_edges

    def __getattr__(self, name: str) -> Any:
        if name == 'dedupe_edges':
            return self._group
        return getattr(self._defaults, name)


class _SubclassSingleOnly(DefaultDedupeEdgesPrompts):
    """A default-group subclass that overrides only ``resolve_edge``."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def resolve_edge(self, context: dict[str, Any]) -> ChatPrompt:
        self.calls.append(SINGLE)
        return _static_prompt('subclass single')


class _SubclassBoth(_SubclassSingleOnly):
    """The same subclass with its own ``resolve_edges_batch``."""

    def resolve_edges_batch(self, context: dict[str, Any]) -> ChatPrompt:
        self.calls.append(BATCH)
        return _static_prompt('subclass batch')


class _DuckSingleOnly:
    """A duck-typed group (not a ``DedupeEdgesPrompts``) with only ``resolve_edge``."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def resolve_edge(self, context: dict[str, Any]) -> ChatPrompt:
        self.calls.append(SINGLE)
        return _static_prompt('duck single')


class _DuckBoth(_DuckSingleOnly):
    """A duck-typed group that also provides ``resolve_edges_batch``."""

    def resolve_edges_batch(self, context: dict[str, Any]) -> ChatPrompt:
        self.calls.append(BATCH)
        return _static_prompt('duck batch')


class _DecisionRecordingClient(RecordingLLM, DecisionsClientBase):
    """``RecordingLLM``'s recording behaviour on a real ``DecisionsClientBase`` subclass."""

    provider = 'test'
    _input_too_long_signal = ValueError

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: Any = None,
        max_tokens: int = 0,
        model_size: Any = None,
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def _parse_payload(self, payload: Any) -> tuple[str, str, dict[str, dict[str, Any]]]:
        raise NotImplementedError

    def _unsupported_prompt_error(self, prompt_name: str | None) -> ValueError:
        return ValueError(f'unsupported prompt {prompt_name}')

    def _model_not_set_error(self) -> ValueError:
        return ValueError('model not set')

    def _single_question_too_long_error(self) -> Exception:
        return RuntimeError('question too long')

    async def _post_for_fit(
        self,
        instructions: str,
        state: str,
        questions: dict[str, dict[str, Any]],
        model: str,
    ) -> dict[str, Any]:
        raise NotImplementedError


# --- positive control ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_untouched_runtime_uses_the_batch_prompt_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if the two edges that need the model stop being batched by default.
    llm = RecordingLLM()
    resolved = await _resolve_gated(monkeypatch, llm)
    _assert_batch_used_once(llm, resolved)


# --- a. routed models differ ---------------------------------------------------------


@pytest.mark.asyncio
async def test_route_with_other_model_id_for_resolve_edge_disables_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if the route check compares only the transport (or ignores routes): batch would be used.
    llm = RecordingLLM()
    transport = transport_for(llm)
    runtime = _runtime(
        llm,
        model=_model(llm, model_id='model-a', transport=transport),
        routes=PromptRoutes(
            dedupe_edges=PromptRoutes.DedupeEdges(
                resolve_edge=_model(llm, model_id='model-b', transport=transport)
            )
        ),
    )
    resolved = await _resolve_gated(monkeypatch, llm, runtime=runtime)
    _assert_per_edge_used(llm, resolved)


@pytest.mark.asyncio
async def test_route_with_same_model_id_on_other_transport_disables_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if the route check compares model ids only: batch would be used across two transports.
    llm = RecordingLLM()
    runtime = _runtime(
        llm,
        model=_model(llm, model_id='same-model', transport=transport_for(llm)),
        routes=PromptRoutes(
            dedupe_edges=PromptRoutes.DedupeEdges(
                resolve_edge=_model(llm, model_id='same-model', transport=transport_for(llm))
            )
        ),
    )
    resolved = await _resolve_gated(monkeypatch, llm, runtime=runtime)
    _assert_per_edge_used(llm, resolved)


# --- b. LLMModel.prompt_overrides ----------------------------------------------------


@pytest.mark.asyncio
async def test_model_override_of_resolve_edge_only_disables_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if a model override of the single-edge prompt is bypassed by the batch call.
    llm = RecordingLLM()
    single = _RecordingBuilder('model single')
    model = _model(
        llm,
        prompt_overrides=LLMPromptOverrides(
            dedupe_edges=LLMPromptOverrides.DedupeEdges(resolve_edge=single)
        ),
    )
    resolved = await _resolve_gated(monkeypatch, llm, runtime=_runtime(llm, model=model))
    _assert_per_edge_used(llm, resolved)
    assert single.calls == ['model single', 'model single']


@pytest.mark.asyncio
async def test_model_override_of_both_prompts_keeps_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if overriding the batch prompt as well does not re-enable batching.
    llm = RecordingLLM(batch=_two_empty_answers)
    single = _RecordingBuilder('model single')
    batch = _RecordingBuilder('model batch')
    model = _model(
        llm,
        prompt_overrides=LLMPromptOverrides(
            dedupe_edges=LLMPromptOverrides.DedupeEdges(
                resolve_edge=single, resolve_edges_batch=batch
            )
        ),
    )
    resolved = await _resolve_gated(monkeypatch, llm, runtime=_runtime(llm, model=model))
    _assert_batch_used_once(llm, resolved)
    # The batch call used the batch override builder, not the single one.
    assert batch.calls == ['model batch']
    assert single.calls == []


# --- c. LLMRuntime.prompt_overrides --------------------------------------------------


@pytest.mark.asyncio
async def test_runtime_override_of_resolve_edge_only_disables_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if a runtime override of the single-edge prompt is bypassed by the batch call.
    llm = RecordingLLM()
    single = _RecordingBuilder('runtime single')
    runtime = _runtime(
        llm,
        prompt_overrides=LLMPromptOverrides(
            dedupe_edges=LLMPromptOverrides.DedupeEdges(resolve_edge=single)
        ),
    )
    resolved = await _resolve_gated(monkeypatch, llm, runtime=runtime)
    _assert_per_edge_used(llm, resolved)
    assert single.calls == ['runtime single', 'runtime single']


@pytest.mark.asyncio
async def test_runtime_override_of_both_prompts_keeps_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if overriding the batch prompt as well does not re-enable batching.
    llm = RecordingLLM(batch=_two_empty_answers)
    single = _RecordingBuilder('runtime single')
    batch = _RecordingBuilder('runtime batch')
    runtime = _runtime(
        llm,
        prompt_overrides=LLMPromptOverrides(
            dedupe_edges=LLMPromptOverrides.DedupeEdges(
                resolve_edge=single, resolve_edges_batch=batch
            )
        ),
    )
    resolved = await _resolve_gated(monkeypatch, llm, runtime=runtime)
    _assert_batch_used_once(llm, resolved)
    assert batch.calls == ['runtime batch']
    assert single.calls == []


# --- d. prompt library groups --------------------------------------------------------


@pytest.mark.asyncio
async def test_library_override_of_resolve_edge_only_disables_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if the _OverrideGroup proxy hides the single-edge override from the gate.
    llm = RecordingLLM()
    single = _RecordingBuilder('library single')
    library = create_prompt_library({'dedupe_edges': {'resolve_edge': single}})
    resolved = await _resolve_gated(monkeypatch, llm, library=library)
    _assert_per_edge_used(llm, resolved)
    assert single.calls == ['library single', 'library single']


@pytest.mark.asyncio
async def test_library_override_of_batch_keeps_batch_and_uses_the_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if a library that supplies its own batch builder is still treated as unbatchedable.
    llm = RecordingLLM(batch=_two_empty_answers)
    batch = _RecordingBuilder('library batch')
    library = create_prompt_library({'dedupe_edges': {'resolve_edges_batch': batch}})
    resolved = await _resolve_gated(monkeypatch, llm, library=library)
    _assert_batch_used_once(llm, resolved)
    assert batch.calls == ['library batch']


@pytest.mark.asyncio
async def test_subclass_overriding_resolve_edge_only_disables_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if a default-group subclass overriding resolve_edge is still called default.
    llm = RecordingLLM()
    group = _SubclassSingleOnly()
    resolved = await _resolve_gated(monkeypatch, llm, library=_GroupLibrary(group))
    _assert_per_edge_used(llm, resolved)
    assert group.calls == [SINGLE, SINGLE]


@pytest.mark.asyncio
async def test_subclass_with_own_batch_builder_keeps_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if a subclass that defines its own batch builder is still treated as unbatchedable.
    llm = RecordingLLM(batch=_two_empty_answers)
    group = _SubclassBoth()
    resolved = await _resolve_gated(monkeypatch, llm, library=_GroupLibrary(group))
    _assert_batch_used_once(llm, resolved)
    assert group.calls == [BATCH]


@pytest.mark.asyncio
async def test_duck_typed_group_with_only_resolve_edge_disables_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if a non-DedupeEdgesPrompts group without a batch builder is accepted as batchedable.
    llm = RecordingLLM()
    group = _DuckSingleOnly()
    resolved = await _resolve_gated(monkeypatch, llm, library=_GroupLibrary(group))
    _assert_per_edge_used(llm, resolved)
    assert group.calls == [SINGLE, SINGLE]


@pytest.mark.asyncio
async def test_duck_typed_group_with_both_builders_keeps_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if a duck-typed group providing both builders is rejected by the gate.
    llm = RecordingLLM(batch=_two_empty_answers)
    group = _DuckBoth()
    resolved = await _resolve_gated(monkeypatch, llm, library=_GroupLibrary(group))
    _assert_batch_used_once(llm, resolved)
    assert group.calls == [BATCH]


# --- e. decisions client -------------------------------------------------------------


@pytest.mark.asyncio
async def test_decisions_client_disables_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    # fails if a decisions client is offered the batch prompt it cannot answer.
    llm = _DecisionRecordingClient()
    assert isinstance(llm, DecisionsClientBase)
    runtime = _runtime(llm)
    resolved = await _resolve_gated(monkeypatch, llm, runtime=runtime)
    _assert_per_edge_used(llm, resolved)


# --- f. monkeypatched resolver functions ---------------------------------------------


@pytest.mark.asyncio
async def test_replaced_dedupe_extracted_edge_disables_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if the batch path bypasses the module's replaced _dedupe_extracted_edge.
    llm = RecordingLLM()
    calls: list[str] = []
    original = edge_ops._dedupe_extracted_edge

    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        calls.append(args[0].uuid)
        return await original(*args, **kwargs)

    monkeypatch.setattr(edge_ops, '_dedupe_extracted_edge', wrapper)
    resolved = await _resolve_gated(monkeypatch, llm)
    _assert_per_edge_used(llm, resolved)
    assert calls == ['e0', 'e1']


@pytest.mark.asyncio
async def test_replaced_decide_edge_against_candidates_disables_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if the batch path bypasses the module's replaced decide_edge_against_candidates.
    llm = RecordingLLM()
    calls: list[str] = []
    original = edge_ops.decide_edge_against_candidates

    async def wrapper(*args: Any, **kwargs: Any) -> EdgeDecision:
        calls.append(args[0].uuid)
        return await original(*args, **kwargs)

    monkeypatch.setattr(edge_ops, 'decide_edge_against_candidates', wrapper)
    resolved = await _resolve_gated(monkeypatch, llm)
    _assert_per_edge_used(llm, resolved)
    assert calls == ['e0', 'e1']


# --- precomputed decisions at unit level ---------------------------------------------


@pytest.mark.asyncio
async def test_empty_precomputed_decision_skips_the_zero_candidate_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if an empty precomputed decision is treated like no decision (returns None candidates).
    llm = RecordingLLM()
    clients = install(monkeypatch, SearchStub(), llm)
    extracted = make_edge('e0', 'a', 'b', 'NEW FACT', valid_at=ts(2026, 6, 1))
    episode = make_episode()
    empty = EdgeDuplicate(duplicate_facts=[], contradicted_facts=[])

    resolved, duplicates, candidates = await edge_ops._dedupe_extracted_edge(
        extracted, [], [], episode, None, clients=clients, precomputed_decision=empty
    )
    _, _, upstream_candidates = await edge_ops._dedupe_extracted_edge(
        extracted, [], [], episode, None, clients=clients
    )

    assert resolved is extracted
    assert duplicates == []
    assert candidates == []
    assert candidates is not None
    assert upstream_candidates is None
    assert llm.calls == []


@pytest.mark.asyncio
async def test_precomputed_decision_selects_duplicates_by_idx_and_drops_out_of_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if a precomputed decision's idx are not checked against the candidate lists.
    llm = RecordingLLM()
    clients = install(monkeypatch, SearchStub(), llm)
    extracted = make_edge('e0', 'x', 'y', 'NEW FACT')
    rel0 = make_edge('rel0', 'a', 'b', 'REL ZERO')
    rel1 = make_edge('rel1', 'a', 'b', 'REL ONE')
    inv0 = make_edge('inv0', 'c', 'd', 'INV ZERO')
    decision = EdgeDuplicate(duplicate_facts=[1, 2, -1], contradicted_facts=[0, 2, 3, -1])

    result = await decide_edge_against_candidates(
        extracted, [rel0, rel1], [inv0], clients=clients, precomputed_decision=decision
    )

    assert result.exact_match is None
    assert [edge.uuid for edge in result.duplicates] == ['rel1']
    assert [edge.uuid for edge in result.contradicted] == ['rel0', 'inv0']
    assert llm.calls == []


@pytest.mark.asyncio
async def test_precomputed_decision_kwarg_passed_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if _dedupe_extracted_edge passes precomputed_decision=None on a plain call.
    llm = RecordingLLM()
    clients = install(monkeypatch, SearchStub(), llm)
    recorded: list[dict[str, Any]] = []

    async def fake_decide(*args: Any, **kwargs: Any) -> EdgeDecision:
        recorded.append(dict(kwargs))
        return EdgeDecision()

    monkeypatch.setattr(edge_ops, 'decide_edge_against_candidates', fake_decide)
    extracted = make_edge('e0', 'a', 'b', 'NEW FACT')
    related = [make_edge('rel0', 'a', 'b', 'OLD FACT')]
    episode = make_episode()
    decision = EdgeDuplicate(duplicate_facts=[], contradicted_facts=[])

    await edge_ops._dedupe_extracted_edge(extracted, related, [], episode, None, clients=clients)
    await edge_ops._dedupe_extracted_edge(
        extracted, related, [], episode, None, clients=clients, precomputed_decision=decision
    )

    assert len(recorded) == 2
    assert 'precomputed_decision' not in recorded[0]
    assert recorded[1]['precomputed_decision'] is decision


# --- serial add_episode --------------------------------------------------------------


def _stub_serial_extraction(monkeypatch: pytest.MonkeyPatch, edges: list[EntityEdge]) -> None:
    """Replace graphiti_module's extraction and save steps with doubles."""
    node_a = EntityNode(uuid='source_uuid', name='Alice', group_id=GROUP, labels=['Entity'])
    node_b = EntityNode(uuid='target_uuid', name='Bob', group_id=GROUP, labels=['Entity'])
    index_map = {node_a.uuid: [0], node_b.uuid: [0]}
    monkeypatch.setattr(
        graphiti_module, 'extract_nodes', AsyncMock(return_value=([node_a, node_b], index_map))
    )
    monkeypatch.setattr(graphiti_module, 'classify_entity_subtypes', AsyncMock(return_value=None))
    monkeypatch.setattr(
        graphiti_module,
        'resolve_extracted_nodes',
        AsyncMock(return_value=([node_a, node_b], {}, [])),
    )
    monkeypatch.setattr(graphiti_module, 'extract_edges', AsyncMock(return_value=(edges, [])))
    monkeypatch.setattr(
        graphiti_module,
        'extract_attributes_from_nodes',
        AsyncMock(side_effect=lambda clients, nodes, *args, **kwargs: nodes),
    )
    monkeypatch.setattr(graphiti_module, 'add_nodes_and_edges_bulk', AsyncMock(return_value=None))


@pytest.mark.asyncio
@pytest.mark.parametrize('batch_edge_dedupe', [True, False], ids=['option_on', 'default_off'])
async def test_serial_add_episode_uses_batch_prompt_only_when_option_is_on(
    monkeypatch: pytest.MonkeyPatch, batch_edge_dedupe: bool
) -> None:
    # fails if add_episode does not pass batch_edge_dedupe (on) or passes it when off.
    llm = RecordingLLM()
    e0 = make_edge('e0', 'source_uuid', 'target_uuid', 'NEW ZERO', valid_at=ts(2026, 6, 1))
    e1 = make_edge('e1', 'source_uuid', 'target_uuid', 'NEW ONE', valid_at=ts(2026, 6, 1))
    c0 = make_edge('c0', 'source_uuid', 'target_uuid', 'OLD ZERO', valid_at=ts(2025, 1, 1))
    c1 = make_edge('c1', 'source_uuid', 'target_uuid', 'OLD ONE', valid_at=ts(2025, 1, 1))
    search = SearchStub(pair={e0.fact: [c0], e1.fact: [c1]})
    clients = install_runtime(monkeypatch, search, _runtime(llm))
    _stub_serial_extraction(monkeypatch, [e0, e1])

    graphiti = make_bare_graphiti()
    graphiti.clients = clients
    graphiti.driver = clients.driver
    graphiti.store_raw_episode_content = True
    graphiti.batch_edge_dedupe = batch_edge_dedupe
    graphiti.tracer = MagicMock()
    graphiti._resolve_request_scope = MagicMock(
        side_effect=lambda group_id: (group_id, graphiti.driver, graphiti.clients)
    )
    graphiti.retrieve_episodes = AsyncMock(return_value=[])

    await graphiti.add_episode(
        name='episode',
        episode_body='Alice lives in Rome',
        source_description='test',
        reference_time=ts(2026, 6, 1),
        group_id=GROUP,
    )

    if batch_edge_dedupe:
        assert llm.names == [BATCH]
    else:
        assert llm.names == [SINGLE, SINGLE]
        assert BATCH not in llm.names
