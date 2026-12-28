"""Regression tests for the PR #34 review fixes (F10), ported to the 1.0.1 APIs.

Each test names the review finding it covers. The fork's
``test_batch_prompt_rules_match_resolve_edge`` lives in
``tests/prompts/test_dedupe_edges_batch_prompt.py``.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from graphiti_core.edge_expiry import EdgeExpiryContext, EdgeExpiryDecision
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import GraphitiRequestTooLargeError
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.ingestion.change_set import ResolutionTrace
from graphiti_core.llm_client.errors import (
    EmptyResponseError,
    OutputTruncatedError,
    RateLimitError,
    RefusalError,
)
from graphiti_core.prompts import dedupe_edges
from graphiti_core.prompts.dedupe_edges import EdgeDuplicateBatch
from graphiti_core.prompts.lib import (
    PROMPT_GROUPS,
    default_chat_prompt_library,
    validate_prompt_library,
)
from graphiti_core.prompts.models import ChatPrompt
from graphiti_core.utils.maintenance import edge_operations as edge_ops
from graphiti_core.utils.maintenance.edge_operations import (
    EdgeDecision,
    _can_batch_edge_dedupe,
    _resolve_edge_dedupe_chunk,
    resolve_extracted_edges,
)
from tests.utils.maintenance.batch_edge_dedupe_helpers import (
    BATCH,
    SINGLE,
    RecordingLLM,
    SearchStub,
    install,
    make_edge,
    make_episode,
    make_nodes,
    ts,
)


def _clients(
    monkeypatch: pytest.MonkeyPatch, search: SearchStub, llm: RecordingLLM
) -> GraphitiClients:
    """``install`` plus the driver, embedder and tracer stubs ``resolve_extracted_edges`` reads."""
    clients = install(monkeypatch, search, llm)
    return clients.model_copy(
        update={
            'driver': MagicMock(),
            'embedder': MagicMock(),
            'cross_encoder': MagicMock(),
            'tracer': MagicMock(),
        }
    )


class _RecordingExpiryHook:
    def __init__(self) -> None:
        self.contexts: list[EdgeExpiryContext] = []

    async def decide_edge_expiry(self, context: EdgeExpiryContext) -> EdgeExpiryDecision:
        self.contexts.append(context)
        return EdgeExpiryDecision.EXPIRE


# F1: an edge whose only candidates the prefilter drops still gets own-end expiry and the hook.
@pytest.mark.asyncio
async def test_prefilter_emptied_edge_with_own_end_is_expired_and_hook_consulted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale = make_edge(
        'stale', 'a', 'c', 'Alice used RabbitMQ', valid_at=ts(2024), invalid_at=ts(2025)
    )
    search = SearchStub(wide={'Alice uses Kafka': [stale]})
    llm = RecordingLLM()
    clients = _clients(monkeypatch, search, llm)
    hook = _RecordingExpiryHook()
    extracted = make_edge(
        'new', 'a', 'b', 'Alice uses Kafka', valid_at=ts(2026, 6, 1), invalid_at=ts(2026, 9, 1)
    )

    resolved, invalidated, _new_edges = await resolve_extracted_edges(
        clients,
        [extracted],
        make_episode(),
        make_nodes('a', 'b', 'c'),
        {},
        {},
        edge_expiry_hook=hook,
        batch_edge_dedupe=True,
    )

    assert llm.calls == []
    assert [e.uuid for e in resolved] == ['new']
    assert resolved[0].expired_at is not None
    assert [c.resolved_edge.uuid for c in hook.contexts] == ['new']
    assert invalidated == []
    assert stale.invalid_at == ts(2025)


# F1 with the switch on and one edge: the prefilter, not the single-edge path, empties it.
@pytest.mark.asyncio
async def test_single_edge_batch_path_prefilter_emptied_edge_is_expired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale = make_edge(
        'stale', 'a', 'c', 'Alice used RabbitMQ', valid_at=ts(2024), invalid_at=ts(2025)
    )
    search = SearchStub(wide={'Alice uses Kafka': [stale]})
    llm = RecordingLLM()
    clients = _clients(monkeypatch, search, llm)
    extracted = make_edge(
        'new', 'a', 'b', 'Alice uses Kafka', valid_at=ts(2026, 6, 1), invalid_at=ts(2026, 9, 1)
    )

    resolved, invalidated, _new_edges = await resolve_extracted_edges(
        clients,
        [extracted],
        make_episode(),
        make_nodes('a', 'b', 'c'),
        {},
        {},
        batch_edge_dedupe=True,
    )

    assert llm.calls == []
    assert [e.uuid for e in resolved] == ['new']
    assert resolved[0].expired_at is not None
    assert invalidated == []


# N1: the trace records the candidates the prefilter dropped, so commit repair skips them.
@pytest.mark.asyncio
async def test_trace_records_candidates_before_prefilter(monkeypatch: pytest.MonkeyPatch) -> None:
    stale = make_edge(
        'stale', 'a', 'c', 'Alice used RabbitMQ', valid_at=ts(2024), invalid_at=ts(2025)
    )
    search = SearchStub(wide={'Alice uses Kafka': [stale]})
    llm = RecordingLLM()
    clients = _clients(monkeypatch, search, llm)
    trace = ResolutionTrace()

    await resolve_extracted_edges(
        clients,
        [make_edge('new', 'a', 'b', 'Alice uses Kafka', valid_at=ts(2026, 6, 1))],
        make_episode(),
        make_nodes('a', 'b', 'c'),
        {},
        {},
        trace=trace,
        batch_edge_dedupe=True,
    )

    # The candidate was dropped before the model saw it, yet the trace still lists it.
    assert llm.calls == []
    assert trace.seen_invalidation_candidates == {'new': ['stale']}


# F2 / F14: malformed batch entries fail validation instead of being coerced or dropped.
@pytest.mark.parametrize(
    'entry',
    [
        {'request_id': 0},
        {'request_id': 0, 'duplicate_facts': [1.7], 'contradicted_facts': []},
        {'request_id': 0, 'duplicate_facts': [], 'contradicted_facts': '2'},
        {'request_id': 2.9, 'duplicate_facts': [], 'contradicted_facts': []},
        {'request_id': None, 'duplicate_facts': [], 'contradicted_facts': []},
        'junk',
    ],
)
def test_batch_response_rejects_malformed_entries(entry: Any) -> None:
    with pytest.raises(ValidationError):
        EdgeDuplicateBatch(edge_resolutions=[entry])


def _chunk_inputs() -> tuple[list[EntityEdge], list[list[EntityEdge]], list[list[EntityEdge]]]:
    extracted = [
        make_edge('e0', 'a', 'b', 'New A', valid_at=ts(2026, 6, 1)),
        make_edge('e1', 'a', 'c', 'New B', valid_at=ts(2026, 6, 1)),
    ]
    related = [[make_edge('ca', 'a', 'b', 'Old A', valid_at=ts(2025))], []]
    existing = [[], [make_edge('cb', 'a', 'd', 'Old B', valid_at=ts(2025))]]
    return extracted, related, existing


def _chunk_clients(
    monkeypatch: pytest.MonkeyPatch, batch: Any
) -> tuple[GraphitiClients, RecordingLLM]:
    llm = RecordingLLM(batch=batch)
    return install(monkeypatch, SearchStub(), llm), llm


def _assert_no_fact_text(log_text: str) -> None:
    for fact in ('New A', 'New B', 'Old A', 'Old B'):
        assert fact not in log_text, fact


# F2 through the chunk: an omitted field rejects the chunk rather than meaning "no decision".
@pytest.mark.asyncio
async def test_batch_chunk_with_missing_fields_falls_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    extracted, related, existing = _chunk_inputs()

    def batch(_messages: list[Any]) -> dict[str, Any]:
        return {
            'edge_resolutions': [
                {'request_id': 0},
                {'request_id': 1, 'duplicate_facts': [], 'contradicted_facts': []},
            ]
        }

    clients, _llm = _chunk_clients(monkeypatch, batch)

    with caplog.at_level(logging.WARNING):
        result = await _resolve_edge_dedupe_chunk(clients, [0, 1], extracted, related, existing)

    assert result is None
    assert caplog.records
    _assert_no_fact_text(caplog.text)


# F4: an idx outside a request's own range rejects the chunk.
@pytest.mark.parametrize(
    'resolutions',
    [
        # Request 1 has no duplicate candidates, so duplicate idx 0 belongs to another request.
        [
            {'request_id': 0, 'duplicate_facts': [], 'contradicted_facts': []},
            {'request_id': 1, 'duplicate_facts': [0], 'contradicted_facts': []},
        ],
        # Request 0 has one candidate in total; contradicted idx 1 is out of range.
        [
            {'request_id': 0, 'duplicate_facts': [], 'contradicted_facts': [1]},
            {'request_id': 1, 'duplicate_facts': [], 'contradicted_facts': []},
        ],
        [
            {'request_id': 0, 'duplicate_facts': [-1], 'contradicted_facts': []},
            {'request_id': 1, 'duplicate_facts': [], 'contradicted_facts': []},
        ],
    ],
)
@pytest.mark.asyncio
async def test_batch_chunk_out_of_range_idx_falls_back(
    monkeypatch: pytest.MonkeyPatch, resolutions: list[dict[str, Any]]
) -> None:
    extracted, related, existing = _chunk_inputs()
    clients, _llm = _chunk_clients(monkeypatch, lambda _messages: {'edge_resolutions': resolutions})

    assert await _resolve_edge_dedupe_chunk(clients, [0, 1], extracted, related, existing) is None


@pytest.mark.asyncio
async def test_batch_chunk_in_range_answers_are_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extracted, related, existing = _chunk_inputs()

    def batch(_messages: list[Any]) -> dict[str, Any]:
        return {
            'edge_resolutions': [
                {'request_id': 0, 'duplicate_facts': [0], 'contradicted_facts': []},
                {'request_id': 1, 'duplicate_facts': [], 'contradicted_facts': [0]},
            ]
        }

    clients, _llm = _chunk_clients(monkeypatch, batch)

    result = await _resolve_edge_dedupe_chunk(clients, [0, 1], extracted, related, existing)

    assert result is not None
    assert result[0].duplicate_facts == [0]
    assert result[1].contradicted_facts == [0]


# F6: provider and quota failures propagate; a bad response shape falls back.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error', [RateLimitError('429'), RuntimeError('transport down')], ids=['rate_limit', 'runtime']
)
async def test_batch_chunk_propagates_provider_errors(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    extracted, related, existing = _chunk_inputs()

    def batch(_messages: list[Any]) -> dict[str, Any]:
        raise error

    clients, _llm = _chunk_clients(monkeypatch, batch)

    with pytest.raises(type(error)):
        await _resolve_edge_dedupe_chunk(clients, [0, 1], extracted, related, existing)


# Reversed rule: only parse and answer-shape errors fall back; every other error propagates,
# and it reaches the caller of resolve_extracted_edges with no per-edge call.
@pytest.mark.asyncio
async def test_non_fallback_error_propagates_out_of_resolve_extracted_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cand_a = make_edge('ca', 'a', 'b', 'Existing A', valid_at=ts(2025, 1, 1))
    cand_b = make_edge('cb', 'a', 'c', 'Existing B', valid_at=ts(2025, 1, 1))
    e0 = make_edge('e0', 'a', 'b', 'New A', valid_at=ts(2026, 6, 1))
    e1 = make_edge('e1', 'a', 'c', 'New B', valid_at=ts(2026, 6, 1))

    def batch(_messages: list[Any]) -> dict[str, Any]:
        raise RuntimeError('boom')

    llm = RecordingLLM(
        single=lambda _messages: {'duplicate_facts': [], 'contradicted_facts': []}, batch=batch
    )
    clients = _clients(monkeypatch, SearchStub(pair={e0.fact: [cand_a], e1.fact: [cand_b]}), llm)

    with pytest.raises(RuntimeError):
        await resolve_extracted_edges(
            clients,
            [e0, e1],
            make_episode(),
            make_nodes('a', 'b', 'c'),
            {},
            {},
            batch_edge_dedupe=True,
        )
    assert llm.names == [BATCH]


def _validation_error() -> ValidationError:
    try:
        EdgeDuplicateBatch(**{'edge_resolutions': [{'request_id': 0}]})
    except ValidationError as error:
        return error
    raise AssertionError('expected EdgeDuplicateBatch to reject the entry')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error',
    [
        _validation_error(),
        json.JSONDecodeError('bad json', '{', 0),
        EmptyResponseError('empty output'),
        OutputTruncatedError('truncated output'),
        RefusalError('refused'),
        GraphitiRequestTooLargeError('too large'),
    ],
    ids=['validation', 'json_decode', 'empty', 'truncated', 'refusal', 'too_large'],
)
async def test_batch_chunk_falls_back_on_listed_errors_and_logs_no_fact_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    extracted, related, existing = _chunk_inputs()

    def batch(_messages: list[Any]) -> dict[str, Any]:
        raise error

    clients, _llm = _chunk_clients(monkeypatch, batch)

    with caplog.at_level(logging.WARNING):
        result = await _resolve_edge_dedupe_chunk(clients, [0, 1], extracted, related, existing)

    assert result is None
    assert caplog.records
    _assert_no_fact_text(caplog.text)


# N4: replacing either module resolver turns batching off.
@pytest.mark.parametrize(
    'function_name', ['decide_edge_against_candidates', '_dedupe_extracted_edge']
)
def test_replacing_resolver_function_disables_batching(
    monkeypatch: pytest.MonkeyPatch, function_name: str
) -> None:
    clients = install(monkeypatch, SearchStub(), RecordingLLM())
    assert _can_batch_edge_dedupe(clients)

    async def replacement(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError('not called')

    monkeypatch.setattr(edge_ops, function_name, replacement)

    assert not _can_batch_edge_dedupe(clients)


# N3: a replacement with upstream's signature (no precomputed_decision) still works per-edge.
@pytest.mark.asyncio
async def test_upstream_signature_decide_replacement_is_called_without_new_kwarg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = edge_ops.decide_edge_against_candidates
    seen_kwargs: list[dict[str, Any]] = []

    async def upstream_signature(
        extracted_edge: EntityEdge,
        related_edges: list[EntityEdge],
        existing_edges: list[EntityEdge],
        *,
        clients: GraphitiClients,
    ) -> EdgeDecision:
        seen_kwargs.append({'clients': clients})
        return await original(extracted_edge, related_edges, existing_edges, clients=clients)

    monkeypatch.setattr(edge_ops, 'decide_edge_against_candidates', upstream_signature)
    candidate = make_edge('c', 'a', 'b', 'Old fact', valid_at=ts(2025))
    llm = RecordingLLM()
    clients = _clients(monkeypatch, SearchStub(), llm)

    resolved, invalidated, _duplicates = await edge_ops.resolve_extracted_edge(
        clients,
        make_edge('new', 'a', 'b', 'New fact', valid_at=ts(2026, 6, 1)),
        [candidate],
        [],
        make_episode(),
    )

    assert resolved.uuid == 'new'
    assert seen_kwargs == [{'clients': clients}]
    assert llm.names == [SINGLE]
    assert invalidated == []


# F10: a prompt library written before the batch prompt existed stays valid.
def test_custom_dedupe_edges_prompts_without_batch_method_instantiates() -> None:
    class OldPrompts(dedupe_edges.DedupeEdgesPrompts):
        def resolve_edge(self, context: dict[str, Any]) -> ChatPrompt:
            return ChatPrompt.from_messages(dedupe_edges.resolve_edge(context))

    OldPrompts()


def test_duck_typed_library_without_batch_prompt_validates() -> None:
    groups = {
        group_name: SimpleNamespace(
            **{
                name: getattr(getattr(default_chat_prompt_library, group_name), name)
                for name in function_names
                if (group_name, name) != ('dedupe_edges', 'resolve_edges_batch')
            }
        )
        for group_name, function_names in PROMPT_GROUPS.items()
    }
    specs = {
        name: spec
        for name, spec in default_chat_prompt_library.specs.items()
        if name != 'dedupe_edges.resolve_edges_batch'
    }

    validate_prompt_library(SimpleNamespace(**groups, specs=specs))
