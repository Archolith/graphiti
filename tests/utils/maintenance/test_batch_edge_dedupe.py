"""Batch edge dedupe tests ported from the fork (F10) to the 1.0.1 APIs.

The fork's ``existing_edges_override`` test has no 1.0.1 equivalent; it is replaced by
``test_verbatim_related_edge_skips_invalidation_search``.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.llm_client.errors import RateLimitError
from graphiti_core.prompts.lib import default_chat_prompt_library, get_prompt_builder
from graphiti_core.utils.maintenance.edge_operations import (
    _chunk_edge_dedupe_indices,
    prefilter_invalidation_candidates,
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
    """``install`` plus the driver and embedder stubs ``resolve_extracted_edges`` reads."""
    clients = install(monkeypatch, search, llm)
    return clients.model_copy(
        update={
            'driver': MagicMock(),
            'embedder': MagicMock(),
            'cross_encoder': MagicMock(),
            'tracer': MagicMock(),
        }
    )


def test_resolve_edges_batch_prompt_is_static_first_and_clears_cache_floor() -> None:
    tiktoken = pytest.importorskip('tiktoken')
    enc = tiktoken.get_encoding('o200k_base')

    ctx_a = {
        'edge_requests': [
            {
                'request_id': 0,
                'existing_edges': [{'idx': 0, 'fact': 'Alice lives in Austin'}],
                'edge_invalidation_candidates': [],
                'new_edge': 'Alice moved to Seattle',
            }
        ]
    }
    ctx_b = {
        'edge_requests': [
            {
                'request_id': 0,
                'existing_edges': [],
                'edge_invalidation_candidates': [{'idx': 0, 'fact': 'API runs on v1'}],
                'new_edge': 'API upgraded to v2',
            },
            {
                'request_id': 1,
                'existing_edges': [{'idx': 0, 'fact': 'Bob speaks English'}],
                'edge_invalidation_candidates': [],
                'new_edge': 'Bob speaks Spanish',
            },
        ]
    }

    builder = get_prompt_builder(default_chat_prompt_library, 'dedupe_edges.resolve_edges_batch')
    prompt_a = builder(ctx_a)
    prompt_b = builder(ctx_b)
    sys_a = prompt_a.system
    usr_a = prompt_a.user

    assert sys_a.role == 'system'
    assert usr_a.role == 'user'
    assert sys_a.content == prompt_b.system.content
    assert '<EDGE REQUESTS>' not in sys_a.content
    assert 'Alice lives in Austin' not in sys_a.content
    assert '<EDGE REQUESTS>' in usr_a.content
    assert 'contains 1 independent requests with request_id 0 through 0.' in usr_a.content
    assert 'contains 2 independent requests with request_id 0 through 1.' in prompt_b.user.content
    assert len(enc.encode(sys_a.content)) >= 1024


def test_temporal_prefilter_drops_provably_ended_invalidation_candidates_only() -> None:
    new_edge = make_edge('new', 'a', 'b', 'Alice uses Kafka', valid_at=ts(2026, 6, 1))
    ended_before = make_edge(
        'old-ended',
        'a',
        'c',
        'Alice used RabbitMQ',
        valid_at=ts(2025, 1, 1),
        invalid_at=ts(2026, 1, 1),
    )
    ended_exact = make_edge(
        'old-exact',
        'a',
        'd',
        'Alice used SQS',
        valid_at=ts(2025, 6, 1),
        invalid_at=ts(2026, 6, 1),
    )
    still_active = make_edge(
        'active', 'a', 'e', 'Alice uses Redis', valid_at=ts(2025, 6, 1), invalid_at=None
    )
    overlapping_end = make_edge(
        'overlap',
        'a',
        'f',
        'Alice uses NATS',
        valid_at=ts(2025, 6, 1),
        invalid_at=ts(2026, 9, 1),
    )

    kept = prefilter_invalidation_candidates(
        new_edge, [], [ended_before, ended_exact, still_active, overlapping_end]
    )
    assert [e.uuid for e in kept] == ['active', 'overlap']


def test_temporal_prefilter_keeps_candidate_when_duplicate_has_earlier_or_missing_valid_at() -> (
    None
):
    new_edge = make_edge('new', 'a', 'b', 'fact', valid_at=ts(2026, 6, 1))
    earlier_related = make_edge('rel-early', 'a', 'b', 'earlier dup', valid_at=ts(2025, 6, 1))
    undated_related = make_edge('rel-none', 'a', 'b', 'undated dup', valid_at=None)
    candidate = make_edge(
        'cand', 'a', 'c', 'old', valid_at=ts(2025, 1, 1), invalid_at=ts(2026, 1, 1)
    )

    # Candidate ended in Jan 2026, AFTER rel-early's June 2025 start -> must NOT be dropped.
    assert prefilter_invalidation_candidates(new_edge, [earlier_related], [candidate]) == [
        candidate
    ]
    # Undated related edge could resolve with unknown valid_at -> must NOT drop.
    assert prefilter_invalidation_candidates(new_edge, [undated_related], [candidate]) == [
        candidate
    ]
    # Undated new edge -> must NOT drop.
    undated_new = make_edge('new-none', 'a', 'b', 'fact', valid_at=None)
    assert prefilter_invalidation_candidates(undated_new, [], [candidate]) == [candidate]


@pytest.mark.asyncio
async def test_temporal_prefilter_emptying_candidates_skips_llm_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ended = make_edge(
        'ended', 'a', 'c', 'old fact', valid_at=ts(2024, 1, 1), invalid_at=ts(2025, 1, 1)
    )
    search = SearchStub(wide={'new fact': [ended]})
    llm = RecordingLLM()
    clients = _clients(monkeypatch, search, llm)

    extracted = make_edge('new', 'a', 'b', 'new fact', valid_at=ts(2026, 6, 1))
    resolved, invalidated, new_edges = await resolve_extracted_edges(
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
    assert [e.uuid for e in new_edges] == ['new']
    assert invalidated == []


@pytest.mark.asyncio
async def test_verbatim_related_edge_skips_invalidation_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = make_edge('stored-1', 'a', 'b', 'Alice works at Acme')
    e0 = make_edge('e0', 'a', 'b', '  alice WORKS at acme  ')
    cand = make_edge('cand-1', 'c', 'd', 'Someone else', valid_at=ts(2025, 1, 1))
    e1 = make_edge('e1', 'c', 'd', 'Bob runs', valid_at=ts(2026, 6, 1))
    search = SearchStub(pair={e0.fact: [stored]}, wide={e1.fact: [cand]})
    llm = RecordingLLM()
    clients = _clients(monkeypatch, search, llm)

    resolved, invalidated, new_edges = await resolve_extracted_edges(
        clients,
        [e0, e1],
        make_episode('ep-2'),
        make_nodes('a', 'b', 'c', 'd'),
        {},
        {},
        batch_edge_dedupe=True,
    )

    # The verbatim edge takes one pair search and no wide search; the other edge still gets one.
    assert search.calls == [
        (e0.fact, 'pair'),
        (e1.fact, 'pair'),
        (e1.fact, 'wide'),
    ]
    assert not any(fact == e0.fact and kind == 'wide' for fact, kind in search.calls)
    assert [e.uuid for e in resolved] == ['stored-1', 'e1']
    assert [e.uuid for e in new_edges] == ['e1']
    assert invalidated == []
    # The exact match made no LLM call; only the other edge used the per-edge prompt.
    assert llm.names == [SINGLE]


@pytest.mark.asyncio
async def test_resolve_extracted_edges_batches_multiple_semantic_edges_into_one_llm_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cand_dup = make_edge('dup-0', 'a', 'b', 'Alice joined Acme in 2020', valid_at=ts(2020, 1, 1))
    cand_old = make_edge('old-1', 'a', 'c', 'Service uses Redis', valid_at=ts(2024, 1, 1))
    cand_other = make_edge('other-2', 'b', 'c', 'Bob runs marathons', valid_at=ts(2025, 1, 1))

    e0 = make_edge('e0', 'a', 'b', 'Alice started at Acme in 2020', valid_at=ts(2026, 6, 1))
    e1 = make_edge(
        'e1', 'a', 'c', 'Service migrated to Postgres from Redis', valid_at=ts(2026, 6, 1)
    )
    e2 = make_edge('e2', 'b', 'c', 'Bob cycles on weekends', valid_at=ts(2026, 6, 1))

    search = SearchStub(
        pair={e0.fact: [cand_dup], e2.fact: [cand_other]},
        wide={e1.fact: [cand_old]},
    )

    def batch_answer(_messages: list[Any]) -> dict[str, Any]:
        return {
            'edge_resolutions': [
                {'request_id': 0, 'duplicate_facts': [0], 'contradicted_facts': []},
                {'request_id': 1, 'duplicate_facts': [], 'contradicted_facts': [0]},
                {'request_id': 2, 'duplicate_facts': [], 'contradicted_facts': []},
            ]
        }

    llm = RecordingLLM(batch=batch_answer)
    clients = _clients(monkeypatch, search, llm)

    resolved, invalidated, new_edges = await resolve_extracted_edges(
        clients,
        [e0, e1, e2],
        make_episode('ep-9'),
        make_nodes('a', 'b', 'c'),
        {},
        {},
        batch_edge_dedupe=True,
    )

    assert len(llm.calls) == 1
    assert llm.names == [BATCH]
    assert [e.uuid for e in resolved] == ['dup-0', 'e1', 'e2']
    assert [e.uuid for e in new_edges] == ['e1', 'e2']
    assert [e.uuid for e in invalidated] == ['old-1']
    assert cand_old.invalid_at == ts(2026, 6, 1)
    assert 'ep-9' in cand_dup.episodes


@pytest.mark.asyncio
async def test_batch_edge_dedupe_falls_back_cleanly_on_missing_request_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cand_a = make_edge('ca', 'a', 'b', 'Existing A', valid_at=ts(2025, 1, 1))
    cand_b = make_edge('cb', 'a', 'c', 'Existing B', valid_at=ts(2025, 1, 1))
    e0 = make_edge('e0', 'a', 'b', 'New A', valid_at=ts(2026, 6, 1))
    e1 = make_edge('e1', 'a', 'c', 'New B', valid_at=ts(2026, 6, 1))

    search = SearchStub(pair={e0.fact: [cand_a], e1.fact: [cand_b]})

    def single_answer(_messages: list[Any]) -> dict[str, Any]:
        return {'duplicate_facts': [0], 'contradicted_facts': []}

    def batch_answer(_messages: list[Any]) -> dict[str, Any]:
        # Missing request_id=1 -> must trigger per-edge fallback for this chunk.
        return {
            'edge_resolutions': [
                {'request_id': 0, 'duplicate_facts': [0], 'contradicted_facts': []}
            ]
        }

    llm = RecordingLLM(single=single_answer, batch=batch_answer)
    clients = _clients(monkeypatch, search, llm)

    resolved, _inv, _new = await resolve_extracted_edges(
        clients,
        [e0, e1],
        make_episode(),
        make_nodes('a', 'b', 'c'),
        {},
        {},
        batch_edge_dedupe=True,
    )

    assert llm.names[0] == BATCH
    assert llm.names.count(SINGLE) == 2
    assert [e.uuid for e in resolved] == ['ca', 'cb']


@pytest.mark.asyncio
async def test_batch_edge_dedupe_propagates_rate_limit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cand = make_edge('c1', 'a', 'b', 'Existing', valid_at=ts(2025, 1, 1))
    e0 = make_edge('e0', 'a', 'b', 'New 0', valid_at=ts(2026, 6, 1))
    e1 = make_edge('e1', 'a', 'b', 'New 1', valid_at=ts(2026, 6, 1))

    search = SearchStub(pair={e0.fact: [cand], e1.fact: [cand]})

    def batch_answer(_messages: list[Any]) -> dict[str, Any]:
        raise RateLimitError('429')

    llm = RecordingLLM(batch=batch_answer)
    clients = _clients(monkeypatch, search, llm)

    with pytest.raises(RateLimitError):
        await resolve_extracted_edges(
            clients,
            [e0, e1],
            make_episode(),
            make_nodes('a', 'b'),
            {},
            {},
            batch_edge_dedupe=True,
        )
    assert llm.names == [BATCH]


def test_chunk_edge_dedupe_indices_respects_max_items_and_max_chars() -> None:
    edges = [make_edge(f'e{i}', 'a', 'b', f'Fact number {i}') for i in range(5)]
    related = [[make_edge(f'r{i}', 'a', 'b', f'Candidate {i}')] for i in range(5)]
    inv = [[] for _ in range(5)]

    chunks, singles = _chunk_edge_dedupe_indices(
        [0, 1, 2, 3, 4], edges, related, inv, max_items=2, max_chars=24_000
    )
    assert chunks == [[0, 1], [2, 3]]
    assert singles == [4]

    # Huge single edge is routed to singles instead of breaking the char budget.
    big_edges = [
        make_edge('e0', 'a', 'b', 'X' * 500),
        make_edge('e1', 'a', 'b', 'small 1'),
        make_edge('e2', 'a', 'b', 'small 2'),
    ]
    chunks2, singles2 = _chunk_edge_dedupe_indices(
        [0, 1, 2], big_edges, [[], [], []], [[], [], []], max_items=12, max_chars=400
    )
    assert singles2 == [0]
    assert chunks2 == [[1, 2]]


@pytest.mark.asyncio
async def test_batch_edge_dedupe_off_by_default_uses_single_edge_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cand = make_edge('c1', 'a', 'b', 'Existing', valid_at=ts(2025, 1, 1))
    e0 = make_edge('e0', 'a', 'b', 'New 0', valid_at=ts(2026, 6, 1))
    e1 = make_edge('e1', 'a', 'b', 'New 1', valid_at=ts(2026, 6, 1))

    search = SearchStub(pair={e0.fact: [cand], e1.fact: [cand]})
    llm = RecordingLLM()
    clients = _clients(monkeypatch, search, llm)

    await resolve_extracted_edges(clients, [e0, e1], make_episode(), make_nodes('a', 'b'), {}, {})

    assert llm.names == [SINGLE, SINGLE]
