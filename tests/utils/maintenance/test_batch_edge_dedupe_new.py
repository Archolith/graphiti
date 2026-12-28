"""New F10 tests for batch_edge_dedupe: switch-off parity, prefilter and chunks.

Each test states in a comment how it fails without the unit it covers. Offline: search,
embeddings, subtype classification and timestamps are stubbed by the shared helpers.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import pytest

from graphiti_core.edge_expiry import EdgeExpiryContext, EdgeExpiryDecision
from graphiti_core.edge_invalidation import (
    EdgeInvalidationContext,
    EdgeInvalidationDecision,
    EdgeInvalidationReason,
)
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.ingestion.change_set import ResolutionTrace
from graphiti_core.llm_client.errors import RateLimitError
from graphiti_core.utils.maintenance import edge_operations as edge_ops
from graphiti_core.utils.maintenance.edge_operations import (
    apply_temporal_invalidation,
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
    request_ids,
    ts,
    user_text,
)

KEEP = EdgeInvalidationDecision.KEEP
INVALIDATE = EdgeInvalidationDecision.INVALIDATE
FIXED_NOW = ts(2030, 1, 1)
DATES = [None, ts(2020, 1, 1), ts(2020, 6, 1), ts(2021, 1, 1), ts(2022, 1, 1)]
FACT_MARKERS = ('CANDMARKERALPHA', 'CANDMARKERBETA', 'EXTRACTMARKERALPHA', 'EXTRACTMARKERBETA')


class PolicyHook:
    """Records every invalidation context and answers with a fixed decision."""

    def __init__(self, decision: EdgeInvalidationDecision) -> None:
        self.decision = decision
        self.contexts: list[EdgeInvalidationContext] = []

    async def decide_edge_invalidation(
        self, context: EdgeInvalidationContext
    ) -> EdgeInvalidationDecision:
        self.contexts.append(context)
        return self.decision


class RecordingExpiryHook:
    """Records every expiry context and answers with a fixed decision."""

    def __init__(self, decision: EdgeExpiryDecision = EdgeExpiryDecision.EXPIRE) -> None:
        self.decision = decision
        self.contexts: list[EdgeExpiryContext] = []

    async def decide_edge_expiry(self, context: EdgeExpiryContext) -> EdgeExpiryDecision:
        self.contexts.append(context)
        return self.decision


def _clients(
    monkeypatch: pytest.MonkeyPatch, search: SearchStub, llm: RecordingLLM
) -> GraphitiClients:
    """``install`` plus the driver, embedder and tracer stubs resolve reads."""
    clients = install(monkeypatch, search, llm)
    return clients.model_copy(
        update={
            'driver': MagicMock(),
            'embedder': MagicMock(),
            'cross_encoder': MagicMock(),
            'tracer': MagicMock(),
        }
    )


def _batch_requests(messages: list[Any]) -> list[dict[str, Any]]:
    text = user_text(messages)
    block = text.split('<EDGE REQUESTS>', 1)[1].split('</EDGE REQUESTS>', 1)[0]
    return json.loads(block)


def _pick_matching_fact_answer(target_fact: str) -> Callable[[list[Any]], dict[str, Any]]:
    """Answer each request with the idx of the duplicate candidate matching ``target_fact``."""

    def answer(messages: list[Any]) -> dict[str, Any]:
        resolutions = []
        for request in _batch_requests(messages):
            idx = next(
                (edge['idx'] for edge in request['existing_edges'] if edge['fact'] == target_fact),
                None,
            )
            resolutions.append(
                {
                    'request_id': request['request_id'],
                    'duplicate_facts': [] if idx is None else [idx],
                    'contradicted_facts': [],
                }
            )
        return {'edge_resolutions': resolutions}

    return answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'call_kwargs', [{}, {'batch_edge_dedupe': False}], ids=['default', 'explicit_false']
)
async def test_switch_off_matches_upstream_searches_prompts_and_trace(
    monkeypatch: pytest.MonkeyPatch, call_kwargs: dict[str, Any]
) -> None:
    # fails if the default turns batching on, skips the verbatim edge's wide search, sorts or prefilters.
    e0 = make_edge('e0', 'a', 'b', 'EXTRACT ONE', valid_at=ts(2026, 6, 1))
    e1 = make_edge('e1', 'c', 'd', 'EXTRACT TWO', valid_at=ts(2026, 6, 1))
    e2 = make_edge('e2', 'e', 'f', 'EXTRACT THREE', valid_at=ts(2026, 6, 1))
    dup_z = make_edge('dup-z', 'a', 'b', 'ZETA DUPLICATE', valid_at=ts(2025, 1, 1))
    dup_a = make_edge('dup-a', 'a', 'b', 'ALPHA DUPLICATE', valid_at=ts(2025, 1, 1))
    verbatim = make_edge('verb', 'c', 'd', '  extract two ', valid_at=ts(2025, 1, 1))
    dup2 = make_edge('dup2', 'e', 'f', 'GAMMA DUPLICATE', valid_at=ts(2025, 1, 1))
    expired = make_edge(
        'expired', 'a', 'g', 'DELTA EXPIRED', valid_at=ts(2024, 1, 1), invalid_at=ts(2025, 1, 1)
    )
    active = make_edge('active', 'a', 'h', 'CHARLIE ACTIVE', valid_at=ts(2025, 6, 1))
    wide1 = make_edge('wide1', 'c', 'x', 'EPSILON WIDE', valid_at=ts(2025, 1, 1))
    wide2 = make_edge('wide2', 'e', 'y', 'THETA WIDE', valid_at=ts(2025, 1, 1))
    search = SearchStub(
        pair={e0.fact: [dup_z, dup_a], e1.fact: [verbatim], e2.fact: [dup2]},
        wide={e0.fact: [expired, active], e1.fact: [wide1], e2.fact: [wide2]},
    )
    llm = RecordingLLM()
    clients = _clients(monkeypatch, search, llm)
    trace = ResolutionTrace()

    resolved, _invalidated, _new = await resolve_extracted_edges(
        clients,
        [e0, e1, e2],
        make_episode(),
        make_nodes('a', 'b', 'c', 'd', 'e', 'f'),
        {},
        {},
        trace=trace,
        **call_kwargs,
    )

    assert search.count('pair') == 3
    assert search.count('wide') == 3
    expected_calls = sorted(
        [
            (e0.fact, 'pair'),
            (e1.fact, 'pair'),
            (e2.fact, 'pair'),
            (e0.fact, 'wide'),
            (e1.fact, 'wide'),
            (e2.fact, 'wide'),
        ]
    )
    assert sorted(search.calls) == expected_calls
    # Two SINGLE calls: the verbatim edge makes none. No batch prompt.
    assert llm.names == [SINGLE, SINGLE]
    assert BATCH not in llm.names
    # The trace keeps search order, not sorted order, and keeps the prefilterable candidate.
    assert trace.seen_duplicate_candidates == {
        'e0': ['dup-z', 'dup-a'],
        'e1': ['verb'],
        'e2': ['dup2'],
    }
    assert trace.seen_invalidation_candidates == {
        'e0': ['expired', 'active'],
        'e1': ['wide1'],
        'e2': ['wide2'],
    }
    # The per-edge prompt shows the same unsorted, unfiltered order.
    prompts = [user_text(messages) for messages in llm.messages_for(SINGLE)]
    assert len(prompts) == 2
    e0_prompt = next(text for text in prompts if e0.fact in text)
    assert e0_prompt.index('ZETA DUPLICATE') < e0_prompt.index('ALPHA DUPLICATE')
    assert e0_prompt.index('DELTA EXPIRED') < e0_prompt.index('CHARLIE ACTIVE')
    assert [edge.uuid for edge in resolved] == ['e0', 'verb', 'e2']


def test_property5_prefiltered_candidate_cannot_affect_temporal_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if the prefilter drops a candidate that apply_temporal_invalidation would still act on.
    monkeypatch.setattr(edge_ops, 'utc_now', lambda: FIXED_NOW)
    dropped = kept = 0
    for cand_valid in DATES:
        for cand_invalid in DATES:
            for res_valid in DATES:
                for res_invalid in DATES:
                    candidate = make_edge(
                        'cand',
                        'a',
                        'c',
                        'candidate',
                        valid_at=cand_valid,
                        invalid_at=cand_invalid,
                    )
                    resolved = make_edge(
                        'res', 'a', 'b', 'resolved', valid_at=res_valid, invalid_at=res_invalid
                    )
                    if prefilter_invalidation_candidates(resolved, [], [candidate]):
                        kept += 1
                        continue
                    dropped += 1
                    res_copy = resolved.model_copy(deep=True)
                    cand_copy = candidate.model_copy(deep=True)
                    cand_before = cand_copy.model_dump()
                    invalidated = apply_temporal_invalidation(res_copy, [cand_copy])
                    assert invalidated == []
                    assert cand_copy.model_dump() == cand_before
                    # Only the resolved edge's own end rule may change it: same as no candidate.
                    baseline = resolved.model_copy(deep=True)
                    apply_temporal_invalidation(baseline, [])
                    assert (res_copy.invalid_at, res_copy.expired_at) == (
                        baseline.invalid_at,
                        baseline.expired_at,
                    )
                    own_end = (
                        FIXED_NOW
                        if resolved.invalid_at and resolved.expired_at is None
                        else resolved.expired_at
                    )
                    assert (res_copy.invalid_at, res_copy.expired_at) == (
                        resolved.invalid_at,
                        own_end,
                    )
    assert dropped > 0
    assert kept > 0


def test_property5_prefilter_must_be_safe_for_extracted_and_related() -> None:
    # fails if the prefilter ignores the related duplicate's valid_at and drops a candidate safe only for the extracted edge.
    for cand_valid in DATES:
        for cand_invalid in DATES:
            for ext_valid in DATES:
                for rel_valid in DATES:
                    candidate = make_edge(
                        'cand',
                        'a',
                        'c',
                        'candidate',
                        valid_at=cand_valid,
                        invalid_at=cand_invalid,
                    )
                    extracted = make_edge(
                        'extracted', 'a', 'b', 'extracted fact', valid_at=ext_valid
                    )
                    related = make_edge('related', 'a', 'b', 'related fact', valid_at=rel_valid)
                    kept = prefilter_invalidation_candidates(extracted, [related], [candidate])
                    safe_extracted = (
                        prefilter_invalidation_candidates(extracted, [], [candidate]) == []
                    )
                    safe_related = prefilter_invalidation_candidates(related, [], [candidate]) == []
                    assert (kept == []) == (safe_extracted and safe_related)


@pytest.mark.asyncio
async def test_duplicate_candidates_are_never_prefiltered_out_of_batch_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if the prefilter also drops duplicate (related) candidates that ended before the edge.
    e0 = make_edge('e0', 'a', 'b', 'New zero fact', valid_at=ts(2026, 1, 1))
    rel0 = make_edge(
        'rel0', 'a', 'b', 'Old ended zero', valid_at=ts(2020, 1, 1), invalid_at=ts(2020, 6, 1)
    )
    e1 = make_edge('e1', 'c', 'd', 'New one fact', valid_at=ts(2026, 1, 1))
    rel1 = make_edge(
        'rel1', 'c', 'd', 'Old ended one', valid_at=ts(2020, 1, 1), invalid_at=ts(2020, 6, 1)
    )
    search = SearchStub(pair={e0.fact: [rel0], e1.fact: [rel1]})
    llm = RecordingLLM()
    clients = _clients(monkeypatch, search, llm)

    await resolve_extracted_edges(
        clients,
        [e0, e1],
        make_episode(),
        make_nodes('a', 'b', 'c', 'd'),
        {},
        {},
        batch_edge_dedupe=True,
    )

    assert llm.names == [BATCH]
    text = user_text(llm.messages_for(BATCH)[0])
    assert 'Old ended zero' in text
    assert 'Old ended one' in text


@pytest.mark.asyncio
async def test_two_chunks_one_malformed_only_the_malformed_chunk_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if the valid chunk also takes per-edge calls or the malformed chunk skips its per-edge calls.
    monkeypatch.setattr(edge_ops, 'EDGE_DEDUP_BATCH_MAX_ITEMS', 2)
    edges = [
        make_edge(f'e{i}', 'a', f'n{i}', f'Extract {i}', valid_at=ts(2026, 6, 1)) for i in range(4)
    ]
    cands = [
        make_edge(f'c{i}', 'a', f'n{i}', f'Stored {i}', valid_at=ts(2025, 1, 1)) for i in range(4)
    ]
    search = SearchStub(pair={edges[i].fact: [cands[i]] for i in range(4)})

    def batch(messages: list[Any]) -> dict[str, Any]:
        ids = request_ids(messages)
        if edges[0].fact in user_text(messages):
            return {
                'edge_resolutions': [
                    {'request_id': rid, 'duplicate_facts': [0], 'contradicted_facts': []}
                    for rid in ids
                ]
            }
        # The second chunk answers only one of its two requests.
        return {
            'edge_resolutions': [
                {'request_id': ids[0], 'duplicate_facts': [0], 'contradicted_facts': []}
            ]
        }

    def single(_messages: list[Any]) -> dict[str, Any]:
        return {'duplicate_facts': [0], 'contradicted_facts': []}

    llm = RecordingLLM(single=single, batch=batch)
    clients = _clients(monkeypatch, search, llm)

    resolved, _invalidated, _new = await resolve_extracted_edges(
        clients,
        edges,
        make_episode(),
        make_nodes('a', 'n0', 'n1', 'n2', 'n3'),
        {},
        {},
        batch_edge_dedupe=True,
    )

    single_texts = [user_text(messages) for messages in llm.messages_for(SINGLE)]
    batch_texts = [user_text(messages) for messages in llm.messages_for(BATCH)]
    assert len(batch_texts) == 2
    assert len(single_texts) == 2
    # Only the second chunk's edges took the per-edge prompt.
    assert all('Extract 2' in text or 'Extract 3' in text for text in single_texts)
    # Each edge had exactly one decision source: its accepted batch answer or its own call.
    for i, edge in enumerate(edges):
        single_hits = sum(edge.fact in text for text in single_texts)
        batch_hits = sum(edge.fact in text for text in batch_texts)
        assert batch_hits == 1
        assert single_hits == (0 if i < 2 else 1)
        assert single_hits + (1 if i < 2 else 0) == 1
    assert [edge.uuid for edge in resolved] == ['c0', 'c1', 'c2', 'c3']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error',
    [RateLimitError('429'), RuntimeError('transport down')],
    ids=['rate_limit', 'runtime'],
)
async def test_batch_provider_error_propagates_without_per_edge_calls(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    # fails if a provider or runtime error from the batch call turns into per-edge resolve_edge calls.
    c0 = make_edge('c0', 'a', 'b', 'Old zero', valid_at=ts(2025, 1, 1))
    c1 = make_edge('c1', 'a', 'c', 'Old one', valid_at=ts(2025, 1, 1))
    e0 = make_edge('e0', 'a', 'b', 'New zero', valid_at=ts(2026, 6, 1))
    e1 = make_edge('e1', 'a', 'c', 'New one', valid_at=ts(2026, 6, 1))

    def batch(_messages: list[Any]) -> dict[str, Any]:
        raise error

    llm = RecordingLLM(batch=batch)
    clients = _clients(monkeypatch, SearchStub(pair={e0.fact: [c0], e1.fact: [c1]}), llm)

    with pytest.raises(type(error)):
        await resolve_extracted_edges(
            clients,
            [e0, e1],
            make_episode(),
            make_nodes('a', 'b', 'c'),
            {},
            {},
            batch_edge_dedupe=True,
        )
    assert SINGLE not in llm.names
    assert llm.names == [BATCH]


@pytest.mark.asyncio
async def test_candidate_order_does_not_change_batch_prompt_or_resolved_uuid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fails if candidate search order leaks into the batch prompt, so the prompt or picked uuid differs.

    async def run(reverse: bool) -> tuple[str, list[str], list[str | None]]:
        e0 = make_edge('e0', 'a', 'b', 'New fact zero', valid_at=ts(2026, 1, 1))
        e1 = make_edge('e1', 'c', 'd', 'New fact one', valid_at=ts(2026, 1, 1))
        a0 = make_edge('u-a0', 'a', 'b', 'Same duplicate', valid_at=ts(2025, 1, 1))
        b0 = make_edge('u-b0', 'a', 'b', 'Same duplicate', valid_at=ts(2025, 1, 1))
        a1 = make_edge('u-a1', 'c', 'd', 'Same duplicate', valid_at=ts(2025, 1, 1))
        b1 = make_edge('u-b1', 'c', 'd', 'Same duplicate', valid_at=ts(2025, 1, 1))
        pair = {
            e0.fact: [b0, a0] if reverse else [a0, b0],
            e1.fact: [b1, a1] if reverse else [a1, b1],
        }
        llm = RecordingLLM(batch=_pick_matching_fact_answer('Same duplicate'))
        clients = _clients(monkeypatch, SearchStub(pair=pair), llm)
        resolved, _invalidated, _new = await resolve_extracted_edges(
            clients,
            [e0, e1],
            make_episode(),
            make_nodes('a', 'b', 'c', 'd'),
            {},
            {},
            batch_edge_dedupe=True,
        )
        return user_text(llm.messages_for(BATCH)[0]), [edge.uuid for edge in resolved], llm.names

    text_a, uuids_a, names_a = await run(False)
    text_b, uuids_b, names_b = await run(True)
    assert names_a == names_b == [BATCH]
    assert text_a == text_b
    assert uuids_a == uuids_b == ['u-a0', 'u-a1']


@pytest.mark.asyncio
@pytest.mark.parametrize('decision', [KEEP, INVALIDATE], ids=['keep', 'invalidate'])
async def test_invalidation_hook_with_batch_matches_per_edge_path(
    monkeypatch: pytest.MonkeyPatch, decision: EdgeInvalidationDecision
) -> None:
    # fails if a batched contradicted_facts answer ignores edge_invalidation_hook (or consults it differently).
    monkeypatch.setattr(edge_ops, 'utc_now', lambda: FIXED_NOW)

    def build() -> tuple[Any, ...]:
        e0 = make_edge('e0', 'a', 'b', 'NEW ZERO', valid_at=ts(2026, 6, 1))
        e1 = make_edge('e1', 'c', 'd', 'NEW ONE', valid_at=ts(2026, 6, 1))
        cand = make_edge('cand', 'a', 'x', 'OLD CANDIDATE', valid_at=ts(2025, 1, 1))
        rel = make_edge('rel', 'c', 'd', 'OLD DUPLICATE', valid_at=ts(2025, 1, 1))
        return e0, e1, cand, rel

    async def run(batch_edge_dedupe: bool) -> tuple[Any, ...]:
        e0, e1, cand, rel = build()
        search = SearchStub(pair={e1.fact: [rel]}, wide={e0.fact: [cand]})
        if batch_edge_dedupe:

            def batch(_messages: list[Any]) -> dict[str, Any]:
                return {
                    'edge_resolutions': [
                        {'request_id': 0, 'duplicate_facts': [], 'contradicted_facts': [0]},
                        {'request_id': 1, 'duplicate_facts': [], 'contradicted_facts': []},
                    ]
                }

            llm = RecordingLLM(batch=batch)
        else:

            def single(messages: list[Any]) -> dict[str, Any]:
                if e0.fact in user_text(messages):
                    return {'duplicate_facts': [], 'contradicted_facts': [0]}
                return {'duplicate_facts': [], 'contradicted_facts': []}

            llm = RecordingLLM(single=single)
        clients = _clients(monkeypatch, search, llm)
        hook = PolicyHook(decision)
        resolved, invalidated, _new = await resolve_extracted_edges(
            clients,
            [e0, e1],
            make_episode(),
            make_nodes('a', 'b', 'c', 'd', 'x'),
            {},
            {},
            edge_invalidation_hook=hook,
            batch_edge_dedupe=batch_edge_dedupe,
        )
        return llm, hook, resolved, invalidated, cand

    llm_b, hook_b, resolved_b, invalidated_b, cand_b = await run(True)
    llm_s, hook_s, resolved_s, invalidated_s, cand_s = await run(False)

    assert llm_b.names == [BATCH]
    assert llm_s.names == [SINGLE, SINGLE]
    assert [(e.uuid, e.invalid_at, e.expired_at) for e in resolved_b] == [
        (e.uuid, e.invalid_at, e.expired_at) for e in resolved_s
    ]
    assert (cand_b.invalid_at, cand_b.expired_at) == (cand_s.invalid_at, cand_s.expired_at)
    assert [e.uuid for e in invalidated_b] == [e.uuid for e in invalidated_s]
    assert [c.reason for c in hook_b.contexts] == [c.reason for c in hook_s.contexts]
    assert hook_b.contexts[0].reason is EdgeInvalidationReason.CONTRADICTION
    if decision is INVALIDATE:
        assert cand_b.invalid_at == ts(2026, 6, 1)
        assert cand_b.expired_at == FIXED_NOW
        assert [e.uuid for e in invalidated_b] == ['cand']
    else:
        assert cand_b.invalid_at is None
        assert cand_b.expired_at is None
        assert invalidated_b == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'expiry_decision',
    [EdgeExpiryDecision.EXPIRE, EdgeExpiryDecision.WORLD_END],
    ids=['expire', 'world_end'],
)
async def test_expiry_hook_with_batch_matches_per_edge_path(
    monkeypatch: pytest.MonkeyPatch, expiry_decision: EdgeExpiryDecision
) -> None:
    # fails if an edge resolved by a batch duplicate answer skips edge_expiry_hook or expires differently.
    monkeypatch.setattr(edge_ops, 'utc_now', lambda: FIXED_NOW)

    def build() -> tuple[Any, ...]:
        e0 = make_edge('e0', 'a', 'b', 'MENTION ZERO', valid_at=ts(2026, 6, 1))
        e1 = make_edge('e1', 'c', 'd', 'MENTION ONE', valid_at=ts(2026, 6, 1))
        stored = make_edge(
            'stored',
            'a',
            'b',
            'STORED ZERO',
            valid_at=ts(2025, 1, 1),
            invalid_at=ts(2025, 6, 1),
        )
        rel1 = make_edge('rel1', 'c', 'd', 'STORED ONE', valid_at=ts(2025, 1, 1))
        return e0, e1, stored, rel1

    async def run(batch_edge_dedupe: bool) -> tuple[Any, ...]:
        e0, e1, stored, rel1 = build()
        search = SearchStub(pair={e0.fact: [stored], e1.fact: [rel1]})
        if batch_edge_dedupe:

            def batch(_messages: list[Any]) -> dict[str, Any]:
                return {
                    'edge_resolutions': [
                        {'request_id': 0, 'duplicate_facts': [0], 'contradicted_facts': []},
                        {'request_id': 1, 'duplicate_facts': [], 'contradicted_facts': []},
                    ]
                }

            llm = RecordingLLM(batch=batch)
        else:

            def single(messages: list[Any]) -> dict[str, Any]:
                if e0.fact in user_text(messages):
                    return {'duplicate_facts': [0], 'contradicted_facts': []}
                return {'duplicate_facts': [], 'contradicted_facts': []}

            llm = RecordingLLM(single=single)
        clients = _clients(monkeypatch, search, llm)
        hook = RecordingExpiryHook(expiry_decision)
        resolved, invalidated, _new = await resolve_extracted_edges(
            clients,
            [e0, e1],
            make_episode(),
            make_nodes('a', 'b', 'c', 'd'),
            {},
            {},
            edge_expiry_hook=hook,
            batch_edge_dedupe=batch_edge_dedupe,
        )
        return llm, hook, resolved, invalidated, stored

    llm_b, hook_b, resolved_b, invalidated_b, stored_b = await run(True)
    llm_s, hook_s, resolved_s, invalidated_s, stored_s = await run(False)

    assert llm_b.names == [BATCH]
    assert llm_s.names == [SINGLE, SINGLE]
    assert [(e.uuid, e.invalid_at, e.expired_at) for e in resolved_b] == [
        (e.uuid, e.invalid_at, e.expired_at) for e in resolved_s
    ]
    assert [c.resolved_edge.uuid for c in hook_b.contexts] == ['stored']
    assert [c.resolved_edge.uuid for c in hook_s.contexts] == ['stored']
    assert hook_b.contexts[0].is_duplicate
    assert invalidated_b == [] and invalidated_s == []
    assert stored_b.invalid_at == ts(2025, 6, 1)
    if expiry_decision is EdgeExpiryDecision.EXPIRE:
        assert stored_b.expired_at == FIXED_NOW
    else:
        assert stored_b.expired_at is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'answer', ['missing_request', 'validation'], ids=['missing_request', 'validation_error']
)
async def test_rejected_batch_warning_contains_no_fact_text(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    answer: str,
) -> None:
    # fails if a rejected batch logs pydantic error text or exc_info carrying the fact strings.
    c0 = make_edge('c0', 'a', 'b', 'CANDMARKERALPHA', valid_at=ts(2025, 1, 1))
    c1 = make_edge('c1', 'a', 'c', 'CANDMARKERBETA', valid_at=ts(2025, 1, 1))
    e0 = make_edge('e0', 'a', 'b', 'EXTRACTMARKERALPHA', valid_at=ts(2026, 6, 1))
    e1 = make_edge('e1', 'a', 'c', 'EXTRACTMARKERBETA', valid_at=ts(2026, 6, 1))
    if answer == 'missing_request':
        malformed: dict[str, Any] = {
            'edge_resolutions': [{'request_id': 0, 'duplicate_facts': [], 'contradicted_facts': []}]
        }
    else:
        malformed = {
            'edge_resolutions': [
                {'request_id': 0},
                {'request_id': 1, 'duplicate_facts': [], 'contradicted_facts': []},
            ]
        }
    llm = RecordingLLM(batch=lambda _messages: malformed)
    clients = _clients(monkeypatch, SearchStub(pair={e0.fact: [c0], e1.fact: [c1]}), llm)

    with caplog.at_level(logging.WARNING):
        await resolve_extracted_edges(
            clients,
            [e0, e1],
            make_episode(),
            make_nodes('a', 'b', 'c'),
            {},
            {},
            batch_edge_dedupe=True,
        )

    records = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert records
    if answer == 'validation':
        assert any('ValidationError' in record.getMessage() for record in records)
    for record in records:
        text = record.getMessage() + (record.exc_text or '')
        for marker in FACT_MARKERS:
            assert marker not in text
        assert record.exc_info is None
