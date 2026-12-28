"""Shared scaffolding for the batch_edge_dedupe tests (F10).

``RecordingLLM`` is an LLM client double behind a real ``LLMRuntime``, so the real prompt
names, builders and routes run. ``SearchStub`` replaces ``edge_operations.search`` and counts
the searches. ``install`` patches the parts of ``resolve_extracted_edges`` that are not under
test (embeddings, subtype classification, timestamp extraction).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.llm_client.llm_runtime import LLMRuntime
from graphiti_core.llm_client.prompt_config import LLMTransport
from graphiti_core.nodes import EntityNode, EpisodicNode
from graphiti_core.search.search_config import SearchResults
from graphiti_core.utils.maintenance import edge_operations as edge_ops
from tests.llm_runtime_helpers import make_clients_for

SINGLE = 'dedupe_edges.resolve_edge'
BATCH = 'dedupe_edges.resolve_edges_batch'
GROUP = 'g1'


def ts(year: int, month: int = 1, day: int = 1) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def make_edge(
    uuid: str,
    src: str,
    tgt: str,
    fact: str,
    *,
    valid_at: datetime | None = None,
    invalid_at: datetime | None = None,
    group_id: str = GROUP,
    name: str = 'RELATES_TO',
) -> EntityEdge:
    return EntityEdge(
        uuid=uuid,
        source_node_uuid=src,
        target_node_uuid=tgt,
        name=name,
        group_id=group_id,
        fact=fact,
        episodes=[],
        created_at=ts(2026, 1, 1),
        valid_at=valid_at,
        invalid_at=invalid_at,
    )


def make_episode(uuid: str = 'ep-1', valid_at: datetime | None = None) -> EpisodicNode:
    return EpisodicNode(
        uuid=uuid,
        name='Episode',
        group_id=GROUP,
        source='message',  # type: ignore[arg-type]
        source_description='chat',
        content='content',
        valid_at=valid_at or ts(2026, 6, 1),
    )


def make_nodes(*uuids: str) -> list[EntityNode]:
    return [EntityNode(uuid=u, name=u, group_id=GROUP, labels=['Entity']) for u in uuids]


def user_text(messages: list[Any]) -> str:
    return messages[-1].content


class RecordingLLM:
    """Records every call; answers come from ``single`` and ``batch`` callables.

    ``single(messages)`` and ``batch(messages)`` return the answer dict, or raise. The
    default single answer is "no duplicate, no contradiction". The default batch answer
    reads the request ids from the prompt and answers each one with an empty decision.
    """

    def __init__(
        self,
        *,
        single: Callable[[list[Any]], dict[str, Any]] | None = None,
        batch: Callable[[list[Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.calls: list[tuple[str | None, list[Any]]] = []
        self._single = single
        self._batch = batch

    @property
    def names(self) -> list[str | None]:
        return [name for name, _ in self.calls]

    def messages_for(self, name: str) -> list[list[Any]]:
        return [messages for call_name, messages in self.calls if call_name == name]

    async def generate_response(
        self,
        messages: list[Any],
        response_model: Any = None,
        max_tokens: int | None = None,
        model_size: Any = None,
        prompt_name: str | None = None,
        *,
        attribute_extraction: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append((prompt_name, messages))
        if prompt_name == SINGLE:
            if self._single is not None:
                return self._single(messages)
            return {'duplicate_facts': [], 'contradicted_facts': []}
        if prompt_name == BATCH:
            if self._batch is not None:
                return self._batch(messages)
            return empty_batch_answer(messages)
        return {}


def request_ids(messages: list[Any]) -> list[int]:
    """The request ids of a batch prompt, read from its JSON block."""
    text = user_text(messages)
    block = text.split('<EDGE REQUESTS>', 1)[1].split('</EDGE REQUESTS>', 1)[0]
    return [item['request_id'] for item in json.loads(block)]


def empty_batch_answer(messages: list[Any]) -> dict[str, Any]:
    return {
        'edge_resolutions': [
            {'request_id': rid, 'duplicate_facts': [], 'contradicted_facts': []}
            for rid in request_ids(messages)
        ]
    }


class SearchStub:
    """Stands in for ``edge_operations.search``.

    ``pair`` maps a query fact to the edges the endpoint-filtered search returns, ``wide`` the
    same for the unfiltered search. ``calls`` lists ``(fact, 'pair' | 'wide')`` in call order.
    """

    def __init__(
        self,
        pair: dict[str, list[EntityEdge]] | None = None,
        wide: dict[str, list[EntityEdge]] | None = None,
    ) -> None:
        self.pair = pair or {}
        self.wide = wide or {}
        self.calls: list[tuple[str, str]] = []

    async def __call__(
        self, clients: Any, query: str, *args: Any, search_filter: Any = None, **kwargs: Any
    ) -> SearchResults:
        kind = (
            'pair' if search_filter is not None and search_filter.edge_source_node_uuids else 'wide'
        )
        self.calls.append((query, kind))
        source = self.pair if kind == 'pair' else self.wide
        return SearchResults(edges=list(source.get(query, [])))

    def count(self, kind: str) -> int:
        return sum(1 for _, call_kind in self.calls if call_kind == kind)


def patch_operations(monkeypatch: Any, search: SearchStub) -> None:
    """Patch the parts of ``resolve_extracted_edges`` that are not under test."""
    monkeypatch.setattr(edge_ops, 'search', search)
    monkeypatch.setattr(edge_ops, 'create_entity_edge_embeddings', AsyncMock(return_value=None))
    monkeypatch.setattr(edge_ops, 'classify_edge_subtypes', AsyncMock(return_value=None))
    monkeypatch.setattr(edge_ops, '_extract_edge_timestamps', AsyncMock(return_value=None))


def transport_for(llm: Any) -> LLMTransport[Any]:
    """An ``LLMTransport`` around a test double that is not an ``LLMClient``."""
    transport = object.__new__(LLMTransport)
    transport.client = llm
    transport.models = None
    return transport


def install(
    monkeypatch: Any, search: SearchStub, llm: RecordingLLM, *, library: Any = None
) -> GraphitiClients:
    """Patch the parts of resolve_extracted_edges that are not under test; return clients."""
    patch_operations(monkeypatch, search)
    clients = make_clients_for(llm, library=library, max_coroutines=1)
    # resolve_extracted_edges reads these unconditionally; the patched operations ignore them.
    return clients.model_copy(
        update={
            'driver': MagicMock(),
            'embedder': MagicMock(),
            'cross_encoder': MagicMock(),
            'tracer': MagicMock(),
        }
    )


def install_runtime(monkeypatch: Any, search: SearchStub, runtime: LLMRuntime) -> GraphitiClients:
    """Patch like ``install``; return clients whose ``llm_runtime`` is ``runtime``.

    The driver, embedder, cross encoder and tracer are mocks, so a caller that reads
    ``clients.driver`` (the serial ``add_episode``) needs no database either.
    """
    patch_operations(monkeypatch, search)
    return GraphitiClients.model_construct(
        llm_runtime=runtime,
        driver=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        tracer=MagicMock(),
        max_coroutines=1,
    )
