"""An edge never offers its own stored copy as an invalidation candidate.

A caller that supplies the uuid of an existing edge updates it: the search returns the stored
copy (same uuid, older fact) and the dedupe LLM may mark it contradicted. Expiring it would
send two rows with one uuid and different facts to the save. `_dedupe_extracted_edge` drops
that copy from the decided candidates (log 'Dropped the stored copy of edge'); any other
contradicted candidate still invalidates as upstream.

Ported from the fork's add_triplet suite. Not ported (add_triplet-only rules):
`test_stored_copy_of_the_incoming_edge_is_not_an_invalidation_candidate` (add_triplet filters
the graph-wide search before the resolver), and
`test_update_wins_when_resolved_to_its_own_stored_copy` /
`test_own_copy_duplicate_takes_the_validity_window_as_one_value` (add_triplet overrides the
resolved row's fact, dates, attributes and validity window).
"""

import logging
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

import graphiti_core.utils.maintenance.edge_operations as edge_ops
from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EpisodeType, EpisodicNode
from graphiti_core.prompts import default_chat_prompt_library
from graphiti_core.utils.maintenance.edge_operations import resolve_extracted_edge
from tests.llm_runtime_helpers import make_clients_for

GROUP_ID = 'self_candidate_group'
FIXED_NOW = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)
NOW = datetime(2024, 3, 1, tzinfo=UTC)
LATER = datetime(2024, 4, 1, tzinfo=UTC)
STORED_UUID = 'edge-1'
OTHER_UUID = 'edge-other'
DROPPED_LOG = 'Dropped the stored copy of edge'


@pytest.fixture(autouse=True)
def _patch_edge_ops(monkeypatch):
    monkeypatch.setattr(edge_ops, 'utc_now', lambda: FIXED_NOW)
    monkeypatch.setattr(edge_ops, '_extract_edge_timestamps', AsyncMock(return_value=None))


def _edge(uuid: str, fact: str, valid_at: datetime) -> EntityEdge:
    return EntityEdge(
        uuid=uuid,
        source_node_uuid='source_uuid',
        target_node_uuid='target_uuid',
        name='WORKS_WITH',
        fact=fact,
        group_id=GROUP_ID,
        created_at=NOW,
        valid_at=valid_at,
        episodes=['ep-0'],
    )


def _llm(answer: dict) -> MagicMock:
    async def generate_response(messages, **kwargs):
        return dict(answer)

    llm = MagicMock()
    llm.generate_response = AsyncMock(side_effect=generate_response)
    return llm


def _clients(llm: MagicMock) -> GraphitiClients:
    return make_clients_for(
        llm,
        library=default_chat_prompt_library,
        driver=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        tracer=MagicMock(),
    )


def _episode() -> EpisodicNode:
    return EpisodicNode(
        uuid='ep-0',
        name='Episode',
        group_id=GROUP_ID,
        source=EpisodeType.message,
        source_description='desc',
        content='Episode content',
        valid_at=FIXED_NOW,
    )


@pytest.mark.parametrize('pair_hits', [['stored'], ['stored', 'other']])
async def test_stored_copy_from_the_same_pair_search_is_never_invalidated(pair_hits, caplog):
    # The stored copy shares the endpoints, so the same-pair search returns it beside the fresh
    # mention and the LLM marks every pair hit contradicted. Only the other edge is expired.
    incoming = _edge(STORED_UUID, 'Alice works with Bob at Acme', LATER)
    stored = _edge(STORED_UUID, 'Alice works with Bob at Initech', NOW)
    other = _edge(OTHER_UUID, 'Alice manages Bob', NOW)
    hits = {'stored': stored, 'other': other}
    related = [hits[hit] for hit in pair_hits]
    answer = {'duplicate_facts': [], 'contradicted_facts': list(range(len(pair_hits)))}

    with caplog.at_level(logging.INFO, logger=edge_ops.logger.name):
        resolved, invalidated, duplicates = await resolve_extracted_edge(
            _clients(_llm(answer)), incoming, related, [], _episode()
        )

    assert resolved is incoming
    assert resolved.expired_at is None
    assert duplicates == []
    assert [edge.uuid for edge in invalidated] == ([OTHER_UUID] if 'other' in pair_hits else [])
    if 'other' in pair_hits:
        # A real contradiction from another edge still invalidates it.
        assert other.expired_at is not None
    assert DROPPED_LOG in caplog.text


async def test_old_copy_is_still_invalidated_when_the_update_resolves_to_another_edge(caplog):
    # The mention duplicates a different edge and the LLM marks the update's own stored copy
    # contradicted. The resolved edge's uuid is the other edge's, so the old copy stays a
    # candidate and is expired as upstream; nothing is dropped.
    incoming = _edge(STORED_UUID, 'Alice works with Bob at Acme', LATER)
    stored = _edge(STORED_UUID, 'Alice works with Bob at Initech', NOW)
    other = _edge(OTHER_UUID, 'Alice and Bob work together at Acme', LATER)
    answer = {'duplicate_facts': [0], 'contradicted_facts': [1]}

    with caplog.at_level(logging.INFO, logger=edge_ops.logger.name):
        resolved, invalidated, duplicates = await resolve_extracted_edge(
            _clients(_llm(answer)), incoming, [other, stored], [], _episode()
        )

    assert resolved is other
    assert duplicates == [other]
    assert invalidated == [stored]
    assert stored.fact == 'Alice works with Bob at Initech'
    assert stored.expired_at is not None
    assert DROPPED_LOG not in caplog.text
