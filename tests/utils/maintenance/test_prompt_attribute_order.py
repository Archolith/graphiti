"""Stored attributes and labels reach prompts in a database-independent order.

Neo4j and FalkorDB return stored properties and labels in different orders. The same data
must give byte-identical messages, and merge lineage must stay out of every prompt while the
node keeps it.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.prompts import (
    default_chat_prompt_library,  # type: ignore[attr-defined]
)
from graphiti_core.prompts.extract_edges import extract_attributes as edge_extract_attributes
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance.dedup_helpers import (
    DedupResolutionState,
    build_candidate_indexes,
)
from graphiti_core.utils.maintenance.node_operations import (
    _extract_entity_attributes,
    _extract_entity_summaries_batch,
    _resolve_with_llm,
)
from tests.llm_runtime_helpers import make_clients_for

LINEAGE = {
    'merge_audit': ['{"absorbed_uuid": "a"}'],
    'merged_from': ['a'],
    'last_merge_op_id': 'op-1',
}


class PersonSchema(BaseModel):
    favorite_food: str


def _episode() -> EpisodicNode:
    return EpisodicNode(
        name='episode',
        group_id='group',
        source=EpisodeType.message,
        source_description='test',
        content='content',
        valid_at=utc_now(),
    )


def _llm(response: dict) -> tuple[MagicMock, AsyncMock]:
    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    generate = AsyncMock(return_value=response)
    llm_client.generate_response = generate
    return llm_client, generate


def _clients(llm_client):
    return make_clients_for(llm_client, library=default_chat_prompt_library)


def _text(generate: AsyncMock) -> str:
    assert generate.await_args is not None
    return '\n'.join(message.content for message in generate.await_args.args[0])


def _in_order(mapping: dict, order: list[str]) -> dict:
    return {key: mapping[key] for key in order}


# Equal data, opposite insertion order.
_ATTRIBUTES = {'zeta': 'last', 'alpha': 'first', 'middle': 'mid', **LINEAGE}
_ORDER_A = list(_ATTRIBUTES)
_ORDER_B = list(reversed(_ORDER_A))
_LABELS_A = ['Entity', 'Person', 'Employee']
_LABELS_B = list(reversed(_LABELS_A))


async def _dedupe_text(attributes_order: list[str], labels: list[str]) -> str:
    candidate = EntityNode(name='Dizzy Gillespie', group_id='group', labels=list(labels))
    candidate.attributes = _in_order(_ATTRIBUTES, attributes_order)
    extracted = EntityNode(name='Dizzy', group_id='group', labels=list(labels))
    indexes = build_candidate_indexes([candidate])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])
    llm_client, generate = _llm(
        {'entity_resolutions': [{'id': 0, 'name': 'Dizzy Gillespie', 'duplicate_candidate_id': 0}]}
    )

    await _resolve_with_llm(
        [extracted],
        indexes,
        state,
        episode=_episode(),
        previous_episodes=[],
        entity_types=None,
        clients=_clients(llm_client),
    )
    return _text(generate)


@pytest.mark.asyncio
async def test_dedupe_prompt_is_independent_of_attribute_and_label_order():
    text_a = await _dedupe_text(_ORDER_A, _LABELS_A)
    text_b = await _dedupe_text(_ORDER_B, _LABELS_B)

    assert text_a == text_b
    assert text_a.index('"alpha"') < text_a.index('"middle"') < text_a.index('"zeta"')
    assert not any(key in text_a for key in LINEAGE)


@pytest.mark.asyncio
async def test_dedupe_does_not_reorder_the_nodes_own_labels():
    candidate = EntityNode(name='Dizzy Gillespie', group_id='group', labels=list(_LABELS_B))
    extracted = EntityNode(name='Dizzy', group_id='group', labels=list(_LABELS_B))
    indexes = build_candidate_indexes([candidate])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])
    llm_client, _ = _llm({'entity_resolutions': []})

    await _resolve_with_llm(
        [extracted],
        indexes,
        state,
        episode=_episode(),
        previous_episodes=[],
        entity_types=None,
        clients=_clients(llm_client),
    )

    assert candidate.labels == _LABELS_B
    assert extracted.labels == _LABELS_B


async def _attributes_run(attributes_order: list[str], labels: list[str]):
    attributes = {'favorite_food': 'ramen', **_ATTRIBUTES}
    node = EntityNode(
        name='Grace',
        group_id='group',
        labels=list(labels),
        attributes=_in_order(attributes, attributes_order + ['favorite_food']),
    )
    llm_client, generate = _llm({'favorite_food': 'sushi'})
    result = await _extract_entity_attributes(
        node, _episode(), [], PersonSchema, clients=_clients(llm_client)
    )
    return node, result, _text(generate)


@pytest.mark.asyncio
async def test_attribute_extraction_prompt_is_independent_of_attribute_and_label_order():
    _, _, text_a = await _attributes_run(_ORDER_A, _LABELS_A)
    _, _, text_b = await _attributes_run(_ORDER_B, _LABELS_B)

    assert text_a == text_b
    # This prompt renders the node dict with repr(), so keys are single-quoted.
    assert text_a.index("'alpha'") < text_a.index("'middle'") < text_a.index("'zeta'")


@pytest.mark.asyncio
async def test_attribute_extraction_keeps_stored_lineage_but_not_in_messages():
    node, result, text = await _attributes_run(_ORDER_A, _LABELS_A)

    assert not any(key in text for key in LINEAGE)
    assert 'ramen' in text
    # Lineage is stored bookkeeping: it stays on the node's attributes, only the prompt omits it.
    for key, value in LINEAGE.items():
        assert result[key] == value
        assert node.attributes[key] == value
    assert result['favorite_food'] == 'sushi'
    assert node.labels == _LABELS_A  # labels untouched


async def _summary_text(attributes_order: list[str], labels: list[str]) -> str:
    node = EntityNode(
        name='Alice',
        group_id='group',
        labels=list(labels),
        summary='Alice is a person. ' * 200,  # long enough to need the LLM
        attributes=_in_order(_ATTRIBUTES, attributes_order),
    )
    llm_client, generate = _llm({'summaries': [{'name': 'Alice', 'summary': 'Alice is a person.'}]})

    await _extract_entity_summaries_batch(
        _clients(llm_client),
        [node],
        episode=_episode(),
        previous_episodes=[],
        edges_by_node={},
    )
    assert node.labels == labels
    return _text(generate)


@pytest.mark.asyncio
async def test_summary_prompt_is_independent_of_attribute_and_label_order():
    text_a = await _summary_text(_ORDER_A, _LABELS_A)
    text_b = await _summary_text(_ORDER_B, _LABELS_B)

    assert text_a == text_b
    assert text_a.index('"alpha"') < text_a.index('"middle"') < text_a.index('"zeta"')
    assert not any(key in text_a for key in LINEAGE)


def _edge_context(attributes: dict | None) -> dict:
    return {'fact': 'Alice owns a car.', 'reference_time': 'now', 'existing_attributes': attributes}


def _edge_text(attributes: dict | None) -> str:
    return '\n'.join(
        message.content for message in edge_extract_attributes(_edge_context(attributes))
    )


def test_edge_existing_attributes_are_independent_of_key_order():
    edge_attributes = {'zeta': 1, 'alpha': 2, 'middle': {'b': 1, 'a': 2}}
    reordered = {'middle': {'b': 1, 'a': 2}, 'alpha': 2, 'zeta': 1}

    text = _edge_text(edge_attributes)

    assert text == _edge_text(reordered)
    assert text.index('"alpha"') < text.index('"middle"') < text.index('"zeta"')
    assert list(edge_attributes) == ['zeta', 'alpha', 'middle']  # input untouched


@pytest.mark.parametrize('attributes', [None, {}])
def test_edge_empty_existing_attributes_render_as_before(attributes):
    text = _edge_text(attributes)

    assert f'<EXISTING ATTRIBUTES>\n{"null" if attributes is None else "{}"}\n' in text
