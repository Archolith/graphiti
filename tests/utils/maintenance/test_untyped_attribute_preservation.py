"""Untyped entities keep their stored attributes; typed extraction overlays on top of them."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode
from graphiti_core.utils.maintenance.node_operations import (
    _extract_entity_attributes,
    extract_attributes_from_nodes,
)
from tests.llm_runtime_helpers import make_clients_for


class EmptySchema(BaseModel):
    pass


class PersonSchema(BaseModel):
    favorite_food: str


def _make_clients() -> tuple[GraphitiClients, AsyncMock]:
    embedder = MagicMock()
    embedder.create_batch = AsyncMock(side_effect=lambda inputs: [[0.0, 0.0] for _ in inputs])
    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_generate = AsyncMock()
    llm_client.generate_response = llm_generate

    clients = make_clients_for(
        llm_client, driver=MagicMock(), embedder=embedder, cross_encoder=MagicMock()
    )
    return clients, llm_generate


@pytest.mark.asyncio
async def test_untyped_entity_type_preserves_attributes_without_llm():
    clients, llm_generate = _make_clients()
    node = EntityNode(
        name='Alice',
        group_id='group',
        labels=['Entity'],
        attributes={'external_property': 'keep-me'},
    )

    result = await _extract_entity_attributes(node, None, None, None, clients=clients)

    assert result == {'external_property': 'keep-me'}
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_untyped_result_is_distinct_shallow_copy():
    clients, llm_generate = _make_clients()
    node = EntityNode(
        name='Bob',
        group_id='group',
        labels=['Entity'],
        attributes={'external_property': 'keep-me'},
    )

    result = await _extract_entity_attributes(node, None, None, None, clients=clients)

    assert result is not node.attributes
    assert result == node.attributes
    result['external_property'] = 'mutated'
    assert node.attributes['external_property'] == 'keep-me'
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_fields_schema_preserves_attributes_without_llm():
    clients, llm_generate = _make_clients()
    node = EntityNode(
        name='Carol',
        group_id='group',
        labels=['Entity'],
        attributes={'external_property': 'keep-me'},
    )

    result = await _extract_entity_attributes(node, None, None, EmptySchema, clients=clients)

    assert result == {'external_property': 'keep-me'}
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_untyped_empty_attributes_returns_empty_dict():
    clients, llm_generate = _make_clients()
    node = EntityNode(name='Dave', group_id='group', labels=['Entity'])

    result = await _extract_entity_attributes(node, None, None, None, clients=clients)

    assert result == {}
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_extract_attributes_from_nodes_preserves_untyped_attributes():
    clients, llm_generate = _make_clients()
    typed_node = EntityNode(
        name='Eve',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'external_property': 'keep-me'},
    )
    untyped_node = EntityNode(
        name='Frank',
        group_id='group',
        labels=['Entity'],
        attributes={'external_property': 'keep-me'},
    )
    original_untyped_attributes = untyped_node.attributes
    llm_generate.return_value = {'favorite_food': 'sushi'}

    result = await extract_attributes_from_nodes(
        clients,
        [typed_node, untyped_node],
        None,
        None,
        entity_types={'Person': PersonSchema},
    )

    # Untyped node keeps its attributes (compare against the pre-call mapping: result[1] is
    # the same node object after any assignment).
    assert result[1].attributes == original_untyped_attributes
    assert result[1].attributes is not original_untyped_attributes

    # Typed node goes through the LLM and overlays extracted fields on prior attributes. The
    # summary step makes no model call here: the nodes have no summary text to condense.
    assert llm_generate.await_count == 1
    assert result[0].attributes == {'external_property': 'keep-me', 'favorite_food': 'sushi'}


@pytest.mark.asyncio
async def test_typed_schema_overlay_keeps_fields_omitted_by_llm():
    clients, llm_generate = _make_clients()
    node = EntityNode(
        name='Grace',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'favorite_food': 'ramen', 'external_property': 'keep-me'},
    )
    llm_generate.return_value = {'favorite_food': 'sushi'}

    result = await _extract_entity_attributes(node, None, None, PersonSchema, clients=clients)

    # LLM response wins for extracted fields; prior values are retained otherwise.
    assert result == {'external_property': 'keep-me', 'favorite_food': 'sushi'}
    llm_generate.assert_awaited_once()
