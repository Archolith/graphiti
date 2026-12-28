"""A malformed model reply must raise, never read as "no duplicates".

The real ``OpenAIGenericClient`` parses the stubbed chat completion and hands the dict to
the real ``resolve_extracted_nodes``, which validates it as ``NodeResolutions``. A reply
without ``entity_resolutions`` must fail the call instead of leaving every extracted node
unresolved, which would look like the model found no duplicates.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.prompts import default_chat_prompt_library
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance import node_operations
from tests.llm_runtime_helpers import make_clients_for


class DummyChatCompletions:
    """The provider side of a real client: one fixed reply to every request."""

    def __init__(self, content: str, finish_reason: str = 'stop'):
        self.create_calls: list[dict] = []
        self._content = content
        self._finish_reason = finish_reason

    async def create(self, **kwargs):
        self.create_calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self._content),
                    finish_reason=self._finish_reason,
                )
            ]
        )


class DummyClient:
    def __init__(self, completions: DummyChatCompletions):
        self.chat = SimpleNamespace(completions=completions)
        self.base_url = None


def _node(name: str) -> EntityNode:
    return EntityNode(name=name, group_id='group', labels=['Entity'])


def _episode() -> EpisodicNode:
    return EpisodicNode(
        name='episode',
        group_id='group',
        source=EpisodeType.message,
        source_description='test',
        content='content',
        valid_at=utc_now(),
    )


def _pools(monkeypatch, pools_by_name: dict[str, list[EntityNode]]) -> None:
    """Make the candidate search return fixed pools; the lookup is not under test."""

    async def collect(clients, extracted_nodes, **kwargs):
        return [list(pools_by_name[node.name]) for node in extracted_nodes]

    monkeypatch.setattr(node_operations, 'collect_candidate_nodes', collect)


def _clients(content: str) -> tuple[GraphitiClients, DummyChatCompletions]:
    completions = DummyChatCompletions(content)
    llm_client = OpenAIGenericClient(
        config=LLMConfig(api_key='test', model='test-model'),
        client=DummyClient(completions),
    )
    clients = make_clients_for(
        llm_client,
        library=default_chat_prompt_library,
        driver=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
    )
    return clients, completions


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    """Tenacity's exponential wait would only slow the test down."""

    async def _no_sleep(seconds):
        return None

    monkeypatch.setattr(asyncio, 'sleep', _no_sleep)


async def _resolve_with_reply(monkeypatch, content: str) -> DummyChatCompletions:
    """Run the dedupe step against a real client that replies `content`."""
    clients, completions = _clients(content)
    alpha, bravo = _node('Alpha'), _node('Bravo')
    _pools(monkeypatch, {'Alpha': [_node('Cand A')], 'Bravo': [_node('Cand B')]})
    nodes = None

    with pytest.raises(ValidationError) as error:
        nodes = await node_operations.resolve_extracted_nodes(
            clients, [alpha, bravo], _episode(), []
        )

    assert nodes is None, 'a malformed reply must not resolve to a node list'
    assert 'entity_resolutions' in str(error.value)
    return completions


@pytest.mark.asyncio
async def test_empty_object_reply_raises_instead_of_no_duplicates(monkeypatch):
    completions = await _resolve_with_reply(monkeypatch, '{}')

    assert len(completions.create_calls) == 1


@pytest.mark.asyncio
async def test_error_object_reply_raises_instead_of_no_duplicates(monkeypatch):
    completions = await _resolve_with_reply(monkeypatch, '{"error": "overloaded"}')

    assert len(completions.create_calls) == 1
