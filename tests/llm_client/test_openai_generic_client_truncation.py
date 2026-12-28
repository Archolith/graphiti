"""A cut-off or malformed reply must fail as such, never parse as a nested fragment.

Ported to the 1.0.1 client surface: ``_generate_response`` takes ``model`` as a
keyword-only argument, and retry behaviour is exercised through ``generate_response``
(which goes through the tenacity wrapper).
"""

import json
from types import SimpleNamespace

import pytest

import graphiti_core.llm_client as llm_client_package
from graphiti_core.errors import GraphitiRequestTooLargeError
from graphiti_core.llm_client import OutputTruncatedError
from graphiti_core.llm_client.client import is_server_or_retry_error
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.llm_client.request_guard import RequestGuard
from graphiti_core.prompts.models import Message

VALID = '{"entities": [{"name": "a"}], "edges": [{"fact": "x"}]}'
CUT_IN_EDGES = '{"entities": [{"name": "a"}], "edges": [{"fact": "x"}, {"fa'
CUT_IN_ENTITIES = '{"entities": [{"name": "a"}, {"na'
BAD_TEXT_IN_EDGES = '{"entities": [], "edges": [{"fact": "x"}, oops]}'
BAD_TEXT_BETWEEN_KEYS = '{"entities": [{"name": "a"}] oops, "edges": []}'
CUT_ARRAY = '[{"name": "a"}, {"na'


class DummyChatCompletions:
    def __init__(
        self,
        content: str,
        finish_reason: str | None = 'stop',
        error: Exception | None = None,
    ):
        self.create_calls: list[dict] = []
        self._content = content
        self._finish_reason = finish_reason
        self._error = error

    async def create(self, **kwargs):
        self.create_calls.append(kwargs)
        if self._error is not None:
            raise self._error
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


class ProviderContextLengthError(Exception):
    """Provider error carrying the structured code the context-length classifier reads."""

    code = 'context_length_exceeded'


def _make_client(
    content: str,
    finish_reason: str | None = 'stop',
    error: Exception | None = None,
    guard: RequestGuard | None = None,
) -> tuple[OpenAIGenericClient, DummyChatCompletions]:
    completions = DummyChatCompletions(content, finish_reason=finish_reason, error=error)
    client = OpenAIGenericClient(
        config=LLMConfig(api_key='test', model='test-model'),
        client=DummyClient(completions),
        request_guard=guard,
    )
    return client, completions


def _messages() -> list[Message]:
    return [Message(role='system', content='s'), Message(role='user', content='u')]


@pytest.mark.parametrize('content', [CUT_IN_EDGES, CUT_IN_ENTITIES, VALID, ''])
async def test_length_finish_raises_truncation_for_any_body(content):
    client, _ = _make_client(content, finish_reason='length')

    with pytest.raises(OutputTruncatedError, match='max_tokens=123'):
        await client._generate_response(_messages(), max_tokens=123, model=client.model)


@pytest.mark.parametrize(
    'content',
    [
        CUT_IN_EDGES,
        CUT_IN_ENTITIES,
        BAD_TEXT_IN_EDGES,
        BAD_TEXT_BETWEEN_KEYS,
        CUT_ARRAY,
        f'```json\n{CUT_IN_EDGES}',
        f'  \n{CUT_IN_ENTITIES}',
    ],
)
@pytest.mark.parametrize('finish_reason', ['stop', None])
async def test_broken_document_raises_instead_of_returning_a_fragment(content, finish_reason):
    client, _ = _make_client(content, finish_reason=finish_reason)

    with pytest.raises(json.JSONDecodeError):
        await client._generate_response(_messages(), model=client.model)


@pytest.mark.parametrize(
    ('content', 'expected'),
    [
        (VALID, json.loads(VALID)),
        (f'  {VALID}  ', json.loads(VALID)),
        (f'```json\n{VALID}\n```', json.loads(VALID)),
        ('{"foo": "bar"} note: {incomplete', {'foo': 'bar'}),
        ('Here it is: {"foo": "bar"}', {'foo': 'bar'}),
        ('{broken {"foo": "bar"}', {'foo': 'bar'}),
        ('[Note] {"foo": "bar"}', {'foo': 'bar'}),
    ],
)
async def test_complete_and_prose_wrapped_replies_still_parse(content, expected):
    client, _ = _make_client(content)

    assert await client._generate_response(_messages(), model=client.model) == expected


CUT_AFTER_PROSE = 'Result:\n{"entity_resolutions": [{"id": 0, "name": "a"}, {"id": 1, "na'


@pytest.mark.parametrize(
    'content',
    [
        CUT_AFTER_PROSE,
        f'Here you go:\n```json\n{CUT_IN_EDGES}',
        f'Note {{a}} first. {CUT_IN_ENTITIES}',
        f'Result: {CUT_ARRAY}',
    ],
)
async def test_cut_off_document_after_prose_raises_and_is_retried(content, monkeypatch):
    async def no_sleep(*_args, **_kwargs):
        return None

    monkeypatch.setattr('asyncio.sleep', no_sleep)
    client, completions = _make_client(content)

    with pytest.raises(json.JSONDecodeError):
        await client.generate_response(_messages())

    assert len(completions.create_calls) == 4


@pytest.mark.parametrize(
    ('content', 'expected'),
    [
        ('Use {a} or [Note] then: {"foo": "bar"}', {'foo': 'bar'}),
        ('Result:\n{"foo": "bar"}', {'foo': 'bar'}),
        ('Result: [{"foo": "bar"}] done', [{'foo': 'bar'}]),
    ],
)
def test_prose_then_valid_document_and_inert_braces_still_parse(content, expected):
    payload = OpenAIGenericClient._extract_json_payload(content)

    assert json.loads(payload) == expected


async def test_truncation_is_not_retried_at_the_same_limit():
    client, completions = _make_client(CUT_IN_EDGES, finish_reason='length')

    with pytest.raises(OutputTruncatedError):
        await client.generate_response(_messages())

    assert len(completions.create_calls) == 1
    assert is_server_or_retry_error(OutputTruncatedError('cut off')) is False


async def test_length_finish_with_valid_json_body_raises_and_returns_nothing():
    client, completions = _make_client(VALID, finish_reason='length')
    result = None

    with pytest.raises(OutputTruncatedError):
        result = await client.generate_response(_messages())

    assert result is None, 'a cut-off reply must never be returned, even when it parses'
    assert len(completions.create_calls) == 1


async def test_failure_listener_sees_truncation_with_response_metadata():
    failures = []

    class Listener:
        def on_request_failed(self, context, error, phase, response):
            failures.append((error, phase, response))

    client, _ = _make_client(
        CUT_IN_EDGES, finish_reason='length', guard=RequestGuard(failure_listener=Listener())
    )

    with pytest.raises(OutputTruncatedError):
        await client._generate_response(_messages(), model=client.model)

    assert len(failures) == 1
    error, phase, response = failures[0]
    assert isinstance(error, OutputTruncatedError)
    assert phase == 'provider_error'
    assert response is not None


async def test_context_length_error_raises_request_too_large_once():
    provider_error = ProviderContextLengthError('maximum context length is 4096 tokens')
    client, completions = _make_client(VALID, error=provider_error)

    with pytest.raises(GraphitiRequestTooLargeError) as exc_info:
        await client.generate_response(_messages())

    assert len(completions.create_calls) == 1
    assert exc_info.value.__cause__ is provider_error
    assert is_server_or_retry_error(exc_info.value) is False


def test_output_truncated_error_is_exported_from_the_package():
    assert OutputTruncatedError is llm_client_package.errors.OutputTruncatedError
    assert 'OutputTruncatedError' in llm_client_package.__all__
