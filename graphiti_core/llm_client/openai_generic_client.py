"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import json
import logging
import re
import time
import typing
from dataclasses import replace
from typing import Any, Literal

import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from ..errors import GraphitiRequestTooLargeError
from ..prompts.models import Message
from .client import LLMClient, get_extraction_language_instruction, is_server_or_retry_error
from .config import DEFAULT_MAX_TOKENS, LLMConfig, ModelSize
from .errors import EmptyResponseError, OutputTruncatedError, RateLimitError
from .openai_base_client import BaseOpenAIClient
from .request_guard import (
    RequestGuard,
    build_request_context,
    build_response_metadata,
    enforce_request_ceiling,
    is_context_length_error,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL = 'gpt-6-luna'

StructuredOutputMode = Literal['json_schema', 'json_object']

# Group 1 ends just before the document. Prose such as "{broken" or "[Note]" doesn't match.
_JSON_DOCUMENT_START = re.compile(r'(\s*)(?:\{\s*"|\[\s*[\{\["])')


class OpenAIGenericClient(LLMClient):
    """Send chat completion requests to an OpenAI-compatible endpoint.

    The default model is ``gpt-6-luna``. Set a model that the endpoint supports
    when this default is not available. The client requests ``json_schema`` output
    by default. Set ``structured_output_mode`` to ``json_object`` when the endpoint
    does not support ``json_schema``.

    Attributes:
        client (AsyncOpenAI): The OpenAI client used to interact with the API.
        model (str): The model name to use for generating responses.
        temperature (float): The temperature to use for generating responses.
        max_tokens (int): The maximum number of tokens to generate in a response.
        structured_output_mode (StructuredOutputMode): How structured output is requested.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        client: typing.Any = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        structured_output_mode: StructuredOutputMode = 'json_schema',
        request_guard: RequestGuard | None = None,
        *,
        prompt_caching: bool = False,
    ):
        """Initialize the client with its configuration and API client.

        Args:
            config: The API key, model, base URL, temperature, and token limit.
            client: An optional async API client. The client creates an ``AsyncOpenAI``
                instance when this value is not set.
            max_tokens: Maximum response tokens. The default is 16,384
                (``DEFAULT_MAX_TOKENS``).
            structured_output_mode: Use ``json_schema`` by default. Use ``json_object``
                when the endpoint does not support ``json_schema``.
            request_guard: Optional typed bundle of request-scoped hooks (ceiling
                resolver, lifecycle hook, failure listener, correlation provider). See
                :mod:`graphiti_core.llm_client.request_guard`. With no guard the client
                behaves as upstream.
            prompt_caching: Keyword-only. False (default) sends the explicit
                ``prompt_cache_options`` that upstream sends for ``gpt-6*`` models, which
                turns off prefix caching. True omits the field so the provider's default
                caching applies and static-first prompts can be cached.
        """
        super().__init__(config)

        self.prompt_caching = prompt_caching
        self.max_tokens = max_tokens
        self.structured_output_mode: StructuredOutputMode = structured_output_mode
        self.request_guard: RequestGuard | None = request_guard

        if client is None:
            self.client = AsyncOpenAI(api_key=self.config.api_key, base_url=self.config.base_url)
        else:
            self.client = client

    def _build_response_format(self, response_model: type[BaseModel] | None) -> dict[str, Any]:
        """Build the ``response_format`` payload for the chat completion request.

        Uses native ``json_schema`` when a response model is provided and the client is in
        ``json_schema`` mode; otherwise falls back to ``json_object``. In ``json_object``
        mode the schema is not enforced by the API — ``generate_response`` injects it into
        the prompt instead.
        """
        if response_model is None or self.structured_output_mode == 'json_object':
            return {'type': 'json_object'}

        # Native json_schema. We intentionally omit "strict": true — strict mode requires
        # the schema to meet OpenAI's strict subset (additionalProperties: false, every
        # field required), which raw model_json_schema() routinely violates (that's why the
        # dedicated OpenAIClient uses responses.parse() instead). So adherence is best-effort
        # on OpenAI-proper; constrained-decoding servers (vLLM, llama.cpp) still enforce it.
        return {
            'type': 'json_schema',
            'json_schema': {
                'name': getattr(response_model, '__name__', 'structured_response'),
                'schema': response_model.model_json_schema(),
            },
        }

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        """Strip a wrapping markdown code fence from a JSON payload.

        OpenAI-compatible models served via Ollama/llama.cpp etc. frequently wrap their
        output in a ```json … ``` fence even when a json_schema/json_object response_format
        is requested, which breaks a bare ``json.loads``. No-op when there is no fence.
        """
        stripped = text.strip()
        if stripped.startswith('```'):
            stripped = re.sub(r'^```[a-zA-Z0-9_-]*[ \t]*\r?\n?', '', stripped)
            stripped = re.sub(r'\r?\n?```[ \t]*$', '', stripped)
        return stripped.strip()

    @staticmethod
    def _extract_json_payload(text: str) -> str:
        """Normalize a model response to a JSON payload string.

        Tries a direct parse first. On failure, scans left-to-right and returns the
        FIRST decodable JSON object/array found (via ``json.JSONDecoder.raw_decode``),
        so prose-wrapped payloads survive even when the prose contains later brace
        fragments or trailing malformed spans. When nothing decodes, the original
        text is returned so the caller's ``json.loads`` raises the original
        ``JSONDecodeError`` — preserving the existing retry semantics for genuinely
        retryable parse failures.

        A reply that opens as a JSON document is decoded only from its start, and so is a
        document that follows prose: when a brace that opens a document (``{"`` or ``[{``)
        fails to decode, the original text is returned. Scanning inside it would return a
        nested fragment of a broken or cut-off document as if it were the whole payload.
        A brace that does not open a document (``{a}``, ``[1]``) is skipped.
        """
        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            pass
        decoder = json.JSONDecoder()
        document_start = _JSON_DOCUMENT_START.match(text)
        if document_start is not None:
            start = document_start.end(1)
            try:
                _, end = decoder.raw_decode(text, start)
            except json.JSONDecodeError:
                return text
            return text[start:end]
        for index, char in enumerate(text):
            if char not in '{[':
                continue
            try:
                _, end = decoder.raw_decode(text, index)
            except json.JSONDecodeError:
                if _JSON_DOCUMENT_START.match(text, index) is not None:
                    # A document opens here and is cut off or broken. Scanning on would return
                    # one of its inner fragments as the payload; fail so the caller retries.
                    return text
                continue
            return text[index:end]
        return text

    def _resolve_endpoint(self) -> str | None:
        """Return the provider endpoint of the underlying client, when discoverable."""
        base_url = getattr(self.client, 'base_url', None)
        return str(base_url) if base_url else None

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None,
        prompt_name: str | None = None,
    ) -> dict[str, typing.Any]:
        openai_messages: list[ChatCompletionMessageParam] = []
        for m in messages:
            m.content = self._clean_input(m.content)
            if m.role == 'user':
                openai_messages.append({'role': 'user', 'content': m.content})
            elif m.role == 'system':
                openai_messages.append({'role': 'system', 'content': m.content})
        # A per-call model override (LLMRuntime routing) wins over the client model; the
        # request guard sizes and reports the model actually sent.
        model_name = model or self.model or DEFAULT_MODEL

        guard = self.request_guard
        context = None
        if guard is not None:
            # Request-scoped facts are built fresh per call: no shared mutable state.
            context = build_request_context(
                model=model_name,
                endpoint=self._resolve_endpoint(),
                messages=openai_messages,
                prompt_name=prompt_name,
            )
            if guard.correlation_provider is not None:
                correlation = guard.correlation_provider.resolve_correlation(context)
                # Only the opaque correlation id is consumer-suppliable, never the
                # measured structural facts.
                if isinstance(correlation, str):
                    context = replace(context, correlation_id=correlation)
            if guard.ceiling_resolver is not None:
                ceiling = await guard.ceiling_resolver.resolve_request_ceiling(context)
                try:
                    enforce_request_ceiling(context, ceiling)
                except GraphitiRequestTooLargeError as exc:
                    if guard.failure_listener is not None:
                        # Pre-send rejection: no response metadata exists yet.
                        guard.failure_listener.on_request_failed(
                            context, exc, 'ceiling_rejected', None
                        )
                    raise

        response_metadata = None
        try:
            request_started: float | None = None
            if guard is not None and context is not None:
                if guard.lifecycle_hook is not None:
                    guard.lifecycle_hook.on_request_started(context)
                request_started = time.perf_counter()
            request_kwargs: dict[str, Any] = {
                'model': model_name,
                'messages': openai_messages,
                'max_tokens': max_tokens,
                'response_format': self._build_response_format(response_model),  # type: ignore[arg-type]
            }
            # The o1 and o4 families also reject max_tokens; the base check only knows o3 and GPT.
            if BaseOpenAIClient._is_reasoning_model(model_name) or model_name.lower().startswith(
                ('gpt-5', 'o1', 'o3', 'o4')
            ):
                request_kwargs['max_completion_tokens'] = request_kwargs.pop('max_tokens')
            if not BaseOpenAIClient._is_reasoning_model(model_name):
                request_kwargs['temperature'] = self.temperature
            cache_options = (
                None if self.prompt_caching else BaseOpenAIClient._prompt_cache_options(model_name)
            )
            if cache_options is not None:
                request_kwargs['extra_body'] = {'prompt_cache_options': cache_options}

            response = await self.client.chat.completions.create(**request_kwargs)
            choices = list(getattr(response, 'choices', None) or [])
            result = (choices[0].message.content or '') if choices else ''
            if guard is not None and context is not None:
                duration_ms = (
                    int((time.perf_counter() - request_started) * 1000)
                    if request_started is not None
                    else None
                )
                response_metadata = build_response_metadata(
                    response, raw=result, duration_ms=duration_ms
                )
                if guard.lifecycle_hook is not None:
                    guard.lifecycle_hook.on_request_completed(context, response_metadata)
            if not choices:
                raise EmptyResponseError('LLM returned a response with no choices')
            # Checked before parsing: the visible text may be empty when reasoning used the
            # whole budget, and a cut-off payload must never be parsed or returned, even
            # when the cut-off text happens to be valid JSON.
            if getattr(choices[0], 'finish_reason', None) == 'length':
                raise OutputTruncatedError(
                    f'LLM output reached the output token limit (max_tokens={max_tokens})'
                )
            # An empty body (refusal or a flaky endpoint) would make json.loads raise a
            # cryptic JSONDecodeError; surface a clear error instead.
            if not result:
                raise EmptyResponseError('LLM returned an empty response')
            # Many OpenAI-compatible/local models wrap JSON in a ```json fence even under a
            # structured response_format; strip it before parsing. JSON wrapped in prose is
            # cut down to its payload; anything else raises the original JSONDecodeError.
            return json.loads(self._extract_json_payload(self._strip_code_fences(result)))
        except openai.RateLimitError as e:
            if guard is not None and context is not None and guard.failure_listener is not None:
                guard.failure_listener.on_request_failed(context, e, 'provider_error', None)
            raise RateLimitError from e
        except Exception as e:
            if guard is not None and context is not None and guard.failure_listener is not None:
                guard.failure_listener.on_request_failed(
                    context, e, 'provider_error', response_metadata
                )
            if is_context_length_error(e):
                # The payload is deterministic; the provider rejected it for context size.
                # Retrying unchanged only burns provider calls, and callers can catch
                # GraphitiRequestTooLargeError to split the request instead.
                raise GraphitiRequestTooLargeError(
                    'Provider rejected the assembled LLM request because it exceeds the '
                    'model context window.'
                ) from e
            logger.error(f'Error in generating LLM response: {e}')
            raise

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_random_exponential(multiplier=10, min=5, max=120),
        retry=retry_if_exception(is_server_or_retry_error),
        after=lambda retry_state: (
            logger.warning(
                f'Retrying {retry_state.fn.__name__ if retry_state.fn else "function"} '
                f'after {retry_state.attempt_number} attempts...'
            )
            if retry_state.attempt_number > 1
            else None
        ),
        reraise=True,
    )
    async def _generate_response_with_retry(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None,
        prompt_name: str | None = None,
    ) -> dict[str, typing.Any]:
        # Overrides the base wrapper only to carry prompt_name to the request guard; the
        # retry policy is the base one (is_server_or_retry_error), which does not retry
        # OutputTruncatedError or GraphitiRequestTooLargeError.
        return await self._generate_response(
            messages,
            response_model,
            max_tokens,
            model_size,
            model=model,
            prompt_name=prompt_name,
        )

    async def generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int | None = None,
        model_size: ModelSize = ModelSize.medium,
        prompt_name: str | None = None,
        *,
        attribute_extraction: bool = False,
        model: str | None = None,
    ) -> dict[str, typing.Any]:
        self._apply_attribute_extraction_preamble(messages, attribute_extraction)
        if max_tokens is None:
            max_tokens = self.max_tokens

        # In json_object fallback mode the API does not enforce the schema, so embed it in
        # the prompt to guide the model. In json_schema mode the schema is enforced via
        # response_format, so no prompt injection is needed.
        if response_model is not None and self.structured_output_mode == 'json_object':
            serialized_model = json.dumps(response_model.model_json_schema())
            messages[
                -1
            ].content += (
                f'\n\nRespond with a JSON object in the following format:\n\n{serialized_model}'
            )

        # Add multilingual extraction instructions
        messages[0].content += get_extraction_language_instruction()

        # Wrap entire operation in tracing span
        with self.tracer.start_span('llm.generate') as span:
            attributes = {
                'llm.provider': 'openai',
                'model.size': model_size.value,
                'max_tokens': max_tokens,
            }
            if prompt_name:
                attributes['prompt.name'] = prompt_name
            span.add_attributes(attributes)

            try:
                # Delegate to the base tenacity wrapper so transient JSONDecodeError /
                # RateLimitError get backoff-retried (4 attempts) — most relevant in the
                # json_object fallback path for less-reliable providers. This is the clean
                # retry mechanism (same pattern as Gliner2Client); the old hand-rolled
                # re-prompt loop is intentionally not reinstated.
                return await self._generate_response_with_retry(
                    messages,
                    response_model,
                    max_tokens=max_tokens,
                    model_size=model_size,
                    model=model,
                    prompt_name=prompt_name,
                )
            except Exception as e:
                span.set_status('error', str(e))
                span.record_exception(e)
                raise
