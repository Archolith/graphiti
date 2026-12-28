"""Tests for the batched edge-dedupe prompt (``dedupe_edges.resolve_edges_batch``)."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.prompt_config import (
    LLMPromptOverrides,
    LLMTransport,
    PromptRoutes,
    flatten_overrides,
    flatten_routes,
)
from graphiti_core.prompts import create_prompt_library, dedupe_edges
from graphiti_core.prompts.dedupe_edges import (
    DedupeEdgesPrompts,
    DefaultDedupeEdgesPrompts,
    EdgeDuplicate,
    EdgeDuplicateBatch,
)
from graphiti_core.prompts.lib import (
    BUILTIN_PROMPT_SPECS,
    PROMPT_GROUPS,
    default_chat_prompt_library,
    get_prompt_builder,
    validate_prompt_library,
)
from graphiti_core.prompts.models import ChatPrompt, PromptSpec, SystemMessage, UserMessage

BATCH_NAME = 'dedupe_edges.resolve_edges_batch'

# Rule fragments 1.0.1's _RESOLVE_EDGE_SYSTEM_PROMPT states that the batch prompt keeps verbatim.
_SHARED_RULES = [
    'NEVER mark facts as contradicted unless the new fact explicitly makes the old fact false.',
    'NEVER mark facts as duplicates if they have key differences, particularly around numeric '
    'values, dates, or key qualifiers.',
    'Do NOT treat additional activity, progress, status, or project-update facts as contradictions '
    'of role, ownership, responsibility, membership, or assignment facts.',
    'A contradiction requires explicit evidence that the old fact stopped being true or was '
    'replaced, such as clear termination, replacement, transfer, or mutually exclusive '
    'current-state language.',
    'Do NOT infer contradiction from recency alone, episode dates, meeting dates, weekly snapshots,',
    'Do NOT mark additive facts as contradictions when both can remain true simultaneously (for '
    'example, speaking multiple languages or working on multiple projects).',
    '(including clear paraphrases with the exact same meaning, dates, and quantities)',
    'even if the wording looks identical.',
]

# 1.0.1 rule text rewritten in per-request form: (resolve_edge fragment, batch fragment).
_PER_REQUEST_RULES = [
    (
        'Only mark a fact as contradicted when the NEW FACT and the existing fact cannot both be '
        'true.',
        'Only mark a fact as contradicted when `new_edge` and an existing fact in the SAME request '
        'cannot both be true.',
    ),
    (
        '- duplicate_facts: ONLY idx values from EXISTING FACTS (NEVER include FACT INVALIDATION '
        'CANDIDATES)',
        "- `duplicate_facts`: ONLY `idx` values from that request's `existing_edges` (NEVER include "
        '`edge_invalidation_candidates`)',
    ),
    (
        '- contradicted_facts: idx values from EITHER list (EXISTING FACTS or FACT INVALIDATION '
        'CANDIDATES)',
        '- `contradicted_facts`: `idx` values from EITHER `existing_edges` or '
        '`edge_invalidation_candidates` of that request',
    ),
    (
        '- The idx values are continuous across both lists (FACT INVALIDATION CANDIDATES start '
        'where EXISTING FACTS end)',
        '- The `idx` values are continuous within each request (`edge_invalidation_candidates` '
        'start where `existing_edges` end)',
    ),
    (
        '- Never invent idx values that are not present in the provided lists.',
        '- Never invent `idx` values that do not appear in that request.',
    ),
    (
        'If the NEW FACT represents identical factual information as any fact in EXISTING FACTS',
        "If `new_edge` represents identical factual information as any fact in that request's "
        '`existing_edges`',
    ),
    (
        'Never put an idx from FACT INVALIDATION CANDIDATES into duplicate_facts',
        'Never put an `idx` from `edge_invalidation_candidates` into `duplicate_facts`',
    ),
    (
        'If no duplicates, return an empty list for duplicate_facts.',
        'If no duplicates exist in `existing_edges`, return `duplicate_facts: []`.',
    ),
    (
        'A fact from EXISTING FACTS can be both a duplicate AND contradicted only when the same '
        'assertion is restated with an explicit incompatible change.',
        'A fact from `existing_edges` can be both a duplicate AND contradicted only when the same '
        'assertion is restated with an explicit incompatible change.',
    ),
    (
        'Return all contradicted idx values in contradicted_facts.',
        'Return all contradicted `idx` values in `contradicted_facts`.',
    ),
    (
        'If no contradictions, return an empty list for contradicted_facts.',
        'If no contradictions exist, return `contradicted_facts: []`.',
    ),
]


def _flat(messages: list[Any]) -> str:
    return ' '.join(' '.join(message.content for message in messages).split())


def _squash(text: str) -> str:
    return ' '.join(text.split())


def _resolve_example_results(text: str) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    pattern = r'Result: duplicate_facts=\[([0-9, ]*)\], contradicted_facts=\[([0-9, ]*)\]'
    results: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for dup, contra in re.findall(pattern, text):
        results.append(
            (
                tuple(int(i) for i in dup.replace(' ', '').split(',') if i),
                tuple(int(i) for i in contra.replace(' ', '').split(',') if i),
            )
        )
    return results


def _batch_example_results(text: str) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    section = text.split('Result edge_resolutions:')[1].split('(Notes:')[0]
    entries = [
        json.loads(line.strip().rstrip(','))
        for line in section.splitlines()
        if line.strip() not in ('', '[', ']')
    ]
    return [(tuple(e['duplicate_facts']), tuple(e['contradicted_facts'])) for e in entries]


def test_batch_prompt_rules_match_resolve_edge() -> None:
    resolve_text = _squash(dedupe_edges._RESOLVE_EDGE_SYSTEM_PROMPT)
    batch_text = _squash(dedupe_edges._RESOLVE_EDGES_BATCH_SYSTEM_PROMPT)

    for rule in _SHARED_RULES:
        assert rule in resolve_text, rule
        assert rule in batch_text, rule

    for resolve_rule, batch_rule in _PER_REQUEST_RULES:
        assert resolve_rule in resolve_text, resolve_rule
        assert batch_rule in batch_text, batch_rule

    assert 'A fact from EXISTING FACTS' in resolve_text


def test_batch_prompt_teaches_every_resolve_edge_example() -> None:
    resolve_text = dedupe_edges._RESOLVE_EDGE_SYSTEM_PROMPT
    batch_text = dedupe_edges._RESOLVE_EDGES_BATCH_SYSTEM_PROMPT

    example_block = resolve_text.split('<EXAMPLE>')[1]
    facts = re.findall(r'"([^"]+)"', example_block)
    assert len(facts) >= 16  # 8 examples, one existing and one new fact each, plus quoted extras
    for fact in facts:
        assert f'"{fact}"' in batch_text, fact

    resolve_results = _resolve_example_results(example_block)
    batch_results = _batch_example_results(batch_text)
    assert len(resolve_results) == 8
    # The single-prompt examples number idx across all facts; each batch request restarts at 0,
    # so compare the shape of every verdict (how many duplicates and contradictions), not the idx.
    shape = [(len(dup), len(contra)) for dup, contra in resolve_results]
    assert [(len(dup), len(contra)) for dup, contra in batch_results] == shape


def test_batch_example_requests_carry_resolve_edge_facts() -> None:
    example_block = dedupe_edges._RESOLVE_EDGE_SYSTEM_PROMPT.split('<EXAMPLE>')[1]
    batch_block = dedupe_edges._RESOLVE_EDGES_BATCH_SYSTEM_PROMPT
    requests_json = batch_block.split('Input EDGE REQUESTS:')[1].split('Result edge_resolutions:')[
        0
    ]
    requests = json.loads(requests_json)

    existing_facts = re.findall(r'EXISTING FACTS?: idx=\d+, "([^"]+)"', example_block)
    new_facts = re.findall(r'NEW FACT: "([^"]+)"', example_block)
    assert len(existing_facts) == 8
    assert len(new_facts) == 8
    for index, request in enumerate(requests):
        assert request['request_id'] == index
        assert request['new_edge'] == new_facts[index]
        assert request['existing_edges'][0]['fact'] == existing_facts[index]


def _duck_library(
    *,
    omit_batch: bool = False,
    batch_function: Any | None = None,
    batch_spec: PromptSpec | None = None,
) -> SimpleNamespace:
    groups: dict[str, SimpleNamespace] = {}
    for group_name, function_names in PROMPT_GROUPS.items():
        source = getattr(default_chat_prompt_library, group_name)
        members = {
            name: getattr(source, name)
            for name in function_names
            if not (omit_batch and f'{group_name}.{name}' == BATCH_NAME)
        }
        groups[group_name] = SimpleNamespace(**members)
    if batch_function is not None:
        groups['dedupe_edges'] = SimpleNamespace(
            **{**vars(groups['dedupe_edges']), 'resolve_edges_batch': batch_function}
        )
    specs = dict(BUILTIN_PROMPT_SPECS)
    if omit_batch:
        del specs[BATCH_NAME]
    if batch_spec is not None:
        specs[BATCH_NAME] = batch_spec
    return SimpleNamespace(**groups, specs=specs)


def test_library_without_batch_prompt_validates() -> None:
    library = _duck_library(omit_batch=True)

    validate_prompt_library(library)
    assert not hasattr(library.dedupe_edges, 'resolve_edges_batch')
    assert BATCH_NAME not in library.specs
    with pytest.raises(ValueError, match=f'Prompt library does not provide {BATCH_NAME}'):
        get_prompt_builder(library, BATCH_NAME)


def test_library_with_non_callable_batch_function_fails() -> None:
    library = _duck_library(batch_function='not callable')

    with pytest.raises(ValueError, match='must be callable: dedupe_edges.resolve_edges_batch'):
        validate_prompt_library(library)


def test_library_with_wrong_batch_spec_schema_fails() -> None:
    wrong_model = _duck_library(
        batch_spec=PromptSpec(name=BATCH_NAME, response_model=EdgeDuplicate),
    )
    with pytest.raises(ValueError, match='response_model mismatch'):
        validate_prompt_library(wrong_model)

    wrong_dynamic = _duck_library(
        batch_spec=PromptSpec(
            name=BATCH_NAME, response_model=EdgeDuplicateBatch, dynamic_schema=True
        ),
    )
    with pytest.raises(ValueError, match='dynamic_schema mismatch'):
        validate_prompt_library(wrong_dynamic)


def test_batch_override_and_route_fields_exist_and_flatten() -> None:
    def custom(_context: dict[str, Any]) -> ChatPrompt:
        return ChatPrompt(
            system=SystemMessage(content='custom system'),
            user=UserMessage(content='custom user'),
        )

    overrides = LLMPromptOverrides(
        dedupe_edges=LLMPromptOverrides.DedupeEdges(resolve_edges_batch=custom)
    )
    assert flatten_overrides(overrides) == {BATCH_NAME: custom}

    model = LLMTransport(MagicMock(spec=LLMClient)).model('gpt-4.1')
    routes = PromptRoutes(dedupe_edges=PromptRoutes.DedupeEdges(resolve_edges_batch=model))
    flat = flatten_routes(routes)
    assert flat[BATCH_NAME] is model
    assert 'dedupe_edges.resolve_edge' not in flat


def test_default_library_builds_batch_messages_from_edge_requests() -> None:
    assert DefaultDedupeEdgesPrompts.resolve_edges_batch is DedupeEdgesPrompts.resolve_edges_batch

    prompt = default_chat_prompt_library.dedupe_edges.resolve_edges_batch(
        {
            'edge_requests': [
                {
                    'request_id': 0,
                    'existing_edges': [{'idx': 0, 'fact': 'Alice lives in Austin'}],
                    'edge_invalidation_candidates': [],
                    'new_edge': 'Alice lives in Austin',
                }
            ]
        }
    )
    assert isinstance(prompt, ChatPrompt)
    messages = prompt.as_messages()
    assert messages[0].role == 'system'
    assert '<EDGE REQUESTS>' not in messages[0].content
    assert '<EDGE REQUESTS>' in messages[1].content
    assert 'Alice lives in Austin' in messages[1].content
    assert 'contains 1 independent requests with request_id 0 through 0.' in messages[1].content


def test_create_prompt_library_accepts_batch_override_and_keeps_default() -> None:
    def custom(_context: dict[str, Any]) -> ChatPrompt:
        return ChatPrompt(
            system=SystemMessage(content='custom batch'),
            user=UserMessage(content='custom user'),
        )

    library = create_prompt_library({'dedupe_edges': {'resolve_edges_batch': custom}})
    prompt = library.dedupe_edges.resolve_edges_batch({'edge_requests': []})
    assert prompt.system.content == 'custom batch'
    assert callable(library.dedupe_edges.resolve_edge)
    validate_prompt_library(library)
