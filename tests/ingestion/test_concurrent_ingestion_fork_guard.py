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

# Tests for the refusal of the hooks by the entry points that do not run them.

import contextlib
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder import EmbedderClient
from graphiti_core.graphiti import Graphiti
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.ingestion import ConcurrentIngestionConfig
from graphiti_core.ingestion.scheduler import ConcurrentIngestor
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EntityNode, EpisodeType
from graphiti_core.tracer import NoOpTracer
from tests.llm_runtime_helpers import make_llm_runtime

GROUP = 'fork_guard_group'
T0 = datetime(2026, 1, 1, tzinfo=UTC)
ROUTED = object()
HOOKS = (
    'identity_gate_hook',
    'candidate_filter_hook',
    'node_pre_resolution_hook',
    'single_episode_extraction_hook',
    'edge_expiry_hook',
    'edge_invalidation_hook',
)
# `preserved_edge_attributes` is an option, not a hook, and is refused by the same rule when
# it names at least one property; an empty set means "not set".
_INSTANCE_HOOKS = {name: object() for name in HOOKS} | {
    'preserved_edge_attributes': frozenset({'x'})
}


def make_graphiti(config: ConcurrentIngestionConfig | None = None) -> Graphiti:
    driver = Mock()
    driver._database = GROUP
    graphiti = Graphiti.__new__(Graphiti)
    graphiti.driver = driver
    graphiti.tracer = NoOpTracer()
    graphiti.clients = GraphitiClients.model_construct(  # no validation, for test doubles
        driver=driver,
        llm_runtime=make_llm_runtime(Mock(spec=LLMClient)),
        embedder=Mock(spec=EmbedderClient),
        cross_encoder=Mock(spec=CrossEncoderClient),
        tracer=graphiti.tracer,
    )
    graphiti.concurrent_ingestion = config
    ingestor = Mock()
    ingestor.add_episode = AsyncMock(return_value=ROUTED)
    ingestor.add_episode_bulk = AsyncMock(return_value=ROUTED)
    graphiti._concurrent_ingestor = ingestor
    for name in HOOKS:
        setattr(graphiti, name, None)
    return graphiti


def refusal(operation: str, hook: str) -> str:
    """The message of the refusal of `hook` by `operation`."""
    return f'{operation} does not support {hook}'


def assert_untouched(graphiti: Graphiti) -> None:
    """The refused call read nothing, wrote nothing, and called no embedder or model."""
    assert graphiti.driver.mock_calls == []
    assert graphiti.clients.embedder.mock_calls == []
    assert graphiti.clients.llm_runtime.client.mock_calls == []


async def add_episode(graphiti: Graphiti, **kwargs):
    return await graphiti.add_episode(
        name='episode',
        episode_body='content',
        source_description='test',
        reference_time=T0,
        group_id=GROUP,
        **kwargs,
    )


@pytest.mark.parametrize('hook', sorted(_INSTANCE_HOOKS))
async def test_instance_hooks_are_rejected(hook):
    graphiti = make_graphiti(ConcurrentIngestionConfig(window=4))
    setattr(graphiti, hook, _INSTANCE_HOOKS[hook])

    with pytest.raises(ValueError, match=refusal('add_episode with concurrent ingestion', hook)):
        await add_episode(graphiti)
    with pytest.raises(ValueError, match=refusal('add_episode_bulk', hook)):
        await graphiti.add_episode_bulk([], group_id=GROUP)

    graphiti._concurrent_ingestor.add_episode.assert_not_awaited()
    graphiti._concurrent_ingestor.add_episode_bulk.assert_not_awaited()


@pytest.mark.parametrize('hook', sorted(_INSTANCE_HOOKS))
async def test_class_defaults_do_not_mask_an_instance_hook(hook):
    graphiti = make_graphiti(ConcurrentIngestionConfig(window=4))
    for name in HOOKS:
        graphiti.__dict__.pop(name, None)  # fall back to the class defaults
    setattr(graphiti, hook, _INSTANCE_HOOKS[hook])

    with pytest.raises(ValueError, match=refusal('add_episode with concurrent ingestion', hook)):
        await add_episode(graphiti)


async def test_an_empty_preserved_edge_attributes_does_not_refuse():
    # Empty means "not set", so the concurrent paths route as they do with no option.
    graphiti = make_graphiti(ConcurrentIngestionConfig(window=4))
    graphiti.preserved_edge_attributes = frozenset()

    assert await add_episode(graphiti) is ROUTED
    assert await graphiti.add_episode_bulk([], group_id=GROUP) is ROUTED

    graphiti._concurrent_ingestor.add_episode.assert_awaited_once()
    graphiti._concurrent_ingestor.add_episode_bulk.assert_awaited_once()


async def test_enabled_for_group_is_asked_once_so_fork_options_are_never_dropped():
    # A callable that says no and then yes must not let `uuid_seed` skip the refusal (no answer)
    # and then be dropped by the concurrent route (yes answer).
    answers = [False, True, True]
    asked: list[str] = []

    def enabled_for_group(group_id: str) -> bool:
        asked.append(group_id)
        return answers[len(asked) - 1]

    graphiti = make_graphiti(
        ConcurrentIngestionConfig(window=4, enabled_for_group=enabled_for_group)
    )

    # The first answer was no, so the call takes the single-episode path, which cannot finish
    # on test doubles; only the route it did not take matters here.
    with contextlib.suppress(Exception):
        await add_episode(graphiti, uuid_seed='s')

    assert asked[:1] == [GROUP]
    graphiti._concurrent_ingestor.add_episode.assert_not_awaited()


async def test_enabled_for_group_answer_is_reused_for_the_concurrent_route():
    answers = [True, False, False]
    asked: list[str] = []

    def enabled_for_group(group_id: str) -> bool:
        asked.append(group_id)
        return answers[len(asked) - 1]

    graphiti = make_graphiti(
        ConcurrentIngestionConfig(window=4, enabled_for_group=enabled_for_group)
    )

    assert await add_episode(graphiti) is ROUTED
    assert asked == [GROUP]


async def test_no_hook_routes_to_the_concurrent_ingestor():
    graphiti = make_graphiti(ConcurrentIngestionConfig(window=4))

    assert await add_episode(graphiti) is ROUTED
    assert await graphiti.add_episode_bulk([], group_id=GROUP) is ROUTED

    graphiti._concurrent_ingestor.add_episode.assert_awaited_once()
    graphiti._concurrent_ingestor.add_episode_bulk.assert_awaited_once()


@pytest.mark.parametrize('hook', sorted(_INSTANCE_HOOKS))
async def test_public_concurrent_ingestor_rejects_instance_hooks(hook):
    graphiti = make_graphiti(ConcurrentIngestionConfig(window=4))
    setattr(graphiti, hook, _INSTANCE_HOOKS[hook])
    ingestor = ConcurrentIngestor(graphiti, ConcurrentIngestionConfig(window=4))
    common = dict(
        group_id=GROUP,
        entity_types=None,
        excluded_entity_types=None,
        edge_types=None,
        edge_type_map=None,
        custom_extraction_instructions=None,
        saga=None,
    )

    with pytest.raises(ValueError, match=refusal('ConcurrentIngestor.add_episode', hook)):
        await ingestor.add_episode(
            name='episode',
            episode_body='content',
            source_description='test',
            reference_time=T0,
            source=EpisodeType.text,
            uuid=None,
            previous_episode_uuids=None,
            saga_previous_episode_uuid=None,
            identity_properties=None,
            **common,
        )

    with pytest.raises(ValueError, match=refusal('ConcurrentIngestor.add_episode_bulk', hook)):
        await ingestor.add_episode_bulk(
            bulk_episodes=[],
            strict_edge_types=False,
            use_combined_extraction=True,
            identity_properties=None,
            **common,
        )


@pytest.mark.parametrize('hook', sorted(_INSTANCE_HOOKS))
@pytest.mark.parametrize(
    'config', [None, ConcurrentIngestionConfig(window=4)], ids=['serial', 'concurrent']
)
async def test_add_episode_bulk_rejects_hooks_before_any_effect(hook, config):
    graphiti = make_graphiti(config)
    setattr(graphiti, hook, _INSTANCE_HOOKS[hook])

    with pytest.raises(ValueError, match=refusal('add_episode_bulk', hook)):
        await graphiti.add_episode_bulk([], group_id=GROUP)

    assert_untouched(graphiti)


@pytest.mark.parametrize('hook', sorted(_INSTANCE_HOOKS))
async def test_add_triplet_rejects_hooks_before_any_effect(hook):
    graphiti = make_graphiti()
    setattr(graphiti, hook, _INSTANCE_HOOKS[hook])
    source = EntityNode(name='Alice', group_id=GROUP, labels=['Person'])
    target = EntityNode(name='Bob', group_id=GROUP, labels=['Person'])
    edge = EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        name='WORKS_WITH',
        fact='Alice works with Bob',
        group_id=GROUP,
        created_at=T0,
    )

    with pytest.raises(ValueError, match=refusal('add_triplet', hook)):
        await graphiti.add_triplet(source, edge, target)

    assert_untouched(graphiti)
