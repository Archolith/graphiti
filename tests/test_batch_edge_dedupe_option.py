"""The ``Graphiti(batch_edge_dedupe=...)`` option (F10 U5).

Off is the default and matches upstream: only the serial ``add_episode`` edge resolver
passes the option on, and only when it is True. The bulk, triplet and concurrent entry
points refuse it like a fork hook.
"""

from collections.abc import Mapping
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

import graphiti_core.graphiti as graphiti_module
from graphiti_core.cross_encoder import CrossEncoderClient
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder import EmbedderClient
from graphiti_core.graphiti import Graphiti
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.ingestion import ConcurrentIngestionConfig
from graphiti_core.ingestion.scheduler import ConcurrentIngestor
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.tracer import NoOpTracer
from tests.llm_runtime_helpers import make_llm_runtime

GROUP = 'batch_dedupe_group'
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _make_graphiti(**kwargs) -> Graphiti:
    return Graphiti(
        graph_driver=Mock(spec=GraphDriver),
        llm_runtime=make_llm_runtime(Mock(spec=LLMClient)),
        embedder=Mock(spec=EmbedderClient),
        cross_encoder=Mock(spec=CrossEncoderClient),
        **kwargs,
    )


def _new_graphiti(config: ConcurrentIngestionConfig | None = None) -> Graphiti:
    """An object made by ``Graphiti.__new__``, relying on the class defaults."""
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
    ingestor.add_episode = AsyncMock(return_value=object())
    ingestor.add_episode_bulk = AsyncMock(return_value=object())
    graphiti._concurrent_ingestor = ingestor
    return graphiti


# --- constructor and validation -------------------------------------------------------------


def test_batch_edge_dedupe_defaults_to_false():
    assert _make_graphiti().batch_edge_dedupe is False


def test_batch_edge_dedupe_class_default_is_false():
    assert Graphiti.__new__(Graphiti).batch_edge_dedupe is False


def test_batch_edge_dedupe_true_is_stored():
    assert _make_graphiti(batch_edge_dedupe=True).batch_edge_dedupe is True


@pytest.mark.parametrize('value', [1, 'yes', None])
def test_non_bool_batch_edge_dedupe_is_rejected(value):
    with pytest.raises(TypeError, match='batch_edge_dedupe must be a bool'):
        _make_graphiti(batch_edge_dedupe=value)


@pytest.mark.parametrize('value', [1, 'yes', None])
def test_invalid_batch_edge_dedupe_fails_before_any_client_is_created(monkeypatch, value):
    openai_client = Mock()
    monkeypatch.setattr(graphiti_module, 'OpenAIClient', openai_client)

    with pytest.raises(TypeError, match='batch_edge_dedupe must be a bool'):
        Graphiti(
            graph_driver=Mock(spec=GraphDriver),
            embedder=Mock(spec=EmbedderClient),
            cross_encoder=Mock(spec=CrossEncoderClient),
            batch_edge_dedupe=value,
        )

    openai_client.assert_not_called()


# --- the serial resolver call ---------------------------------------------------------------


def _episode() -> EpisodicNode:
    return EpisodicNode(
        uuid='episode_0',
        name='Episode 0',
        group_id=GROUP,
        source=EpisodeType.message,
        source_description='desc',
        content='Episode content',
        valid_at=datetime(2026, 10, 8, 12, 0, tzinfo=UTC),
    )


async def _resolver_kwargs(monkeypatch, graphiti: Graphiti) -> Mapping[str, object]:
    resolve = AsyncMock(return_value=([], [], []))
    monkeypatch.setattr(graphiti_module, 'resolve_extracted_edges', resolve)

    await graphiti._extract_and_resolve_edges(
        _episode(),
        [],
        [],
        {},
        GROUP,
        None,
        [],
        {},
        clients=graphiti.clients,
        precomputed_edges=[],
    )
    call = resolve.await_args
    assert call is not None
    return call.kwargs


async def test_extract_and_resolve_edges_passes_the_kwarg_when_true(monkeypatch):
    kwargs = await _resolver_kwargs(monkeypatch, _make_graphiti(batch_edge_dedupe=True))

    assert kwargs['batch_edge_dedupe'] is True


async def test_extract_and_resolve_edges_omits_the_kwarg_when_false(monkeypatch):
    kwargs = await _resolver_kwargs(monkeypatch, _make_graphiti())

    assert 'batch_edge_dedupe' not in kwargs


# --- refusal by the other entry points ------------------------------------------------------


async def test_add_episode_bulk_refuses_batch_edge_dedupe():
    graphiti = _new_graphiti()
    graphiti.batch_edge_dedupe = True

    with pytest.raises(ValueError, match='add_episode_bulk does not support batch_edge_dedupe'):
        await graphiti.add_episode_bulk([], group_id=GROUP)


async def test_add_triplet_refuses_batch_edge_dedupe():
    graphiti = _new_graphiti()
    graphiti.batch_edge_dedupe = True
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

    with pytest.raises(ValueError, match='add_triplet does not support batch_edge_dedupe'):
        await graphiti.add_triplet(source, edge, target)


async def test_concurrent_ingestion_refuses_batch_edge_dedupe():
    graphiti = _new_graphiti(ConcurrentIngestionConfig(window=4))
    graphiti.batch_edge_dedupe = True

    with pytest.raises(
        ValueError,
        match='add_episode with concurrent ingestion does not support batch_edge_dedupe',
    ):
        await graphiti.add_episode(
            name='episode',
            episode_body='content',
            source_description='test',
            reference_time=T0,
            group_id=GROUP,
        )


async def test_public_concurrent_ingestor_refuses_batch_edge_dedupe():
    graphiti = _new_graphiti(ConcurrentIngestionConfig(window=4))
    graphiti.batch_edge_dedupe = True
    ingestor = ConcurrentIngestor(graphiti, ConcurrentIngestionConfig(window=4))

    with pytest.raises(
        ValueError, match='ConcurrentIngestor.add_episode does not support batch_edge_dedupe'
    ):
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
            group_id=GROUP,
            entity_types=None,
            excluded_entity_types=None,
            edge_types=None,
            edge_type_map=None,
            custom_extraction_instructions=None,
            saga=None,
        )

    with pytest.raises(
        ValueError,
        match='ConcurrentIngestor.add_episode_bulk does not support batch_edge_dedupe',
    ):
        await ingestor.add_episode_bulk(
            bulk_episodes=[],
            strict_edge_types=False,
            use_combined_extraction=True,
            identity_properties=None,
            group_id=GROUP,
            entity_types=None,
            excluded_entity_types=None,
            edge_types=None,
            edge_type_map=None,
            custom_extraction_instructions=None,
            saga=None,
        )
