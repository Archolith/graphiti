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
from abc import ABC
from collections.abc import Callable, Mapping
from datetime import datetime
from enum import Enum
from time import time
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from graphiti_core.embedder import EmbedderClient
from graphiti_core.helpers import (
    parse_db_date,
    validate_node_labels,
)
from graphiti_core.utils.datetime_utils import utc_now

logger = logging.getLogger(__name__)

NODE_DEDUP_CANDIDATE_LIMIT = 15


class EpisodeType(Enum):
    """
    Enumeration of different types of episodes that can be processed.

    This enum defines the various sources or formats of episodes that the system
    can handle. It's used to categorize and potentially handle different types
    of input data differently.

    Attributes:
    -----------
    message : str
        Represents a standard message-type episode. The content for this type
        should be formatted as "actor: content". For example, "user: Hello, how are you?"
        or "assistant: I'm doing well, thank you for asking."
    json : str
        Represents an episode containing a JSON string object with structured data.
    text : str
        Represents a plain text episode.
    """

    message = 'message'
    json = 'json'
    text = 'text'
    fact_triple = 'fact_triple'

    @staticmethod
    def from_str(episode_type: str):
        if episode_type == 'message':
            return EpisodeType.message
        if episode_type == 'json':
            return EpisodeType.json
        if episode_type == 'text':
            return EpisodeType.text
        if episode_type == 'fact_triple':
            return EpisodeType.fact_triple
        logger.error(f'Episode type: {episode_type} not implemented')
        raise NotImplementedError


class Node(BaseModel, ABC):
    uuid: str = Field(default_factory=lambda: str(uuid4()))
    name: str = Field(description='name of the node')
    group_id: str = Field(description='partition of the graph')
    labels: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: utc_now())

    model_config = ConfigDict(validate_assignment=True)

    @field_validator('labels')
    @classmethod
    def validate_labels(cls, value: list[str]) -> list[str]:
        validate_node_labels(value)
        return value

    def __hash__(self):
        return hash(self.uuid)

    def __eq__(self, other):
        if isinstance(other, Node):
            return self.uuid == other.uuid
        return False


class EpisodicNode(Node):
    source: EpisodeType = Field(description='source type')
    source_description: str = Field(description='description of the data source')
    content: str = Field(description='raw episode data')
    valid_at: datetime = Field(
        description='datetime of when the original document was created',
    )
    entity_edges: list[str] = Field(
        description='list of entity edges referenced in this episode',
        default_factory=list,
    )
    episode_metadata: dict[str, Any] | None = Field(
        description='customer-defined metadata key-value pairs for filtering',
        default=None,
    )


class EntityNode(Node):
    name_embedding: list[float] | None = Field(default=None, description='embedding of the name')
    summary: str = Field(description='regional summary of surrounding edges', default_factory=str)
    attributes: dict[str, Any] = Field(
        default={}, description='Additional attributes of the node. Dependent on node labels'
    )

    @field_validator('summary', mode='before')
    @classmethod
    def coerce_none_summary(cls, value: Any) -> Any:
        # An explicit summary=None (e.g. a null from the extraction LLM) behaves
        # the same as omission: the str default factory yields ''.
        if value is None:
            return ''
        return value

    async def generate_name_embedding(self, embedder: EmbedderClient):
        start = time()
        # Assignment-based construction paths can leave name as None; embedding
        # must degrade to the empty string instead of crashing on .replace.
        if self.name is None:
            self.name = ''
        text = self.name.replace('\n', ' ')
        self.name_embedding = await embedder.create(input_data=[text])
        end = time()
        logger.debug(
            f'embedded entity {self.uuid} name ({len(text)} chars) in {(end - start) * 1000} ms'
        )

        return self.name_embedding


class CommunityNode(Node):
    name_embedding: list[float] | None = Field(default=None, description='embedding of the name')
    summary: str = Field(description='region summary of member nodes', default_factory=str)

    async def generate_name_embedding(self, embedder: EmbedderClient):
        start = time()
        if self.name is None:
            self.name = ''
        text = self.name.replace('\n', ' ')
        self.name_embedding = await embedder.create(input_data=[text])
        end = time()
        logger.debug(
            f'embedded entity {self.uuid} name ({len(text)} chars) in {(end - start) * 1000} ms'
        )

        return self.name_embedding


class SagaNode(Node):
    summary: str = ''
    first_episode_uuid: str | None = None
    last_episode_uuid: str | None = None
    last_summarized_at: datetime | None = None
    # Maximum ``valid_at`` (episode reference time) across all episodes covered
    # by the most recent summary. ``last_summarized_at`` is the ingestion-time
    # filter watermark for the next incremental summarize run; this field
    # carries the episode-time semantics for public/temporal consumers.
    last_summarized_episode_valid_at: datetime | None = None
    _summary_episodes_fetched: int = PrivateAttr(default=0)
    _summary_episodes_selected: int = PrivateAttr(default=0)
    _summary_episodes_skipped: int = PrivateAttr(default=0)
    _summary_selected_episode_bytes: int = PrivateAttr(default=0)


# Node helpers
def get_episodic_node_from_record(record: Any) -> EpisodicNode:
    created_at = parse_db_date(record['created_at'])
    valid_at = parse_db_date(record['valid_at'])
    episode_metadata = record.get('episode_metadata')
    if isinstance(episode_metadata, str):
        episode_metadata = json.loads(episode_metadata)

    if created_at is None:
        raise ValueError(f'created_at cannot be None for episode {record.get("uuid", "unknown")}')
    if valid_at is None:
        raise ValueError(f'valid_at cannot be None for episode {record.get("uuid", "unknown")}')

    return EpisodicNode(
        content=record['content'],
        created_at=created_at,
        valid_at=valid_at,
        uuid=record['uuid'],
        group_id=record['group_id'],
        source=EpisodeType.from_str(record['source']),
        name=record['name'],
        source_description=record['source_description'],
        entity_edges=record['entity_edges'],
        episode_metadata=episode_metadata,
    )


# Entity-record tolerance.
#
# Process-level group-id resolver for entity records whose stored group_id is
# null. Registration is startup configuration, not per-record patching. The
# resolver receives a read-only mapping over an isolated snapshot of the record
# and returns a str (authoritative, including '') or None. With no resolver set,
# or when it returns None, a null group_id behaves as in upstream 1.0.1. A
# group_id that is present, including '', is never passed to the resolver.
EntityRecordGroupIdResolver = Callable[[Mapping[str, Any]], str | None]

_entity_record_group_id_resolver: EntityRecordGroupIdResolver | None = None

_DIAGNOSTIC_BOUND = 512
_logged_null_group_keys: set[str] = set()
_logged_repaired_timestamp_keys: set[str] = set()
_LEGACY_UTC_SUFFIX = 'Z[UTC]'


def set_entity_record_group_id_resolver(resolver: EntityRecordGroupIdResolver | None) -> None:
    """Register (or reset with None) the process-level entity-record group-id resolver."""
    global _entity_record_group_id_resolver
    if resolver is not None and not callable(resolver):
        raise TypeError(f'group-id resolver must be callable or None, got {type(resolver)!r}')
    _entity_record_group_id_resolver = resolver


def _record_log_key(record: Mapping[str, Any]) -> str:
    key = record.get('uuid') or record.get('name')
    return str(key) if key is not None else '<unknown>'


def _log_once(seen: set[str], key: str, message: str) -> None:
    if key in seen:
        return
    if len(seen) >= _DIAGNOSTIC_BOUND:
        seen.pop()
    seen.add(key)
    logger.warning(message)


def _resolver_snapshot(record: dict[str, Any]) -> Mapping[str, Any]:
    # Return-value-only authority: the resolver gets a read-only mapping over its own
    # snapshot, with nested containers copied so nested mutation stays isolated.
    snapshot = dict(record)
    if isinstance(snapshot.get('attributes'), dict):
        snapshot['attributes'] = dict(snapshot['attributes'])
    if snapshot.get('labels') is not None:
        snapshot['labels'] = list(snapshot['labels'])
    return MappingProxyType(snapshot)


def _repair_created_at(record: dict[str, Any], log_key: str) -> Any:
    created_at = record.get('created_at')
    if isinstance(created_at, str) and created_at.endswith(_LEGACY_UTC_SUFFIX):
        original = created_at
        created_at = created_at[: -len(_LEGACY_UTC_SUFFIX)] + '+00:00'
        record['created_at'] = created_at
        _log_once(
            _logged_repaired_timestamp_keys,
            log_key,
            f'entity record {log_key}: repaired legacy timestamp {original!r} to {created_at!r}',
        )
    return created_at


def get_entity_node_from_record(record: Any) -> EntityNode:
    # Defensive copy: never mutate the caller-owned record, its attributes, or labels.
    record = dict(record)
    attributes = dict(record['attributes'])
    attributes.pop('uuid', None)
    attributes.pop('name', None)
    attributes.pop('group_id', None)
    attributes.pop('name_embedding', None)
    attributes.pop('summary', None)
    attributes.pop('created_at', None)
    attributes.pop('labels', None)

    labels = record.get('labels')
    labels = list(labels) if labels is not None else []
    record['attributes'] = attributes
    record['labels'] = labels

    log_key = _record_log_key(record)
    group_id = record.get('group_id')
    if group_id is None and _entity_record_group_id_resolver is not None:
        resolved = _entity_record_group_id_resolver(_resolver_snapshot(record))
        if resolved is not None and not isinstance(resolved, str):
            raise TypeError(f'group-id resolver must return str or None, got {type(resolved)!r}')
        if resolved is not None:
            group_id = resolved
            record['group_id'] = group_id
            _log_once(
                _logged_null_group_keys,
                log_key,
                f'entity record {log_key}: null group_id repaired to {group_id!r}',
            )

    created_at = _repair_created_at(record, log_key)

    if 'Entity_' + group_id.replace('-', '') in labels:
        labels.remove('Entity_' + group_id.replace('-', ''))

    entity_node = EntityNode(
        uuid=record['uuid'],
        name=record['name'],
        name_embedding=record.get('name_embedding'),
        group_id=group_id,
        labels=labels,
        created_at=parse_db_date(created_at),  # type: ignore
        summary=record['summary'],
        attributes=attributes,
    )

    return entity_node


def get_community_node_from_record(record: Any) -> CommunityNode:
    return CommunityNode(
        uuid=record['uuid'],
        name=record['name'],
        group_id=record['group_id'],
        name_embedding=record['name_embedding'],
        created_at=parse_db_date(record['created_at']),  # type: ignore
        summary=record['summary'],
    )


def get_saga_node_from_record(record: Any) -> SagaNode:
    last_summarized_at = record.get('last_summarized_at')
    last_summarized_episode_valid_at = record.get('last_summarized_episode_valid_at')
    return SagaNode(
        uuid=record['uuid'],
        name=record['name'],
        group_id=record['group_id'],
        created_at=parse_db_date(record['created_at']),  # type: ignore
        summary=record.get('summary', '') or '',
        first_episode_uuid=record.get('first_episode_uuid'),
        last_episode_uuid=record.get('last_episode_uuid'),
        last_summarized_at=parse_db_date(last_summarized_at) if last_summarized_at else None,  # type: ignore
        last_summarized_episode_valid_at=(
            parse_db_date(last_summarized_episode_valid_at)  # type: ignore
            if last_summarized_episode_valid_at
            else None
        ),
    )


async def create_entity_node_embeddings(embedder: EmbedderClient, nodes: list[EntityNode]):
    # filter out falsey values from nodes
    filtered_nodes = [node for node in nodes if node.name]

    if not filtered_nodes:
        return

    name_embeddings = await embedder.create_batch([node.name for node in filtered_nodes])
    for node, name_embedding in zip(filtered_nodes, name_embeddings, strict=True):
        node.name_embedding = name_embedding
