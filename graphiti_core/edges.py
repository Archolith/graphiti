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

import inspect
import logging
from abc import ABC
from collections.abc import Awaitable, Callable, Collection, Iterable
from datetime import datetime
from time import time
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, PrivateAttr, model_validator

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.embedder import EmbedderClient
from graphiti_core.helpers import graph_safe_attribute_values, parse_db_date
from graphiti_core.models.edges.edge_db_queries import (
    get_entity_edge_save_bulk_query,
    get_entity_edge_save_query,
    get_falkor_mixed_edge_save_query,
)
from graphiti_core.nodes import Node
from graphiti_core.utils.datetime_utils import ensure_utc

logger = logging.getLogger(__name__)

ENTITY_EDGE_ENDPOINT_KEYS = frozenset(
    {'source_uuid', 'target_uuid', 'source_node_uuid', 'target_node_uuid'}
)
ENTITY_EDGE_RESERVED_KEYS = ENTITY_EDGE_ENDPOINT_KEYS | {
    'uuid',
    'fact',
    'fact_embedding',
    'name',
    'group_id',
    'episodes',
    'created_at',
    'expired_at',
    'valid_at',
    'invalid_at',
    'reference_time',
}


def strip_entity_edge_reserved_keys(attributes: dict[str, Any]) -> dict[str, Any]:
    for key in ENTITY_EDGE_RESERVED_KEYS:
        attributes.pop(key, None)
    return attributes


class Edge(BaseModel, ABC):
    uuid: str = Field(default_factory=lambda: str(uuid4()))
    group_id: str = Field(description='partition of the graph')
    source_node_uuid: str
    target_node_uuid: str
    created_at: datetime

    def __hash__(self):
        return hash(self.uuid)

    def __eq__(self, other):
        if isinstance(other, Node):
            return self.uuid == other.uuid
        return False


class EpisodicEdge(Edge):
    pass


class EntityEdge(Edge):
    name: str = Field(description='name of the edge, relation name')
    fact: str = Field(description='fact representing the edge and nodes that it connects')
    fact_embedding: list[float] | None = Field(default=None, description='embedding of the fact')
    episodes: list[str] = Field(
        default_factory=list,
        description='list of episode ids that reference these entity edges',
    )
    expired_at: datetime | None = Field(
        default=None,
        description=(
            'datetime of when Graphiti marked the edge as invalidated (transaction time); '
            'use invalid_at to find when the fact stopped being true'
        ),
    )
    valid_at: datetime | None = Field(
        default=None,
        description=(
            'datetime of when the fact became true; future-tense plans/promises use the '
            'episode reference time rather than the future occurrence date'
        ),
    )
    invalid_at: datetime | None = Field(
        default=None,
        description='datetime of when the fact stopped being true; soft deadlines are not invalid_at',
    )
    reference_time: datetime | None = Field(
        default=None, description='reference timestamp from the episode that produced this edge'
    )
    attributes: dict[str, Any] = Field(
        default={}, description='Additional attributes of the edge. Dependent on edge name'
    )

    # In-memory only, never saved: the uuid this object was loaded from the store under. While
    # it still matches ``uuid`` the save never recreates the edge if another writer deleted it
    # meanwhile. A new uuid saves as a new edge (MERGE), as does an object rebuilt from
    # model_dump(); model_copy and deepcopy keep the mark.
    _loaded_uuid: str | None = PrivateAttr(default=None)

    # In-memory only, never saved: set when this resolution recomputed or cleared the edge's
    # attributes, so reconcile_edge_copies knows which copy's attributes are fresh.
    _attributes_resolved: bool = PrivateAttr(default=False)

    @property
    def _loaded_from_store(self) -> bool:
        return self._loaded_uuid is not None and self._loaded_uuid == self.uuid

    @_loaded_from_store.setter
    def _loaded_from_store(self, value: bool) -> None:
        self._loaded_uuid = self.uuid if value else None

    @model_validator(mode='before')
    @classmethod
    def coerce_none_fields(cls, data: Any) -> Any:
        # Degenerate LLM output can supply explicit Nones for required fields.
        # An explicit None behaves like omission so default factories run for
        # uuid/episodes; the other required str fields coerce to ''.
        if isinstance(data, dict):
            data = dict(data)
            for field in ('uuid', 'episodes'):
                if data.get(field) is None:
                    data.pop(field, None)
            for field in ('group_id', 'name', 'fact', 'source_node_uuid', 'target_node_uuid'):
                if field in data and data[field] is None:
                    data[field] = ''
        return data

    async def generate_embedding(self, embedder: EmbedderClient):
        start = time()

        # Assignment paths (e.g. object.__setattr__) can leave fact as None;
        # degrade to the empty string instead of crashing on .replace.
        if self.fact is None:
            self.fact = ''
        text = self.fact.replace('\n', ' ')
        self.fact_embedding = await embedder.create(input_data=[text])

        end = time()
        logger.debug(
            f'embedded edge {self.uuid} fact ({len(text)} chars) in {(end - start) * 1000} ms'
        )

        return self.fact_embedding


class CommunityEdge(Edge):
    pass


class HasEpisodeEdge(Edge):
    pass


class NextEpisodeEdge(Edge):
    pass


# Edge helpers
def _earliest(values: list[datetime | None]) -> datetime | None:
    """Return the earliest value, comparing in UTC; None when every value is None."""
    earliest: datetime | None = None
    earliest_utc: datetime | None = None
    for value in values:
        value_utc = ensure_utc(value)
        if value_utc is not None and (earliest_utc is None or value_utc < earliest_utc):
            earliest, earliest_utc = value, value_utc
    return earliest


def _copy_identity(edge: EntityEdge) -> tuple[str, str, str, str]:
    return edge.group_id, edge.source_node_uuid, edge.target_node_uuid, edge.fact


def reconcile_edge_copies(
    resolved_edges: list[EntityEdge], invalidated_edges: list[EntityEdge]
) -> None:
    """Give every copy of the same stored edge one merged state, in place.

    Mentions resolve in parallel, each against its own fetched copy of a stored edge, and the
    save is a full replace per row, so the last copy saved would win. One copy can be expired
    by a contradiction while another stays live. Every copy instead takes the earliest
    ``expired_at``, the earliest ``invalid_at`` (resolution only ever moves it earlier, so two
    copies that differ always differ by a truncation) and the union of ``episodes``, so any
    supersession found by one mention survives in any save order. ``attributes`` come from the
    last copy whose attributes resolution recomputed or cleared (list order); a copy that was
    only returned by the exact-fact fast path or passed as an invalidation candidate is never
    the source. When no copy was recomputed, attributes are left as they are.

    Copies always agree on group, endpoints and fact. A uuid group that does not is not copies
    of one edge; it is left untouched and logged.
    """
    copies: dict[str, list[EntityEdge]] = {}
    for edge in (*resolved_edges, *invalidated_edges):
        copies.setdefault(edge.uuid, []).append(edge)
    for uuid, edges in copies.items():
        if len(edges) < 2:
            continue
        if len({_copy_identity(edge) for edge in edges}) > 1:
            logger.warning('Edges sharing uuid %s are not copies of one edge; not reconciled', uuid)
            continue
        expired_at = _earliest([edge.expired_at for edge in edges])
        invalid_at = _earliest([edge.invalid_at for edge in edges])
        episodes: list[str] = []
        for edge in edges:
            for episode_uuid in edge.episodes:
                if episode_uuid not in episodes:
                    episodes.append(episode_uuid)
        recomputed = [edge for edge in edges if edge._attributes_resolved]
        attributes = recomputed[-1].attributes if recomputed else None
        for edge in edges:
            edge.expired_at = expired_at
            edge.invalid_at = invalid_at
            edge.episodes = list(episodes)
            if attributes is not None:
                edge.attributes = dict(attributes)


def entity_edge_attributes_without_endpoint_keys(edge: EntityEdge) -> dict[str, Any]:
    attributes = graph_safe_attribute_values(edge.attributes or {})
    return {key: value for key, value in attributes.items() if key not in ENTITY_EDGE_ENDPOINT_KEYS}


def entity_edge_save_row(
    edge: EntityEdge,
    *,
    source_key: str = 'source_node_uuid',
    target_key: str = 'target_node_uuid',
) -> dict[str, Any]:
    """The row a full-replace entity-edge save writes.

    Every save path builds its row here, so none drops a core field and no attribute replaces
    one. Attributes can hold stale string copies of typed fields, so a core field always wins
    over an attribute of the same name, whatever the key.
    """
    row: dict[str, Any] = {
        'uuid': edge.uuid,
        source_key: edge.source_node_uuid,
        target_key: edge.target_node_uuid,
        'name': edge.name,
        'fact': edge.fact,
        'fact_embedding': edge.fact_embedding,
        'group_id': edge.group_id,
        'episodes': edge.episodes,
        'created_at': edge.created_at,
        'expired_at': edge.expired_at,
        'valid_at': edge.valid_at,
        'invalid_at': edge.invalid_at,
        'reference_time': edge.reference_time,
    }
    for key, value in entity_edge_attributes_without_endpoint_keys(edge).items():
        if key not in ENTITY_EDGE_RESERVED_KEYS:
            row[key] = value
    return row


async def entity_edge_save_records(result: Any) -> list[Any]:
    """Records from a save's result: an EagerResult, an (records, ...) tuple or a session result."""
    records = getattr(result, 'records', None)
    if isinstance(records, list):
        return records
    if isinstance(result, tuple) and result and isinstance(result[0], list):
        return result[0]
    data = getattr(result, 'data', None)
    if callable(data):
        rows = data()
        if inspect.isawaitable(rows):
            rows = await rows
        return rows if isinstance(rows, list) else []
    return []


def apply_saved_expiry(edges: Iterable[EntityEdge], records: Iterable[Any]) -> None:
    """Give in-memory edges the expiry the save stored, logging each restore.

    The save keeps an earlier stored expiry over a stale incoming one. Without this the
    caller's edges, and the results built from them, would report an edge live that is stored
    expired. Records lacking the stored values (other providers) change nothing. For copies of
    one edge the last row is the stored state.
    """
    stored: dict[str, tuple[datetime | None, datetime | None]] = {}
    for record in records:
        try:
            stored[record['uuid']] = (
                parse_db_date(record['expired_at']),
                parse_db_date(record['invalid_at']),
            )
        except (KeyError, TypeError, IndexError):
            return
    for edge in edges:
        if edge.uuid not in stored:
            continue
        expired_at, invalid_at = stored[edge.uuid]
        if ensure_utc(edge.expired_at) == ensure_utc(expired_at) and ensure_utc(
            edge.invalid_at
        ) == ensure_utc(invalid_at):
            continue
        logger.info(
            'Edge %s keeps its stored expiry over a stale save: '
            'expired_at %s -> %s, invalid_at %s -> %s',
            edge.uuid,
            edge.expired_at,
            expired_at,
            edge.invalid_at,
            invalid_at,
        )
        edge.expired_at = expired_at
        edge.invalid_at = invalid_at


def report_deleted_edges_not_saved(edges: Iterable[EntityEdge], records: list[Any]) -> None:
    """Log each edge loaded from the store that the save skipped as deleted."""
    saved: set[str] = set()
    for record in records:
        try:
            saved.add(record['uuid'])
        except (KeyError, TypeError, IndexError):
            return
    for uuid in sorted({edge.uuid for edge in edges if edge._loaded_from_store} - saved):
        logger.info(
            'Edge %s was not saved: no stored copy with its uuid is left '
            '(deleted by another writer, or an endpoint node is missing)',
            uuid,
        )


# Providers whose save query returns the stored expiry and skips a deleted loaded edge.
EXPIRY_PROVIDERS = (GraphProvider.NEO4J, GraphProvider.FALKORDB)


async def save_entity_edge(
    run: Callable[..., Awaitable[Any]], edge: EntityEdge, provider: GraphProvider
) -> Any:
    row = entity_edge_save_row(edge, source_key='source_uuid', target_key='target_uuid')
    result = await run(
        get_entity_edge_save_query(provider, stored=edge._loaded_from_store), edge_data=row
    )
    if provider in EXPIRY_PROVIDERS and result is not None:
        records = await entity_edge_save_records(result)
        report_deleted_edges_not_saved([edge], records)
        apply_saved_expiry([edge], records)
    return result


async def save_entity_edge_row_records(
    run: Callable[..., Awaitable[Any]],
    rows: list[dict[str, Any]],
    loaded_uuids: Collection[str],
    provider: GraphProvider,
) -> list[Any] | None:
    """Save rows and return the records the save queries returned.

    A uuid in ``loaded_uuids`` makes every row with that uuid update-only, so a loaded copy
    that is in the batch with a fresh copy of the same edge never recreates it. Returns None
    when a query gave no result (the records are then unknown, not empty). Sends no query for
    zero rows.
    """
    loaded = set(loaded_uuids)
    fresh_rows = [row for row in rows if row['uuid'] not in loaded]
    loaded_rows = [row for row in rows if row['uuid'] in loaded]

    records: list[Any] = []
    missing_result = False

    if provider == GraphProvider.FALKORDB and fresh_rows and loaded_rows:
        # Falkor sessions have no rollback across statements: one command does the check and
        # all the writes.
        result = await run(
            get_falkor_mixed_edge_save_query(),
            entity_edges=rows,
            loaded_uuids=sorted(loaded),
        )
        if result is not None:
            records.extend(await entity_edge_save_records(result))
        else:
            missing_result = True
    else:
        for stored, batch in ((False, fresh_rows), (True, loaded_rows)):
            if not batch:
                continue
            result = await run(
                get_entity_edge_save_bulk_query(provider, stored=stored),
                entity_edges=batch,
            )
            if result is not None:
                records.extend(await entity_edge_save_records(result))
            else:
                missing_result = True

    return None if missing_result else records


async def save_entity_edge_rows(
    run: Callable[..., Awaitable[Any]],
    edges: list[EntityEdge],
    rows: list[dict[str, Any]],
    provider: GraphProvider,
) -> None:
    """Save the rows of ``edges``; an edge loaded from the store is update-only."""
    loaded = {edge.uuid for edge in edges if edge._loaded_from_store}
    records = await save_entity_edge_row_records(run, rows, loaded, provider)
    if records is None:
        # No result: nothing says which edges were saved, so none is reported as deleted.
        return
    report_deleted_edges_not_saved(edges, records)
    apply_saved_expiry(edges, records)


def get_entity_edge_from_record(record: Any) -> EntityEdge:
    episodes = record['episodes']
    attributes = strip_entity_edge_reserved_keys(record['attributes'])

    edge = EntityEdge(
        uuid=record['uuid'],
        source_node_uuid=record['source_node_uuid'],
        target_node_uuid=record['target_node_uuid'],
        fact=record['fact'],
        fact_embedding=record.get('fact_embedding'),
        name=record['name'],
        group_id=record['group_id'],
        episodes=episodes,
        created_at=parse_db_date(record['created_at']),  # type: ignore
        expired_at=parse_db_date(record['expired_at']),
        valid_at=parse_db_date(record['valid_at']),
        invalid_at=parse_db_date(record['invalid_at']),
        reference_time=parse_db_date(record.get('reference_time')),
        attributes=attributes,
    )
    edge._loaded_from_store = True

    return edge


async def create_entity_edge_embeddings(embedder: EmbedderClient, edges: list[EntityEdge]):
    # filter out falsey values from edges
    filtered_edges = [edge for edge in edges if edge.fact]

    if len(filtered_edges) == 0:
        return
    fact_embeddings = await embedder.create_batch([edge.fact for edge in filtered_edges])
    for edge, fact_embedding in zip(filtered_edges, fact_embeddings, strict=True):
        edge.fact_embedding = fact_embedding
