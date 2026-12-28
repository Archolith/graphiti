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
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable
from datetime import datetime
from time import time
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, PrivateAttr, model_validator
from typing_extensions import LiteralString

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.embedder import EmbedderClient
from graphiti_core.errors import EdgeNotFoundError, GroupsEdgesNotFoundError
from graphiti_core.graph_queries import range_operand
from graphiti_core.helpers import parse_db_date
from graphiti_core.models.edges.edge_db_queries import (
    COMMUNITY_EDGE_RETURN,
    EPISODIC_EDGE_RETURN,
    EPISODIC_EDGE_SAVE,
    HAS_EPISODE_EDGE_RETURN,
    HAS_EPISODE_EDGE_SAVE,
    NEXT_EPISODE_EDGE_RETURN,
    NEXT_EPISODE_EDGE_SAVE,
    get_community_edge_save_query,
    get_entity_edge_return_query,
    get_entity_edge_save_bulk_query,
    get_entity_edge_save_query,
    get_falkor_mixed_edge_save_query,
)
from graphiti_core.nodes import Node
from graphiti_core.utils.datetime_utils import ensure_utc

logger = logging.getLogger(__name__)


class Edge(BaseModel, ABC):
    uuid: str = Field(default_factory=lambda: str(uuid4()))
    group_id: str = Field(description='partition of the graph')
    source_node_uuid: str
    target_node_uuid: str
    created_at: datetime

    @abstractmethod
    async def save(self, driver: GraphDriver): ...

    async def delete(self, driver: GraphDriver):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.edge_delete(self, driver)
            except NotImplementedError:
                pass

        await driver.execute_query(
            """
            MATCH (n)-[e:MENTIONS|RELATES_TO|HAS_MEMBER {uuid: $uuid}]->(m)
            DELETE e
            """,
            uuid=self.uuid,
        )

        logger.debug(f'Deleted Edge: {self.uuid}')

    @classmethod
    async def delete_by_uuids(cls, driver: GraphDriver, uuids: list[str]):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.edge_delete_by_uuids(
                    cls, driver, uuids
                )
            except NotImplementedError:
                pass

        await driver.execute_query(
            """
                MATCH (n)-[e:MENTIONS|RELATES_TO|HAS_MEMBER]->(m)
                WHERE e.uuid IN $uuids
                DELETE e
                """,
            uuids=uuids,
        )

        logger.debug(f'Deleted Edges: {uuids}')

    def __hash__(self):
        return hash(self.uuid)

    def __eq__(self, other):
        if isinstance(other, Node):
            return self.uuid == other.uuid
        return False

    @classmethod
    async def get_by_uuid(cls, driver: GraphDriver, uuid: str): ...


class EpisodicEdge(Edge):
    async def save(self, driver: GraphDriver):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.episodic_edge_save(self, driver)
            except NotImplementedError:
                pass

        result = await driver.execute_query(
            EPISODIC_EDGE_SAVE,
            episode_uuid=self.source_node_uuid,
            entity_uuid=self.target_node_uuid,
            uuid=self.uuid,
            group_id=self.group_id,
            created_at=self.created_at,
        )

        logger.debug(f'Saved edge to Graph: {self.uuid}')

        return result

    @classmethod
    async def get_by_uuid(cls, driver: GraphDriver, uuid: str):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.episodic_edge_get_by_uuid(
                    cls, driver, uuid
                )
            except NotImplementedError:
                pass

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Episodic)-[e:MENTIONS {uuid: $uuid}]->(m:Entity)
            RETURN
            """
            + EPISODIC_EDGE_RETURN,
            uuid=uuid,
            routing_='r',
        )

        edges = [get_episodic_edge_from_record(record) for record in records]

        if len(edges) == 0:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    @classmethod
    async def get_by_uuids(cls, driver: GraphDriver, uuids: list[str]):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.episodic_edge_get_by_uuids(
                    cls, driver, uuids
                )
            except NotImplementedError:
                pass

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
            WHERE e.uuid IN $uuids
            RETURN
            """
            + EPISODIC_EDGE_RETURN,
            uuids=uuids,
            routing_='r',
        )

        edges = [get_episodic_edge_from_record(record) for record in records]

        if len(edges) == 0:
            raise EdgeNotFoundError(uuids[0])
        return edges

    @classmethod
    async def get_by_group_ids(
        cls,
        driver: GraphDriver,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.episodic_edge_get_by_group_ids(
                    cls, driver, group_ids, limit, uuid_cursor
                )
            except NotImplementedError:
                pass

        cursor_query: str = (
            f'AND {range_operand("e.uuid", driver.provider)} < $uuid' if uuid_cursor else ''
        )
        limit_query: LiteralString = 'LIMIT $limit' if limit is not None else ''

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
            WHERE e.group_id IN $group_ids
            """
            + cursor_query
            + """
            RETURN
            """
            + EPISODIC_EDGE_RETURN
            + """
            ORDER BY e.uuid DESC
            """
            + limit_query,
            group_ids=group_ids,
            uuid=uuid_cursor,
            limit=limit,
            routing_='r',
        )

        edges = [get_episodic_edge_from_record(record) for record in records]

        if len(edges) == 0:
            raise GroupsEdgesNotFoundError(group_ids)
        return edges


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
    # In-memory only, never saved: set when edge resolution recomputed (or cleared) the
    # attributes of this object. reconcile_edge_copies uses it to prefer those attributes
    # over a copy that kept its fetched ones. model_copy/deepcopy carry it; the reset in
    # resolve_extracted_edges clears it before each resolution.
    _attributes_resolved: bool = PrivateAttr(default=False)
    # In-memory only, never saved: the uuid this object was loaded from the store under. While
    # it still matches ``uuid`` the save never recreates the edge if another writer
    # deleted it meanwhile (menhir#261). A new uuid saves as a new edge (upstream MERGE), as
    # does an object rebuilt from model_dump().
    _loaded_uuid: str | None = PrivateAttr(default=None)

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

    async def load_fact_embedding(self, driver: GraphDriver):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.edge_load_embeddings(self, driver)
            except NotImplementedError:
                pass

        query = """
            MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid}]->(m:Entity)
            RETURN e.fact_embedding AS fact_embedding
        """

        if driver.provider == GraphProvider.NEPTUNE:
            query = """
                MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid}]->(m:Entity)
                RETURN [x IN split(e.fact_embedding, ",") | toFloat(x)] as fact_embedding
            """

        records, _, _ = await driver.execute_query(
            query,
            uuid=self.uuid,
            routing_='r',
        )

        if len(records) == 0:
            raise EdgeNotFoundError(self.uuid)

        self.fact_embedding = records[0]['fact_embedding']

    async def save(self, driver: GraphDriver):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.edge_save(self, driver)
            except NotImplementedError:
                pass

        result = await save_entity_edge(driver.execute_query, self, driver.provider)

        logger.debug(f'Saved edge to Graph: {self.uuid}')

        return result

    @classmethod
    async def get_by_uuid(cls, driver: GraphDriver, uuid: str, group_id: str | None = None):
        """Get an entity edge by UUID.

        Parameters
        ----------
        driver : GraphDriver
            The graph driver.
        uuid : str
            The edge UUID.
        group_id : str | None
            If set, the edge must belong to this group or EdgeNotFoundError is raised.
            If None, the lookup does not check the group.

        Raises
        ------
        EdgeNotFoundError
            If the edge is not found in the selected group.
        """
        if driver.graph_operations_interface:
            try:
                edge = await driver.graph_operations_interface.edge_get_by_uuid(cls, driver, uuid)
            except NotImplementedError:
                pass
            else:
                if group_id is not None and edge.group_id != group_id:
                    raise EdgeNotFoundError(uuid)
                return edge

        match_query = """
            MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid}]->(m:Entity)
        """
        group_filter: LiteralString = 'WHERE e.group_id = $group_id' if group_id is not None else ''
        records, _, _ = await driver.execute_query(
            match_query
            + group_filter
            + """
            RETURN
            """
            + get_entity_edge_return_query(driver.provider),
            uuid=uuid,
            group_id=group_id,
            routing_='r',
        )

        edges = [get_entity_edge_from_record(record, driver.provider) for record in records]
        if group_id is not None:
            edges = [edge for edge in edges if edge.group_id == group_id]

        if len(edges) == 0:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    @classmethod
    async def get_between_nodes(
        cls, driver: GraphDriver, source_node_uuid: str, target_node_uuid: str
    ):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.edge_get_between_nodes(
                    cls, driver, source_node_uuid, target_node_uuid
                )
            except NotImplementedError:
                pass

        match_query = """
            MATCH (n:Entity {uuid: $source_node_uuid})-[e:RELATES_TO]->(m:Entity {uuid: $target_node_uuid})
        """
        records, _, _ = await driver.execute_query(
            match_query
            + """
            RETURN
            """
            + get_entity_edge_return_query(driver.provider),
            source_node_uuid=source_node_uuid,
            target_node_uuid=target_node_uuid,
            routing_='r',
        )

        edges = [get_entity_edge_from_record(record, driver.provider) for record in records]

        return edges

    @classmethod
    async def get_by_uuids(cls, driver: GraphDriver, uuids: list[str], group_id: str | None = None):
        """Get entity edges by UUID.

        Parameters
        ----------
        driver : GraphDriver
            The graph driver.
        uuids : list[str]
            The edge UUIDs.
        group_id : str | None
            If set, edges from other groups are excluded. If None, no group check is performed.
        """
        if driver.graph_operations_interface:
            try:
                edges = await driver.graph_operations_interface.edge_get_by_uuids(
                    cls, driver, uuids
                )
            except NotImplementedError:
                pass
            else:
                if group_id is not None:
                    edges = [edge for edge in edges if edge.group_id == group_id]
                return edges

        if len(uuids) == 0:
            return []

        group_filter: LiteralString = 'AND e.group_id = $group_id' if group_id is not None else ''
        match_query = (
            """
            MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
            WHERE e.uuid IN $uuids
            """
            + group_filter
            + """
            RETURN
            """
        )
        records, _, _ = await driver.execute_query(
            match_query + get_entity_edge_return_query(driver.provider),
            uuids=uuids,
            group_id=group_id,
            routing_='r',
        )

        edges = [get_entity_edge_from_record(record, driver.provider) for record in records]
        if group_id is not None:
            edges = [edge for edge in edges if edge.group_id == group_id]

        return edges

    @classmethod
    async def get_by_group_ids(
        cls,
        driver: GraphDriver,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
        with_embeddings: bool = False,
    ):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.edge_get_by_group_ids(
                    cls, driver, group_ids, limit, uuid_cursor
                )
            except NotImplementedError:
                pass

        cursor_query: str = (
            f'AND {range_operand("e.uuid", driver.provider)} < $uuid' if uuid_cursor else ''
        )
        limit_query: LiteralString = 'LIMIT $limit' if limit is not None else ''
        with_embeddings_query: LiteralString = (
            """,
                e.fact_embedding AS fact_embedding
                """
            if with_embeddings
            else ''
        )

        match_query = """
            MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
        """
        records, _, _ = await driver.execute_query(
            match_query
            + """
            WHERE e.group_id IN $group_ids
            """
            + cursor_query
            + """
            RETURN
            """
            + get_entity_edge_return_query(driver.provider)
            + with_embeddings_query
            + """
            ORDER BY e.uuid DESC
            """
            + limit_query,
            group_ids=group_ids,
            uuid=uuid_cursor,
            limit=limit,
            routing_='r',
        )

        edges = [get_entity_edge_from_record(record, driver.provider) for record in records]

        if len(edges) == 0:
            raise GroupsEdgesNotFoundError(group_ids)
        return edges

    @classmethod
    async def get_by_node_uuid(cls, driver: GraphDriver, node_uuid: str):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.edge_get_by_node_uuid(
                    cls, driver, node_uuid
                )
            except NotImplementedError:
                pass

        match_query = """
            MATCH (n:Entity {uuid: $node_uuid})-[e:RELATES_TO]-(m:Entity)
        """
        records, _, _ = await driver.execute_query(
            match_query
            + """
            RETURN
            """
            + get_entity_edge_return_query(driver.provider),
            node_uuid=node_uuid,
            routing_='r',
        )

        edges = [get_entity_edge_from_record(record, driver.provider) for record in records]

        return edges


class CommunityEdge(Edge):
    async def save(self, driver: GraphDriver):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.community_edge_save(self, driver)
            except NotImplementedError:
                pass

        result = await driver.execute_query(
            get_community_edge_save_query(driver.provider),
            community_uuid=self.source_node_uuid,
            entity_uuid=self.target_node_uuid,
            uuid=self.uuid,
            group_id=self.group_id,
            created_at=self.created_at,
        )

        logger.debug(f'Saved edge to Graph: {self.uuid}')

        return result

    @classmethod
    async def get_by_uuid(cls, driver: GraphDriver, uuid: str):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.community_edge_get_by_uuid(
                    cls, driver, uuid
                )
            except NotImplementedError:
                pass

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Community)-[e:HAS_MEMBER {uuid: $uuid}]->(m)
            RETURN
            """
            + COMMUNITY_EDGE_RETURN,
            uuid=uuid,
            routing_='r',
        )

        edges = [get_community_edge_from_record(record) for record in records]

        return edges[0]

    @classmethod
    async def get_by_uuids(cls, driver: GraphDriver, uuids: list[str]):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.community_edge_get_by_uuids(
                    cls, driver, uuids
                )
            except NotImplementedError:
                pass

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Community)-[e:HAS_MEMBER]->(m)
            WHERE e.uuid IN $uuids
            RETURN
            """
            + COMMUNITY_EDGE_RETURN,
            uuids=uuids,
            routing_='r',
        )

        edges = [get_community_edge_from_record(record) for record in records]

        return edges

    @classmethod
    async def get_by_group_ids(
        cls,
        driver: GraphDriver,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.community_edge_get_by_group_ids(
                    cls, driver, group_ids, limit, uuid_cursor
                )
            except NotImplementedError:
                pass

        cursor_query: str = (
            f'AND {range_operand("e.uuid", driver.provider)} < $uuid' if uuid_cursor else ''
        )
        limit_query: LiteralString = 'LIMIT $limit' if limit is not None else ''

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Community)-[e:HAS_MEMBER]->(m)
            WHERE e.group_id IN $group_ids
            """
            + cursor_query
            + """
            RETURN
            """
            + COMMUNITY_EDGE_RETURN
            + """
            ORDER BY e.uuid DESC
            """
            + limit_query,
            group_ids=group_ids,
            uuid=uuid_cursor,
            limit=limit,
            routing_='r',
        )

        edges = [get_community_edge_from_record(record) for record in records]

        return edges


class HasEpisodeEdge(Edge):
    async def save(self, driver: GraphDriver):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.has_episode_edge_save(self, driver)
            except NotImplementedError:
                pass

        result = await driver.execute_query(
            HAS_EPISODE_EDGE_SAVE,
            saga_uuid=self.source_node_uuid,
            episode_uuid=self.target_node_uuid,
            uuid=self.uuid,
            group_id=self.group_id,
            created_at=self.created_at,
        )

        logger.debug(f'Saved edge to Graph: {self.uuid}')

        return result

    async def delete(self, driver: GraphDriver):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.has_episode_edge_delete(self, driver)
            except NotImplementedError:
                pass

        await driver.execute_query(
            """
            MATCH (n:Saga)-[e:HAS_EPISODE {uuid: $uuid}]->(m:Episodic)
            DELETE e
            """,
            uuid=self.uuid,
        )

        logger.debug(f'Deleted Edge: {self.uuid}')

    @classmethod
    async def get_by_uuid(cls, driver: GraphDriver, uuid: str):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.has_episode_edge_get_by_uuid(
                    cls, driver, uuid
                )
            except NotImplementedError:
                pass

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Saga)-[e:HAS_EPISODE {uuid: $uuid}]->(m:Episodic)
            RETURN
            """
            + HAS_EPISODE_EDGE_RETURN,
            uuid=uuid,
            routing_='r',
        )

        edges = [get_has_episode_edge_from_record(record) for record in records]

        if len(edges) == 0:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    @classmethod
    async def get_by_uuids(cls, driver: GraphDriver, uuids: list[str]):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.has_episode_edge_get_by_uuids(
                    cls, driver, uuids
                )
            except NotImplementedError:
                pass

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Saga)-[e:HAS_EPISODE]->(m:Episodic)
            WHERE e.uuid IN $uuids
            RETURN
            """
            + HAS_EPISODE_EDGE_RETURN,
            uuids=uuids,
            routing_='r',
        )

        edges = [get_has_episode_edge_from_record(record) for record in records]

        return edges

    @classmethod
    async def get_by_group_ids(
        cls,
        driver: GraphDriver,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.has_episode_edge_get_by_group_ids(
                    cls, driver, group_ids, limit, uuid_cursor
                )
            except NotImplementedError:
                pass

        cursor_query: str = (
            f'AND {range_operand("e.uuid", driver.provider)} < $uuid' if uuid_cursor else ''
        )
        limit_query: LiteralString = 'LIMIT $limit' if limit is not None else ''

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Saga)-[e:HAS_EPISODE]->(m:Episodic)
            WHERE e.group_id IN $group_ids
            """
            + cursor_query
            + """
            RETURN
            """
            + HAS_EPISODE_EDGE_RETURN
            + """
            ORDER BY e.uuid DESC
            """
            + limit_query,
            group_ids=group_ids,
            uuid=uuid_cursor,
            limit=limit,
            routing_='r',
        )

        edges = [get_has_episode_edge_from_record(record) for record in records]

        return edges


class NextEpisodeEdge(Edge):
    async def save(self, driver: GraphDriver):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.next_episode_edge_save(self, driver)
            except NotImplementedError:
                pass

        result = await driver.execute_query(
            NEXT_EPISODE_EDGE_SAVE,
            source_episode_uuid=self.source_node_uuid,
            target_episode_uuid=self.target_node_uuid,
            uuid=self.uuid,
            group_id=self.group_id,
            created_at=self.created_at,
        )

        logger.debug(f'Saved edge to Graph: {self.uuid}')

        return result

    async def delete(self, driver: GraphDriver):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.next_episode_edge_delete(
                    self, driver
                )
            except NotImplementedError:
                pass

        await driver.execute_query(
            """
            MATCH (n:Episodic)-[e:NEXT_EPISODE {uuid: $uuid}]->(m:Episodic)
            DELETE e
            """,
            uuid=self.uuid,
        )

        logger.debug(f'Deleted Edge: {self.uuid}')

    @classmethod
    async def get_by_uuid(cls, driver: GraphDriver, uuid: str):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.next_episode_edge_get_by_uuid(
                    cls, driver, uuid
                )
            except NotImplementedError:
                pass

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Episodic)-[e:NEXT_EPISODE {uuid: $uuid}]->(m:Episodic)
            RETURN
            """
            + NEXT_EPISODE_EDGE_RETURN,
            uuid=uuid,
            routing_='r',
        )

        edges = [get_next_episode_edge_from_record(record) for record in records]

        if len(edges) == 0:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    @classmethod
    async def get_by_uuids(cls, driver: GraphDriver, uuids: list[str]):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.next_episode_edge_get_by_uuids(
                    cls, driver, uuids
                )
            except NotImplementedError:
                pass

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Episodic)-[e:NEXT_EPISODE]->(m:Episodic)
            WHERE e.uuid IN $uuids
            RETURN
            """
            + NEXT_EPISODE_EDGE_RETURN,
            uuids=uuids,
            routing_='r',
        )

        edges = [get_next_episode_edge_from_record(record) for record in records]

        return edges

    @classmethod
    async def get_by_group_ids(
        cls,
        driver: GraphDriver,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ):
        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.next_episode_edge_get_by_group_ids(
                    cls, driver, group_ids, limit, uuid_cursor
                )
            except NotImplementedError:
                pass

        cursor_query: str = (
            f'AND {range_operand("e.uuid", driver.provider)} < $uuid' if uuid_cursor else ''
        )
        limit_query: LiteralString = 'LIMIT $limit' if limit is not None else ''

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Episodic)-[e:NEXT_EPISODE]->(m:Episodic)
            WHERE e.group_id IN $group_ids
            """
            + cursor_query
            + """
            RETURN
            """
            + NEXT_EPISODE_EDGE_RETURN
            + """
            ORDER BY e.uuid DESC
            """
            + limit_query,
            group_ids=group_ids,
            uuid=uuid_cursor,
            limit=limit,
            routing_='r',
        )

        edges = [get_next_episode_edge_from_record(record) for record in records]

        return edges


# Edge helpers
def get_episodic_edge_from_record(record: Any) -> EpisodicEdge:
    return EpisodicEdge(
        uuid=record['uuid'],
        group_id=record['group_id'],
        source_node_uuid=record['source_node_uuid'],
        target_node_uuid=record['target_node_uuid'],
        created_at=parse_db_date(record['created_at']),  # type: ignore
    )


def entity_edge_save_row(
    edge: EntityEdge,
    *,
    source_key: str = 'source_node_uuid',
    target_key: str = 'target_node_uuid',
    with_attributes: bool = True,
) -> dict[str, Any]:
    """The row a full-replace entity-edge save writes.

    Archolith fork: every save path builds its row here, so none drops a core field (upstream
    driver ops omitted reference_time, menhir#260) and no attribute replaces one. Attributes can
    hold stale string copies of typed fields, so a core field always wins over an attribute.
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
    if with_attributes:
        for key, value in (edge.attributes or {}).items():
            if key not in row:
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

    Archolith fork (menhir#259): the save keeps an earlier stored expiry over a stale
    incoming one. Without this the caller's edges, and the AddEpisodeResults built from them,
    would report an edge live that is stored expired. Records lacking the effective values
    (other providers) change nothing. For copies of one edge the last row is the stored state.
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
    """Log each edge loaded from the store that the save skipped as deleted (menhir#261)."""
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


async def save_entity_edge_rows(
    run: Callable[..., Awaitable[Any]],
    edges: list[EntityEdge],
    rows: list[dict[str, Any]],
    provider: GraphProvider,
) -> None:
    """A loaded copy makes every row with its UUID update-only."""
    loaded = {edge.uuid for edge in edges if edge._loaded_from_store}
    fresh_rows = [row for row in rows if row['uuid'] not in loaded]
    loaded_rows = [row for row in rows if row['uuid'] in loaded]

    records: list[Any] = []
    missing_result = False

    if provider == GraphProvider.FALKORDB and fresh_rows and loaded_rows:
        # Falkor sessions have no rollback across statements.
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

    if not missing_result:
        report_deleted_edges_not_saved(edges, records)

    apply_saved_expiry(edges, records)


async def save_entity_edge_rows_neo4j(
    run: Callable[..., Awaitable[Any]], edges: list[EntityEdge], rows: list[dict[str, Any]]
) -> None:
    """Compatibility entry point for existing fork callers."""
    await save_entity_edge_rows(run, edges, rows, GraphProvider.NEO4J)


def get_entity_edge_from_record(record: Any, provider: GraphProvider) -> EntityEdge:
    episodes = record['episodes']
    attributes = record['attributes']
    attributes.pop('uuid', None)
    attributes.pop('source_node_uuid', None)
    attributes.pop('target_node_uuid', None)
    attributes.pop('fact', None)
    attributes.pop('fact_embedding', None)
    attributes.pop('name', None)
    attributes.pop('group_id', None)
    attributes.pop('episodes', None)
    attributes.pop('created_at', None)
    attributes.pop('expired_at', None)
    attributes.pop('valid_at', None)
    attributes.pop('invalid_at', None)
    attributes.pop('reference_time', None)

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


def get_community_edge_from_record(record: Any):
    return CommunityEdge(
        uuid=record['uuid'],
        group_id=record['group_id'],
        source_node_uuid=record['source_node_uuid'],
        target_node_uuid=record['target_node_uuid'],
        created_at=parse_db_date(record['created_at']),  # type: ignore
    )


def get_has_episode_edge_from_record(record: Any) -> HasEpisodeEdge:
    return HasEpisodeEdge(
        uuid=record['uuid'],
        group_id=record['group_id'],
        source_node_uuid=record['source_node_uuid'],
        target_node_uuid=record['target_node_uuid'],
        created_at=parse_db_date(record['created_at']),  # type: ignore
    )


def get_next_episode_edge_from_record(record: Any) -> NextEpisodeEdge:
    return NextEpisodeEdge(
        uuid=record['uuid'],
        group_id=record['group_id'],
        source_node_uuid=record['source_node_uuid'],
        target_node_uuid=record['target_node_uuid'],
        created_at=parse_db_date(record['created_at']),  # type: ignore
    )


async def create_entity_edge_embeddings(embedder: EmbedderClient, edges: list[EntityEdge]):
    # filter out falsey values from edges
    filtered_edges = [edge for edge in edges if edge.fact]

    if len(filtered_edges) == 0:
        return
    fact_embeddings = await embedder.create_batch([edge.fact for edge in filtered_edges])
    for edge, fact_embedding in zip(filtered_edges, fact_embeddings, strict=True):
        edge.fact_embedding = fact_embedding
