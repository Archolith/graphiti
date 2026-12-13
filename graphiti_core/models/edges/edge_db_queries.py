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

from graphiti_core.driver.driver import GraphProvider

EPISODIC_EDGE_SAVE = """
    MATCH (episode:Episodic {uuid: $episode_uuid})
    MATCH (node:Entity {uuid: $entity_uuid})
    MERGE (episode)-[e:MENTIONS {uuid: $uuid}]->(node)
    SET
        e.group_id = $group_id,
        e.created_at = $created_at
    RETURN e.uuid AS uuid
"""


def get_episodic_edge_save_bulk_query(provider: GraphProvider) -> str:
    return """
        UNWIND $episodic_edges AS edge
        MATCH (episode:Episodic {uuid: edge.source_node_uuid})
        MATCH (node:Entity {uuid: edge.target_node_uuid})
        MERGE (episode)-[e:MENTIONS {uuid: edge.uuid}]->(node)
        SET
            e.group_id = edge.group_id,
            e.created_at = edge.created_at
        RETURN e.uuid AS uuid
    """


EPISODIC_EDGE_RETURN = """
    e.uuid AS uuid,
    e.group_id AS group_id,
    n.uuid AS source_node_uuid,
    m.uuid AS target_node_uuid,
    e.created_at AS created_at
"""


# Full-replace save of a Neo4j entity edge that never undoes a stored expiry. A writer that
# fetched the edge before another writer expired it would otherwise save it back live, or with a
# later end. Once the stored edge is expired, the save keeps the earliest expired_at and the
# earliest non-null invalid_at (the reconcile_edge_copies rule). The lock write comes first so
# the stored values read next are the latest committed ones (read committed); the full replace
# then drops the lock property.
_NEO4J_KEEP_STORED_EXPIRY = """
                SET e._graphiti_save_lock = true
                WITH e{carry}, e.expired_at AS stored_expired_at, e.invalid_at AS stored_invalid_at
                SET e = {row}
                FOREACH (keep IN CASE WHEN stored_expired_at IS NOT NULL THEN [1] ELSE [] END |
                    SET e.expired_at = CASE
                            WHEN {row}.expired_at IS NULL OR stored_expired_at < {row}.expired_at
                            THEN stored_expired_at ELSE {row}.expired_at END,
                        e.invalid_at = CASE
                            WHEN {row}.invalid_at IS NULL
                                OR (stored_invalid_at IS NOT NULL AND stored_invalid_at < {row}.invalid_at)
                            THEN stored_invalid_at ELSE {row}.invalid_at END)
"""


# FalkorDB serializes writes per graph. Capture the two old values inside the same command,
# before replacing the map. The driver serializes datetimes to comparable UTC ISO strings.
# Only an expired edge constrains invalid_at: a live edge's planned end can still change.
_FALKOR_KEEP_STORED_EXPIRY = """
                WITH {rel}{carry}, {rel}.expired_at AS stored_expired_at,
                     {rel}.invalid_at AS stored_invalid_at
                SET {rel} = {row}
                SET {rel}.fact_embedding = vecf32({row}.fact_embedding),
                    {rel}.expired_at = CASE
                        WHEN stored_expired_at IS NOT NULL
                             AND ({row}.expired_at IS NULL OR stored_expired_at < {row}.expired_at)
                        THEN stored_expired_at ELSE {row}.expired_at END,
                    {rel}.invalid_at = CASE
                        WHEN stored_expired_at IS NOT NULL AND stored_invalid_at IS NOT NULL
                             AND ({row}.invalid_at IS NULL OR stored_invalid_at < {row}.invalid_at)
                        THEN stored_invalid_at ELSE {row}.invalid_at END
"""


def _falkor_edge_save(*, bulk: bool, stored: bool, mixed: bool = False) -> str:
    """Only a new edge may create a relationship. Match loaded edges in the same write."""
    row = 'edge' if bulk else '$edge_data'
    rel = 'r' if bulk else 'e'
    key = 'node_uuid' if bulk else 'uuid'
    action = 'MATCH' if stored else 'MERGE'
    guard = ''
    if mixed:
        # Keep the existence check and all writes in a single Falkor command.
        guard = """
        OPTIONAL MATCH (source)-[existing:RELATES_TO {uuid: edge.uuid}]->(target)
        WITH source, target, edge, existing
        WHERE existing IS NOT NULL OR NOT (edge.uuid IN $loaded_uuids)
        """
    unwind = 'UNWIND $entity_edges AS edge' if bulk else ''
    keep = _FALKOR_KEEP_STORED_EXPIRY.format(rel=rel, row=row, carry=', edge' if bulk else '')
    return f"""
        {unwind}
        MATCH (source:Entity {{uuid: {row}.source_{key}}})
        MATCH (target:Entity {{uuid: {row}.target_{key}}})
        {guard}
        {action} (source)-[{rel}:RELATES_TO {{uuid: {row}.uuid}}]->(target)
        {keep}
        RETURN {rel}.uuid AS uuid, {rel}.expired_at AS expired_at, {rel}.invalid_at AS invalid_at
    """


def get_falkor_mixed_edge_save_query() -> str:
    return _falkor_edge_save(bulk=True, stored=False, mixed=True)


# Archolith fork (menhir#261): the save of an edge loaded from the store. After the endpoints
# match, every stored copy of its uuid is locked; when none is left, another writer deleted the
# edge and the row is skipped, so a stale save never recreates it. A delete that commits
# between reading the copies and locking them fails this transaction instead. The copies are
# unlocked after the save (a copy that is e already lost the lock to the full replace).
_NEO4J_LOCK_STORED_COPIES = """
                WITH source, target{carry}, [()-[stored:RELATES_TO {{uuid: {row}.uuid}}]->() | stored] AS stored_copies
                WHERE size(stored_copies) > 0
                FOREACH (stored IN stored_copies | SET stored._graphiti_save_lock = true)
"""
_NEO4J_UNLOCK_STORED_COPIES = """
                FOREACH (stored IN stored_copies | REMOVE stored._graphiti_save_lock)
"""


def get_entity_edge_save_query(
    provider: GraphProvider, has_aoss: bool = False, stored: bool = False
) -> str:
    """Save one entity edge. ``stored`` (Neo4j and FalkorDB): the edge was loaded from the store, so the
    save skips it when another writer has deleted it (menhir#261)."""
    match provider:
        case GraphProvider.FALKORDB:
            return _falkor_edge_save(bulk=False, stored=stored)
        case GraphProvider.NEPTUNE:
            return """
                MATCH (source:Entity {uuid: $edge_data.source_uuid})
                MATCH (target:Entity {uuid: $edge_data.target_uuid})
                MERGE (source)-[e:RELATES_TO {uuid: $edge_data.uuid}]->(target)
                SET e = removeKeyFromMap(removeKeyFromMap($edge_data, "fact_embedding"), "episodes")
                SET e.fact_embedding = join([x IN coalesce($edge_data.fact_embedding, []) | toString(x) ], ",")
                SET e.episodes = join($edge_data.episodes, ",")
                RETURN $edge_data.uuid AS uuid
            """
        case GraphProvider.RELATE:
            return """
                MATCH (source:Entity {uuid: $edge_data.source_uuid})
                MATCH (target:Entity {uuid: $edge_data.target_uuid})
                MERGE (source)-[e:RELATES_TO {uuid: $edge_data.uuid}]->(target)
                SET e = $edge_data
                RETURN e.uuid AS uuid
            """
        case _:  # Neo4j
            save_embedding_query = (
                """WITH e CALL db.create.setRelationshipVectorProperty(e, "fact_embedding", $edge_data.fact_embedding)"""
                if not has_aoss
                else ''
            )
            if stored:
                return (
                    """
                        MATCH (source:Entity {uuid: $edge_data.source_uuid})
                        MATCH (target:Entity {uuid: $edge_data.target_uuid})
                        """
                    + _NEO4J_LOCK_STORED_COPIES.format(row='$edge_data', carry='')
                    + """
                        MERGE (source)-[e:RELATES_TO {uuid: $edge_data.uuid}]->(target)
                        """
                    + _NEO4J_KEEP_STORED_EXPIRY.format(row='$edge_data', carry=', stored_copies')
                    + _NEO4J_UNLOCK_STORED_COPIES
                    + save_embedding_query
                    + """
                RETURN e.uuid AS uuid, e.expired_at AS expired_at, e.invalid_at AS invalid_at
                """
                )
            return (
                (
                    """
                        MATCH (source:Entity {uuid: $edge_data.source_uuid})
                        MATCH (target:Entity {uuid: $edge_data.target_uuid})
                        MERGE (source)-[e:RELATES_TO {uuid: $edge_data.uuid}]->(target)
                        """
                    + _NEO4J_KEEP_STORED_EXPIRY.format(row='$edge_data', carry='')
                    + save_embedding_query
                )
                + """
                RETURN e.uuid AS uuid, e.expired_at AS expired_at, e.invalid_at AS invalid_at
                """
            )


def get_entity_edge_save_bulk_query(
    provider: GraphProvider, has_aoss: bool = False, stored: bool = False
) -> str:
    """Save a batch of entity edges. ``stored`` (Neo4j and FalkorDB): every row is an edge loaded from
    the store, skipped when another writer has deleted it (menhir#261)."""
    match provider:
        case GraphProvider.FALKORDB:
            return _falkor_edge_save(bulk=True, stored=stored)
        case GraphProvider.NEPTUNE:
            return """
                UNWIND $entity_edges AS edge
                MATCH (source:Entity {uuid: edge.source_node_uuid})
                MATCH (target:Entity {uuid: edge.target_node_uuid})
                MERGE (source)-[r:RELATES_TO {uuid: edge.uuid}]->(target)
                SET r = removeKeyFromMap(removeKeyFromMap(edge, "fact_embedding"), "episodes")
                SET r.fact_embedding = join([x IN coalesce(edge.fact_embedding, []) | toString(x) ], ",")
                SET r.episodes = join(edge.episodes, ",")
                RETURN edge.uuid AS uuid
            """
        case GraphProvider.RELATE:
            return """
                UNWIND $entity_edges AS edge
                MATCH (source:Entity {uuid: edge.source_node_uuid})
                MATCH (target:Entity {uuid: edge.target_node_uuid})
                MERGE (source)-[e:RELATES_TO {uuid: edge.uuid}]->(target)
                SET e = edge
                RETURN edge.uuid AS uuid
            """
        case _:
            save_embedding_query = (
                'WITH e, edge CALL db.create.setRelationshipVectorProperty(e, "fact_embedding", edge.fact_embedding)'
                if not has_aoss
                else ''
            )
            if stored:
                return (
                    """
                    UNWIND $entity_edges AS edge
                    MATCH (source:Entity {uuid: edge.source_node_uuid})
                    MATCH (target:Entity {uuid: edge.target_node_uuid})
                    """
                    + _NEO4J_LOCK_STORED_COPIES.format(row='edge', carry=', edge')
                    + """
                    MERGE (source)-[e:RELATES_TO {uuid: edge.uuid}]->(target)
                    """
                    + _NEO4J_KEEP_STORED_EXPIRY.format(row='edge', carry=', edge, stored_copies')
                    + _NEO4J_UNLOCK_STORED_COPIES
                    + save_embedding_query
                    + """
                RETURN edge.uuid AS uuid, e.expired_at AS expired_at, e.invalid_at AS invalid_at
            """
                )
            return (
                """
                    UNWIND $entity_edges AS edge
                    MATCH (source:Entity {uuid: edge.source_node_uuid})
                    MATCH (target:Entity {uuid: edge.target_node_uuid})
                    MERGE (source)-[e:RELATES_TO {uuid: edge.uuid}]->(target)
                    """
                + _NEO4J_KEEP_STORED_EXPIRY.format(row='edge', carry=', edge')
                + save_embedding_query
                + """
                RETURN edge.uuid AS uuid, e.expired_at AS expired_at, e.invalid_at AS invalid_at
            """
            )


def get_entity_edge_update_bulk_query(provider: GraphProvider, has_aoss: bool = False) -> str:
    """Return the bulk save query of the provider, with `MATCH` in the place of `MERGE`.

    The query changes an edge that exists and creates nothing. Concurrent ingestion
    uses it to update a stored edge, so that an edge that a different writer deleted
    is not created again.
    """
    query = get_entity_edge_save_bulk_query(provider, has_aoss)
    if query.count('MERGE (source)-[') != 1:
        raise ValueError(f'no update query for the entity edge save query of {provider}')
    return query.replace('MERGE (source)-[', 'MATCH (source)-[')


def get_entity_edge_return_query(provider: GraphProvider) -> str:
    # `fact_embedding` is not returned by default and must be manually loaded using `load_fact_embedding()`.
    # Direction semantics: NEO4J/FALKORDB/NEPTUNE read source/target from the relationship itself
    # via Cypher's built-in `startNode(e)`/`endNode(e)`, so the returned direction matches the
    # stored relationship regardless of whether the surrounding MATCH is directed or undirected.
    if provider == GraphProvider.NEPTUNE:
        return """
        e.uuid AS uuid,
        startNode(e).uuid AS source_node_uuid,
        endNode(e).uuid AS target_node_uuid,
        e.group_id AS group_id,
        e.name AS name,
        e.fact AS fact,
        split(e.episodes, ',') AS episodes,
        e.created_at AS created_at,
        e.expired_at AS expired_at,
        e.valid_at AS valid_at,
        e.invalid_at AS invalid_at,
        e.reference_time AS reference_time,
        properties(e) AS attributes
    """

    return """
        e.uuid AS uuid,
        startNode(e).uuid AS source_node_uuid,
        endNode(e).uuid AS target_node_uuid,
        e.group_id AS group_id,
        e.created_at AS created_at,
        e.name AS name,
        e.fact AS fact,
        e.episodes AS episodes,
        e.expired_at AS expired_at,
        e.valid_at AS valid_at,
        e.invalid_at AS invalid_at,
        e.reference_time AS reference_time,
        properties(e) AS attributes
    """


def get_community_edge_save_query(provider: GraphProvider) -> str:
    match provider:
        case GraphProvider.FALKORDB:
            return """
                MATCH (community:Community {uuid: $community_uuid})
                MATCH (node {uuid: $entity_uuid})
                MERGE (community)-[e:HAS_MEMBER {uuid: $uuid}]->(node)
                SET e = {uuid: $uuid, group_id: $group_id, created_at: $created_at}
                RETURN e.uuid AS uuid
            """
        case GraphProvider.NEPTUNE:
            return """
                MATCH (community:Community {uuid: $community_uuid})
                MATCH (node {uuid: $entity_uuid})
                WHERE node:Entity OR node:Community
                MERGE (community)-[r:HAS_MEMBER {uuid: $uuid}]->(node)
                SET r.uuid= $uuid
                SET r.group_id= $group_id
                SET r.created_at= $created_at
                RETURN r.uuid AS uuid
            """
        case _:  # Neo4j
            return """
                MATCH (community:Community {uuid: $community_uuid})
                MATCH (node:Entity | Community {uuid: $entity_uuid})
                MERGE (community)-[e:HAS_MEMBER {uuid: $uuid}]->(node)
                SET e = {uuid: $uuid, group_id: $group_id, created_at: $created_at}
                RETURN e.uuid AS uuid
            """


COMMUNITY_EDGE_RETURN = """
    e.uuid AS uuid,
    e.group_id AS group_id,
    n.uuid AS source_node_uuid,
    m.uuid AS target_node_uuid,
    e.created_at AS created_at
"""


HAS_EPISODE_EDGE_SAVE = """
    MATCH (saga:Saga {uuid: $saga_uuid, group_id: $group_id})
    MATCH (episode:Episodic {uuid: $episode_uuid, group_id: $group_id})
    MERGE (saga)-[e:HAS_EPISODE {uuid: $uuid}]->(episode)
    SET
        e.group_id = $group_id,
        e.created_at = $created_at
    RETURN e.uuid AS uuid
"""

HAS_EPISODE_EDGE_RETURN = """
    e.uuid AS uuid,
    e.group_id AS group_id,
    n.uuid AS source_node_uuid,
    m.uuid AS target_node_uuid,
    e.created_at AS created_at
"""


NEXT_EPISODE_EDGE_SAVE = """
    MATCH (source_episode:Episodic {uuid: $source_episode_uuid, group_id: $group_id})
    MATCH (target_episode:Episodic {uuid: $target_episode_uuid, group_id: $group_id})
    MERGE (source_episode)-[e:NEXT_EPISODE {uuid: $uuid}]->(target_episode)
    SET
        e.group_id = $group_id,
        e.created_at = $created_at
    RETURN e.uuid AS uuid
"""

NEXT_EPISODE_EDGE_RETURN = """
    e.uuid AS uuid,
    e.group_id AS group_id,
    n.uuid AS source_node_uuid,
    m.uuid AS target_node_uuid,
    e.created_at AS created_at
"""
