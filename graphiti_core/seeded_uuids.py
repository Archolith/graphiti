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

from collections.abc import Collection, Sequence
from uuid import NAMESPACE_URL, uuid5

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode
from graphiti_core.utils.maintenance.dedup_helpers import normalize_string_exact


def seeded_uuid(seed: str, kind: str, index: int) -> str:
    """Return the uuid of the `index`-th item of `kind` for `seed`.

    The uuid depends on the seed, the kind and the position of the item in the input
    order of the producer. It does not depend on the time or on the order of task completion.
    """
    return str(uuid5(NAMESPACE_URL, f'graphiti:uuid_seed:{seed}:{kind}:{index}'))


def reseed_extraction(
    seed: str,
    nodes: Sequence[EntityNode],
    edges: Sequence[EntityEdge] | None = None,
    node_episode_index_map: dict[str, list[int]] | None = None,
    node_kind: str = 'node',
    edge_kind: str = 'edge',
    preserve: Collection[str] = (),
) -> dict[str, str]:
    """Replace the uuids of freshly extracted nodes and edges with seeded uuids, in list order.

    Changes the objects in place. The edge endpoints and the keys of `node_episode_index_map`
    follow the new node uuids. A node whose uuid is in `preserve` keeps it, and its index is
    still used up, so the uuids of the other nodes are the same as without `preserve`.
    Returns the map from old to new node uuid; preserved nodes are not in it.
    """
    node_map: dict[str, str] = {}
    for index, node in enumerate(nodes):
        if node.uuid in preserve:
            continue
        new_uuid = seeded_uuid(seed, node_kind, index)
        node_map[node.uuid] = new_uuid
        node.uuid = new_uuid

    if node_episode_index_map:
        items = [(node_map.get(key, key), value) for key, value in node_episode_index_map.items()]
        node_episode_index_map.clear()
        node_episode_index_map.update(items)

    for index, edge in enumerate(edges or []):
        edge.uuid = seeded_uuid(seed, edge_kind, index)
        edge.source_node_uuid = node_map.get(edge.source_node_uuid, edge.source_node_uuid)
        edge.target_node_uuid = node_map.get(edge.target_node_uuid, edge.target_node_uuid)

    return node_map


async def ensure_seeded_uuids_free(
    driver: GraphDriver,
    group_id: str,
    nodes: Sequence[EntityNode],
    edges: Sequence[EntityEdge] | None = None,
    preserve: Collection[str] = (),
) -> None:
    """Raise ValueError when a seeded uuid is already stored for a different entity or fact.

    A uuid from a seed depends only on the seed, the kind and the position, and a save replaces
    the whole stored row. A repeated seed with a different extraction would overwrite unrelated
    rows. The same seed with the same items passes. A stored entity must have the same name
    (compared with ``normalize_string_exact``) and a stored edge the same fact. Edges are
    compared by fact only: at this point their endpoints are still unresolved, so an honest
    re-run must not be refused. Nodes in ``preserve`` keep their own uuid and are not read.
    Reads nothing when there are no items. The message names the uuid, never a name or a fact.
    """
    node_uuids = [node.uuid for node in nodes if node.uuid not in preserve]
    edge_uuids = [edge.uuid for edge in edges or []]
    if node_uuids:
        stored_nodes = await driver.entity_node_ops.get_by_uuids(
            driver, node_uuids, group_id=group_id
        )
        names = {node.uuid: node.name for node in nodes}
        for stored in stored_nodes:
            new_name = names.get(stored.uuid)
            if new_name is not None and normalize_string_exact(
                stored.name
            ) != normalize_string_exact(new_name):
                raise ValueError(
                    f'uuid_seed: the seeded uuid {stored.uuid} is already stored for a different '
                    'entity; use a different uuid_seed'
                )
    if edge_uuids:
        stored_edges = await driver.entity_edge_ops.get_by_uuids(
            driver, edge_uuids, group_id=group_id
        )
        facts = {edge.uuid: edge.fact for edge in edges or []}
        for stored_edge in stored_edges:
            new_fact = facts.get(stored_edge.uuid)
            if new_fact is not None and normalize_string_exact(
                stored_edge.fact
            ) != normalize_string_exact(new_fact):
                raise ValueError(
                    f'uuid_seed: the seeded uuid {stored_edge.uuid} is already stored for a '
                    'different fact; use a different uuid_seed'
                )
