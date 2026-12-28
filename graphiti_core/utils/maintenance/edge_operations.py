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
from dataclasses import dataclass, field
from datetime import datetime
from time import time
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from graphiti_core.edge_expiry import (
    EdgeExpiryContext,
    EdgeExpiryDecision,
    EdgeExpiryHook,
    edge_expiry_kwargs,
    evaluate_edge_expiry_decision,
)
from graphiti_core.edge_invalidation import (
    EdgeInvalidationContext,
    EdgeInvalidationDecision,
    EdgeInvalidationHook,
    EdgeInvalidationReason,
    edge_invalidation_kwargs,
    evaluate_edge_invalidation_decision,
)
from graphiti_core.edges import (
    CommunityEdge,
    EntityEdge,
    EpisodicEdge,
    create_entity_edge_embeddings,
    reconcile_edge_copies,
)
from graphiti_core.errors import GraphitiRequestTooLargeError
from graphiti_core.graphiti_types import (
    GraphitiClients,
    generate_prompt_response,
)
from graphiti_core.helpers import semaphore_gather
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.llm_client.decisions_client_base import DecisionsClientBase
from graphiti_core.llm_client.errors import EmptyResponseError, OutputTruncatedError, RefusalError
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode
from graphiti_core.prompts.dedupe_edges import (
    DedupeEdgesPrompts,
    DefaultDedupeEdgesPrompts,
    EdgeDuplicate,
    EdgeDuplicateBatch,
)
from graphiti_core.prompts.extract_edges import Edge as ExtractedEdge
from graphiti_core.prompts.extract_edges import (
    EdgeTimestamps,
    ExtractedEdges,
)
from graphiti_core.prompts.lib import _OverrideGroup
from graphiti_core.prompts.prompt_helpers import to_prompt_json
from graphiti_core.search.search import search
from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.utils.datetime_utils import ensure_utc, utc_now
from graphiti_core.utils.maintenance.attribute_utils import apply_capped_attributes
from graphiti_core.utils.maintenance.dangling_endpoints import (
    prune_unreferenced_materialized_nodes,
    resolve_endpoint,
)
from graphiti_core.utils.maintenance.dedup_helpers import normalize_string_exact
from graphiti_core.utils.maintenance.edge_type_hierarchy import (
    classify_edge_subtypes,
    is_strict_ancestor,
    top_level_edge_types,
)
from graphiti_core.utils.maintenance.extraction_utils import build_edge_types_context
from graphiti_core.utils.maintenance.temporal_edge_utils import (
    apply_extracted_timestamps,
    normalize_future_temporal_bounds,
)
from graphiti_core.utils.text_utils import concatenate_episodes

if TYPE_CHECKING:
    from graphiti_core.ingestion.change_set import ResolutionTrace

logger = logging.getLogger(__name__)

DEFAULT_EDGE_NAME = 'RELATES_TO'

# Limits of one batched dedupe call (batch_edge_dedupe). A bigger set is split into chunks.
EDGE_DEDUP_BATCH_MAX_ITEMS = 12
EDGE_DEDUP_BATCH_MAX_CHARS = 24_000


def build_episodic_edges(
    entity_nodes: list[EntityNode],
    episode_uuid: str | list[str],
    created_at: datetime,
    node_episode_index_map: dict[str, list[int]] | None = None,
) -> list[EpisodicEdge]:
    """Build episodic (MENTIONED_IN) edges between entity nodes and episodes.

    Parameters
    ----------
    entity_nodes : list[EntityNode]
        Nodes to connect to episodes.
    episode_uuid : str | list[str]
        A single episode UUID or a list of episode UUIDs.
    created_at : datetime
        Timestamp for the edges.
    node_episode_index_map : dict[str, list[int]] | None
        Optional mapping from node UUID to 0-indexed episode positions.
        When provided with a list of episode_uuids, each node is connected
        only to its attributed episodes. When None, every node is connected
        to all episodes.
    """
    episode_uuids = [episode_uuid] if isinstance(episode_uuid, str) else episode_uuid

    episodic_edges: list[EpisodicEdge] = []
    for node in entity_nodes:
        if node_episode_index_map and node.uuid in node_episode_index_map:
            indices = node_episode_index_map[node.uuid]
        else:
            indices = list(range(len(episode_uuids)))

        for idx in indices:
            if 0 <= idx < len(episode_uuids):
                episodic_edges.append(
                    EpisodicEdge(
                        source_node_uuid=episode_uuids[idx],
                        target_node_uuid=node.uuid,
                        created_at=created_at,
                        group_id=node.group_id,
                    )
                )

    logger.debug(f'Built {len(episodic_edges)} episodic edges')

    return episodic_edges


def build_community_edges(
    entity_nodes: list[EntityNode],
    community_node: CommunityNode,
    created_at: datetime,
) -> list[CommunityEdge]:
    edges: list[CommunityEdge] = [
        CommunityEdge(
            source_node_uuid=community_node.uuid,
            target_node_uuid=node.uuid,
            created_at=created_at,
            group_id=community_node.group_id,
        )
        for node in entity_nodes
    ]

    return edges


async def extract_edges(
    clients: GraphitiClients,
    episode: EpisodicNode | list[EpisodicNode],
    nodes: list[EntityNode],
    previous_episodes: list[EpisodicNode],
    edge_type_map: dict[tuple[str, str], list[str]],
    group_id: str = '',
    edge_types: dict[str, type[BaseModel]] | None = None,
    strict_edge_types: bool = False,
    custom_extraction_instructions: str | None = None,
) -> tuple[list[EntityEdge], list[EntityNode]]:
    """Extract edges from one or more episodes.

    Parameters
    ----------
    episode : EpisodicNode | list[EpisodicNode]
        A single episode or a list of episodes to extract edges from.
        When a list is provided, their contents are concatenated for extraction
        and edges are linked to all episode UUIDs.

    Returns
    -------
    tuple[list[EntityEdge], list[EntityNode]]
        Extracted edges and any endpoint nodes materialized onto ``nodes`` for
        dangling source/target names that survived edge filters.
    """
    episodes = episode if isinstance(episode, list) else [episode]
    primary_episode = episodes[0]

    start = time()
    initial_node_uuids = {node.uuid for node in nodes}

    extract_edges_max_tokens = 16384

    prompt_edge_types = top_level_edge_types(edge_types)
    edge_types_context = build_edge_types_context(
        prompt_edge_types,
        edge_type_map,
    )
    if strict_edge_types and not edge_types_context:
        logger.debug('No edge types available for strict edge extraction')
        return [], []

    allowed_edge_type_names = set(prompt_edge_types or {}) if strict_edge_types else None

    # Build normalized name-to-node mapping for validation / materialization
    name_to_node: dict[str, EntityNode] = {
        normalize_string_exact(node.name): node for node in nodes
    }

    # Build episode attribution instructions for multi-episode extraction
    episode_attribution = ''
    if len(episodes) > 1:
        episode_attribution = (
            '\n8. **Episode Attribution**: The CURRENT_MESSAGE contains multiple episodes labeled '
            '[Episode 0], [Episode 1], etc. Each episode header includes a timestamp indicating '
            'when that episode occurred. Use the per-episode timestamp to resolve relative time '
            'mentions within each episode rather than relying solely on REFERENCE_TIME. '
            'For each extracted fact, set `episode_indices` '
            'to the 0-based list of episode numbers that the fact was derived from. '
            'A fact sourced from Episodes 0 and 1 should have `episode_indices: [0, 1]`.'
        )

    # Prepare context for LLM
    # Use the latest episode's timestamp as the primary reference time
    latest_episode = max(episodes, key=lambda ep: ep.valid_at)
    context = {
        'episode_content': concatenate_episodes(episodes),
        'nodes': [{'name': node.name, 'entity_types': sorted(node.labels)} for node in nodes],
        'previous_episodes': [
            {
                'content': ep.content,
                'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
            }
            for ep in previous_episodes
        ],
        'reference_time': latest_episode.valid_at,
        'edge_types': edge_types_context,
        'strict_edge_types': strict_edge_types,
        'custom_extraction_instructions': (custom_extraction_instructions or '')
        + episode_attribution,
    }

    llm_response = await generate_prompt_response(
        clients,
        'extract_edges.edge',
        context,
        response_model=ExtractedEdges,
        max_tokens=extract_edges_max_tokens,
    )
    all_edges_data = ExtractedEdges(**llm_response).edges

    # '' is a real group id; fall back to the episode's group only when none was given.
    edge_group_id = group_id if group_id is not None else primary_episode.group_id

    # Validate entity names; materialize dangling endpoints only for edges we keep
    edges_data: list[ExtractedEdge] = []
    for edge_data in all_edges_data:
        source_name = edge_data.source_entity_name.strip()
        target_name = edge_data.target_entity_name.strip()
        if not source_name or not target_name:
            logger.warning('Skipping edge with empty source or target entity name')
            continue

        if not edge_data.fact.strip():
            continue

        if (
            allowed_edge_type_names is not None
            and edge_data.relation_type not in allowed_edge_type_names
        ):
            logger.debug(
                'Skipping edge with relation type "%s" not in strict edge ontology',
                edge_data.relation_type,
            )
            continue

        source_node, _ = resolve_endpoint(
            source_name,
            group_id=edge_group_id,
            name_to_node=name_to_node,
            nodes=nodes,
        )
        target_node, _ = resolve_endpoint(
            target_name,
            group_id=edge_group_id,
            name_to_node=name_to_node,
            nodes=nodes,
        )

        # Keep canonical names on the edge payload for the conversion loop below
        edge_data.source_entity_name = source_node.name
        edge_data.target_entity_name = target_node.name
        edges_data.append(edge_data)

    end = time()
    logger.debug(f'Extracted {len(edges_data)} new edges in {(end - start) * 1000:.0f} ms')

    if len(edges_data) == 0:
        materialized_nodes = prune_unreferenced_materialized_nodes(
            nodes,
            initial_uuids=initial_node_uuids,
            referenced_uuids=set(),
        )
        return [], materialized_nodes

    # Convert the extracted data into EntityEdge objects
    edges = []
    for edge_data in edges_data:
        # Validate Edge Date information
        valid_at = edge_data.valid_at
        invalid_at = edge_data.invalid_at
        valid_at_datetime = None
        invalid_at_datetime = None

        # Names already validated / rewritten to canonical node names above
        source_node = name_to_node[normalize_string_exact(edge_data.source_entity_name)]
        target_node = name_to_node[normalize_string_exact(edge_data.target_entity_name)]

        source_node_uuid = source_node.uuid
        target_node_uuid = target_node.uuid

        if valid_at:
            try:
                valid_at_datetime = ensure_utc(
                    datetime.fromisoformat(valid_at.replace('Z', '+00:00'))
                )
            except ValueError:
                logger.warning('Error parsing valid_at date, skipping')

        if invalid_at:
            try:
                invalid_at_datetime = ensure_utc(
                    datetime.fromisoformat(invalid_at.replace('Z', '+00:00'))
                )
            except ValueError as e:
                logger.warning(f'WARNING: Error parsing invalid_at date: {e}. Input: {invalid_at}')

        # Map episode_indices (0-indexed) to episode UUIDs.
        # Clamp indices to valid range and fall back to all episodes if empty.
        edge_episode_uuids = []
        for idx in edge_data.episode_indices:
            if 0 <= idx < len(episodes):
                edge_episode_uuids.append(episodes[idx].uuid)
        if not edge_episode_uuids:
            edge_episode_uuids = [ep.uuid for ep in episodes]

        edge_reference_time = (
            episodes[edge_data.episode_indices[0]].valid_at
            if edge_data.episode_indices and 0 <= edge_data.episode_indices[0] < len(episodes)
            else primary_episode.valid_at
        )
        valid_at_datetime, invalid_at_datetime = normalize_future_temporal_bounds(
            edge_data.fact,
            edge_reference_time,
            valid_at_datetime,
            invalid_at_datetime,
        )

        edge = EntityEdge(
            source_node_uuid=source_node_uuid,
            target_node_uuid=target_node_uuid,
            name=edge_data.relation_type,
            group_id=group_id if group_id is not None else primary_episode.group_id,
            fact=edge_data.fact,
            episodes=edge_episode_uuids,
            created_at=utc_now(),
            valid_at=valid_at_datetime,
            invalid_at=invalid_at_datetime,
            reference_time=edge_reference_time,
        )
        edges.append(edge)
        logger.debug(
            f'Created new edge {edge.uuid} from {edge.source_node_uuid} to {edge.target_node_uuid}'
        )

    logger.debug(f'Extracted edges: {[e.uuid for e in edges]}')

    referenced_uuids = {edge.source_node_uuid for edge in edges} | {
        edge.target_node_uuid for edge in edges
    }
    materialized_nodes = prune_unreferenced_materialized_nodes(
        nodes,
        initial_uuids=initial_node_uuids,
        referenced_uuids=referenced_uuids,
    )
    if materialized_nodes:
        logger.warning(
            'Materialized %d dangling edge endpoint node(s) for group_id=%s',
            len(materialized_nodes),
            edge_group_id,
        )

    return edges, materialized_nodes


def pair_search_filter(edge: EntityEdge) -> SearchFilters:
    """Filter restricting an edge search to the extracted edge's endpoints.

    src IN {a, b} AND tgt IN {a, b} covers both orientations in one query.
    The filter can reduce the candidate set before ranking. It also
    admits self-loops on either endpoint when a != b -- callers drop those
    with same_pair_edges.
    """
    endpoints = [edge.source_node_uuid, edge.target_node_uuid]
    return SearchFilters(
        edge_source_node_uuids=endpoints,
        edge_target_node_uuids=endpoints,
    )


def same_pair_edges(extracted_edge: EntityEdge, candidates: list[EntityEdge]) -> list[EntityEdge]:
    """Keep only edges between the extracted edge's endpoints, either
    orientation (drops the self-loops a {a,b}x{a,b} endpoint filter admits)."""
    pair = {
        (extracted_edge.source_node_uuid, extracted_edge.target_node_uuid),
        (extracted_edge.target_node_uuid, extracted_edge.source_node_uuid),
    }
    return [edge for edge in candidates if (edge.source_node_uuid, edge.target_node_uuid) in pair]


async def gather_edge_candidates(
    clients: GraphitiClients,
    edges: list[EntityEdge],
    *,
    include_related: bool = True,
    include_invalidation: bool = True,
    group_id_filter: bool = False,
    use_semaphore_gather: bool = True,
) -> list[tuple[list[EntityEdge], list[EntityEdge]]]:
    related_edges_lists: list[list[EntityEdge]] = [[] for _ in edges]
    if include_related:
        related_searches = [
            search(
                clients,
                edge.fact,
                group_ids=[edge.group_id],
                config=EDGE_HYBRID_SEARCH_RRF,
                search_filter=pair_search_filter(edge),
                query_vector=edge.fact_embedding,
            )
            for edge in edges
        ]
        if use_semaphore_gather:
            related_search_results = list(
                await semaphore_gather(*related_searches, max_coroutines=clients.max_coroutines)
            )
        else:
            related_search_results = [await result for result in related_searches]
        related_edges_lists = [
            [
                candidate
                for candidate in same_pair_edges(edge, result.edges)
                if not group_id_filter or candidate.group_id == edge.group_id
            ]
            for edge, result in zip(edges, related_search_results, strict=True)
        ]
    invalidation_edges_lists: list[list[EntityEdge]] = (
        [] if include_invalidation else [[] for _ in edges]
    )
    if include_invalidation:
        invalidation_searches = [
            search(
                clients,
                edge.fact,
                group_ids=[edge.group_id],
                config=EDGE_HYBRID_SEARCH_RRF,
                search_filter=SearchFilters(),
                query_vector=edge.fact_embedding,
            )
            for edge in edges
        ]
        if use_semaphore_gather:
            invalidation_search_results = list(
                await semaphore_gather(
                    *invalidation_searches, max_coroutines=clients.max_coroutines
                )
            )
        else:
            invalidation_search_results = [await result for result in invalidation_searches]
        for extracted_edge, related_edges, result in zip(
            edges, related_edges_lists, invalidation_search_results, strict=True
        ):
            related_uuids = {edge.uuid for edge in related_edges}
            invalidation_edges = [edge for edge in result.edges if edge.uuid not in related_uuids]
            if group_id_filter:
                invalidation_edges = [
                    edge for edge in invalidation_edges if edge.group_id == extracted_edge.group_id
                ]
            invalidation_edges_lists.append(invalidation_edges)

    return list(zip(related_edges_lists, invalidation_edges_lists, strict=True))


def find_verbatim_related_edge(
    extracted_edge: EntityEdge, related_edges: list[EntityEdge]
) -> EntityEdge | None:
    """Return the first same-direction edge with the same normalized fact, or None."""
    normalized_fact = normalize_string_exact(extracted_edge.fact)
    for edge in related_edges:
        if (
            edge.source_node_uuid == extracted_edge.source_node_uuid
            and edge.target_node_uuid == extracted_edge.target_node_uuid
            and normalize_string_exact(edge.fact) == normalized_fact
        ):
            return edge
    return None


def _candidate_cannot_interact_temporally(
    candidate: EntityEdge, possible_resolved_edges: list[EntityEdge]
) -> bool:
    """True when ``candidate`` ended before every possible resolved edge started.

    Then ``_contradiction_invalidates`` is False for every pair (its first clause), and the
    candidate cannot start after a resolved edge, so it cannot expire one either. Every
    resolved edge needs a start date: an undated edge may be dated later.
    """
    candidate_invalid_at = ensure_utc(candidate.invalid_at)
    if candidate_invalid_at is None or not possible_resolved_edges:
        return False
    candidate_valid_at = ensure_utc(candidate.valid_at)
    for resolved in possible_resolved_edges:
        resolved_valid_at = ensure_utc(resolved.valid_at)
        if resolved_valid_at is None or candidate_invalid_at > resolved_valid_at:
            return False
        if candidate_valid_at is not None and candidate_valid_at > resolved_valid_at:
            return False
    return True


def prefilter_invalidation_candidates(
    extracted_edge: EntityEdge,
    related_edges: list[EntityEdge],
    invalidation_edges: list[EntityEdge],
) -> list[EntityEdge]:
    """Drop the invalidation candidates that provably cannot interact with the edge.

    The edge resolves to itself or to one of its duplicate candidates, so a candidate is
    dropped only when it cannot interact with any of them. Duplicate candidates are kept.
    """
    if not invalidation_edges:
        return invalidation_edges
    possible_resolved = [extracted_edge, *related_edges]
    return [
        candidate
        for candidate in invalidation_edges
        if not _candidate_cannot_interact_temporally(candidate, possible_resolved)
    ]


def _group_provides_own(group: Any, method: str) -> bool:
    """True when the prompt group has its own ``method``, not the one ABC default."""
    if isinstance(group, _OverrideGroup):
        return method in group._overrides or _group_provides_own(group._base, method)
    if isinstance(group, DedupeEdgesPrompts):
        if method in vars(group):
            return True
        return getattr(type(group), method, None) is not getattr(DedupeEdgesPrompts, method)
    return callable(getattr(group, method, None))


def _resolve_edge_is_default(group: Any) -> bool:
    """True when the group's ``resolve_edge`` is the built-in one (no override, no subclass)."""
    if isinstance(group, _OverrideGroup):
        return 'resolve_edge' not in group._overrides and _resolve_edge_is_default(group._base)
    return (
        isinstance(group, DefaultDedupeEdgesPrompts)
        and 'resolve_edge' not in vars(group)
        and type(group).resolve_edge is DefaultDedupeEdgesPrompts.resolve_edge
    )


def _can_batch_edge_dedupe(clients: GraphitiClients) -> bool:
    """True when one batch call may stand in for the per-edge ``resolve_edge`` calls.

    It may not when it would bypass a route, an override or a client of the single-edge
    prompt, or when the module's resolver functions are replaced.
    """
    single_name = 'dedupe_edges.resolve_edge'
    batch_name = 'dedupe_edges.resolve_edges_batch'
    runtime = clients.llm_runtime
    single_model = runtime.resolve_model(single_name)
    batch_model = runtime.resolve_model(batch_name)
    if single_model.id != batch_model.id or single_model.transport is not batch_model.transport:
        return False
    # A decisions client answers named prompts only, and has none for the batch prompt.
    if isinstance(single_model.transport.client, DecisionsClientBase):
        return False

    single_replaced = (
        single_name in single_model.flat_overrides or single_name in runtime.prompt_overrides
    )
    batch_replaced = (
        batch_name in batch_model.flat_overrides or batch_name in runtime.prompt_overrides
    )
    if single_replaced and not batch_replaced:
        return False
    if not batch_replaced:
        group = getattr(runtime.library, 'dedupe_edges', None)
        if not (
            _group_provides_own(group, 'resolve_edges_batch') or _resolve_edge_is_default(group)
        ):
            return False
        if not callable(getattr(group, 'resolve_edges_batch', None)):
            return False

    return (
        _dedupe_extracted_edge is _ORIGINAL_DEDUPE_EXTRACTED_EDGE
        and decide_edge_against_candidates is _ORIGINAL_DECIDE_EDGE_AGAINST_CANDIDATES
    )


def _edge_dedupe_request(
    request_id: int,
    extracted_edge: EntityEdge,
    related_edges: list[EntityEdge],
    invalidation_edges: list[EntityEdge],
) -> dict[str, Any]:
    offset = len(related_edges)
    return {
        'request_id': request_id,
        'existing_edges': [{'idx': i, 'fact': edge.fact} for i, edge in enumerate(related_edges)],
        'edge_invalidation_candidates': [
            {'idx': offset + i, 'fact': edge.fact} for i, edge in enumerate(invalidation_edges)
        ],
        'new_edge': extracted_edge.fact,
    }


def _chunk_edge_dedupe_indices(
    indices: list[int],
    extracted_edges: list[EntityEdge],
    related_edges_lists: list[list[EntityEdge]],
    invalidation_lists: list[list[EntityEdge]],
    *,
    max_items: int,
    max_chars: int,
) -> tuple[list[list[int]], list[int]]:
    """Pack edge indices into chunks of two or more that fit the limits.

    Returns ``(chunks, singles)``. A single is an edge that does not fit a chunk or is left
    alone in one; it takes the per-edge call.
    """
    chunks: list[list[int]] = []
    singles: list[int] = []
    current: list[int] = []
    current_chars = 0

    def close_current() -> None:
        if len(current) >= 2:
            chunks.append(list(current))
        else:
            singles.extend(current)

    for index in indices:
        request = _edge_dedupe_request(
            len(current),
            extracted_edges[index],
            related_edges_lists[index],
            invalidation_lists[index],
        )
        item_chars = len(to_prompt_json(request))
        if item_chars > max_chars:
            singles.append(index)
            continue
        if current and (len(current) >= max_items or current_chars + item_chars > max_chars):
            close_current()
            current = [index]
            current_chars = item_chars
        else:
            current.append(index)
            current_chars += item_chars
    if current:
        close_current()
    return chunks, singles


class _BatchAnswerError(Exception):
    """The batch answer was not a JSON object."""


# What a chunk falls back on: output that cannot be parsed or is not a full answer. Anything
# else (rate limit, quota, auth, transport, an unknown failure) stops the episode, because a
# per-edge call would meet the same failure.
_BATCH_FALLBACK_ERRORS = (
    ValidationError,
    json.JSONDecodeError,
    EmptyResponseError,
    OutputTruncatedError,
    RefusalError,
    GraphitiRequestTooLargeError,
)


async def _resolve_edge_dedupe_chunk(
    clients: GraphitiClients,
    chunk: list[int],
    extracted_edges: list[EntityEdge],
    related_edges_lists: list[list[EntityEdge]],
    invalidation_lists: list[list[EntityEdge]],
) -> dict[int, EdgeDuplicate] | None:
    """Decide one chunk of edges with one model call.

    Returns ``{edge index: decision}`` when the answer accounts for every request exactly
    once with every idx in range. Returns None otherwise, and the chunk's edges then take
    their own calls. Logs carry the exception type and the counts, never fact text.
    """
    requests = [
        _edge_dedupe_request(
            request_id, extracted_edges[i], related_edges_lists[i], invalidation_lists[i]
        )
        for request_id, i in enumerate(chunk)
    ]
    try:
        response = await generate_prompt_response(
            clients,
            'dedupe_edges.resolve_edges_batch',
            {'edge_requests': requests},
            response_model=EdgeDuplicateBatch,
            model_size=ModelSize.small,
        )
        if not isinstance(response, dict):
            raise _BatchAnswerError
        batch = EdgeDuplicateBatch(**response)
    except (*_BATCH_FALLBACK_ERRORS, _BatchAnswerError) as error:
        logger.warning(
            'Batched edge dedupe failed (%s) for %d edges; using per-edge calls',
            type(error).__name__,
            len(chunk),
        )
        return None

    decisions: dict[int, EdgeDuplicate] = {}
    for item in batch.edge_resolutions:
        request_id = item.request_id
        if not 0 <= request_id < len(chunk) or request_id in decisions:
            logger.warning(
                'Batched edge dedupe answered an unknown or repeated request; '
                'using per-edge calls for %d edges',
                len(chunk),
            )
            return None
        index = chunk[request_id]
        duplicate_count = len(related_edges_lists[index])
        candidate_count = duplicate_count + len(invalidation_lists[index])
        # Every request numbers its facts from 0, so an idx out of range is the only sign of
        # an answer given for the wrong request. Reject the chunk instead of dropping the idx.
        if any(not 0 <= idx < duplicate_count for idx in item.duplicate_facts) or any(
            not 0 <= idx < candidate_count for idx in item.contradicted_facts
        ):
            logger.warning(
                'Batched edge dedupe answered an idx out of range; '
                'using per-edge calls for %d edges',
                len(chunk),
            )
            return None
        decisions[request_id] = EdgeDuplicate(
            duplicate_facts=item.duplicate_facts, contradicted_facts=item.contradicted_facts
        )
    if len(decisions) != len(chunk):
        logger.warning(
            'Batched edge dedupe answered %d of %d requests; using per-edge calls',
            len(decisions),
            len(chunk),
        )
        return None
    return {index: decisions[request_id] for request_id, index in enumerate(chunk)}


def _sort_candidates(edges: list[EntityEdge]) -> list[EntityEdge]:
    """Order candidates by ``(fact, uuid)``: search ranks tie on random uuids."""
    return sorted(edges, key=lambda edge: (edge.fact, edge.uuid))


async def _gather_candidates_for_batching(
    clients: GraphitiClients, extracted_edges: list[EntityEdge]
) -> tuple[list[list[EntityEdge]], list[list[EntityEdge]], set[int]]:
    """Find the candidates of every edge for ``batch_edge_dedupe``.

    Returns ``(related lists, searched invalidation lists, verbatim indices)``. An edge with a
    verbatim same-direction duplicate takes no invalidation search, because the exact match
    ends its resolution before any candidate is read. The lists are sorted and the
    invalidation lists are not yet prefiltered.
    """
    related_only = await gather_edge_candidates(
        clients, extracted_edges, include_invalidation=False
    )
    related_lists = [_sort_candidates(related) for related, _ in related_only]
    verbatim = {
        i
        for i, (edge, related) in enumerate(zip(extracted_edges, related_lists, strict=True))
        if find_verbatim_related_edge(edge, related) is not None
    }
    rest = [i for i in range(len(extracted_edges)) if i not in verbatim]
    searched_lists: list[list[EntityEdge]] = [[] for _ in extracted_edges]
    if rest:
        invalidation_only = await gather_edge_candidates(
            clients, [extracted_edges[i] for i in rest], include_related=False
        )
        for i, (_, invalidation) in zip(rest, invalidation_only, strict=True):
            # `gather_edge_candidates` cannot drop the duplicate candidates itself here.
            related_uuids = {edge.uuid for edge in related_lists[i]}
            searched_lists[i] = _sort_candidates(
                [edge for edge in invalidation if edge.uuid not in related_uuids]
            )
    return related_lists, searched_lists, verbatim


def precomputed_decision_kwargs(decision: EdgeDuplicate | None) -> dict[str, Any]:
    """Return resolve kwargs for a precomputed decision; empty when unset, as upstream calls."""
    return {'precomputed_decision': decision} if decision is not None else {}


async def resolve_extracted_edges(
    clients: GraphitiClients,
    extracted_edges: list[EntityEdge],
    episode: EpisodicNode,
    entities: list[EntityNode],
    edge_types: dict[str, type[BaseModel]],
    edge_type_map: dict[tuple[str, str], list[str]],
    strict_edge_types: bool = False,
    invalidated_by: dict[str, list[str]] | None = None,
    trace: 'ResolutionTrace | None' = None,
    custom_extraction_instructions: str | None = None,
    *,
    preserved_attributes: frozenset[str] = frozenset(),
    edge_expiry_hook: EdgeExpiryHook | None = None,
    edge_invalidation_hook: EdgeInvalidationHook | None = None,
    batch_edge_dedupe: bool = False,
) -> tuple[list[EntityEdge], list[EntityEdge], list[EntityEdge]]:
    """Resolve extracted edges against existing graph context.

    An edge whose name is a custom edge type must join the entity types that the
    type's signature declares in ``edge_type_map``. A mismatched edge is dropped
    when ``strict_edge_types`` is set and renamed to ``DEFAULT_EDGE_NAME`` otherwise.

    When `invalidated_by` is given, it is filled with the uuid of every
    invalidated edge mapped to the uuids of the resolved edges that invalidated it.

    ``preserved_attributes`` names caller-owned edge properties that keep their stored values
    when a duplicate's attributes are recomputed (see :func:`_dedupe_extracted_edge`). Copies
    of one stored edge are merged as the last step (:func:`reconcile_edge_copies`).

    ``edge_expiry_hook`` and ``edge_invalidation_hook`` (see :mod:`graphiti_core.edge_expiry`
    and :mod:`graphiti_core.edge_invalidation`) are consulted by
    :func:`apply_temporal_invalidation_with_hooks`; with neither set the call is upstream.

    When `trace` is given, it records the candidates that each extracted edge saw and
    one operation for each change that the resolution makes to a stored edge.

    ``batch_edge_dedupe`` (off: upstream searches, prompts and candidate order) changes how the
    candidates are found and decided. An edge with a verbatim duplicate takes no invalidation
    search; both candidate lists are sorted by ``(fact, uuid)``; invalidation candidates that
    provably cannot interact with the edge in time are not sent to the model (the trace still
    records them); and, when the routes and prompts allow it (:func:`_can_batch_edge_dedupe`),
    the edges that need the model are decided together in chunked calls. A chunk whose answer
    is malformed or incomplete falls back to per-edge calls; a provider error is raised.

    Returns
    -------
    tuple[list[EntityEdge], list[EntityEdge], list[EntityEdge]]
        A tuple of (resolved_edges, invalidated_edges, new_edges) where:
        - resolved_edges: All edges after resolution (may include existing edges if duplicates found)
        - invalidated_edges: Edges that were invalidated/contradicted by new information
        - new_edges: Only edges that are new to the graph (not duplicates of existing edges)
    """
    driver = clients.driver
    embedder = clients.embedder

    # Build entity hash table
    uuid_entity_map: dict[str, EntityNode] = {entity.uuid: entity for entity in entities}

    # Collect all node UUIDs referenced by edges that are not in the entities list
    referenced_node_uuids = set()
    for extracted_edge in extracted_edges:
        if extracted_edge.source_node_uuid not in uuid_entity_map:
            referenced_node_uuids.add(extracted_edge.source_node_uuid)
        if extracted_edge.target_node_uuid not in uuid_entity_map:
            referenced_node_uuids.add(extracted_edge.target_node_uuid)

    # Fetch missing nodes from the database
    if referenced_node_uuids:
        # Limit the lookup to the edge group.
        edge_group_id = extracted_edges[0].group_id
        missing_nodes = await driver.entity_node_ops.get_by_uuids(
            driver, list(referenced_node_uuids), group_id=edge_group_id
        )
        if trace is not None:
            trace.record_endpoint_lookup(sorted(referenced_node_uuids), list(missing_nodes))
        for node in missing_nodes:
            uuid_entity_map[node.uuid] = node

    # Determine which edge types are relevant for each edge based on node signatures.
    # `edge_types_lst` stores the subset of custom edge definitions whose
    # node signature matches each extracted edge.
    edge_types_lst: list[dict[str, type[BaseModel]]] = []
    for extracted_edge in extracted_edges:
        edge_types_lst.append(
            _edge_types_for_endpoints(extracted_edge, uuid_entity_map, edge_types, edge_type_map)
        )

    extracted_edges, edge_types_lst = enforce_edge_type_signatures(
        extracted_edges, edge_types_lst, edge_type_map, strict_edge_types
    )

    if extracted_edges:
        await classify_edge_subtypes(
            clients,
            extracted_edges,
            episode,
            uuid_entity_map,
            edge_types,
            edge_type_map,
            custom_extraction_instructions,
        )
        edge_types_lst = []
        signed_edge_types = {name for names in edge_type_map.values() for name in names}
        for edge in extracted_edges:
            matching_types = _edge_types_for_endpoints(
                edge, uuid_entity_map, edge_types, edge_type_map
            )
            if edge.name in edge_types:
                matching_types[edge.name] = edge_types[edge.name]
            # Include stored subtype schemas so edge deduplication keeps subtype attributes.
            for candidate_name, candidate_model in edge_types.items():
                if is_strict_ancestor(edge.name, candidate_name, edge_types) and (
                    candidate_name not in signed_edge_types or candidate_name in matching_types
                ):
                    matching_types[candidate_name] = candidate_model
            edge_types_lst.append(matching_types)

    # Fast path: deduplicate same-direction and same-type reverse-direction matches
    seen: dict[tuple[str, str, str], EntityEdge] = {}
    deduplicated_edges: list[EntityEdge] = []
    deduplicated_edge_types: list[dict[str, type[BaseModel]]] = []

    for edge, matching_edge_types in zip(extracted_edges, edge_types_lst, strict=True):
        if find_exact_duplicate_edge(edge, seen) is not None:
            continue

        deduplicated_edges.append(edge)
        deduplicated_edge_types.append(matching_edge_types)

    extracted_edges = deduplicated_edges
    edge_types_lst = deduplicated_edge_types

    await create_entity_edge_embeddings(embedder, extracted_edges)

    # With the option off the two lists below are upstream's and `searched_candidates` is the
    # same list as `edge_invalidation_candidates`.
    verbatim_indices: set[int] = set()
    if batch_edge_dedupe:
        (
            related_edges_lists,
            searched_candidates,
            verbatim_indices,
        ) = await _gather_candidates_for_batching(clients, extracted_edges)
        edge_invalidation_candidates = searched_candidates
    else:
        edge_candidates = await gather_edge_candidates(
            clients,
            extracted_edges,
        )
        related_edges_lists = [related for related, _ in edge_candidates]
        edge_invalidation_candidates = [invalidation for _, invalidation in edge_candidates]
        searched_candidates = edge_invalidation_candidates

    logger.debug(
        f'Related edges: {[e.uuid for edges_lst in related_edges_lists for e in edges_lst]}'
    )

    # A resolved-attributes mark must come from this resolution, not from an earlier one that
    # handed back the same object. The lists searched cover the candidates a prefilter drops.
    for edge in extracted_edges:
        edge._attributes_resolved = False
    for candidates in (*related_edges_lists, *searched_candidates):
        for edge in candidates:
            edge._attributes_resolved = False

    # The prefilter runs after the marks are reset and after the trace has the full lists.
    prefilter_emptied: set[int] = set()
    if batch_edge_dedupe:
        edge_invalidation_candidates = []
        for i, (extracted_edge, related_edges, searched) in enumerate(
            zip(extracted_edges, related_edges_lists, searched_candidates, strict=True)
        ):
            kept = prefilter_invalidation_candidates(extracted_edge, related_edges, searched)
            if searched and not kept and not related_edges:
                prefilter_emptied.add(i)
            edge_invalidation_candidates.append(kept)

    watched_edges: list[EntityEdge] = []
    if trace is not None:
        extracted_uuids = {edge.uuid for edge in extracted_edges}
        for extracted_edge, related_edges, existing_edges in zip(
            extracted_edges, related_edges_lists, searched_candidates, strict=True
        ):
            trace.record_edge_candidates(extracted_edge.uuid, related_edges, existing_edges)
            # An edge is a stored record when the call did not extract it.
            watched_edges.extend(
                edge
                for edge in [*related_edges, *existing_edges]
                if edge.uuid not in extracted_uuids
            )
        trace.watch_stored_edges(watched_edges)

    precomputed_decisions: dict[int, EdgeDuplicate] = {}
    if batch_edge_dedupe:
        semantic_indices = [
            i
            for i, (related_edges, existing_edges) in enumerate(
                zip(related_edges_lists, edge_invalidation_candidates, strict=True)
            )
            if i not in verbatim_indices and (related_edges or existing_edges)
        ]
        if len(semantic_indices) >= 2 and _can_batch_edge_dedupe(clients):
            chunks, _singles = _chunk_edge_dedupe_indices(
                semantic_indices,
                extracted_edges,
                related_edges_lists,
                edge_invalidation_candidates,
                max_items=EDGE_DEDUP_BATCH_MAX_ITEMS,
                max_chars=EDGE_DEDUP_BATCH_MAX_CHARS,
            )
            if chunks:
                chunk_results = await semaphore_gather(
                    *[
                        _resolve_edge_dedupe_chunk(
                            clients,
                            chunk,
                            extracted_edges,
                            related_edges_lists,
                            edge_invalidation_candidates,
                        )
                        for chunk in chunks
                    ],
                    max_coroutines=getattr(clients, 'max_coroutines', None),
                )
                for chunk_decisions in chunk_results:
                    if chunk_decisions is not None:
                        precomputed_decisions.update(chunk_decisions)
        # The prefilter left nothing to compare against, so the decision is "no duplicate and
        # no contradiction". Keeping the edge on the decision path (not the zero-candidate
        # return) keeps own-end expiry and edge_expiry_hook, as the model's empty answer would.
        for i in prefilter_emptied:
            precomputed_decisions.setdefault(
                i, EdgeDuplicate(duplicate_facts=[], contradicted_facts=[])
            )

    dedupe_results: list[tuple[EntityEdge, list[EntityEdge], list[EntityEdge] | None]] = list(
        await semaphore_gather(
            *[
                _dedupe_extracted_edge(
                    extracted_edge,
                    related_edges,
                    existing_edges,
                    episode,
                    extracted_edge_types,
                    clients=clients,
                    **preserved_attributes_kwargs(preserved_attributes),
                    **precomputed_decision_kwargs(precomputed_decisions.get(i)),
                )
                for i, (
                    extracted_edge,
                    related_edges,
                    existing_edges,
                    extracted_edge_types,
                ) in enumerate(
                    zip(
                        extracted_edges,
                        related_edges_lists,
                        edge_invalidation_candidates,
                        edge_types_lst,
                        strict=True,
                    )
                )
            ],
            max_coroutines=getattr(clients, 'max_coroutines', None),
        )
    )

    resolved_edges: list[EntityEdge] = []
    invalidated_edges: list[EntityEdge] = []
    new_edges: list[EntityEdge] = []
    for extracted_edge, (resolved_edge, _duplicates, _candidates) in zip(
        extracted_edges, dedupe_results, strict=True
    ):
        resolved_edges.append(resolved_edge)

        # Track edges that are new (not duplicates of existing edges)
        # An edge is new if the resolved edge UUID matches the extracted edge UUID
        if resolved_edge.uuid == extracted_edge.uuid:
            new_edges.append(resolved_edge)

    logger.debug(f'Resolved edges: {[e.uuid for e in resolved_edges]}')
    logger.debug(f'New edges (non-duplicates): {[e.uuid for e in new_edges]}')

    # Sequential: a hook may await, and the edges are shared objects.
    for extracted_edge, (resolved_edge, _duplicates, candidates) in zip(
        extracted_edges, dedupe_results, strict=True
    ):
        if candidates is None:
            continue
        had_end_date = resolved_edge.invalid_at is not None
        invalidated = await apply_temporal_invalidation_with_hooks(
            resolved_edge,
            candidates,
            extracted_edge,
            episode,
            **edge_expiry_kwargs(edge_expiry_hook),
            **edge_invalidation_kwargs(edge_invalidation_hook),
        )
        invalidated_edges.extend(invalidated)
        if trace is not None:
            trace.mark_ended_as_candidate(invalidated)
            if not had_end_date and resolved_edge.invalid_at is not None:
                trace.ended_by_candidate.add(resolved_edge.uuid)
        if invalidated_by is not None:
            for edge in invalidated:
                invalidated_by.setdefault(edge.uuid, []).append(resolved_edge.uuid)

    await semaphore_gather(
        create_entity_edge_embeddings(embedder, resolved_edges),
        create_entity_edge_embeddings(embedder, invalidated_edges),
        max_coroutines=getattr(clients, 'max_coroutines', None),
    )

    if trace is not None:
        trace.collect_edge_operations(watched_edges)

    # Copies of one stored edge take one merged state. Last, so the trace operations above keep
    # their own merge rules and the saved rows agree whatever order they are written in.
    reconcile_edge_copies(resolved_edges, invalidated_edges)

    return resolved_edges, invalidated_edges, new_edges


def find_exact_duplicate_edge(
    edge: EntityEdge, seen: dict[tuple[str, str, str], EntityEdge]
) -> EntityEdge | None:
    """Return the earlier edge that `edge` duplicates, or add `edge` to `seen`.

    An edge is a duplicate of an earlier edge when the two have the same source, the
    same target, and the same normalized fact. It is also a duplicate when the two
    have opposite directions, the same normalized fact, and the same name.
    """
    key = (
        edge.source_node_uuid,
        edge.target_node_uuid,
        normalize_string_exact(edge.fact),
    )
    if key in seen:
        return seen[key]

    reverse_key = (
        edge.target_node_uuid,
        edge.source_node_uuid,
        normalize_string_exact(edge.fact),
    )
    reverse_edge = seen.get(reverse_key)
    if reverse_edge is not None and reverse_edge.name == edge.name:
        return reverse_edge

    seen[key] = edge
    return None


def _edge_types_for_endpoints(
    extracted_edge: EntityEdge,
    uuid_entity_map: dict[str, EntityNode],
    edge_types: dict[str, type[BaseModel]],
    edge_type_map: dict[tuple[str, str], list[str]],
) -> dict[str, type[BaseModel]]:
    """Return the custom edge types whose signature matches the edge's endpoint labels."""
    source_node = uuid_entity_map.get(extracted_edge.source_node_uuid)
    target_node = uuid_entity_map.get(extracted_edge.target_node_uuid)
    source_node_labels = (
        sorted(source_node.labels) + ['Entity'] if source_node is not None else ['Entity']
    )
    target_node_labels = (
        sorted(target_node.labels) + ['Entity'] if target_node is not None else ['Entity']
    )

    matching_edge_types: dict[str, type[BaseModel]] = {}
    for source_label in source_node_labels:
        for target_label in target_node_labels:
            for type_name in edge_type_map.get((source_label, target_label), []):
                type_model = edge_types.get(type_name)
                if type_model is not None:
                    matching_edge_types[type_name] = type_model
    return matching_edge_types


def enforce_edge_type_signatures(
    extracted_edges: list[EntityEdge],
    edge_types_lst: list[dict[str, type[BaseModel]]],
    edge_type_map: dict[tuple[str, str], list[str]],
    strict_edge_types: bool,
) -> tuple[list[EntityEdge], list[dict[str, type[BaseModel]]]]:
    """Apply the custom edge type signatures to the extracted edges.

    ``edge_types_lst[i]`` holds the custom edge types whose signature matches the
    endpoint labels of ``extracted_edges[i]``. An edge named after an edge type
    that declares at least one signature in ``edge_type_map``, but is not in its
    matching set, violates the signature. Such an edge is dropped when
    ``strict_edge_types`` is set, and renamed to ``DEFAULT_EDGE_NAME`` otherwise.
    Edges named after a type with no declared signature pass through unchanged,
    because such a type applies between any entity types.
    """
    signed_edge_types = {name for names in edge_type_map.values() for name in names}
    kept_edges: list[EntityEdge] = []
    kept_edge_types: list[dict[str, type[BaseModel]]] = []
    for extracted_edge, matching_edge_types in zip(extracted_edges, edge_types_lst, strict=True):
        if (
            extracted_edge.name in signed_edge_types
            and extracted_edge.name not in matching_edge_types
        ):
            if strict_edge_types:
                logger.info(
                    'Dropping edge %s: name %s does not match the endpoint signature',
                    extracted_edge.uuid,
                    extracted_edge.name,
                )
                continue
            logger.info(
                'Renaming edge %s from %s to %s: name does not match the endpoint signature',
                extracted_edge.uuid,
                extracted_edge.name,
                DEFAULT_EDGE_NAME,
            )
            extracted_edge.name = DEFAULT_EDGE_NAME
            extracted_edge.attributes = {}
        kept_edges.append(extracted_edge)
        kept_edge_types.append(matching_edge_types)
    return kept_edges, kept_edge_types


def apply_temporal_invalidation(
    resolved_edge: EntityEdge,
    invalidation_candidates: list[EntityEdge],
) -> list[EntityEdge]:
    """Expire the resolved edge and any candidate it contradicts.

    Every check here compares dates, so the caller must have dated the edge first.
    Returns the candidate edges this edge invalidated.
    """
    now = utc_now()

    # The edge arrived with an end date, so it is already historical.
    if resolved_edge.invalid_at and not resolved_edge.expired_at:
        resolved_edge.expired_at = now

    # A candidate that starts later supersedes this edge, so expire this one instead.
    if resolved_edge.expired_at is None:
        invalidation_candidates.sort(key=lambda c: (c.valid_at is None, ensure_utc(c.valid_at)))
        for candidate in invalidation_candidates:
            candidate_valid_at_utc = ensure_utc(candidate.valid_at)
            resolved_edge_valid_at_utc = ensure_utc(resolved_edge.valid_at)
            if (
                candidate_valid_at_utc is not None
                and resolved_edge_valid_at_utc is not None
                and candidate_valid_at_utc > resolved_edge_valid_at_utc
            ):
                resolved_edge.invalid_at = candidate.valid_at
                resolved_edge.expired_at = now
                break

    return resolve_edge_contradictions(resolved_edge, invalidation_candidates)


async def apply_temporal_invalidation_with_hooks(
    resolved_edge: EntityEdge,
    invalidation_candidates: list[EntityEdge],
    extracted_edge: EntityEdge,
    episode: EpisodicNode | None,
    *,
    edge_expiry_hook: EdgeExpiryHook | None = None,
    edge_invalidation_hook: EdgeInvalidationHook | None = None,
) -> list[EntityEdge]:
    """Like :func:`apply_temporal_invalidation`, with the two hooks consulted.

    ``extracted_edge`` is the mention ``resolved_edge`` was resolved from (the same object
    when the edge is new). ``edge_expiry_hook`` may declare the edge's own ``invalid_at`` a
    world-time end (:mod:`graphiti_core.edge_expiry`); ``edge_invalidation_hook`` may veto
    each expiry or invalidation (:mod:`graphiti_core.edge_invalidation`). With neither hook
    the synchronous function runs, so it alone owns the upstream rules.

    A hook may run arbitrary code and the edges are shared objects, so each write after an
    await re-checks the edge and keeps an existing expiry and the earlier ``invalid_at``.
    """
    if edge_expiry_hook is None and edge_invalidation_hook is None:
        return apply_temporal_invalidation(resolved_edge, invalidation_candidates)

    now = utc_now()

    # One answer per (reason, target, cause) pair in this call; the LLM may repeat an index.
    invalidation_answers: dict[tuple[EdgeInvalidationReason, int, int], bool] = {}

    async def invalidation_allowed(
        target: EntityEdge, cause: EntityEdge, reason: EdgeInvalidationReason
    ) -> bool:
        if edge_invalidation_hook is None:
            return True
        key = (reason, id(target), id(cause))
        if key not in invalidation_answers:
            decision = evaluate_edge_invalidation_decision(
                await edge_invalidation_hook.decide_edge_invalidation(
                    EdgeInvalidationContext(
                        target_edge=target,
                        cause_edge=cause,
                        reason=reason,
                        target_is_new=target is extracted_edge,
                        episode=episode,
                    )
                )
            )
            invalidation_answers[key] = decision is EdgeInvalidationDecision.INVALIDATE
        return invalidation_answers[key]

    # The edge's own end: upstream expires it; a hook may say it is a world-time end.
    world_end_utc: datetime | None = None
    if resolved_edge.invalid_at and not resolved_edge.expired_at:
        expiry_decision = EdgeExpiryDecision.EXPIRE
        if edge_expiry_hook is not None:
            expiry_decision = evaluate_edge_expiry_decision(
                await edge_expiry_hook.decide_edge_expiry(
                    EdgeExpiryContext(
                        extracted_edge=extracted_edge,
                        resolved_edge=resolved_edge,
                        is_duplicate=resolved_edge is not extracted_edge,
                        episode=episode,
                    )
                )
            )
        own_end_utc = ensure_utc(resolved_edge.invalid_at)
        own_start_utc = ensure_utc(resolved_edge.valid_at)
        # An inverted window (end <= start) is malformed; expire it as upstream does.
        has_window = own_start_utc is None or (
            own_end_utc is not None and own_end_utc > own_start_utc
        )
        if expiry_decision is EdgeExpiryDecision.WORLD_END and has_window:
            world_end_utc = own_end_utc
        elif (
            has_window
            and resolved_edge is not extracted_edge
            and resolved_edge.expired_at is None
            and not await invalidation_allowed(
                resolved_edge, extracted_edge, EdgeInvalidationReason.OWN_END
            )
        ):
            # Vetoed: the stored edge stays live and its own end bounds it like a world-time
            # end, so the newer-candidate step can only move invalid_at earlier, never later.
            world_end_utc = own_end_utc
        elif resolved_edge.expired_at is None:
            # Re-checked: the awaits above can yield to another task that shares this edge.
            resolved_edge.expired_at = now

    # A candidate that starts later supersedes this edge, so expire this one instead.
    if resolved_edge.expired_at is None:
        invalidation_candidates.sort(key=lambda c: (c.valid_at is None, ensure_utc(c.valid_at)))
        resolved_edge_valid_at_utc = ensure_utc(resolved_edge.valid_at)
        for candidate in invalidation_candidates:
            candidate_valid_at_utc = ensure_utc(candidate.valid_at)
            if candidate_valid_at_utc is None:
                continue
            # A world-ended fact is superseded only from inside its window.
            if world_end_utc is not None and candidate_valid_at_utc >= world_end_utc:
                continue
            if resolved_edge_valid_at_utc is None:
                if world_end_utc is not None:
                    # Undated start: the window is open, so an in-window contradiction
                    # expires it as upstream would, without inventing a truncation date.
                    if not await invalidation_allowed(
                        resolved_edge, candidate, EdgeInvalidationReason.NEWER_CANDIDATE
                    ):
                        continue
                    # The await may have let another task end this shared edge.
                    if resolved_edge.expired_at is not None:
                        break
                    resolved_edge.expired_at = now
                    break
                continue
            if candidate_valid_at_utc > resolved_edge_valid_at_utc:
                if not await invalidation_allowed(
                    resolved_edge, candidate, EdgeInvalidationReason.NEWER_CANDIDATE
                ):
                    continue
                # The await may have let another task end this shared edge. Keep the earlier
                # end: never later than either sequential (no-hook) order would leave it.
                if resolved_edge.expired_at is not None:
                    current_end_utc = ensure_utc(resolved_edge.invalid_at)
                    if current_end_utc is None or candidate_valid_at_utc < current_end_utc:
                        resolved_edge.invalid_at = candidate.valid_at
                    break
                resolved_edge.invalid_at = candidate.valid_at
                resolved_edge.expired_at = now
                break

    # Only pairs the hook allowed are passed on; resolve_edge_contradictions re-checks the
    # predicate, so a candidate whose dates changed during an await is skipped, not ended.
    # The cause is the new mention (extracted_edge), never a stored duplicate it matched.
    contradiction_candidates = invalidation_candidates
    if edge_invalidation_hook is not None:
        contradiction_candidates = []
        for candidate in invalidation_candidates:
            if _contradiction_invalidates(candidate, resolved_edge) and await invalidation_allowed(
                candidate, extracted_edge, EdgeInvalidationReason.CONTRADICTION
            ):
                contradiction_candidates.append(candidate)
    return resolve_edge_contradictions(resolved_edge, contradiction_candidates)


def _contradiction_invalidates(edge: EntityEdge, resolved_edge: EntityEdge) -> bool:
    """True when ``resolved_edge`` invalidates ``edge`` (the mutating branch below)."""
    # (Edge invalid before new edge becomes valid) or (new edge invalid before edge becomes valid)
    edge_invalid_at_utc = ensure_utc(edge.invalid_at)
    resolved_edge_valid_at_utc = ensure_utc(resolved_edge.valid_at)
    edge_valid_at_utc = ensure_utc(edge.valid_at)
    resolved_edge_invalid_at_utc = ensure_utc(resolved_edge.invalid_at)

    if (
        edge_invalid_at_utc is not None
        and resolved_edge_valid_at_utc is not None
        and edge_invalid_at_utc <= resolved_edge_valid_at_utc
    ) or (
        edge_valid_at_utc is not None
        and resolved_edge_invalid_at_utc is not None
        and resolved_edge_invalid_at_utc <= edge_valid_at_utc
    ):
        return False
    return (
        edge_valid_at_utc is not None
        and resolved_edge_valid_at_utc is not None
        and edge_valid_at_utc < resolved_edge_valid_at_utc
    )


def resolve_edge_contradictions(
    resolved_edge: EntityEdge, invalidation_candidates: list[EntityEdge]
) -> list[EntityEdge]:
    if len(invalidation_candidates) == 0:
        return []

    # Determine which contradictory edges need to be expired
    invalidated_edges: list[EntityEdge] = []
    for edge in invalidation_candidates:
        # New edge invalidates edge
        if _contradiction_invalidates(edge, resolved_edge):
            edge.invalid_at = resolved_edge.valid_at
            edge.expired_at = edge.expired_at if edge.expired_at is not None else utc_now()
            invalidated_edges.append(edge)

    return invalidated_edges


async def _extract_edge_timestamps(
    edge: EntityEdge,
    episode: EpisodicNode | None,
    *,
    clients: GraphitiClients,
) -> None:
    """Extract valid_at / invalid_at timestamps for an edge via a lightweight LLM call.

    Modifies the edge in place. Skips if the edge already has timestamps set
    (e.g., from the extraction prompt in the separate-extraction path) or if
    no reference time is available.
    """
    if edge.valid_at is not None or edge.invalid_at is not None:
        return

    reference_time = ensure_utc(
        edge.reference_time or (episode.valid_at if episode is not None else None)
    )
    if reference_time is None:
        return

    context = {
        'fact': edge.fact,
        'reference_time': reference_time.isoformat(),
    }
    try:
        llm_response = await generate_prompt_response(
            clients,
            'extract_edges.extract_timestamps',
            context,
            response_model=EdgeTimestamps,
            model_size=ModelSize.small,
        )
        timestamps = EdgeTimestamps(**llm_response)
        apply_extracted_timestamps(
            edge,
            timestamps.valid_at,
            timestamps.invalid_at,
            reference_time,
        )
    except Exception:
        logger.warning('Failed to extract timestamps for edge %s', edge.uuid, exc_info=True)


def preserved_attributes_kwargs(preserved: frozenset[str]) -> dict[str, Any]:
    """Return resolve kwargs for ``preserved``; empty when unset so the call matches upstream."""
    return {'preserved_attributes': preserved} if preserved else {}


async def resolve_extracted_edge(
    clients: GraphitiClients,
    extracted_edge: EntityEdge,
    related_edges: list[EntityEdge],
    existing_edges: list[EntityEdge],
    episode: EpisodicNode,
    edge_type_candidates: dict[str, type[BaseModel]] | None = None,
    *,
    preserved_attributes: frozenset[str] = frozenset(),
    edge_expiry_hook: EdgeExpiryHook | None = None,
    edge_invalidation_hook: EdgeInvalidationHook | None = None,
) -> tuple[EntityEdge, list[EntityEdge], list[EntityEdge]]:
    """Fully resolve one edge on its own: dedupe it, date it, then apply contradictions.

    This wrapper resolves one edge and applies its temporal contradictions.
    """
    resolved_edge, duplicate_edges, candidates = await _dedupe_extracted_edge(
        extracted_edge,
        related_edges,
        existing_edges,
        episode,
        edge_type_candidates,
        clients=clients,
        **preserved_attributes_kwargs(preserved_attributes),
    )
    if candidates is None:
        return resolved_edge, [], duplicate_edges
    invalidated_edges = await apply_temporal_invalidation_with_hooks(
        resolved_edge,
        candidates,
        extracted_edge,
        episode,
        **edge_expiry_kwargs(edge_expiry_hook),
        **edge_invalidation_kwargs(edge_invalidation_hook),
    )
    return resolved_edge, invalidated_edges, duplicate_edges


@dataclass
class EdgeDecision:
    """The decision for one edge against its candidates.

    `exact_match` is a duplicate candidate with the same endpoints and the same
    normalized fact. When it has a value, no model call was made and the other fields
    are empty. `duplicates` are the duplicate candidates that the model selected, and
    the first one is the edge that the new edge resolves to. `contradicted` are the
    candidates that the new edge contradicts.
    """

    exact_match: EntityEdge | None = None
    duplicates: list[EntityEdge] = field(default_factory=list)
    contradicted: list[EntityEdge] = field(default_factory=list)
    started_at: float = field(default_factory=time)


async def decide_edge_against_candidates(
    extracted_edge: EntityEdge,
    related_edges: list[EntityEdge],
    existing_edges: list[EntityEdge],
    *,
    clients: GraphitiClients,
    precomputed_decision: EdgeDuplicate | None = None,
) -> EdgeDecision:
    """Decide if an edge is a duplicate of a candidate and which candidates it contradicts.

    `related_edges` are the duplicate candidates. `existing_edges` are the invalidation
    candidates. The function extracts no attributes and no timestamps, and it changes
    no edge.

    A `precomputed_decision` (a batch answer, or the empty decision of an edge whose
    candidates were all prefiltered) replaces the model call. The exact match still comes
    first and the idx checks still apply.
    """
    # Fast path: if the fact text and endpoints already exist verbatim, reuse the matching edge.
    exact_match = find_verbatim_related_edge(extracted_edge, related_edges)
    if exact_match is not None:
        return EdgeDecision(exact_match=exact_match)

    start = time()

    # Invalidation candidates start where duplicate candidates end
    invalidation_idx_offset = len(related_edges)

    if precomputed_decision is not None:
        response_object = precomputed_decision
    else:
        # Prepare context for LLM with continuous indexing
        related_edges_context = [
            {'idx': i, 'fact': edge.fact} for i, edge in enumerate(related_edges)
        ]
        invalidation_edge_candidates_context = [
            {'idx': invalidation_idx_offset + i, 'fact': existing_edge.fact}
            for i, existing_edge in enumerate(existing_edges)
        ]

        context = {
            'existing_edges': related_edges_context,
            'new_edge': extracted_edge.fact,
            'edge_invalidation_candidates': invalidation_edge_candidates_context,
        }

        if related_edges or existing_edges:
            logger.debug(
                'Resolving edge: sent %d EXISTING FACTS%s and %d INVALIDATION CANDIDATES%s',
                len(related_edges),
                f' (idx 0-{len(related_edges) - 1})' if related_edges else '',
                len(existing_edges),
                f' (idx {invalidation_idx_offset}-'
                f'{invalidation_idx_offset + len(existing_edges) - 1})'
                if existing_edges
                else '',
            )

        llm_response = await generate_prompt_response(
            clients,
            'dedupe_edges.resolve_edge',
            context,
            response_model=EdgeDuplicate,
            model_size=ModelSize.small,
        )
        response_object = EdgeDuplicate(**llm_response)
    duplicate_facts = response_object.duplicate_facts

    # Validate duplicate_facts are in valid range for EXISTING FACTS
    invalid_duplicates = [i for i in duplicate_facts if i < 0 or i >= len(related_edges)]
    if invalid_duplicates:
        logger.warning(
            'LLM returned invalid duplicate_facts idx values %s (valid range: 0-%d for EXISTING FACTS)',
            invalid_duplicates,
            len(related_edges) - 1,
        )

    duplicate_fact_ids: list[int] = [i for i in duplicate_facts if 0 <= i < len(related_edges)]

    # Process contradicted facts (continuous indexing across both lists)
    contradicted_facts: list[int] = response_object.contradicted_facts
    invalidation_candidates: list[EntityEdge] = []

    # Only process contradictions if there are edges to check against
    if related_edges or existing_edges:
        max_valid_idx = len(related_edges) + len(existing_edges) - 1
        invalid_contradictions = [i for i in contradicted_facts if i < 0 or i > max_valid_idx]
        if invalid_contradictions:
            logger.warning(
                'LLM returned invalid contradicted_facts idx values %s (valid range: 0-%d)',
                invalid_contradictions,
                max_valid_idx,
            )

        # Split contradicted facts into those from related_edges vs existing_edges based on offset
        for idx in contradicted_facts:
            if 0 <= idx < len(related_edges):
                # From EXISTING FACTS (duplicate candidates)
                invalidation_candidates.append(related_edges[idx])
            elif invalidation_idx_offset <= idx <= max_valid_idx:
                # From FACT INVALIDATION CANDIDATES (adjust index by offset)
                invalidation_candidates.append(existing_edges[idx - invalidation_idx_offset])

    return EdgeDecision(
        duplicates=[related_edges[idx] for idx in duplicate_fact_ids],
        contradicted=invalidation_candidates,
        started_at=start,
    )


async def _extract_edge_attributes(
    edge: EntityEdge,
    edge_model: type[BaseModel],
    episode: EpisodicNode,
    clients: GraphitiClients,
) -> None:
    edge_attributes_context = {
        'fact': edge.fact,
        'reference_time': episode.valid_at if episode is not None else None,
        'existing_attributes': edge.attributes,
    }
    edge_attributes_response = await generate_prompt_response(
        clients,
        'extract_edges.extract_attributes',
        edge_attributes_context,
        response_model=edge_model,  # type: ignore
        model_size=ModelSize.small,
        attribute_extraction=True,
    )
    merged, _ = apply_capped_attributes(
        edge_attributes_response,
        edge_model,
        edge.attributes,
        merge_mode='replace',
        prompt_name='extract_edges.extract_attributes',
        entity_uuid=edge.uuid,
        group_id=edge.group_id,
    )
    edge.attributes = merged


async def _dedupe_extracted_edge(
    extracted_edge: EntityEdge,
    related_edges: list[EntityEdge],
    existing_edges: list[EntityEdge],
    episode: EpisodicNode,
    edge_type_candidates: dict[str, type[BaseModel]] | None = None,
    *,
    clients: GraphitiClients,
    preserved_attributes: frozenset[str] = frozenset(),
    precomputed_decision: EdgeDuplicate | None = None,
) -> tuple[EntityEdge, list[EntityEdge], list[EntityEdge] | None]:
    """Deduplicate an extracted edge and gather the edges it might contradict.

    Stops before contradiction so the caller can apply temporal invalidation after
    the edge is dated.
    Returns (resolved_edge, duplicate_edges, invalidation_candidates). Candidates is
    None when the edge took an early return and must skip contradiction entirely;
    an empty list would instead mean "no candidates, but still run the checks".

    Parameters
    ----------
    extracted_edge : EntityEdge
        Newly extracted edge whose canonical representation is being resolved.
    related_edges : list[EntityEdge]
        Candidate edges with identical endpoints used for duplicate detection.
    existing_edges : list[EntityEdge]
        Broader set of edges evaluated for contradiction / invalidation.
    episode : EpisodicNode
        Episode providing content context when extracting edge attributes.
    edge_type_candidates : dict[str, type[BaseModel]] | None
        Custom edge types permitted for the current source/target signature.
    clients : GraphitiClients
        The clients used for prompt generation and graph access.
    preserved_attributes : frozenset[str]
        Names of edge properties stored by the caller outside Graphiti. When the edge resolves
        to a duplicate they keep their stored values across the attribute recompute or clear,
        so the full-replace save does not drop them; only a schema field that the recompute
        produced overrides one. A new (non-duplicate) edge is unaffected.
    precomputed_decision : EdgeDuplicate | None
        A decision made elsewhere (a batch answer, or the empty decision of an edge whose
        candidates were all prefiltered). It replaces the model call, and the edge does not
        take the zero-candidate return below, so own-end expiry still runs for it.

    Returns
    -------
    tuple[EntityEdge, list[EntityEdge], list[EntityEdge] | None]
        The resolved edge, duplicates, and invalidation candidates or None.
    """

    def append_episode_provenance(resolved_edge: EntityEdge) -> None:
        for episode_uuid in [*extracted_edge.episodes, episode.uuid]:
            if episode_uuid not in resolved_edge.episodes:
                resolved_edge.episodes.append(episode_uuid)

    # Nothing to compare against, so there is no duplicate and nothing to contradict.
    if precomputed_decision is None and len(related_edges) == 0 and len(existing_edges) == 0:
        # Still extract custom attributes and timestamps even when no dedup needed
        edge_model = edge_type_candidates.get(extracted_edge.name) if edge_type_candidates else None
        if edge_model is not None and len(edge_model.model_fields) != 0:
            await _extract_edge_attributes(extracted_edge, edge_model, episode, clients)
            extracted_edge._attributes_resolved = True

        await _extract_edge_timestamps(extracted_edge, episode, clients=clients)

        return extracted_edge, [], None

    decision = await decide_edge_against_candidates(
        extracted_edge,
        related_edges,
        existing_edges,
        clients=clients,
        **precomputed_decision_kwargs(precomputed_decision),
    )

    # Fast path: the fact text and endpoints already exist verbatim, so reuse the matching edge.
    if decision.exact_match is not None:
        resolved = decision.exact_match
        append_episode_provenance(resolved)
        return resolved, [], None

    resolved_edge = extracted_edge
    for duplicate_edge in decision.duplicates:
        resolved_edge = duplicate_edge
        break

    if decision.duplicates:
        append_episode_provenance(resolved_edge)

    invalidation_candidates: list[EntityEdge] = decision.contradicted

    # The edge being saved never contradicts its own stored copy. A caller that supplies the uuid
    # gets that copy back as a candidate; invalidating it would send two copies with different
    # facts to the save. Extracted edges have fresh uuids, so nothing changes for them.
    if any(c.uuid == resolved_edge.uuid for c in invalidation_candidates):
        logger.info(
            'Dropped the stored copy of edge %s from its own invalidation candidates',
            resolved_edge.uuid,
        )
        invalidation_candidates = [
            c for c in invalidation_candidates if c.uuid != resolved_edge.uuid
        ]

    # Stored values of caller-owned keys on a duplicate; a new edge clears as upstream.
    kept = (
        {
            key: value
            for key, value in (resolved_edge.attributes or {}).items()
            if key in preserved_attributes
        }
        if preserved_attributes and resolved_edge is not extracted_edge
        else {}
    )
    # Only extract structured attributes if the edge's relation_type matches an allowed custom type
    # AND the edge model exists for this node pair signature
    edge_model = edge_type_candidates.get(resolved_edge.name) if edge_type_candidates else None
    if edge_model is not None and len(edge_model.model_fields) != 0:
        await _extract_edge_attributes(resolved_edge, edge_model, episode, clients)
    elif edge_type_candidates is not None:
        # Schema map was supplied but this relation has no model. Clear
        # attributes that belong to a prior schema. Do not wipe when the
        # caller omitted the map: add_triplet puts caller attributes on the
        # edge and never passes edge_type_candidates.
        resolved_edge.attributes = {}
    if kept:
        # Caller-owned properties survive the recompute/clear above and the full-replace save.
        # Only a schema field the recompute produced beats the stored value: the attribute
        # LLM may echo (or null) any existing key it was shown.
        schema_fields = set(edge_model.model_fields) if edge_model is not None else set()
        recomputed = resolved_edge.attributes
        resolved_edge.attributes = {
            **recomputed,
            **{
                key: value
                for key, value in kept.items()
                if key not in schema_fields or key not in recomputed
            },
        }
    resolved_edge._attributes_resolved = True

    # Extract timestamps for new edges (duplicated edges retain their existing timestamps)
    if resolved_edge.uuid == extracted_edge.uuid:
        await _extract_edge_timestamps(resolved_edge, episode, clients=clients)

    end = time()
    logger.debug(
        f'Resolved Edge: {extracted_edge.uuid} -> {resolved_edge.uuid}, '
        f'in {(end - decision.started_at) * 1000} ms'
    )

    return resolved_edge, decision.duplicates, invalidation_candidates


# The batch path runs only while these are the module's own functions: a test double or a
# caller that replaces one of them expects its own call shape and must not be bypassed.
_ORIGINAL_DEDUPE_EXTRACTED_EDGE = _dedupe_extracted_edge
_ORIGINAL_DECIDE_EDGE_AGAINST_CANDIDATES = decide_edge_against_candidates
