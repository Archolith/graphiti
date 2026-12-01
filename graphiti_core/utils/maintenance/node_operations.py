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

import logging
from collections.abc import Awaitable, Callable
from time import time
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from graphiti_core.candidate_filter import (
    CandidateFilterContext,
    CandidateFilterDecision,
    CandidateFilterHook,
    evaluate_candidate_filter_decision,
)
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import GraphitiRequestTooLargeError
from graphiti_core.graphiti_types import GraphitiClients, generate_prompt_response
from graphiti_core.helpers import semaphore_gather
from graphiti_core.identity_gate import (
    IdentityGateContext,
    IdentityGateDecision,
    IdentityGateHook,
    evaluate_identity_decision,
)
from graphiti_core.llm_client import LLMClient
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.node_pre_resolution import (
    NodePreResolutionContext,
    NodePreResolutionHook,
    evaluate_pre_resolution_result,
)
from graphiti_core.nodes import (
    NODE_DEDUP_CANDIDATE_LIMIT,
    EntityNode,
    EpisodeType,
    EpisodicNode,
    create_entity_node_embeddings,
)
from graphiti_core.prompts import prompt_library
from graphiti_core.prompts.dedupe_nodes import NodeDuplicate, NodeResolutions
from graphiti_core.prompts.extract_nodes import (
    ExtractedEntities,
    ExtractedEntity,
    SummarizedEntities,
)
from graphiti_core.prompts.prompt_helpers import without_merge_lineage
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import node_similarity_search
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance.attribute_utils import apply_capped_attributes
from graphiti_core.utils.maintenance.dedup_helpers import (
    DedupCandidateIndexes,
    DedupResolutionState,
    _build_candidate_indexes,
    _identity_key_for_node,
    _identity_type_for_node,
    _normalize_string_exact,
    _promote_resolved_node,
    _resolve_with_identity_properties,
    _resolve_with_similarity,
)
from graphiti_core.utils.text_utils import (
    MAX_SUMMARY_CHARS,
    concatenate_episodes,
    truncate_at_sentence,
)

if TYPE_CHECKING:
    from graphiti_core.ingestion.change_set import ResolutionTrace

logger = logging.getLogger(__name__)

# Maximum number of nodes to summarize in a single LLM call
MAX_NODES = 30
NODE_DEDUP_COSINE_MIN_SCORE = 0.6

NodeSummaryFilter = Callable[[EntityNode], Awaitable[bool]]

# Which stored node attributes reach prompts. 'all' keeps every stored property (upstream).
# 'declared' keeps only the attributes that the node's entity type model declares.
PromptAttributes = Literal['all', 'declared']


def prompt_attributes_for_node(
    node: EntityNode,
    entity_types: dict[str, type[BaseModel]] | None,
    policy: PromptAttributes = 'all',
) -> dict[str, Any]:
    """Return the attributes of `node` that a prompt may show under `policy`."""
    attributes = node.attributes
    if policy == 'all':
        return attributes
    entity_type = _entity_type_for_node(node, entity_types)
    if entity_type is None:
        return {}
    declared = entity_type.model_fields
    return {key: value for key, value in (attributes or {}).items() if key in declared}


def _kwargs_if(condition: bool, **kwargs: Any) -> dict[str, Any]:
    """Keyword arguments to forward only when `condition` holds (typed for pyright)."""
    return kwargs if condition else {}


async def extract_nodes(
    clients: GraphitiClients,
    episode: EpisodicNode | list[EpisodicNode],
    previous_episodes: list[EpisodicNode],
    entity_types: dict[str, type[BaseModel]] | None = None,
    excluded_entity_types: list[str] | None = None,
    custom_extraction_instructions: str | None = None,
) -> tuple[list[EntityNode], dict[str, list[int]]]:
    """Extract entity nodes from one or more episodes.

    Parameters
    ----------
    episode : EpisodicNode | list[EpisodicNode]
        A single episode or a list of episodes to extract entities from.
        When a list is provided, their contents are concatenated for extraction
        and the first episode is used for metadata (source type, group_id, etc.).

    Returns
    -------
    tuple[list[EntityNode], dict[str, list[int]]]
        A tuple of (extracted_nodes, node_episode_index_map) where
        node_episode_index_map maps node UUID to a list of 0-indexed episode
        positions that the node was extracted from.
    """
    episodes = episode if isinstance(episode, list) else [episode]
    primary_episode = episodes[0]

    start = time()
    llm_client = clients.llm_client

    # Build entity types context
    entity_types_context = _filter_entity_types_context(
        _build_entity_types_context(entity_types), excluded_entity_types
    )
    if not entity_types_context:
        logger.debug('No entity types available for extraction after exclusions')
        return [], {}

    # Build episode attribution instructions for multi-episode extraction
    episode_attribution = ''
    if len(episodes) > 1:
        episode_attribution = (
            '\n7. **Episode Attribution**: The content contains multiple episodes labeled '
            '[Episode 0], [Episode 1], etc. Each episode header includes a timestamp indicating '
            'when that episode occurred. For each extracted entity, set `episode_indices` '
            'to the 0-based list of episode numbers where that entity is mentioned. '
            'An entity appearing in Episodes 0 and 2 should have `episode_indices: [0, 2]`.'
        )

    # Build base context
    context = {
        'episode_content': concatenate_episodes(episodes),
        'episode_timestamp': primary_episode.valid_at.isoformat(),
        'previous_episodes': [
            {
                'content': ep.content,
                'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
            }
            for ep in previous_episodes
        ],
        'custom_extraction_instructions': (custom_extraction_instructions or '')
        + episode_attribution,
        'entity_types': entity_types_context,
        'source_description': primary_episode.source_description,
    }

    # Extract entities
    extracted_entities = await _extract_nodes_single(
        llm_client,
        primary_episode,
        context,
        clients=clients,
    )

    # Filter empty names
    filtered_entities = [e for e in extracted_entities if e.name.strip()]

    end = time()
    logger.debug(f'Extracted {len(filtered_entities)} entities in {(end - start) * 1000:.0f} ms')

    # Convert to EntityNode objects with episode attribution
    extracted_nodes, node_episode_index_map = _create_entity_nodes(
        filtered_entities, entity_types_context, excluded_entity_types, episodes
    )
    extracted_nodes = _collapse_exact_duplicate_extracted_nodes(
        extracted_nodes, node_episode_index_map
    )

    logger.debug(f'Extracted nodes: {[n.uuid for n in extracted_nodes]}')
    return extracted_nodes, node_episode_index_map


def _build_entity_types_context(
    entity_types: dict[str, type[BaseModel]] | None,
) -> list[dict]:
    """Build entity types context with ID mappings."""
    entity_types_context = [
        {
            'entity_type_id': 0,
            'entity_type_name': 'Entity',
            'entity_type_description': (
                'A specific, identifiable entity that does not fit any of the other listed '
                'types. Must still be a concrete, meaningful thing — specific enough to be '
                'uniquely identifiable. GOOD: a named entity not covered by the other types. '
                'BAD: "luck", "ideas", "tomorrow", "things", "them", "everybody", '
                '"a sense of wonder", "great times". '
                'When in doubt, do not extract the entity.'
            ),
        }
    ]

    if entity_types is not None:
        entity_types_context += [
            {
                'entity_type_id': i + 1,
                'entity_type_name': type_name,
                'entity_type_description': type_model.__doc__,
            }
            for i, (type_name, type_model) in enumerate(entity_types.items())
        ]

    return entity_types_context


def _filter_entity_types_context(
    entity_types_context: list[dict],
    excluded_entity_types: list[str] | None,
) -> list[dict]:
    """Remove excluded entity types from prompt context and keep IDs contiguous."""
    if not excluded_entity_types:
        return entity_types_context

    excluded_type_names = set(excluded_entity_types)
    filtered_context = [
        entity_type
        for entity_type in entity_types_context
        if entity_type.get('entity_type_name') not in excluded_type_names
    ]

    return [
        {
            **entity_type,
            'entity_type_id': entity_type_id,
        }
        for entity_type_id, entity_type in enumerate(filtered_context)
    ]


def _get_entity_type_description(
    labels: list[str], entity_types: dict[str, type[BaseModel]] | None
) -> str:
    type_name = next(
        (label for label in labels if entity_types is not None and label in entity_types),
        None,
    )
    type_model = (
        entity_types.get(type_name) if entity_types is not None and type_name is not None else None
    )
    return (type_model.__doc__ if type_model is not None else None) or 'Default Entity Type'


def _truncate_type_description(docstring: str) -> str:
    """Extract a concise type description from a docstring for summary prompts.

    Returns the first paragraph (up to the first blank line), capped at 3
    sentences.  This strips GOOD/BAD examples, trigger patterns, and other
    extraction-specific guidance that is irrelevant to summarization.
    """
    # Take only the first paragraph.
    paragraph_lines: list[str] = []
    for line in docstring.splitlines():
        if not line.strip():
            if paragraph_lines:
                break
            continue  # skip leading blank lines
        paragraph_lines.append(line)

    text = ' '.join(line.strip() for line in paragraph_lines)

    # Cap at 3 sentences.
    sentences: list[str] = []
    remaining = text
    for _ in range(3):
        idx = _find_sentence_end(remaining)
        if idx == -1:
            sentences.append(remaining)
            remaining = ''
            break
        sentences.append(remaining[: idx + 1])
        remaining = remaining[idx + 1 :].lstrip()
    return ' '.join(sentences).strip()


def _find_sentence_end(text: str) -> int:
    """Return the index of the first sentence boundary.

    A sentence ends at `.`, `!`, or `?` when followed by end-of-string or
    a space then an uppercase letter.  This avoids splitting on abbreviations
    like "e.g.", "Dr.", or decimals like "2.0".
    """
    n = len(text)
    for i, ch in enumerate(text):
        if ch not in '.!?':
            continue
        # End of string counts as a sentence boundary.
        if i + 1 >= n:
            return i
        # Space followed by an uppercase letter is a sentence boundary.
        if text[i + 1] == ' ' and i + 2 < n and text[i + 2].isupper():
            return i
    return -1


async def _extract_nodes_single(
    llm_client: LLMClient,
    episode: EpisodicNode,
    context: dict,
    *,
    clients: GraphitiClients | None = None,
) -> list[ExtractedEntity]:
    """Extract entities using a single LLM call."""
    llm_response = await _call_extraction_llm(llm_client, episode, context, clients=clients)
    response_object = ExtractedEntities(**llm_response)
    return response_object.extracted_entities


async def _call_extraction_llm(
    llm_client: LLMClient,
    episode: EpisodicNode,
    context: dict,
    *,
    clients: GraphitiClients | None = None,
) -> dict:
    """Call the appropriate extraction prompt based on episode type."""
    if episode.source == EpisodeType.message:
        legacy_prompt = prompt_library.extract_nodes.extract_message
        prompt_name = 'extract_nodes.extract_message'
    elif episode.source == EpisodeType.text:
        legacy_prompt = prompt_library.extract_nodes.extract_text
        prompt_name = 'extract_nodes.extract_text'
    elif episode.source == EpisodeType.json:
        legacy_prompt = prompt_library.extract_nodes.extract_json
        prompt_name = 'extract_nodes.extract_json'
    else:
        # Fallback to text extraction
        legacy_prompt = prompt_library.extract_nodes.extract_text
        prompt_name = 'extract_nodes.extract_text'

    return await generate_prompt_response(
        llm_client,
        prompt_name,
        legacy_prompt,
        context,
        clients=clients,
        response_model=ExtractedEntities,
        group_id=episode.group_id,
    )


def _create_entity_nodes(
    extracted_entities: list[ExtractedEntity],
    entity_types_context: list[dict],
    excluded_entity_types: list[str] | None,
    episodes: list[EpisodicNode],
) -> tuple[list[EntityNode], dict[str, list[int]]]:
    """Convert ExtractedEntity objects to EntityNode objects.

    Returns
    -------
    tuple[list[EntityNode], dict[str, list[int]]]
        A tuple of (nodes, node_episode_index_map) where node_episode_index_map
        maps each node UUID to 0-indexed episode positions the node was extracted from.
    """
    primary_episode = episodes[0]
    extracted_nodes = []
    node_episode_index_map: dict[str, list[int]] = {}

    for extracted_entity in extracted_entities:
        type_id = extracted_entity.entity_type_id
        if 0 <= type_id < len(entity_types_context):
            entity_type_name = entity_types_context[type_id].get('entity_type_name')
        else:
            entity_type_name = 'Entity'

        # Check if this entity type should be excluded
        if excluded_entity_types and entity_type_name in excluded_entity_types:
            logger.debug(f'Excluding entity of type "{entity_type_name}"')
            continue

        labels: list[str] = list({'Entity', str(entity_type_name)})

        new_node = EntityNode(
            name=extracted_entity.name,
            group_id=primary_episode.group_id,
            labels=labels,
            summary='',
            created_at=utc_now(),
        )
        extracted_nodes.append(new_node)

        # Map node to 0-indexed episode positions (LLM returns 0-indexed).
        # Clamp to valid range; fall back to all episodes if empty.
        indices = [i for i in extracted_entity.episode_indices if 0 <= i < len(episodes)]
        if not indices:
            indices = list(range(len(episodes)))
        node_episode_index_map[new_node.uuid] = indices

        logger.debug(f'Created new node: {new_node.uuid}')

    return extracted_nodes, node_episode_index_map


def _collapse_exact_duplicate_extracted_nodes(
    extracted_nodes: list[EntityNode],
    node_episode_index_map: dict[str, list[int]] | None = None,
) -> list[EntityNode]:
    """Collapse same-message duplicates with the same normalized name.

    This is intentionally narrow: it only merges exact normalized-name duplicates that the
    extraction prompt should already have emitted once. When duplicates disagree on specificity,
    keep the more specific node (for example, `Person` over bare `Entity`).

    When node_episode_index_map is provided, episode indices from discarded nodes are merged
    into the canonical node's entry so attribution is preserved.
    """
    if len(extracted_nodes) < 2:
        return extracted_nodes

    canonical_by_name: dict[str, EntityNode] = {}
    ordered_names: list[str] = []

    for node in extracted_nodes:
        normalized_name = _normalize_string_exact(node.name)
        existing = canonical_by_name.get(normalized_name)
        if existing is None:
            canonical_by_name[normalized_name] = node
            ordered_names.append(normalized_name)
            continue

        existing_specific_labels = {label for label in existing.labels if label != 'Entity'}
        node_specific_labels = {label for label in node.labels if label != 'Entity'}
        if len(node_specific_labels) > len(existing_specific_labels) or (
            len(node_specific_labels) == len(existing_specific_labels)
            and len(node.name.strip()) > len(existing.name.strip())
        ):
            old_canonical = existing
            canonical_by_name[normalized_name] = node
            # Merge episode indices: old canonical -> new canonical
            if node_episode_index_map is not None:
                old_indices = node_episode_index_map.pop(old_canonical.uuid, [])
                new_indices = node_episode_index_map.get(node.uuid, [])
                node_episode_index_map[node.uuid] = sorted(set(new_indices + old_indices))
        elif node_episode_index_map is not None:
            # Discard this node; merge its indices into the existing canonical
            discarded_indices = node_episode_index_map.pop(node.uuid, [])
            canonical_indices = node_episode_index_map.get(existing.uuid, [])
            node_episode_index_map[existing.uuid] = sorted(
                set(canonical_indices + discarded_indices)
            )

    return [canonical_by_name[name] for name in ordered_names]


def _merge_candidate_nodes(
    candidate_nodes: list[EntityNode],
    existing_nodes_override: list[EntityNode] | None = None,
) -> list[EntityNode]:
    """Deduplicate candidate nodes while preserving search order and overrides."""
    merged_candidates = list(candidate_nodes)
    if existing_nodes_override is not None:
        merged_candidates.extend(existing_nodes_override)

    seen_candidate_uuids: set[str] = set()
    ordered_candidates: list[EntityNode] = []
    for candidate in merged_candidates:
        if candidate.uuid in seen_candidate_uuids:
            continue
        seen_candidate_uuids.add(candidate.uuid)
        ordered_candidates.append(candidate)

    return ordered_candidates


async def _collect_candidate_nodes(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    existing_nodes_override: list[EntityNode] | None = None,
    identity_properties: dict[str, list[str]] | None = None,
    reuse_name_embeddings: bool = False,
    trace: 'ResolutionTrace | None' = None,
) -> list[list[EntityNode]]:
    """Search per extracted name and return ordered candidates for each extracted node.

    With `reuse_name_embeddings`, a node that has a `name_embedding` uses it for the
    semantic search, and the embedder is called only for the other nodes.
    """
    identity_results = await _collect_identity_property_candidate_nodes(
        clients,
        extracted_nodes,
        identity_properties,
    )
    # Pass `trace` only when it is set, so the call of today stays the same.
    exact_name_results = await _collect_exact_name_candidate_nodes(
        clients, extracted_nodes, **_kwargs_if(trace is not None, trace=trace)
    )
    search_results = await _semantic_candidate_search(
        clients, extracted_nodes, reuse_name_embeddings=reuse_name_embeddings
    )

    candidates_by_node: list[list[EntityNode]] = []
    for identity_result, exact_results, search_result in zip(
        identity_results,
        exact_name_results,
        search_results,
        strict=True,
    ):
        candidates_by_node.append(
            _merge_candidate_nodes(
                identity_result + exact_results + search_result,
                existing_nodes_override,
            )
        )
    return candidates_by_node


async def _collect_identity_property_candidate_nodes(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    identity_properties: dict[str, list[str]] | None,
) -> list[list[EntityNode]]:
    if not extracted_nodes:
        return []
    if not identity_properties:
        return [[] for _ in extracted_nodes]

    async def _lookup_node(node: EntityNode) -> list[EntityNode]:
        identity_type = _identity_type_for_node(node, identity_properties)
        identity_key = _identity_key_for_node(node, identity_properties)
        if identity_type is None or identity_key is None:
            return []

        _, identity_values = identity_key
        try:
            return await EntityNode.get_by_attribute_values(
                clients.driver,
                node.group_id,
                dict(identity_values),
                [identity_type],
                NODE_DEDUP_CANDIDATE_LIMIT,
            )
        except NotImplementedError:
            return []
        except Exception:
            logger.warning(
                'Identity-property node candidate lookup failed; falling back',
                extra={
                    'node_uuid': node.uuid,
                    'group_id': node.group_id,
                    'identity_type': identity_type,
                },
                exc_info=True,
            )
            return []

    return list(
        await semaphore_gather(
            *[_lookup_node(node) for node in extracted_nodes],
            max_coroutines=getattr(clients, 'max_coroutines', None),
        )
    )


async def _collect_exact_name_candidate_nodes(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    trace: 'ResolutionTrace | None' = None,
) -> list[list[EntityNode]]:
    """Fetch durable exact-name candidates before embedding-based search."""
    if not extracted_nodes:
        return []

    names = [node.name for node in extracted_nodes if node.name]
    group_ids = [node.group_id for node in extracted_nodes if node.group_id is not None]
    if not names or not group_ids:
        return [[] for _ in extracted_nodes]

    try:
        candidate_nodes = await EntityNode.get_by_names(clients.driver, names, group_ids)
    except Exception:
        logger.warning(
            'Exact-name node candidate lookup failed; falling back to semantic search',
            extra={
                'extracted_node_count': len(extracted_nodes),
                'group_count': len(set(group_ids)),
            },
            exc_info=True,
        )
        return [[] for _ in extracted_nodes]

    if trace is not None:
        trace.record_name_lookup(names, group_ids, candidate_nodes)

    candidates_by_group_and_name: dict[tuple[str, str], list[EntityNode]] = {}
    for candidate in candidate_nodes:
        name_key = _normalize_string_exact(candidate.name)
        if not name_key:
            continue
        candidates_by_group_and_name.setdefault((candidate.group_id, name_key), []).append(
            candidate
        )

    return [
        list(
            candidates_by_group_and_name.get(
                (node.group_id, _normalize_string_exact(node.name)), []
            )
        )
        for node in extracted_nodes
    ]


async def _apply_candidate_filter(
    candidate_filter_hook: CandidateFilterHook,
    extracted_node: EntityNode,
    candidates: list[EntityNode],
) -> list[EntityNode]:
    """Apply the caller's candidate-filter hook to one merged candidate list.

    Runs exactly once per unique candidate (the input list is already
    deduplicated by :func:`_merge_candidate_nodes`), preserves candidate
    order, and removes candidates for which the hook returns ``EXCLUDE``.
    The hook context is frozen but the node objects are borrowed (shared with
    the in-flight call; read-only by contract).
    """
    filtered: list[EntityNode] = []
    for candidate in candidates:
        decision = evaluate_candidate_filter_decision(
            await candidate_filter_hook.filter_candidate(
                CandidateFilterContext(extracted_node=extracted_node, candidate_node=candidate)
            )
        )
        if decision is CandidateFilterDecision.INCLUDE:
            filtered.append(candidate)
    return filtered


async def _semantic_candidate_search(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    reuse_name_embeddings: bool = False,
) -> list[list[EntityNode]]:
    """Run direct cosine similarity search per extracted node without reranking."""
    if not extracted_nodes:
        return []

    query_indices = [
        index for index, node in enumerate(extracted_nodes) if node.name.replace('\n', ' ').strip()
    ]
    queries = [extracted_nodes[index].name.replace('\n', ' ') for index in query_indices]
    if not queries:
        return [[] for _ in extracted_nodes]

    if reuse_name_embeddings:
        query_vectors = await _name_vectors_with_reuse(
            clients, [extracted_nodes[index] for index in query_indices], queries
        )
    else:
        query_vectors = await _embed_queries(clients, queries)

    search_results = await semaphore_gather(
        *[
            node_similarity_search(
                clients.driver,
                query_vector,
                SearchFilters(),
                [extracted_nodes[index].group_id],
                NODE_DEDUP_CANDIDATE_LIMIT,
                NODE_DEDUP_COSINE_MIN_SCORE,
            )
            for index, query_vector in zip(query_indices, query_vectors, strict=True)
        ],
        max_coroutines=getattr(clients, 'max_coroutines', None),
    )
    results = [[] for _ in extracted_nodes]
    for index, search_result in zip(query_indices, search_results, strict=True):
        results[index] = search_result
    return results


async def _embed_queries(clients: GraphitiClients, queries: list[str]) -> list[list[float]]:
    try:
        query_vectors = await clients.embedder.create_batch(queries)
    except NotImplementedError:
        query_vectors = list(
            await semaphore_gather(
                *[clients.embedder.create(input_data=[query]) for query in queries],
                max_coroutines=getattr(clients, 'max_coroutines', None),
            )
        )

    if len(query_vectors) != len(queries):
        raise ValueError(
            f'embedder returned {len(query_vectors)} vectors for {len(queries)} queries'
        )
    return query_vectors


async def _name_vectors_with_reuse(
    clients: GraphitiClients, nodes: list[EntityNode], queries: list[str]
) -> list[list[float]]:
    """Return the stored name embedding of each node, and embed only the other names."""
    vectors: list[list[float] | None] = [node.name_embedding for node in nodes]
    missing = [index for index, vector in enumerate(vectors) if vector is None]
    if missing:
        embedded = await _embed_queries(clients, [queries[index] for index in missing])
        for index, vector in zip(missing, embedded, strict=True):
            vectors[index] = vector
    return [vector for vector in vectors if vector is not None]


def _commit_resolution(
    state: DedupResolutionState,
    resolved_node: EntityNode | None,
    uuid_map: dict[str, str],
    duplicate_pairs: list[tuple[EntityNode, EntityNode]],
    index: int,
) -> None:
    """Commit a single-node resolution result into the batch-level state."""
    if resolved_node is not None:
        state.resolved_nodes[index] = resolved_node
    state.uuid_map.update(uuid_map)
    state.duplicate_pairs.extend(duplicate_pairs)


async def _resolve_with_llm(
    llm_client: LLMClient,
    extracted_nodes: list[EntityNode],
    indexes: DedupCandidateIndexes,
    state: DedupResolutionState,
    episode: EpisodicNode | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_types: dict[str, type[BaseModel]] | None,
    identity_gate_hook: IdentityGateHook | None = None,
    identity_gate_edges: list[EntityEdge] | None = None,
    *,
    clients: GraphitiClients | None = None,
    prompt_attributes: PromptAttributes = 'all',
) -> None:
    """Escalate unresolved nodes to the dedupe prompt so the LLM can select or reject duplicates.

    The guardrails below defensively ignore malformed or duplicate LLM responses so the
    ingestion workflow remains deterministic even when the model misbehaves.

    When ``identity_gate_hook`` is provided, it is invoked exactly once for each valid
    LLM-proposed merge, after normalized resolutions are available and before the
    candidate is promoted or any resolved-state mutation happens. See
    :mod:`graphiti_core.identity_gate`.
    """
    if not state.unresolved_indices:
        return

    entity_types_dict: dict[str, type[BaseModel]] = entity_types if entity_types is not None else {}

    llm_extracted_nodes = [extracted_nodes[i] for i in state.unresolved_indices]

    extracted_nodes_context = [
        {
            'id': i,
            'name': node.name,
            'entity_type': node.labels,
            'entity_type_description': _get_entity_type_description(node.labels, entity_types_dict),
        }
        for i, node in enumerate(llm_extracted_nodes)
    ]

    sent_ids = [ctx['id'] for ctx in extracted_nodes_context]
    logger.debug(
        'Sending %d entities to LLM for deduplication with IDs 0-%d (actual IDs sent: %s)',
        len(llm_extracted_nodes),
        len(llm_extracted_nodes) - 1,
        sent_ids if len(sent_ids) < 20 else f'{sent_ids[:10]}...{sent_ids[-10:]}',
    )
    if llm_extracted_nodes:
        sample_size = min(3, len(extracted_nodes_context))
        logger.debug(
            'First %d entity IDs: %s',
            sample_size,
            [ctx['id'] for ctx in extracted_nodes_context[:sample_size]],
        )
        if len(extracted_nodes_context) > 3:
            logger.debug(
                'Last %d entity IDs: %s',
                sample_size,
                [ctx['id'] for ctx in extracted_nodes_context[-sample_size:]],
            )

    existing_nodes_context = [
        {
            **prompt_attributes_for_node(candidate, entity_types, prompt_attributes),
            'candidate_id': i,
            'name': candidate.name,
            'entity_types': candidate.labels,
            'summary': candidate.summary[:120] if candidate.summary else '',
        }
        for i, candidate in enumerate(indexes.existing_nodes)
    ]

    # Build candidate_id -> node mapping for resolving duplicates by ID
    candidates_by_id: dict[int, EntityNode] = {
        i: node for i, node in enumerate(indexes.existing_nodes)
    }

    context = {
        'extracted_nodes': extracted_nodes_context,
        'existing_nodes': existing_nodes_context,
        'episode_content': episode.content if episode is not None else '',
        'previous_episodes': (
            [
                {
                    'content': ep.content,
                    'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
                }
                for ep in previous_episodes
            ]
            if previous_episodes is not None
            else []
        ),
    }

    dedupe_nodes_max_tokens = min(llm_client.max_tokens or 16384, 16384)
    llm_response = await generate_prompt_response(
        llm_client,
        'dedupe_nodes.nodes',
        prompt_library.dedupe_nodes.nodes,
        context,
        clients=clients,
        response_model=NodeResolutions,
        max_tokens=dedupe_nodes_max_tokens,
    )

    node_resolutions: list[NodeDuplicate] = NodeResolutions(**llm_response).entity_resolutions

    valid_relative_range = range(len(state.unresolved_indices))
    processed_relative_ids: set[int] = set()

    received_ids = {r.id for r in node_resolutions}
    expected_ids = set(valid_relative_range)
    missing_ids = expected_ids - received_ids
    extra_ids = received_ids - expected_ids

    logger.debug(
        'Received %d resolutions for %d entities',
        len(node_resolutions),
        len(state.unresolved_indices),
    )

    if missing_ids:
        logger.warning('LLM did not return resolutions for IDs: %s', sorted(missing_ids))

    if extra_ids:
        logger.warning(
            'LLM returned invalid IDs outside valid range 0-%d: %s (all returned IDs: %s)',
            len(state.unresolved_indices) - 1,
            sorted(extra_ids),
            sorted(received_ids),
        )

    for resolution in node_resolutions:
        relative_id: int = resolution.id
        duplicate_candidate_id: int = resolution.duplicate_candidate_id

        if relative_id not in valid_relative_range:
            logger.warning(
                'Skipping invalid LLM dedupe id %d (valid range: 0-%d, received %d resolutions)',
                relative_id,
                len(state.unresolved_indices) - 1,
                len(node_resolutions),
            )
            continue

        if relative_id in processed_relative_ids:
            logger.warning('Duplicate LLM dedupe id %s received; ignoring.', relative_id)
            continue
        processed_relative_ids.add(relative_id)

        original_index = state.unresolved_indices[relative_id]
        extracted_node = extracted_nodes[original_index]

        resolved_node: EntityNode
        if duplicate_candidate_id < 0:
            resolved_node = extracted_node
        elif duplicate_candidate_id in candidates_by_id:
            candidate_node = candidates_by_id[duplicate_candidate_id]
            if identity_gate_hook is not None:
                decision = evaluate_identity_decision(
                    await identity_gate_hook.evaluate_identity_gate(
                        IdentityGateContext(
                            extracted_node=extracted_node,
                            candidate_node=candidate_node,
                            candidate_id=duplicate_candidate_id,
                            episode=episode,
                            previous_episodes=(
                                previous_episodes if previous_episodes is not None else []
                            ),
                            edges=(identity_gate_edges if identity_gate_edges is not None else []),
                        )
                    )
                )
                if decision is not IdentityGateDecision.ALLOW:
                    resolved_node = extracted_node
                else:
                    resolved_node = _promote_resolved_node(extracted_node, candidate_node)
            else:
                resolved_node = _promote_resolved_node(extracted_node, candidate_node)
        else:
            logger.warning(
                'Invalid duplicate_candidate_id %d for extracted node %s; treating as no duplicate.',
                duplicate_candidate_id,
                extracted_node.uuid,
            )
            resolved_node = extracted_node

        state.resolved_nodes[original_index] = resolved_node
        state.uuid_map[extracted_node.uuid] = resolved_node.uuid
        if resolved_node.uuid != extracted_node.uuid:
            state.duplicate_pairs.append((extracted_node, resolved_node))


async def _resolve_unresolved_indices(
    llm_client: LLMClient,
    extracted_nodes: list[EntityNode],
    candidate_nodes_by_extracted: list[list[EntityNode]],
    state: DedupResolutionState,
    episode: EpisodicNode | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_types: dict[str, type[BaseModel]] | None,
    identity_gate_hook: IdentityGateHook | None,
    identity_gate_edges: list[EntityEdge] | None,
    *,
    clients: GraphitiClients | None = None,
    prompt_attributes: PromptAttributes = 'all',
) -> None:
    """Resolve the batch's current unresolved indices via the dedupe LLM.

    On :class:`GraphitiRequestTooLargeError` the unresolved index subset is
    bisected at its stable midpoint and each half is resolved recursively;
    each retry's dedupe candidate index is rebuilt only from the candidate
    pools belonging to that subset (order and dedup semantics preserved). If a
    singleton subset still raises, the exception propagates unchanged.
    Semantic search, candidate filtering, and deterministic similarity are
    never rerun here — they completed before LLM escalation.
    """
    if not state.unresolved_indices:
        return

    llm_candidate_nodes = _merge_candidate_nodes(
        [
            candidate
            for idx in state.unresolved_indices
            for candidate in candidate_nodes_by_extracted[idx]
        ]
    )
    # Pass `prompt_attributes` only when it is not the default, so the call of today stays the same.
    policy_kwargs: dict[str, Any] = (
        {'prompt_attributes': prompt_attributes} if prompt_attributes != 'all' else {}
    )
    try:
        await _resolve_with_llm(
            llm_client,
            extracted_nodes,
            _build_candidate_indexes(llm_candidate_nodes),
            state,
            episode,
            previous_episodes,
            entity_types,
            identity_gate_hook=identity_gate_hook,
            identity_gate_edges=identity_gate_edges,
            clients=clients,
            **policy_kwargs,
        )
    except GraphitiRequestTooLargeError:
        if len(state.unresolved_indices) == 1:
            raise
        midpoint = len(state.unresolved_indices) // 2
        for subset in (
            state.unresolved_indices[:midpoint],
            state.unresolved_indices[midpoint:],
        ):
            sub_state = DedupResolutionState(
                resolved_nodes=state.resolved_nodes,
                uuid_map=state.uuid_map,
                unresolved_indices=list(subset),
                duplicate_pairs=state.duplicate_pairs,
            )
            await _resolve_unresolved_indices(
                llm_client,
                extracted_nodes,
                candidate_nodes_by_extracted,
                sub_state,
                episode,
                previous_episodes,
                entity_types,
                identity_gate_hook,
                identity_gate_edges,
                clients=clients,
                **policy_kwargs,
            )


async def _pre_resolve_nodes(
    node_pre_resolution_hook: NodePreResolutionHook,
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    episode: EpisodicNode | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_types: dict[str, type[BaseModel]] | None,
    edges: list[EntityEdge] | None,
) -> dict[int, EntityNode]:
    """Run the pre-resolution hook once per extracted node before search.

    Returns a mapping of extracted-node index to the caller-supplied resolved
    node for indices that did not defer. The hook context is frozen but its
    contents are borrowed (shared with the in-flight call; read-only by
    contract). Invalid hook return shapes raise ``TypeError``; hook
    exceptions propagate unchanged.
    """
    pre_resolved: dict[int, EntityNode] = {}
    for idx, node in enumerate(extracted_nodes):
        result = await node_pre_resolution_hook.pre_resolve_node(
            NodePreResolutionContext(
                extracted_node=node,
                clients=clients,
                episode=episode,
                previous_episodes=(previous_episodes if previous_episodes is not None else []),
                entity_types=entity_types,
                edges=(edges if edges is not None else []),
            )
        )
        resolved = evaluate_pre_resolution_result(result)
        if resolved is not None:
            pre_resolved[idx] = resolved
    return pre_resolved


async def resolve_extracted_nodes(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    episode: EpisodicNode | None = None,
    previous_episodes: list[EpisodicNode] | None = None,
    entity_types: dict[str, type[BaseModel]] | None = None,
    existing_nodes_override: list[EntityNode] | None = None,
    identity_gate_hook: IdentityGateHook | None = None,
    identity_gate_edges: list[EntityEdge] | None = None,
    candidate_filter_hook: CandidateFilterHook | None = None,
    node_pre_resolution_hook: NodePreResolutionHook | None = None,
    node_pre_resolution_edges: list[EntityEdge] | None = None,
    identity_properties: dict[str, list[str]] | None = None,
    trace: 'ResolutionTrace | None' = None,
    prompt_attributes: PromptAttributes = 'all',
) -> tuple[list[EntityNode], dict[str, str], list[tuple[EntityNode, EntityNode]]]:
    """Resolve nodes with semantic retrieval first, then deterministic and LLM dedup.

    When ``identity_gate_hook`` is provided, it gates each valid LLM-proposed merge
    (see :mod:`graphiti_core.identity_gate`); ``identity_gate_edges`` carries the
    request-local extracted/precomputed edge evidence exposed to the hook as an
    ordinary argument. When the hook is absent, behavior is unchanged.

    When ``candidate_filter_hook`` is provided, it is invoked exactly once per
    unique merged candidate per extracted node — after semantic search results
    and ``existing_nodes_override`` have been merged and deduplicated, before
    deterministic exact/fuzzy handling or LLM candidate indexing (see
    :mod:`graphiti_core.candidate_filter`). ``EXCLUDE`` removes the candidate
    from that extracted node's pool; when all candidates are excluded, the
    extracted node keeps Graphiti's ordinary no-candidate behavior (kept as a
    new node) and neither the dedupe LLM nor the identity gate runs for it.
    When the hook is absent, behavior is unchanged.

    When ``node_pre_resolution_hook`` is provided, it is invoked exactly once
    per extracted node before any semantic candidate search (see
    :mod:`graphiti_core.node_pre_resolution`). It must return a
    ``PreResolutionResult``: ``DEFER`` (with ``resolved_node=None``) leaves
    ordinary resolution; ``RESOLVE`` carries the resolved ``EntityNode``,
    which marks the node pre-resolved: it is excluded from candidate
    search, candidate filtering, deterministic similarity, and the dedupe
    LLM, and is committed to the final resolved state, uuid map, and
    duplicate bookkeeping exactly once (a duplicate pair is recorded when the
    resolved UUID differs from the extracted UUID). Any other return type or
    invalid decision/payload combination raises ``TypeError``. The hook
    context's edge evidence comes exclusively from
    ``node_pre_resolution_edges`` — never from ``identity_gate_edges`` — and
    ``node_pre_resolution_edges`` is used only when the hook is configured.
    When the hook is absent, behavior is unchanged.

    When the dedupe LLM request raises
    :class:`~graphiti_core.errors.GraphitiRequestTooLargeError`, the
    unresolved index batch is bisected at its stable midpoint and each half is
    resolved recursively. Each retry's candidate index is rebuilt only from
    the candidate pools of that subset; candidate order and dedup semantics
    are preserved; identity-gate configuration is forwarded to every LLM
    call. Semantic search, candidate filtering, and deterministic similarity
    run exactly once before LLM escalation and are never rerun on split. If a
    singleton batch still raises, the exception propagates unchanged. Without
    the exception, the ordinary one-request path is behavior-identical.

    When `trace` is given, it records the candidates that each extracted node saw and
    one `PatchNode` operation for each extracted node that resolved to a candidate.
    """
    edges = node_pre_resolution_edges if node_pre_resolution_edges is not None else []
    pre_resolved: dict[int, EntityNode] = {}
    if node_pre_resolution_hook is not None:
        pre_resolved = await _pre_resolve_nodes(
            node_pre_resolution_hook,
            clients,
            extracted_nodes,
            episode,
            previous_episodes,
            entity_types,
            edges,
        )

    # Only ordinary (non-pre-resolved) nodes are searched; results are
    # realigned to original extracted-node order with empty pools for
    # pre-resolved indices.
    ordinary_nodes = [node for idx, node in enumerate(extracted_nodes) if idx not in pre_resolved]
    searched_pools = (
        await _collect_candidate_nodes(
            clients,
            ordinary_nodes,
            existing_nodes_override=existing_nodes_override,
            identity_properties=identity_properties,
            **_kwargs_if(trace is not None, trace=trace),
        )
        if ordinary_nodes
        else []
    )
    searched_iter = iter(searched_pools)
    candidate_nodes_by_extracted: list[list[EntityNode]] = [
        [] if idx in pre_resolved else next(searched_iter) for idx in range(len(extracted_nodes))
    ]
    if candidate_filter_hook is not None:
        candidate_nodes_by_extracted = [
            await _apply_candidate_filter(candidate_filter_hook, node, candidates)
            for node, candidates in zip(extracted_nodes, candidate_nodes_by_extracted, strict=True)
        ]

    # The record is before the resolution, which promotes labels of candidates in memory.
    if trace is not None:
        for node, candidates in zip(extracted_nodes, candidate_nodes_by_extracted, strict=True):
            trace.record_node_candidates(node.uuid, candidates)
    return await resolve_nodes_with_candidates(
        clients,
        extracted_nodes,
        candidate_nodes_by_extracted,
        episode,
        previous_episodes,
        entity_types,
        identity_properties,
        trace=trace,
        identity_gate_hook=identity_gate_hook,
        identity_gate_edges=identity_gate_edges,
        pre_resolved=pre_resolved,
        prompt_attributes=prompt_attributes,
    )


async def resolve_nodes_with_candidates(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    candidate_nodes_by_extracted: list[list[EntityNode]],
    episode: EpisodicNode | None = None,
    previous_episodes: list[EpisodicNode] | None = None,
    entity_types: dict[str, type[BaseModel]] | None = None,
    identity_properties: dict[str, list[str]] | None = None,
    *,
    trace: 'ResolutionTrace | None' = None,
    identity_gate_hook: IdentityGateHook | None = None,
    identity_gate_edges: list[EntityEdge] | None = None,
    pre_resolved: dict[int, EntityNode] | None = None,
    prompt_attributes: PromptAttributes = 'all',
) -> tuple[list[EntityNode], dict[str, str], list[tuple[EntityNode, EntityNode]]]:
    """Resolve nodes against given candidates: identity rule, similarity rule, then LLM.

    `candidate_nodes_by_extracted` has one candidate list for each extracted node.

    Archolith fork: `identity_gate_hook` / `identity_gate_edges` gate each LLM-proposed merge
    and `pre_resolved` (extracted-node index to node, from the node pre-resolution hook) is
    committed before resolution; the candidate pools of those indices must be empty. The dedupe
    LLM step bisects on `GraphitiRequestTooLargeError` (see `resolve_extracted_nodes`).
    """
    llm_client = clients.llm_client

    state = DedupResolutionState(
        resolved_nodes=[None] * len(extracted_nodes),
        uuid_map={},
        unresolved_indices=[],
    )

    for idx, resolved in (pre_resolved or {}).items():
        extracted_node = extracted_nodes[idx]
        state.resolved_nodes[idx] = resolved
        state.uuid_map[extracted_node.uuid] = resolved.uuid
        if resolved.uuid != extracted_node.uuid:
            state.duplicate_pairs.append((extracted_node, resolved))

    for idx, (node, candidates) in enumerate(
        zip(extracted_nodes, candidate_nodes_by_extracted, strict=True)
    ):
        if not candidates:
            continue

        indexes = _build_candidate_indexes(candidates)
        local_state = DedupResolutionState(
            resolved_nodes=[None], uuid_map={}, unresolved_indices=[]
        )
        _resolve_with_identity_properties([node], indexes, local_state, identity_properties)
        if local_state.resolved_nodes[0] is not None:
            _commit_resolution(
                state,
                local_state.resolved_nodes[0],
                local_state.uuid_map,
                local_state.duplicate_pairs,
                idx,
            )
            continue

        _resolve_with_similarity([node], indexes, local_state)
        if local_state.resolved_nodes[0] is not None:
            _commit_resolution(
                state,
                local_state.resolved_nodes[0],
                local_state.uuid_map,
                local_state.duplicate_pairs,
                idx,
            )
            continue

        state.unresolved_indices.append(idx)

    if state.unresolved_indices:
        if trace is not None:
            # The dedupe prompt shows the merged candidates to each unresolved node.
            llm_candidate_nodes = _merge_candidate_nodes(
                [
                    candidate
                    for idx in state.unresolved_indices
                    for candidate in candidate_nodes_by_extracted[idx]
                ]
            )
            for idx in state.unresolved_indices:
                trace.record_node_candidates(extracted_nodes[idx].uuid, llm_candidate_nodes)
            trace.node_llm_calls += 1
        await _resolve_unresolved_indices(
            llm_client,
            extracted_nodes,
            candidate_nodes_by_extracted,
            state,
            episode,
            previous_episodes,
            entity_types,
            identity_gate_hook,
            identity_gate_edges,
            clients=clients,
            **_kwargs_if(prompt_attributes != 'all', prompt_attributes=prompt_attributes),
        )

    if not state.unresolved_indices and not any(candidate_nodes_by_extracted):
        logger.debug('No semantic dedup candidates found; keeping all extracted nodes as new')

    for idx, node in enumerate(extracted_nodes):
        if state.resolved_nodes[idx] is None:
            state.resolved_nodes[idx] = node
            state.uuid_map[node.uuid] = node.uuid

    logger.debug(
        'Resolved nodes: %s',
        [node.uuid for node in state.resolved_nodes if node is not None],
    )

    if trace is not None:
        for node in extracted_nodes:
            trace.record_node_resolution(node, state.uuid_map.get(node.uuid, node.uuid))

    return (
        [node for node in state.resolved_nodes if node is not None],
        state.uuid_map,
        state.duplicate_pairs,
    )


def _build_edges_by_node(edges: list[EntityEdge] | None) -> dict[str, list[EntityEdge]]:
    """Build a dictionary mapping node UUIDs to their connected edges."""
    edges_by_node: dict[str, list[EntityEdge]] = {}
    if not edges:
        return edges_by_node
    for edge in edges:
        if edge.source_node_uuid not in edges_by_node:
            edges_by_node[edge.source_node_uuid] = []
        if edge.target_node_uuid not in edges_by_node:
            edges_by_node[edge.target_node_uuid] = []
        edges_by_node[edge.source_node_uuid].append(edge)
        edges_by_node[edge.target_node_uuid].append(edge)
    return edges_by_node


def _entity_type_for_node(
    node: EntityNode,
    entity_types: dict[str, type[BaseModel]] | None,
) -> type[BaseModel] | None:
    if entity_types is None:
        return None
    type_name = next((label for label in node.labels if label in entity_types), None)
    return entity_types.get(type_name) if type_name is not None else None


async def extract_attributes_only_from_nodes(
    clients: GraphitiClients,
    nodes: list[EntityNode],
    episode: EpisodicNode | list[EpisodicNode] | None = None,
    previous_episodes: list[EpisodicNode] | None = None,
    entity_types: dict[str, type[BaseModel]] | None = None,
    validate_shape: bool = True,
    prompt_attributes: PromptAttributes = 'all',
) -> list[EntityNode]:
    if not nodes:
        return nodes

    extraction_inputs: list[tuple[EntityNode, type[BaseModel]]] = []
    for node in nodes:
        entity_type = _entity_type_for_node(node, entity_types)
        if entity_type is None or len(entity_type.model_fields) == 0:
            # Archolith fork (installer #15): no typed schema, no LLM call. Pre-existing
            # attributes are kept and assigned back as a defensive shallow copy (absent
            # attributes become {}), so the node never aliases the caller's mapping.
            node.attributes = dict(node.attributes or {})
            continue
        extraction_inputs.append((node, entity_type))

    if not extraction_inputs:
        return nodes

    attribute_results = await semaphore_gather(
        *[
            _extract_entity_attributes(
                clients.llm_client,
                node,
                episode,
                previous_episodes,
                entity_type,
                clients=clients,
                validate_shape=validate_shape,
                **_kwargs_if(prompt_attributes != 'all', prompt_attributes=prompt_attributes),
            )
            for node, entity_type in extraction_inputs
        ],
        max_coroutines=getattr(clients, 'max_coroutines', None),
    )

    # _extract_entity_attributes returns the already-merged attribute dict
    # (overlay of prior + cap-kept fields), so direct assignment is the merge.
    for (node, _entity_type), attributes in zip(
        extraction_inputs,
        attribute_results,
        strict=True,
    ):
        node.attributes = attributes

    return nodes


async def extract_attributes_from_nodes(
    clients: GraphitiClients,
    nodes: list[EntityNode],
    episode: EpisodicNode | list[EpisodicNode] | None = None,
    previous_episodes: list[EpisodicNode] | None = None,
    entity_types: dict[str, type[BaseModel]] | None = None,
    should_summarize_node: NodeSummaryFilter | None = None,
    edges: list[EntityEdge] | None = None,
    skip_fact_appending: bool = False,
    include_type_descriptions: bool = False,
    skip_attribute_extraction: bool = False,
    prompt_attributes: PromptAttributes = 'all',
) -> list[EntityNode]:
    llm_client = clients.llm_client
    embedder = clients.embedder

    # Pre-build edges lookup for O(E + N) instead of O(N * E)
    edges_by_node = _build_edges_by_node(edges)

    if not skip_attribute_extraction:
        await extract_attributes_only_from_nodes(
            clients,
            nodes,
            episode,
            previous_episodes,
            entity_types,
            **_kwargs_if(prompt_attributes != 'all', prompt_attributes=prompt_attributes),
        )

    # Extract summaries in batch
    await _extract_entity_summaries_batch(
        llm_client,
        nodes,
        episode,
        previous_episodes,
        should_summarize_node,
        edges_by_node,
        skip_fact_appending=skip_fact_appending,
        entity_types=entity_types if include_type_descriptions else None,
        clients=clients,
        max_coroutines=getattr(clients, 'max_coroutines', None),
        **(
            {'prompt_attributes': prompt_attributes, 'declared_entity_types': entity_types}
            if prompt_attributes != 'all'
            else {}
        ),
    )

    await create_entity_node_embeddings(embedder, nodes)

    return nodes


async def _extract_entity_attributes(
    llm_client: LLMClient,
    node: EntityNode,
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_type: type[BaseModel] | None,
    *,
    clients: GraphitiClients | None = None,
    validate_shape: bool = True,
    prompt_attributes: PromptAttributes = 'all',
) -> dict[str, Any]:
    if entity_type is None or len(entity_type.model_fields) == 0:
        # No typed schema: preserve any pre-existing attributes rather than
        # clobbering them. Return a defensive shallow copy so callers assigning
        # this result back cannot alias the original mapping.
        return dict(node.attributes or {})

    shown_attributes = node.attributes
    if prompt_attributes == 'declared':
        shown_attributes = {
            key: value
            for key, value in (node.attributes or {}).items()
            if key in entity_type.model_fields
        }
    attributes_context = _build_episode_context(
        # should not include summary
        node_data={
            'name': node.name,
            'entity_types': node.labels,
            'attributes': without_merge_lineage(shown_attributes),
        },
        episode=episode,
        previous_episodes=previous_episodes,
    )

    llm_response = await generate_prompt_response(
        llm_client,
        'extract_nodes.extract_attributes',
        prompt_library.extract_nodes.extract_attributes,
        attributes_context,
        clients=clients,
        response_model=entity_type,
        model_size=ModelSize.small,
        group_id=node.group_id,
        attribute_extraction=True,
    )
    # Overlay merge: cap-dropped or LLM-omitted fields keep prior values.
    # See attribute_utils for the merge_mode contract; the edge path uses 'replace'.
    merged, _ = apply_capped_attributes(
        llm_response,
        entity_type,
        node.attributes,
        merge_mode='overlay',
        prompt_name='extract_nodes.extract_attributes',
        entity_uuid=node.uuid,
        group_id=node.group_id,
    )

    # Shape validation only — we discard the validated instance because returning
    # `model_dump()` would expand defaults across all fields and clobber prior
    # values that the merge above just preserved.
    if validate_shape:
        entity_type(**merged)

    return merged


async def _extract_entity_summaries_batch(
    llm_client: LLMClient,
    nodes: list[EntityNode],
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
    should_summarize_node: NodeSummaryFilter | None,
    edges_by_node: dict[str, list[EntityEdge]],
    *,
    skip_fact_appending: bool = False,
    entity_types: dict[str, type[BaseModel]] | None = None,
    clients: GraphitiClients | None = None,
    max_coroutines: int | None = None,
    prompt_attributes: PromptAttributes = 'all',
    declared_entity_types: dict[str, type[BaseModel]] | None = None,
) -> None:
    """Extract summaries for multiple entities in batched LLM calls.

    When skip_fact_appending is False (default), nodes with short summaries get edge
    facts appended directly without an LLM call.  Nodes needing summarization are
    partitioned into flights of MAX_NODES and processed with separate LLM calls.

    When skip_fact_appending is True, the raw fact-append shortcut is bypassed and all
    nodes are routed through LLM summarization using an episode-based prompt that
    matches the async graph summary worker.
    """
    # Determine which nodes need LLM summarization vs direct edge fact appending
    nodes_needing_llm: list[EntityNode] = []

    for node in nodes:
        # Check if node should be summarized at all
        if should_summarize_node is not None and not await should_summarize_node(node):
            continue

        if skip_fact_appending:
            # Always route through LLM — no raw fact concatenation.
            if episode is not None or node.summary:
                nodes_needing_llm.append(node)
            continue

        node_edges = edges_by_node.get(node.uuid, [])

        # Build summary with edge facts appended
        summary_with_edges = node.summary
        if node_edges:
            edge_facts = '\n'.join(edge.fact for edge in node_edges if edge.fact)
            summary_with_edges = f'{summary_with_edges}\n{edge_facts}'.strip()

        # If summary is close to the persisted limit, use it directly (append edge facts, no LLM call)
        if summary_with_edges and len(summary_with_edges) <= MAX_SUMMARY_CHARS * 2:
            node.summary = summary_with_edges
            continue

        # Skip if no summary content and no episode to generate from
        if not summary_with_edges and episode is None:
            continue

        # This node needs LLM summarization
        nodes_needing_llm.append(node)

    # If no nodes need LLM summarization, return early
    if not nodes_needing_llm:
        return

    # Partition nodes into flights of MAX_NODES
    node_flights = [
        nodes_needing_llm[i : i + MAX_NODES] for i in range(0, len(nodes_needing_llm), MAX_NODES)
    ]

    # Process flights in parallel
    await semaphore_gather(
        *[
            _process_summary_flight(
                llm_client,
                flight,
                episode,
                previous_episodes,
                use_episode_prompt=skip_fact_appending,
                entity_types=entity_types,
                clients=clients,
                prompt_attributes=prompt_attributes,
                declared_entity_types=declared_entity_types,
            )
            for flight in node_flights
        ],
        max_coroutines=max_coroutines,
    )


async def _process_summary_flight(
    llm_client: LLMClient,
    nodes: list[EntityNode],
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
    *,
    use_episode_prompt: bool = False,
    entity_types: dict[str, type[BaseModel]] | None = None,
    clients: GraphitiClients | None = None,
    prompt_attributes: PromptAttributes = 'all',
    declared_entity_types: dict[str, type[BaseModel]] | None = None,
) -> None:
    """Process a single flight of nodes for batch summarization."""
    # Build entity type descriptions from docstrings, stripping GOOD/BAD
    # few-shot examples that are intended for extraction prompts only.
    entity_type_descriptions: dict[str, str] = {}
    if entity_types is not None:
        for type_name, type_model in entity_types.items():
            if type_model.__doc__:
                entity_type_descriptions[type_name] = _truncate_type_description(type_model.__doc__)

    # Build context for batch summarization
    entities_context = [
        {
            'name': node.name,
            'summary': node.summary,
            'entity_types': node.labels,
            'attributes': prompt_attributes_for_node(
                node, declared_entity_types, prompt_attributes
            ),
        }
        for node in nodes
    ]

    if episode is None:
        episode_content = ''
    elif isinstance(episode, list):
        episode_content = concatenate_episodes(episode)
    else:
        episode_content = episode.content

    batch_context: dict[str, Any] = {
        'entities': entities_context,
        'episode_content': episode_content,
        'previous_episodes': (
            [
                {
                    'content': ep.content,
                    'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
                }
                for ep in previous_episodes
            ]
            if previous_episodes is not None
            else []
        ),
        'entity_type_descriptions': entity_type_descriptions,
    }

    # Get group_id from the first node (all nodes in a batch should have same group_id)
    group_id = nodes[0].group_id if nodes else None

    if use_episode_prompt:
        legacy_prompt = prompt_library.extract_nodes.extract_entity_summaries_from_episodes
        prompt_name = 'extract_nodes.extract_entity_summaries_from_episodes'
    else:
        legacy_prompt = prompt_library.extract_nodes.extract_summaries_batch
        prompt_name = 'extract_nodes.extract_summaries_batch'

    llm_response = await generate_prompt_response(
        llm_client,
        prompt_name,
        legacy_prompt,
        batch_context,
        clients=clients,
        response_model=SummarizedEntities,
        model_size=ModelSize.small,
        group_id=group_id,
    )

    # Build case-insensitive name -> nodes mapping (handles duplicates)
    name_to_nodes: dict[str, list[EntityNode]] = {}
    for node in nodes:
        key = node.name.lower()
        if key not in name_to_nodes:
            name_to_nodes[key] = []
        name_to_nodes[key].append(node)

    # Apply summaries from LLM response
    summaries_response = SummarizedEntities(**llm_response)
    for summarized_entity in summaries_response.summaries:
        matching_nodes = name_to_nodes.get(summarized_entity.name.lower(), [])
        if matching_nodes:
            truncated_summary = truncate_at_sentence(summarized_entity.summary, MAX_SUMMARY_CHARS)
            for node in matching_nodes:
                node.summary = truncated_summary
        else:
            logger.warning(
                'LLM returned summary for unknown entity (first 30 chars): %.30s',
                summarized_entity.name,
            )


def _build_episode_context(
    node_data: dict[str, Any],
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
) -> dict[str, Any]:
    if episode is None:
        episode_content = ''
    elif isinstance(episode, list):
        episode_content = concatenate_episodes(episode)
    else:
        episode_content = episode.content
    return {
        'node': node_data,
        'episode_content': episode_content,
        'previous_episodes': (
            [
                {
                    'content': ep.content,
                    'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
                }
                for ep in previous_episodes
            ]
            if previous_episodes is not None
            else []
        ),
    }
