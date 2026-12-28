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
from dataclasses import dataclass
from time import time
from types import new_class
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
from graphiti_core.helpers import decode_nested_attribute_values, semaphore_gather
from graphiti_core.identity_gate import (
    IdentityGateContext,
    IdentityGateDecision,
    IdentityGateHook,
    evaluate_identity_decision,
)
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
from graphiti_core.prompts.dedupe_nodes import NodeDuplicate, NodeResolutions
from graphiti_core.prompts.extract_nodes import (
    ExtractedEntities,
    ExtractedEntity,
    SummarizedEntities,
)
from graphiti_core.prompts.prompt_helpers import attributes_for_prompt
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import node_similarity_search
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance.attribute_utils import apply_capped_attributes
from graphiti_core.utils.maintenance.dedup_helpers import (
    DedupCandidateIndexes,
    DedupResolutionState,
    _resolve_with_identity_properties,
    _resolve_with_similarity,
    build_candidate_indexes,
    identity_key_for_node,
    identity_type_for_node,
    normalize_string_exact,
    promote_resolved_node,
)
from graphiti_core.utils.maintenance.entity_type_hierarchy import (
    entity_type_depth,
    most_specific_entity_type_name,
    parent_entity_type,
    top_level_entity_types,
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

# Which stored node attributes a prompt shows. 'all' shows every stored property (upstream).
# 'declared' shows only those that the node's entity type model declares. It never changes
# what is stored.
PromptAttributes = Literal['all', 'declared']


def _policy_kwargs(prompt_attributes: PromptAttributes) -> dict[str, Any]:
    """`prompt_attributes` as a keyword only when it is not the default, so a call with the
    default is the call of upstream."""
    return {} if prompt_attributes == 'all' else {'prompt_attributes': prompt_attributes}


def declared_attribute_names(
    node: EntityNode, entity_types: dict[str, type[BaseModel]] | None
) -> set[str] | None:
    """Return the attribute names the entity type of `node` declares (None: no type)."""
    entity_type = _entity_type_for_node(node, entity_types)
    return None if entity_type is None else set(entity_type.model_fields)


def prompt_attributes_for_node(
    node: EntityNode,
    entity_types: dict[str, type[BaseModel]] | None,
    policy: PromptAttributes = 'all',
) -> dict[str, Any]:
    """Return the attributes of `node` for a prompt under `policy`.

    The filter runs first, then `attributes_for_prompt`, so lineage stripping and key order
    stay. An untyped node shows no attribute under 'declared'.
    """
    attributes = node.attributes or {}
    if policy == 'declared':
        declared = declared_attribute_names(node, entity_types)
        attributes = (
            {} if declared is None else {k: v for k, v in attributes.items() if k in declared}
        )
    return attributes_for_prompt(attributes)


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

    prompt_entity_types = top_level_entity_types(entity_types)
    if prompt_entity_types is not None:
        entity_types_context += [
            {
                'entity_type_id': i + 1,
                'entity_type_name': type_name,
                'entity_type_description': type_model.__doc__,
            }
            for i, (type_name, type_model) in enumerate(prompt_entity_types.items())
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
    type_name = most_specific_entity_type_name(labels, entity_types)
    type_model = (
        entity_types.get(type_name) if entity_types is not None and type_name is not None else None
    )
    return (type_model.__doc__ if type_model is not None else None) or 'Default Entity Type'


def _entity_type_labels_for_node(
    node: EntityNode,
    entity_types: dict[str, type[BaseModel]] | None,
) -> list[str]:
    type_name = most_specific_entity_type_name(node.labels, entity_types)
    if type_name is not None and entity_type_depth(type_name, entity_types) > 0:
        return [type_name]
    return node.labels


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
    episode: EpisodicNode,
    context: dict,
    *,
    clients: GraphitiClients,
) -> list[ExtractedEntity]:
    """Extract entities using a single LLM call."""
    llm_response = await _call_extraction_llm(episode, context, clients=clients)
    response_object = ExtractedEntities(**llm_response)
    return response_object.extracted_entities


async def _call_extraction_llm(
    episode: EpisodicNode,
    context: dict,
    *,
    clients: GraphitiClients,
) -> dict:
    """Call the appropriate extraction prompt based on episode type."""
    if episode.source == EpisodeType.message:
        prompt_name = 'extract_nodes.extract_message'
    elif episode.source == EpisodeType.text:
        prompt_name = 'extract_nodes.extract_text'
    elif episode.source == EpisodeType.json:
        prompt_name = 'extract_nodes.extract_json'
    else:
        # Fallback to text extraction
        prompt_name = 'extract_nodes.extract_text'

    return await generate_prompt_response(
        clients,
        prompt_name,
        context,
        response_model=ExtractedEntities,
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
        normalized_name = normalize_string_exact(node.name)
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


async def collect_candidate_nodes(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    existing_nodes_override: list[EntityNode] | None = None,
    identity_properties: dict[str, list[str]] | None = None,
    reuse_name_embeddings: bool = False,
    entity_types: dict[str, type[BaseModel]] | None = None,
    trace: 'ResolutionTrace | None' = None,
) -> list[list[EntityNode]]:
    """Search per extracted name and return ordered candidates for each extracted node.

    With `reuse_name_embeddings`, a node that has a `name_embedding` uses it for the
    semantic search, and the embedder is called only for the other nodes. `trace` records
    the exact-name lookup.
    """
    identity_results = await _collect_identity_property_candidate_nodes(
        clients,
        extracted_nodes,
        identity_properties,
        entity_types,
    )
    exact_name_results = await _collect_exact_name_candidate_nodes(
        clients, extracted_nodes, **({} if trace is None else {'trace': trace})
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
    entity_types: dict[str, type[BaseModel]] | None = None,
) -> list[list[EntityNode]]:
    if not extracted_nodes:
        return []
    if not identity_properties:
        return [[] for _ in extracted_nodes]

    async def _lookup_node(node: EntityNode) -> list[EntityNode]:
        identity_type = identity_type_for_node(node, identity_properties, entity_types)
        identity_key = identity_key_for_node(node, identity_properties, entity_types)
        if identity_type is None or identity_key is None:
            return []

        _, identity_values = identity_key
        try:
            return await clients.driver.entity_node_ops.get_by_attribute_values(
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
    # '' is a real group id; only a missing (None) one is skipped.
    group_ids = [node.group_id for node in extracted_nodes if node.group_id is not None]
    if not names or not group_ids:
        return [[] for _ in extracted_nodes]

    try:
        candidate_nodes = await clients.driver.entity_node_ops.get_by_names(
            clients.driver, names, group_ids
        )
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

    # Empty results too; a failed lookup returned above and is not recorded.
    if trace is not None:
        trace.record_name_lookup(names, group_ids, candidate_nodes)

    candidates_by_group_and_name: dict[tuple[str, str], list[EntityNode]] = {}
    for candidate in candidate_nodes:
        name_key = normalize_string_exact(candidate.name)
        if not name_key:
            continue
        candidates_by_group_and_name.setdefault((candidate.group_id, name_key), []).append(
            candidate
        )

    return [
        list(
            candidates_by_group_and_name.get((node.group_id, normalize_string_exact(node.name)), [])
        )
        for node in extracted_nodes
    ]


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
    query_vectors = await clients.embedder.create_batch(queries)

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


async def _apply_candidate_filter(
    candidate_filter_hook: CandidateFilterHook,
    extracted_node: EntityNode,
    candidates: list[EntityNode],
) -> list[EntityNode]:
    """Apply the candidate-filter hook once per candidate; keep order, drop EXCLUDE.

    The input is already deduplicated by `_merge_candidate_nodes`. The hook context borrows
    the node objects (read-only by contract).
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


@dataclass
class _FilterScope:
    """Per-call filter state for the dedupe step; never stored on nodes or in module state.

    The dedupe prompt lists the merged candidates of all unresolved nodes, so the model can
    pick a candidate that the filter never allowed for the node it answers for. `pool` has the
    candidate uuids each extracted index may resolve to, `excluded` those the filter refused.
    Both are shared by the halves of a bisection, so a verdict is made once per pair.
    """

    hook: CandidateFilterHook
    pool: dict[int, set[str]]
    excluded: dict[int, set[str]]


async def _request_dedupe_resolutions(
    extracted_nodes: list[EntityNode],
    indexes: DedupCandidateIndexes,
    state: DedupResolutionState,
    episode: EpisodicNode | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_types: dict[str, type[BaseModel]] | None,
    *,
    clients: GraphitiClients,
    prompt_attributes: PromptAttributes = 'all',
) -> list[NodeDuplicate]:
    """Send the dedupe prompt for the current unresolved indices and return the raw answers.

    This is the only model request of the dedupe step. It changes no state, so a caller may
    retry it after `GraphitiRequestTooLargeError` without running a hook twice.
    """
    entity_types_dict: dict[str, type[BaseModel]] = entity_types if entity_types is not None else {}

    llm_extracted_nodes = [extracted_nodes[i] for i in state.unresolved_indices]

    extracted_nodes_context = [
        {
            'id': i,
            'name': node.name,
            'entity_type': sorted(node.labels),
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

    existing_nodes_context = [
        {
            **prompt_attributes_for_node(candidate, entity_types, prompt_attributes),
            'candidate_id': i,
            'name': candidate.name,
            'entity_types': sorted(candidate.labels),
            'summary': candidate.summary[:120] if candidate.summary else '',
        }
        for i, candidate in enumerate(indexes.existing_nodes)
    ]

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

    dedupe_nodes_max_tokens = min(clients.llm_client.max_tokens or 16384, 16384)
    llm_response = await generate_prompt_response(
        clients,
        'dedupe_nodes.nodes',
        context,
        response_model=NodeResolutions,
        max_tokens=dedupe_nodes_max_tokens,
    )

    return NodeResolutions(**llm_response).entity_resolutions


async def _apply_dedupe_resolutions(
    node_resolutions: list[NodeDuplicate],
    extracted_nodes: list[EntityNode],
    indexes: DedupCandidateIndexes,
    state: DedupResolutionState,
    episode: EpisodicNode | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_types: dict[str, type[BaseModel]] | None,
    identity_gate_hook: IdentityGateHook | None = None,
    identity_gate_edges: list[EntityEdge] | None = None,
    filter_scope: _FilterScope | None = None,
) -> None:
    """Commit the model's answers into `state`, with the hooks in between.

    The guardrails below defensively ignore malformed or duplicate LLM responses so the
    ingestion workflow remains deterministic even when the model misbehaves.
    """
    # candidate_id -> node mapping for resolving duplicates by ID
    candidates_by_id: dict[int, EntityNode] = {
        i: node for i, node in enumerate(indexes.existing_nodes)
    }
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
            allowed = await _candidate_allowed_for_node(
                filter_scope, original_index, extracted_node, candidate_node
            )
            if allowed and identity_gate_hook is not None:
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
                            edges=identity_gate_edges if identity_gate_edges is not None else [],
                        )
                    )
                )
                allowed = decision is IdentityGateDecision.ALLOW
            if allowed:
                # Promotion mutates the candidate, so it runs only after the gate said ALLOW.
                resolved_node = promote_resolved_node(extracted_node, candidate_node, entity_types)
            else:
                resolved_node = extracted_node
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


async def _candidate_allowed_for_node(
    filter_scope: _FilterScope | None,
    index: int,
    extracted_node: EntityNode,
    candidate: EntityNode,
) -> bool:
    """Whether the model's pick may resolve `extracted_node` under the candidate filter.

    Without a filter this is always True. A pick outside the node's own filtered pool was
    listed only for another node: a pair the filter refused stays refused without a new
    call, and a pair it never saw is judged once and remembered.
    """
    if filter_scope is None or candidate.uuid in filter_scope.pool.get(index, set()):
        return True
    if candidate.uuid in filter_scope.excluded.get(index, set()):
        logger.info(
            'Dedupe picked candidate %s that the filter excluded for node %s; no duplicate.',
            candidate.uuid,
            extracted_node.uuid,
        )
        return False
    decision = evaluate_candidate_filter_decision(
        await filter_scope.hook.filter_candidate(
            CandidateFilterContext(extracted_node=extracted_node, candidate_node=candidate)
        )
    )
    if decision is CandidateFilterDecision.INCLUDE:
        filter_scope.pool.setdefault(index, set()).add(candidate.uuid)
        return True
    filter_scope.excluded.setdefault(index, set()).add(candidate.uuid)
    logger.info(
        'Dedupe picked candidate %s that the filter excluded for node %s; no duplicate.',
        candidate.uuid,
        extracted_node.uuid,
    )
    return False


async def _resolve_with_llm(
    extracted_nodes: list[EntityNode],
    indexes: DedupCandidateIndexes,
    state: DedupResolutionState,
    episode: EpisodicNode | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_types: dict[str, type[BaseModel]] | None,
    identity_gate_hook: IdentityGateHook | None = None,
    identity_gate_edges: list[EntityEdge] | None = None,
    *,
    clients: GraphitiClients,
    filter_scope: _FilterScope | None = None,
    prompt_attributes: PromptAttributes = 'all',
) -> None:
    """Escalate unresolved nodes to the dedupe prompt so the LLM can select or reject duplicates.

    One request, no bisection (see `_resolve_unresolved_indices`). With `identity_gate_hook`,
    each valid proposed merge is gated before the candidate is promoted.
    """
    if not state.unresolved_indices:
        return
    node_resolutions = await _request_dedupe_resolutions(
        extracted_nodes,
        indexes,
        state,
        episode,
        previous_episodes,
        entity_types,
        clients=clients,
        **_policy_kwargs(prompt_attributes),
    )
    await _apply_dedupe_resolutions(
        node_resolutions,
        extracted_nodes,
        indexes,
        state,
        episode,
        previous_episodes,
        entity_types,
        identity_gate_hook,
        identity_gate_edges,
        filter_scope,
    )


async def _resolve_unresolved_indices(
    extracted_nodes: list[EntityNode],
    candidate_nodes_by_extracted: list[list[EntityNode]],
    state: DedupResolutionState,
    episode: EpisodicNode | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_types: dict[str, type[BaseModel]] | None,
    identity_gate_hook: IdentityGateHook | None,
    identity_gate_edges: list[EntityEdge] | None,
    *,
    clients: GraphitiClients,
    filter_scope: _FilterScope | None = None,
    prompt_attributes: PromptAttributes = 'all',
) -> None:
    """Resolve the current unresolved indices with the dedupe model, bisecting a too-large request.

    On `GraphitiRequestTooLargeError` the unresolved indices are split at the midpoint and each
    half is resolved on its own, with a candidate list built from that half's pools only. A
    single node that is still too large propagates the error. The `try` covers the model
    request alone: it changes no state, so the retry cannot run a hook twice. An error raised
    by a hook or by result handling is outside it and propagates unchanged. Search, filtering
    and similarity are not repeated.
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
    indexes = build_candidate_indexes(llm_candidate_nodes)
    try:
        node_resolutions = await _request_dedupe_resolutions(
            extracted_nodes,
            indexes,
            state,
            episode,
            previous_episodes,
            entity_types,
            clients=clients,
            **_policy_kwargs(prompt_attributes),
        )
    except GraphitiRequestTooLargeError:
        if len(state.unresolved_indices) == 1:
            raise
        midpoint = len(state.unresolved_indices) // 2
        for subset in (state.unresolved_indices[:midpoint], state.unresolved_indices[midpoint:]):
            # Shares the result containers with `state`, so every half commits into it.
            sub_state = DedupResolutionState(
                resolved_nodes=state.resolved_nodes,
                uuid_map=state.uuid_map,
                unresolved_indices=list(subset),
                duplicate_pairs=state.duplicate_pairs,
            )
            await _resolve_unresolved_indices(
                extracted_nodes,
                candidate_nodes_by_extracted,
                sub_state,
                episode,
                previous_episodes,
                entity_types,
                identity_gate_hook,
                identity_gate_edges,
                clients=clients,
                filter_scope=filter_scope,
                **_policy_kwargs(prompt_attributes),
            )
        return

    await _apply_dedupe_resolutions(
        node_resolutions,
        extracted_nodes,
        indexes,
        state,
        episode,
        previous_episodes,
        entity_types,
        identity_gate_hook,
        identity_gate_edges,
        filter_scope,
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
    """Run the pre-resolution hook once per extracted node, before any search.

    Returns extracted-node index -> caller-supplied node for the nodes that did not defer.
    A bad return shape raises `TypeError`; a hook exception propagates unchanged.
    """
    pre_resolved: dict[int, EntityNode] = {}
    for idx, node in enumerate(extracted_nodes):
        result = await node_pre_resolution_hook.pre_resolve_node(
            NodePreResolutionContext(
                extracted_node=node,
                clients=clients,
                episode=episode,
                previous_episodes=previous_episodes if previous_episodes is not None else [],
                entity_types=entity_types,
                edges=edges if edges is not None else [],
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
    identity_properties: dict[str, list[str]] | None = None,
    trace: 'ResolutionTrace | None' = None,
    *,
    identity_gate_hook: IdentityGateHook | None = None,
    identity_gate_edges: list[EntityEdge] | None = None,
    candidate_filter_hook: CandidateFilterHook | None = None,
    node_pre_resolution_hook: NodePreResolutionHook | None = None,
    node_pre_resolution_edges: list[EntityEdge] | None = None,
    prompt_attributes: PromptAttributes = 'all',
) -> tuple[list[EntityNode], dict[str, str], list[tuple[EntityNode, EntityNode]]]:
    """Resolve nodes with semantic retrieval first, then deterministic and LLM dedup.

    Hooks (all optional; unset means upstream behaviour; see their modules):
    - `node_pre_resolution_hook` runs once per node before any search. A RESOLVE node is left
      out of every candidate lookup (identity properties, exact name, semantic), the filter,
      the similarity rule and the dedupe model. Its edge evidence is
      `node_pre_resolution_edges`, never `identity_gate_edges`.
    - `candidate_filter_hook` runs once per unique candidate per node, before the similarity
      rule and the dedupe prompt. An excluded candidate can never be chosen for that node,
      also not when the model picks it from the merged candidate list of another node.
    - `identity_gate_hook` gates each valid merge the dedupe model proposes; `identity_gate_edges`
      is its edge evidence.
    A dedupe request that is too large is split in halves (see `_resolve_unresolved_indices`).

    When `trace` is given, it records the candidates that each extracted node saw and
    one `PatchNode` operation for each extracted node that resolved to a candidate. It also
    records the exact-name lookup (`record_name_lookup`).

    `prompt_attributes='declared'` shows the dedupe prompt only the attributes that the entity
    type of each candidate declares (see `prompt_attributes_for_node`).
    """
    pre_resolved: dict[int, EntityNode] = {}
    if node_pre_resolution_hook is not None:
        pre_resolved = await _pre_resolve_nodes(
            node_pre_resolution_hook,
            clients,
            extracted_nodes,
            episode,
            previous_episodes,
            entity_types,
            node_pre_resolution_edges,
        )

    # Passed only when set, so a call without a trace is the call of upstream.
    collect_trace_kwargs: dict[str, Any] = {} if trace is None else {'trace': trace}
    # Pre-resolved nodes are not searched; pools are realigned with empty ones for them.
    ordinary_nodes = [node for idx, node in enumerate(extracted_nodes) if idx not in pre_resolved]
    searched_pools = (
        await collect_candidate_nodes(
            clients,
            ordinary_nodes,
            existing_nodes_override=existing_nodes_override,
            identity_properties=identity_properties,
            entity_types=entity_types,
            **collect_trace_kwargs,
        )
        if ordinary_nodes
        else []
    )
    searched_iter = iter(searched_pools)
    candidate_nodes_by_extracted: list[list[EntityNode]] = [
        [] if idx in pre_resolved else next(searched_iter) for idx in range(len(extracted_nodes))
    ]
    excluded_candidates: dict[int, set[str]] = {}
    if candidate_filter_hook is not None:
        unfiltered = candidate_nodes_by_extracted
        candidate_nodes_by_extracted = [
            await _apply_candidate_filter(candidate_filter_hook, node, candidates)
            for node, candidates in zip(extracted_nodes, unfiltered, strict=True)
        ]
        for idx, (before, after) in enumerate(
            zip(unfiltered, candidate_nodes_by_extracted, strict=True)
        ):
            kept = {candidate.uuid for candidate in after}
            dropped = {candidate.uuid for candidate in before} - kept
            if dropped:
                excluded_candidates[idx] = dropped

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
        candidate_filter_hook=candidate_filter_hook,
        excluded_candidates=excluded_candidates,
        **_policy_kwargs(prompt_attributes),
    )


async def resolve_nodes_with_candidates(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    candidate_nodes_by_extracted: list[list[EntityNode]],
    episode: EpisodicNode | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_types: dict[str, type[BaseModel]] | None = None,
    identity_properties: dict[str, list[str]] | None = None,
    *,
    trace: 'ResolutionTrace | None' = None,
    identity_gate_hook: IdentityGateHook | None = None,
    identity_gate_edges: list[EntityEdge] | None = None,
    pre_resolved: dict[int, EntityNode] | None = None,
    candidate_filter_hook: CandidateFilterHook | None = None,
    excluded_candidates: dict[int, set[str]] | None = None,
    prompt_attributes: PromptAttributes = 'all',
) -> tuple[list[EntityNode], dict[str, str], list[tuple[EntityNode, EntityNode]]]:
    """Resolve nodes against given candidates: identity rule, similarity rule, then LLM.

    `candidate_nodes_by_extracted` has one candidate list for each extracted node.

    `pre_resolved` (extracted-node index -> node, from the pre-resolution hook) is committed
    first; the pools of those indices must be empty. `identity_gate_hook` gates each model
    proposed merge. `candidate_filter_hook` is only used to judge a candidate that the model
    picks for a node whose own pool lacks it; the pools must already be filtered, and
    `excluded_candidates` (index -> uuids the filter refused) spares the repeat call.
    """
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

        indexes = build_candidate_indexes(candidates)
        local_state = DedupResolutionState(
            resolved_nodes=[None], uuid_map={}, unresolved_indices=[]
        )
        _resolve_with_identity_properties(
            [node], indexes, local_state, identity_properties, entity_types
        )
        if local_state.resolved_nodes[0] is not None:
            _commit_resolution(
                state,
                local_state.resolved_nodes[0],
                local_state.uuid_map,
                local_state.duplicate_pairs,
                idx,
            )
            continue

        _resolve_with_similarity([node], indexes, local_state, entity_types)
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
        llm_candidate_nodes = _merge_candidate_nodes(
            [
                candidate
                for idx in state.unresolved_indices
                for candidate in candidate_nodes_by_extracted[idx]
            ]
        )
        if trace is not None:
            # The dedupe prompt shows the merged candidates to each unresolved node.
            for idx in state.unresolved_indices:
                trace.record_node_candidates(extracted_nodes[idx].uuid, llm_candidate_nodes)
            trace.node_llm_calls += 1
        filter_scope = (
            _FilterScope(
                hook=candidate_filter_hook,
                pool={
                    idx: {candidate.uuid for candidate in candidates}
                    for idx, candidates in enumerate(candidate_nodes_by_extracted)
                },
                excluded={idx: set(uuids) for idx, uuids in (excluded_candidates or {}).items()},
            )
            if candidate_filter_hook is not None
            else None
        )
        await _resolve_unresolved_indices(
            extracted_nodes,
            candidate_nodes_by_extracted,
            state,
            episode,
            previous_episodes,
            entity_types,
            identity_gate_hook,
            identity_gate_edges,
            clients=clients,
            filter_scope=filter_scope,
            **_policy_kwargs(prompt_attributes),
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
    type_name = most_specific_entity_type_name(node.labels, entity_types)
    if type_name is None:
        return None

    entity_type = entity_types[type_name]
    parent_types: list[str] = []
    visited = {type_name}
    current = type_name
    while current in entity_types:
        parent = parent_entity_type(entity_types[current])
        if not parent or parent not in entity_types or parent in visited:
            break
        visited.add(parent)
        parent_types.append(parent)
        current = parent

    base_types: list[type[BaseModel]] = [entity_type]
    for parent_type in parent_types:
        parent_model = entity_types[parent_type]
        if parent_model not in entity_type.__mro__ and parent_model not in base_types:
            base_types.append(parent_model)

    if len(base_types) == 1:
        return entity_type
    merged_config: dict[str, Any] = {}
    for parent_type in reversed(parent_types):
        merged_config.update(entity_types[parent_type].model_config)
    merged_config.update(entity_type.model_config)
    return new_class(
        f'{type_name}WithAncestors',
        tuple(base_types),
        exec_body=lambda namespace: namespace.update(
            {'model_config': merged_config, '__module__': entity_type.__module__}
        ),
    )


async def extract_attributes_only_from_nodes(
    clients: GraphitiClients,
    nodes: list[EntityNode],
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_types: dict[str, type[BaseModel]] | None = None,
    validate_shape: bool = True,
    prompt_attributes: PromptAttributes = 'all',
) -> list[EntityNode]:
    """Extract node attributes and optionally defer entity-type validation until resolution."""
    if not nodes or not entity_types:
        return nodes

    extraction_inputs: list[tuple[EntityNode, type[BaseModel]]] = []
    for node in nodes:
        entity_type = _entity_type_for_node(node, entity_types)
        if entity_type is None or len(entity_type.model_fields) == 0:
            # No typed schema, no model call. Keep the stored attributes as a shallow copy, so
            # the node never aliases a mapping its caller still holds.
            node.attributes = dict(node.attributes or {})
            continue
        extraction_inputs.append((node, entity_type))

    if not extraction_inputs:
        return nodes

    attribute_results = await semaphore_gather(
        *[
            _extract_entity_attributes(
                node,
                episode,
                previous_episodes,
                entity_type,
                clients=clients,
                validate_shape=validate_shape,
                entity_types=entity_types,
                **_policy_kwargs(prompt_attributes),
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
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_types: dict[str, type[BaseModel]] | None = None,
    edges: list[EntityEdge] | None = None,
    prompt_attributes: PromptAttributes = 'all',
) -> list[EntityNode]:
    """Extract attributes, summaries, and embeddings for resolved nodes.

    This path validates attributes against each entity type. The pre-resolution identity pass
    uses `extract_attributes_only_from_nodes` with `validate_shape=False`.
    """
    embedder = clients.embedder

    # Pre-build edges lookup for O(E + N) instead of O(N * E)
    edges_by_node = _build_edges_by_node(edges)

    await extract_attributes_only_from_nodes(
        clients,
        nodes,
        episode,
        previous_episodes,
        entity_types,
        **_policy_kwargs(prompt_attributes),
    )

    # Extract summaries in batch
    await _extract_entity_summaries_batch(
        clients,
        nodes,
        episode,
        previous_episodes,
        edges_by_node,
        skip_fact_appending=False,
        entity_types=entity_types,
        include_type_descriptions=False,
        max_coroutines=getattr(clients, 'max_coroutines', None),
        **_policy_kwargs(prompt_attributes),
    )

    await create_entity_node_embeddings(embedder, nodes)

    return nodes


async def _extract_entity_attributes(
    node: EntityNode,
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_type: type[BaseModel] | None,
    *,
    clients: GraphitiClients,
    validate_shape: bool = True,
    entity_types: dict[str, type[BaseModel]] | None = None,
    prompt_attributes: PromptAttributes = 'all',
) -> dict[str, Any]:
    if entity_type is None or len(entity_type.model_fields) == 0:
        # No applicable type means nothing to extract, not "extracted nothing": return the
        # node's prior attributes so the caller's assignment leaves them untouched. Returning
        # {} here would clear attributes a previous typed pass stored on a deduplicated node.
        return dict(node.attributes or {})

    # `prior_attributes` stays complete: it is the base of the merge below. Only the prompt
    # is filtered, so an undeclared stored attribute survives the call.
    prior_attributes = decode_nested_attribute_values(node.attributes or {}, entity_type)
    shown_attributes = prior_attributes
    if prompt_attributes == 'declared':
        shown_attributes = {
            key: value for key, value in prior_attributes.items() if key in entity_type.model_fields
        }
    attributes_context = _build_episode_context(
        # should not include summary
        node_data={
            'name': node.name,
            'entity_types': sorted(_entity_type_labels_for_node(node, entity_types)),
            'attributes': attributes_for_prompt(shown_attributes),
        },
        episode=episode,
        previous_episodes=previous_episodes,
    )

    llm_response = await generate_prompt_response(
        clients,
        'extract_nodes.extract_attributes',
        attributes_context,
        response_model=entity_type,
        model_size=ModelSize.small,
        attribute_extraction=True,
    )
    # Overlay merge: cap-dropped or LLM-omitted fields keep prior values.
    # See attribute_utils for the merge_mode contract; the edge path uses 'replace'.
    merged, _ = apply_capped_attributes(
        llm_response,
        entity_type,
        prior_attributes,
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
    clients: GraphitiClients,
    nodes: list[EntityNode],
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
    edges_by_node: dict[str, list[EntityEdge]],
    *,
    skip_fact_appending: bool = False,
    entity_types: dict[str, type[BaseModel]] | None = None,
    include_type_descriptions: bool = True,
    max_coroutines: int | None = None,
    prompt_attributes: PromptAttributes = 'all',
) -> None:
    """Extract summaries for multiple entities in batched LLM calls.

    When skip_fact_appending is False (default), nodes with short summaries get edge
    facts appended directly without an LLM call.  Nodes needing summarization are
    partitioned into flights of MAX_NODES and processed with separate LLM calls.

    When skip_fact_appending is True, every node uses the
    extract_entity_summaries_from_episodes prompt.
    """
    # Determine which nodes need LLM summarization vs direct edge fact appending
    nodes_needing_llm: list[EntityNode] = []

    for node in nodes:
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
                flight,
                episode,
                previous_episodes,
                use_episode_prompt=skip_fact_appending,
                entity_types=entity_types,
                include_type_descriptions=include_type_descriptions,
                clients=clients,
                **_policy_kwargs(prompt_attributes),
            )
            for flight in node_flights
        ],
        max_coroutines=max_coroutines,
    )


async def _process_summary_flight(
    nodes: list[EntityNode],
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
    *,
    use_episode_prompt: bool = False,
    entity_types: dict[str, type[BaseModel]] | None = None,
    include_type_descriptions: bool = True,
    clients: GraphitiClients,
    prompt_attributes: PromptAttributes = 'all',
) -> None:
    """Process a single flight of nodes for batch summarization."""
    # Build entity type descriptions from docstrings, stripping GOOD/BAD
    # few-shot examples that are intended for extraction prompts only.
    entity_type_descriptions: dict[str, str] = {}
    node_type_labels = {
        node.uuid: _entity_type_labels_for_node(node, entity_types) for node in nodes
    }
    if include_type_descriptions and entity_types is not None:
        has_subtype_nodes = any(
            entity_type_depth(label, entity_types) > 0
            for labels in node_type_labels.values()
            for label in labels
        )
        type_names = (
            dict.fromkeys(labels[-1] for labels in node_type_labels.values() if labels)
            if has_subtype_nodes
            else entity_types
        )
        for type_name in type_names:
            type_model = entity_types.get(type_name)
            if type_model is not None and type_model.__doc__:
                entity_type_descriptions[type_name] = _truncate_type_description(type_model.__doc__)

    # Build context for batch summarization
    entities_context = [
        {
            'name': node.name,
            'summary': node.summary,
            'entity_types': sorted(node_type_labels[node.uuid]),
            'attributes': prompt_attributes_for_node(node, entity_types, prompt_attributes),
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

    if use_episode_prompt:
        prompt_name = 'extract_nodes.extract_entity_summaries_from_episodes'
    else:
        prompt_name = 'extract_nodes.extract_summaries_batch'

    llm_response = await generate_prompt_response(
        clients,
        prompt_name,
        batch_context,
        response_model=SummarizedEntities,
        model_size=ModelSize.small,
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
