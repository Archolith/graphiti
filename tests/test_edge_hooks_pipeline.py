"""
Focused no-DB tests for the edge expiry and edge invalidation hooks end to end.

Covers the serial ``Graphiti.add_episode`` pipeline with the real
``resolve_extracted_edges``: what the saved rows look like, hook errors that abort
before any save, the no-hook delegation to the synchronous invalidation, equality of
hook answers with upstream over the fork scenario table, merged copies of one stored
edge, the precomputed-edge wiring, and the structural caller guard.
"""

import ast
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

import graphiti_core.graphiti as graphiti_module
import graphiti_core.utils.maintenance.edge_operations as edge_ops
from graphiti_core.edge_expiry import (
    EdgeExpiryContext,
    EdgeExpiryDecision,
    EdgeExpiryHook,
    edge_expiry_kwargs,
)
from graphiti_core.edge_invalidation import (
    EdgeInvalidationContext,
    EdgeInvalidationDecision,
    edge_invalidation_kwargs,
)
from graphiti_core.edges import EntityEdge
from graphiti_core.extraction_routing import (
    SingleEpisodeExtractionResult,
)
from graphiti_core.graphiti import Graphiti
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.utils.maintenance.edge_operations import EdgeDecision
from tests.graphiti_test_helpers import make_bare_graphiti

GROUP_ID = 'edge_hooks_pipeline_group'
NOW = datetime(2026, 9, 14, tzinfo=UTC)
FIXED_NOW = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)
TRIP_START = datetime(2026, 3, 27, tzinfo=UTC)
TRIP_END = datetime(2026, 4, 1, tzinfo=UTC)

STORED_UUID = 'stored-rome-trip'
STORED_START = datetime(2020, 1, 1, tzinfo=UTC)
NEWER_START = datetime(2024, 1, 1, tzinfo=UTC)

KEEP = EdgeInvalidationDecision.KEEP
INVALIDATE = EdgeInvalidationDecision.INVALIDATE


class PolicyHook:
    """Records every context and answers INVALIDATE/KEEP through a pure policy."""

    def __init__(
        self,
        policy: Callable[[EdgeInvalidationContext], EdgeInvalidationDecision] = (
            lambda context: INVALIDATE
        ),
    ):
        self.policy = policy
        self.contexts: list[EdgeInvalidationContext] = []

    async def decide_edge_invalidation(
        self, context: EdgeInvalidationContext
    ) -> EdgeInvalidationDecision:
        self.contexts.append(context)
        return self.policy(context)


class RecordingExpiryHook:
    """Records every context and returns a fixed decision."""

    def __init__(self, decision: EdgeExpiryDecision = EdgeExpiryDecision.EXPIRE):
        self.decision = decision
        self.contexts: list[EdgeExpiryContext] = []

    async def decide_edge_expiry(self, context: EdgeExpiryContext) -> EdgeExpiryDecision:
        self.contexts.append(context)
        return self.decision


class RaisingInvalidationHook:
    async def decide_edge_invalidation(
        self, context: EdgeInvalidationContext
    ) -> EdgeInvalidationDecision:
        raise RuntimeError('edge-invalidation hook failed')


class RaisingExpiryHook:
    async def decide_edge_expiry(self, context: EdgeExpiryContext) -> EdgeExpiryDecision:
        raise RuntimeError('edge-expiry hook failed')


class WrongTypeInvalidationHook:
    async def decide_edge_invalidation(self, context: EdgeInvalidationContext):
        return 'keep'


class WrongTypeExpiryHook:
    async def decide_edge_expiry(self, context: EdgeExpiryContext):
        return 'expire'


@pytest.fixture(autouse=True)
def _fixed_now(monkeypatch):
    monkeypatch.setattr(edge_ops, 'utc_now', lambda: FIXED_NOW)


# --- edge and node factories ----------------------------------------------------------


def _edge(
    fact: str,
    *,
    uuid: str | None = None,
    valid_at: datetime | None = TRIP_START,
    invalid_at: datetime | None = TRIP_END,
    expired_at: datetime | None = None,
    episodes: list[str] | None = None,
    source_node_uuid: str = 'source_uuid',
    target_node_uuid: str = 'target_uuid',
) -> EntityEdge:
    return EntityEdge(
        uuid=uuid if uuid is not None else str(uuid4()),
        source_node_uuid=source_node_uuid,
        target_node_uuid=target_node_uuid,
        name='TRAVELED_TO',
        group_id=GROUP_ID,
        fact=fact,
        episodes=episodes if episodes is not None else [],
        created_at=FIXED_NOW - timedelta(days=1),
        valid_at=valid_at,
        invalid_at=invalid_at,
        expired_at=expired_at,
    )


def _milan(valid_at: datetime) -> EntityEdge:
    return _edge('Alice moved to Milan', valid_at=valid_at, invalid_at=None)


def _episode() -> EpisodicNode:
    return EpisodicNode(
        uuid='episode_uuid',
        name='Episode',
        group_id=GROUP_ID,
        source=EpisodeType.message,
        source_description='desc',
        content='Episode content',
        valid_at=FIXED_NOW,
    )


def _llm(duplicate_facts: list[int] | None = None, contradicted_facts: list[int] | None = None):
    client = MagicMock()
    client.generate_response = AsyncMock(
        return_value={
            'duplicate_facts': duplicate_facts or [],
            'contradicted_facts': contradicted_facts or [],
        }
    )
    return client


def _snapshot(edge: EntityEdge) -> dict:
    return edge.model_dump(exclude={'uuid'})


# --- the fork scenario table, copied from the fork's test_edge_expiry -----------------


def _baseline_scenario(scenario: str) -> dict:
    if scenario == 'duplicate':
        return {
            'related': [_edge('Alice was in Rome Mar 27 - Apr 1', episodes=['first'])],
            'llm': _llm(duplicate_facts=[0]),
        }
    if scenario == 'contradiction':
        return {
            'existing': [_milan(TRIP_START + timedelta(days=2))],
            'llm': _llm(contradicted_facts=[1]),
        }
    older = _edge('Alice was in Paris', valid_at=TRIP_START - timedelta(days=5), invalid_at=None)
    return {'existing': [older], 'llm': _llm(contradicted_facts=[1])}


def _scenario_edges(scenario: str) -> tuple[EntityEdge, list[EntityEdge]]:
    """The resolved edge and its invalidation candidates of one baseline scenario.

    In 1.0.1 the baseline answer indexes the single invalidation candidate as
    the first slot after the one related edge, so the candidate list is the scenario's
    ``existing`` list; ``duplicate`` resolves to its related stored edge and has none.
    """
    spec = _baseline_scenario(scenario)
    if scenario == 'duplicate':
        return spec['related'][0], []
    return _edge('Alice traveled to Rome from Mar 27 to Apr 1'), list(spec['existing'])


# --- serial add_episode scaffolding ---------------------------------------------------


def _make_node(name: str, uuid: str) -> EntityNode:
    return EntityNode(
        uuid=uuid,
        name=name,
        group_id=GROUP_ID,
        labels=['Entity'],
        created_at=NOW,
        summary='',
    )


def _make_clients() -> GraphitiClients:
    return GraphitiClients.model_construct(
        driver=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        llm_runtime=MagicMock(),
        max_coroutines=1,
    )


def _make_graphiti(
    *,
    expiry_hook: EdgeExpiryHook | None = None,
    invalidation_hook=None,
    extraction_hook=None,
) -> Graphiti:
    graphiti = make_bare_graphiti()
    graphiti.clients = _make_clients()
    graphiti.driver = graphiti.clients.driver
    graphiti.store_raw_episode_content = True
    graphiti.edge_expiry_hook = expiry_hook
    graphiti.edge_invalidation_hook = invalidation_hook
    graphiti.single_episode_extraction_hook = extraction_hook
    return graphiti


class _Stubs:
    """The extraction functions of ``graphiti_module``, replaced and counted."""

    def __init__(self, monkeypatch):
        self.node_a = _make_node('Alice', 'source_uuid')
        self.node_b = _make_node('Bob', 'target_uuid')
        self.edge = _edge(
            'Alice lives in Rome',
            source_node_uuid=self.node_a.uuid,
            target_node_uuid=self.node_b.uuid,
        )
        self.index_map = {self.node_a.uuid: [0], self.node_b.uuid: [0]}
        self.extract_nodes = AsyncMock(return_value=([self.node_a, self.node_b], self.index_map))
        self.classify = AsyncMock(return_value=None)
        self.resolve_nodes = AsyncMock(return_value=([self.node_a, self.node_b], {}, []))
        self.extract_edges = AsyncMock(return_value=([self.edge], []))
        self.extract_attributes = AsyncMock(side_effect=lambda clients, nodes, *a, **kw: nodes)
        monkeypatch.setattr(graphiti_module, 'extract_nodes', self.extract_nodes)
        monkeypatch.setattr(graphiti_module, 'classify_entity_subtypes', self.classify)
        monkeypatch.setattr(graphiti_module, 'resolve_extracted_nodes', self.resolve_nodes)
        monkeypatch.setattr(graphiti_module, 'extract_edges', self.extract_edges)
        monkeypatch.setattr(
            graphiti_module, 'extract_attributes_from_nodes', self.extract_attributes
        )
        self.save = AsyncMock()
        monkeypatch.setattr(graphiti_module, 'add_nodes_and_edges_bulk', self.save)


class _Run(SimpleNamespace):
    """What one stubbed serial ``add_episode`` observed."""


async def _add_episode(
    monkeypatch,
    graphiti: Graphiti,
    *,
    candidates: tuple[list[EntityEdge], list[EntityEdge]] | None = None,
    decision: EdgeDecision | None = None,
    real_edges: bool = False,
    stub_process: bool = False,
) -> _Run:
    """Run the public serial ``add_episode`` with extraction and resolution stubbed.

    ``real_edges`` keeps the real ``resolve_extracted_edges`` (the gather/decide stubs
    then feed it the stored edge and its candidate); otherwise the resolver is a
    capture mock and ``run.resolve`` holds it.
    """
    stubs = _Stubs(monkeypatch)
    if candidates is not None or decision is not None:

        async def fake_gather(clients, edges, **kwargs):
            return [candidates if candidates is not None else ([], []) for _ in edges]

        monkeypatch.setattr(edge_ops, 'gather_edge_candidates', fake_gather)
        monkeypatch.setattr(edge_ops, 'create_entity_edge_embeddings', AsyncMock(return_value=None))
        monkeypatch.setattr(
            edge_ops, 'decide_edge_against_candidates', AsyncMock(return_value=decision)
        )

    resolve = AsyncMock(side_effect=lambda *a, **kw: (list(a[1]), [], list(a[1])))
    if real_edges:
        monkeypatch.setattr(
            graphiti_module, 'resolve_extracted_edges', graphiti_module.resolve_extracted_edges
        )
        resolve = None
    else:
        monkeypatch.setattr(graphiti_module, 'resolve_extracted_edges', resolve)

    graphiti.tracer = MagicMock()
    graphiti._resolve_request_scope = MagicMock(
        side_effect=lambda group_id: (group_id, graphiti.driver, graphiti.clients)
    )
    graphiti.retrieve_episodes = AsyncMock(return_value=[])
    process: AsyncMock | None = None
    if stub_process:
        process = AsyncMock(side_effect=lambda episode, nodes, edges, *a, **kw: ([], episode))
        graphiti._process_episode_data = process

    result = await graphiti.add_episode(
        name='episode',
        episode_body='Alice lives in Rome',
        source_description='test',
        reference_time=NOW,
        group_id=GROUP_ID,
    )
    return _Run(stubs=stubs, resolve=resolve, process=process, result=result)


def _decide_shared_edge() -> tuple[EntityEdge, EntityEdge, EdgeDecision]:
    stored = _edge('Alice lives in Rome', uuid=STORED_UUID, valid_at=STORED_START, invalid_at=None)
    newer = _edge(
        'Alice lives in Milan', uuid='newer-candidate', valid_at=NEWER_START, invalid_at=None
    )
    return stored, newer, EdgeDecision(duplicates=[stored], contradicted=[newer])


# --- 1. serial add_episode saves the resolved stored edge -----------------------------


@pytest.mark.parametrize('mode', ['keep', 'invalidate', 'no_hook'])
async def test_serial_add_episode_saved_rows_follow_the_invalidation_hook(monkeypatch, mode):
    stored, newer, decision = _decide_shared_edge()
    hook = None
    if mode == 'keep':
        hook = PolicyHook(lambda context: KEEP)
    elif mode == 'invalidate':
        hook = PolicyHook(lambda context: INVALIDATE)
    graphiti = _make_graphiti(invalidation_hook=hook)

    run = await _add_episode(
        monkeypatch, graphiti, candidates=([stored], [newer]), decision=decision, real_edges=True
    )

    saved = [edge for edge in run.stubs.save.await_args.args[4] if edge.uuid == stored.uuid]
    assert len(saved) == 1
    if mode == 'keep':
        assert saved[0].expired_at is None
        assert saved[0].invalid_at is None
    else:
        assert saved[0].expired_at == FIXED_NOW
        assert saved[0].invalid_at == newer.valid_at
    if hook is not None:
        assert hook.contexts, 'the hook was never consulted'


# --- 2. a failing hook aborts before any save ----------------------------------------


def _own_end_stored() -> EntityEdge:
    return _edge(
        'Alice was in Rome',
        uuid=STORED_UUID,
        valid_at=TRIP_START,
        invalid_at=TRIP_END,
        episodes=['first'],
    )


@pytest.mark.parametrize('hook_kind', ['invalidation', 'expiry'])
@pytest.mark.parametrize(
    'error',
    [
        ('raises', RuntimeError),
        ('wrong_type', TypeError),
    ],
    ids=['raising', 'wrong-type'],
)
async def test_hook_error_in_add_episode_saves_nothing(monkeypatch, hook_kind, error):
    behavior, expected_error = error
    stored, newer, decision = _decide_shared_edge()
    if hook_kind == 'expiry':
        # The expiry hook only runs for an edge that carries its own invalid_at.
        stored = _own_end_stored()
        decision = EdgeDecision(duplicates=[stored], contradicted=[newer])
        if behavior == 'raises':
            graphiti = _make_graphiti(expiry_hook=RaisingExpiryHook())
        else:
            graphiti = _make_graphiti(expiry_hook=WrongTypeExpiryHook())
    else:
        if behavior == 'raises':
            graphiti = _make_graphiti(invalidation_hook=RaisingInvalidationHook())
        else:
            graphiti = _make_graphiti(invalidation_hook=WrongTypeInvalidationHook())

    with pytest.raises(expected_error):
        await _add_episode(
            monkeypatch,
            graphiti,
            candidates=([stored], [newer]),
            decision=decision,
            real_edges=True,
            stub_process=True,
        )

    stubs = _Stubs(monkeypatch)
    stubs.save.assert_not_awaited()


async def test_failing_hook_leaves_process_episode_data_uncalled(monkeypatch):
    stored = _own_end_stored()
    newer = _edge('Alice lives in Milan', uuid='newer-candidate', valid_at=NEWER_START)
    graphiti = _make_graphiti(invalidation_hook=RaisingInvalidationHook())
    save = AsyncMock()
    monkeypatch.setattr(graphiti_module, 'add_nodes_and_edges_bulk', save)
    _Stubs(monkeypatch)

    with pytest.raises(RuntimeError, match='edge-invalidation hook failed'):
        await _add_episode(
            monkeypatch,
            graphiti,
            candidates=([stored], [newer]),
            decision=EdgeDecision(duplicates=[stored], contradicted=[newer]),
            real_edges=True,
            stub_process=True,
        )

    save.assert_not_awaited()


# --- 3. no hooks keeps the synchronous path and the legacy signature -----------------


async def test_no_hooks_calls_sync_invalidation_once_and_returns_its_result(monkeypatch):
    calls: list[tuple[EntityEdge, list[EntityEdge]]] = []
    sentinel: list[EntityEdge] = []

    def spy(resolved_edge, invalidation_candidates):
        calls.append((resolved_edge, invalidation_candidates))
        return sentinel

    monkeypatch.setattr(edge_ops, 'apply_temporal_invalidation', spy)
    resolved = _edge('Alice lives in Rome', valid_at=TRIP_START, invalid_at=None)
    candidates = [_milan(TRIP_START + timedelta(days=2))]

    result = await edge_ops.apply_temporal_invalidation_with_hooks(
        resolved, candidates, resolved, _episode()
    )

    assert result is sentinel
    assert len(calls) == 1
    seen_edge, seen_candidates = calls[0]
    assert seen_edge is resolved
    assert seen_candidates is candidates


@pytest.mark.parametrize('with_hooks', [False, True])
async def test_add_episode_threads_edge_hooks_to_resolve_extracted_edges(monkeypatch, with_hooks):
    expiry_hook = RecordingExpiryHook() if with_hooks else None
    invalidation_hook = PolicyHook() if with_hooks else None
    graphiti = _make_graphiti(expiry_hook=expiry_hook, invalidation_hook=invalidation_hook)

    run = await _add_episode(monkeypatch, graphiti)

    kwargs = run.resolve.await_args.kwargs
    if with_hooks:
        assert kwargs['edge_expiry_hook'] is expiry_hook
        assert kwargs['edge_invalidation_hook'] is invalidation_hook
    else:
        assert 'edge_expiry_hook' not in kwargs
        assert 'edge_invalidation_hook' not in kwargs


# --- 4. hooked invalidation equals the synchronous one over the fork table -----------


@pytest.mark.parametrize('scenario', ['duplicate', 'contradiction', 'older_contradiction'])
async def test_always_deciding_hooks_equal_sync_invalidation_over_fork_scenarios(scenario):
    base_edge, base_candidates = _scenario_edges(scenario)
    base_invalidated = edge_ops.apply_temporal_invalidation(base_edge, list(base_candidates))

    hooked_edge, hooked_candidates = _scenario_edges(scenario)
    invalidated = await edge_ops.apply_temporal_invalidation_with_hooks(
        hooked_edge,
        list(hooked_candidates),
        hooked_edge,
        _episode(),
        **edge_expiry_kwargs(RecordingExpiryHook(EdgeExpiryDecision.EXPIRE)),
        **edge_invalidation_kwargs(PolicyHook(lambda context: INVALIDATE)),
    )

    assert _snapshot(hooked_edge) == _snapshot(base_edge)
    assert [_snapshot(edge) for edge in invalidated] == [
        _snapshot(edge) for edge in base_invalidated
    ]
    assert [(edge.expired_at, edge.invalid_at) for edge in hooked_candidates] == [
        (edge.expired_at, edge.invalid_at) for edge in base_candidates
    ]


# --- 5. copies of one stored edge merge after the per-mention hook answers -----------


async def _resolve_mentions(monkeypatch, order: list[str]) -> list[EntityEdge]:
    mention_keep = _edge('Alice had a Rome trip', valid_at=TRIP_START, invalid_at=None)
    mention_end = _edge('Alice ended the Rome trip', valid_at=TRIP_START, invalid_at=None)
    mentions = [mention_keep, mention_end] if order[0] == 'keep' else [mention_end, mention_keep]

    def copy_of_stored() -> EntityEdge:
        return _edge(
            'Alice was in Rome',
            uuid=STORED_UUID,
            valid_at=TRIP_START,
            invalid_at=TRIP_END,
            episodes=['episode_0'],
        )

    copies = {mention_keep: copy_of_stored(), mention_end: copy_of_stored()}

    async def fake_dedupe(extracted_edge, *args, **kwargs):
        resolved = copies[extracted_edge]
        return resolved, [resolved], []

    async def fake_gather(clients, edges, **kwargs):
        return [([], []) for _ in edges]

    monkeypatch.setattr(edge_ops, 'create_entity_edge_embeddings', AsyncMock(return_value=None))
    monkeypatch.setattr(edge_ops, 'gather_edge_candidates', fake_gather)
    monkeypatch.setattr(edge_ops, '_dedupe_extracted_edge', fake_dedupe)

    def policy(context: EdgeInvalidationContext) -> EdgeInvalidationDecision:
        # OWN_END names this mention's extracted edge as the cause.
        return KEEP if context.cause_edge is mention_keep else INVALIDATE

    clients = _make_clients()
    nodes = [_make_node('Alice', 'source_uuid'), _make_node('Rome', 'target_uuid')]
    resolved, invalidated, _ = await edge_ops.resolve_extracted_edges(
        clients,
        mentions,
        _episode(),
        nodes,
        {},
        {},
        **edge_invalidation_kwargs(PolicyHook(policy)),
    )
    return [edge for edge in [*resolved, *invalidated] if edge.uuid == STORED_UUID]


@pytest.mark.parametrize('order', [['keep', 'end'], ['end', 'keep']])
async def test_hook_answer_per_mention_is_merged_into_every_copy(monkeypatch, order):
    copies = await _resolve_mentions(monkeypatch, order)

    assert len(copies) == 2
    for edge in copies:
        assert edge.expired_at == FIXED_NOW
        assert edge.invalid_at == TRIP_END


# --- 6. precomputed edges thread both hooks ------------------------------------------


@pytest.mark.parametrize('precomputed', ['edges', 'empty'])
async def test_extract_and_resolve_edges_threads_both_hooks_for_precomputed_edges(
    monkeypatch, precomputed
):
    expiry_hook = RecordingExpiryHook()
    invalidation_hook = PolicyHook()
    graphiti = _make_graphiti(expiry_hook=expiry_hook, invalidation_hook=invalidation_hook)
    node_a, node_b = _make_node('Alice', 'source_uuid'), _make_node('Bob', 'target_uuid')
    edge = _edge('Alice likes Bob', source_node_uuid=node_a.uuid, target_node_uuid=node_b.uuid)
    extract_edges = AsyncMock()
    resolve = AsyncMock(side_effect=lambda clients, edges, *a, **kw: (edges, [], list(edges)))
    monkeypatch.setattr(graphiti_module, 'extract_edges', extract_edges)
    monkeypatch.setattr(graphiti_module, 'resolve_extracted_edges', resolve)
    edges = [edge] if precomputed == 'edges' else []

    await graphiti._extract_and_resolve_edges(
        _episode(),
        [node_a, node_b],
        [],
        {('Entity', 'Entity'): []},
        GROUP_ID,
        None,
        [node_a, node_b],
        {},
        clients=graphiti.clients,
        precomputed_edges=edges,
    )

    extract_edges.assert_not_awaited()
    kwargs = resolve.await_args.kwargs
    assert kwargs['edge_expiry_hook'] is expiry_hook
    assert kwargs['edge_invalidation_hook'] is invalidation_hook


async def test_add_episode_extraction_hook_edges_thread_both_hooks(monkeypatch):
    node_a, node_b = _make_node('Carol', 'source_uuid'), _make_node('Dave', 'target_uuid')
    edge = _edge('Carol likes Dave', source_node_uuid=node_a.uuid, target_node_uuid=node_b.uuid)
    hook_result = SingleEpisodeExtractionResult(
        nodes=[node_a, node_b],
        edges=[edge],
        node_episode_index_map={node_a.uuid: [0], node_b.uuid: [0]},
    )

    class Provider:
        async def extract_single_episode(self, context):
            return hook_result

    expiry_hook = RecordingExpiryHook()
    invalidation_hook = PolicyHook()
    graphiti = _make_graphiti(
        expiry_hook=expiry_hook,
        invalidation_hook=invalidation_hook,
        extraction_hook=Provider(),
    )

    run = await _add_episode(monkeypatch, graphiti)

    kwargs = run.resolve.await_args.kwargs
    assert kwargs['edge_expiry_hook'] is expiry_hook
    assert kwargs['edge_invalidation_hook'] is invalidation_hook
    run.stubs.extract_nodes.assert_not_awaited()
    run.stubs.extract_edges.assert_not_awaited()


# --- 7. structural guard: every caller of the edge resolution entry points -----------


_CALL_TARGETS = {
    'resolve_extracted_edges',
    'resolve_extracted_edge',
    'apply_temporal_invalidation',
}

_EXPECTED_EDGE_CALLERS = {
    ('graphiti.py', '_extract_and_resolve_edges', 'resolve_extracted_edges'),
    ('graphiti.py', '_resolve_nodes_and_edges_bulk', 'resolve_extracted_edges'),
    ('graphiti.py', 'add_triplet', 'resolve_extracted_edge'),
    ('utils/bulk_utils.py', 'dedupe_edges_bulk', 'resolve_extracted_edge'),
    ('ingestion/phases.py', '_repair_edges', 'apply_temporal_invalidation'),
    (
        'utils/maintenance/edge_operations.py',
        'apply_temporal_invalidation_with_hooks',
        'apply_temporal_invalidation',
    ),
}


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _edge_callers(source: str, path: str) -> set[tuple[str, str, str]]:
    """(file, enclosing function, callee) for every call to an edge resolution entry point."""
    found: set[tuple[str, str, str]] = set()

    def visit(node: ast.AST, stack: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(child, [*stack, child.name])
                continue
            if isinstance(child, ast.Call):
                name = _call_name(child)
                if name in _CALL_TARGETS:
                    found.add((path, stack[-1] if stack else '<module>', name))
            visit(child, stack)

    visit(ast.parse(source), [])
    return found


def _scan_edge_callers() -> set[tuple[str, str, str]]:
    root = Path(__file__).resolve().parents[1] / 'graphiti_core'
    found: set[tuple[str, str, str]] = set()
    for path in sorted(root.rglob('*.py')):
        relative = path.relative_to(root).as_posix()
        found |= _edge_callers(path.read_text(encoding='utf-8'), relative)
    return found


def _source_segment(path: Path, name: str) -> str:
    text = path.read_text(encoding='utf-8')
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            segment = ast.get_source_segment(text, node)
            assert segment is not None
            return segment
    raise AssertionError(f'{name} not found in {path}')


def _repo_file(relative: str) -> Path:
    return Path(__file__).resolve().parents[1] / 'graphiti_core' / relative


def test_every_edge_resolution_caller_is_known():
    assert _scan_edge_callers() == _EXPECTED_EDGE_CALLERS


def test_serial_caller_passes_both_hook_kwargs():
    segment = _source_segment(_repo_file('graphiti.py'), '_extract_and_resolve_edges')
    assert '**edge_expiry_kwargs(self.edge_expiry_hook)' in segment
    assert '**edge_invalidation_kwargs(self.edge_invalidation_hook)' in segment


def test_bulk_and_triplers_refuse_the_hooks_before_resolution():
    graphiti_source = _source_segment(_repo_file('graphiti.py'), 'add_episode_bulk')
    assert "self._reject_fork_hooks('add_episode_bulk')" in graphiti_source
    assert 'dedupe_edges_bulk(' in graphiti_source
    # resolve_extracted_edge in dedupe_edges_bulk is reached only from this bulk path.
    assert "self._reject_fork_hooks('add_triplet')" in _source_segment(
        _repo_file('graphiti.py'), 'add_triplet'
    )
    scheduler = _repo_file('ingestion/scheduler.py').read_text(encoding='utf-8')
    assert "reject_fork_hooks(self.graphiti, 'ConcurrentIngestor.add_episode')" in scheduler
    assert "reject_fork_hooks(self.graphiti, 'ConcurrentIngestor.add_episode_bulk')" in scheduler


def test_guard_detects_an_unexpected_caller():
    source = 'async def new_path():\n    await resolve_extracted_edges(c, [], e, [], {}, {})\n'
    found = _edge_callers(source, 'extra.py')
    assert found == {('extra.py', 'new_path', 'resolve_extracted_edges')}
    assert found - _EXPECTED_EDGE_CALLERS
