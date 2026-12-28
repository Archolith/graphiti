"""Offline tests for FalkorDB range comparisons on indexed text properties.

FalkorDB's range index mis-compares text, so comparisons on indexed text
properties must wrap the property in ``toString(...)``.  Neo4j, Neptune and
relate keep the bare property comparison.
"""

import contextlib
import importlib
import re
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from graphiti_core.cross_encoder import CrossEncoderClient
from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.neo4j.operations.entity_node_ops import Neo4jEntityNodeOperations
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder import EmbedderClient
from graphiti_core.errors import GroupsEdgesNotFoundError
from graphiti_core.graph_queries import get_range_indices
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EntityNode, SagaNode
from graphiti_core.search.search_filters import (
    ComparisonOperator,
    DateFilter,
    SearchFilters,
    date_filter_query_constructor,
    edge_search_filter_query_constructor,
)
from graphiti_core.tracer import NoOpTracer
from graphiti_core.utils.maintenance.graph_data_operations import retrieve_episodes

PROVIDERS = list(GraphProvider)

FALKORDB_CURSOR_OPS = [
    (
        'graphiti_core.driver.falkordb.operations.community_edge_ops',
        'FalkorCommunityEdgeOperations',
        'e.uuid',
    ),
    (
        'graphiti_core.driver.falkordb.operations.community_node_ops',
        'FalkorCommunityNodeOperations',
        'c.uuid',
    ),
    (
        'graphiti_core.driver.falkordb.operations.entity_edge_ops',
        'FalkorEntityEdgeOperations',
        'e.uuid',
    ),
    (
        'graphiti_core.driver.falkordb.operations.entity_node_ops',
        'FalkorEntityNodeOperations',
        'n.uuid',
    ),
    (
        'graphiti_core.driver.falkordb.operations.episode_node_ops',
        'FalkorEpisodeNodeOperations',
        'e.uuid',
    ),
    (
        'graphiti_core.driver.falkordb.operations.episodic_edge_ops',
        'FalkorEpisodicEdgeOperations',
        'e.uuid',
    ),
    (
        'graphiti_core.driver.falkordb.operations.has_episode_edge_ops',
        'FalkorHasEpisodeEdgeOperations',
        'e.uuid',
    ),
    (
        'graphiti_core.driver.falkordb.operations.next_episode_edge_ops',
        'FalkorNextEpisodeEdgeOperations',
        'e.uuid',
    ),
    (
        'graphiti_core.driver.falkordb.operations.saga_node_ops',
        'FalkorSagaNodeOperations',
        's.uuid',
    ),
]

_INDEX_ON_RE = re.compile(r'\bON\s*\(([^)]*)\)')
_PROPERTY_RE = re.compile(r'\.([A-Za-z_][A-Za-z0-9_]*)')
_RANGE_OPERATOR = r'(?<![-<>=!])(?:<=|>=|<(?!-)|(?<!-)>)(?![=>])'


def _mock_driver(provider: GraphProvider) -> MagicMock:
    driver = MagicMock(spec=GraphDriver)
    driver.provider = provider
    driver.graph_operations_interface = None
    driver.execute_query = AsyncMock(return_value=([], None, None))
    driver.clone.return_value = driver
    return driver


def _last_statement(driver: MagicMock) -> str:
    driver.execute_query.assert_awaited()
    statement = driver.execute_query.await_args.args[0]
    assert isinstance(statement, str)
    return statement


def _assert_range_statement(
    statement: str, provider: GraphProvider, wrapped_fragment: str, bare_fragment: str
) -> None:
    if provider == GraphProvider.FALKORDB:
        assert 'toString(' in statement
        assert wrapped_fragment in statement
    else:
        assert 'toString(' not in statement
        assert bare_fragment in statement


def _import_optional_module(module_path: str):
    try:
        return importlib.import_module(module_path)
    except ImportError:
        pytest.importorskip('falkordb')
        raise


def _make_graphiti(driver: MagicMock) -> Graphiti:
    return Graphiti(
        graph_driver=driver,
        llm_client=MagicMock(spec=LLMClient),
        embedder=MagicMock(spec=EmbedderClient),
        cross_encoder=MagicMock(spec=CrossEncoderClient),
        tracer=NoOpTracer(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('provider', PROVIDERS)
@pytest.mark.parametrize('saga', [None, 'my-saga'])
async def test_retrieve_episodes_uses_range_operand(provider, saga):
    driver = _mock_driver(provider)
    reference_time = datetime(2025, 1, 1, tzinfo=timezone.utc)

    await retrieve_episodes(
        driver,
        reference_time,
        last_n=5,
        group_ids=['group'],
        saga=saga,
    )

    _assert_range_statement(
        _last_statement(driver),
        provider,
        'toString(e.valid_at) <= $reference_time',
        'e.valid_at <= $reference_time',
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('provider', PROVIDERS)
async def test_entity_node_cursor_query_uses_range_operand(provider):
    driver = _mock_driver(provider)

    await EntityNode.get_by_group_ids(driver, ['group'], limit=5, uuid_cursor='cursor')

    _assert_range_statement(
        _last_statement(driver),
        provider,
        'AND toString(n.uuid) < $uuid',
        'AND n.uuid < $uuid',
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('provider', PROVIDERS)
async def test_entity_edge_cursor_query_uses_range_operand(provider):
    driver = _mock_driver(provider)

    with contextlib.suppress(GroupsEdgesNotFoundError):
        await EntityEdge.get_by_group_ids(driver, ['group'], limit=5, uuid_cursor='cursor')

    _assert_range_statement(
        _last_statement(driver),
        provider,
        'AND toString(e.uuid) < $uuid',
        'AND e.uuid < $uuid',
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('module_path,class_name,property_expr', FALKORDB_CURSOR_OPS)
async def test_falkordb_operations_cursor_queries_use_to_string(
    module_path, class_name, property_expr
):
    module = _import_optional_module(module_path)
    ops = getattr(module, class_name)()
    driver = _mock_driver(GraphProvider.FALKORDB)

    await ops.get_by_group_ids(driver, ['group'], limit=5, uuid_cursor='cursor')

    statement = _last_statement(driver)
    assert f'AND toString({property_expr}) < $uuid' in statement
    assert f'AND {property_expr} < $uuid' not in statement


@pytest.mark.asyncio
async def test_neo4j_operations_cursor_query_keeps_bare_comparison():
    driver = _mock_driver(GraphProvider.NEO4J)

    await Neo4jEntityNodeOperations().get_by_group_ids(
        driver, ['group'], limit=5, uuid_cursor='cursor'
    )

    statement = _last_statement(driver)
    assert 'AND n.uuid < $uuid' in statement
    assert 'toString(' not in statement


@pytest.mark.asyncio
@pytest.mark.parametrize('provider', PROVIDERS)
async def test_summarize_saga_uses_range_operand(monkeypatch, provider):
    driver = _mock_driver(provider)
    graphiti = _make_graphiti(driver)
    summarized_at = datetime(2025, 1, 1, tzinfo=timezone.utc)
    saga = SagaNode(
        uuid='saga-uuid',
        name='my-saga',
        group_id='group',
        last_summarized_at=summarized_at,
    )
    monkeypatch.setattr(SagaNode, 'get_by_uuid', AsyncMock(return_value=saga))

    await graphiti.summarize_saga('saga-uuid')

    _assert_range_statement(
        _last_statement(driver),
        provider,
        'toString(e.created_at) > $since',
        'e.created_at > $since',
    )


@pytest.mark.parametrize('provider', PROVIDERS)
@pytest.mark.parametrize('operator', list(ComparisonOperator))
def test_date_filter_query_constructor_operators(provider, operator):
    query = date_filter_query_constructor('e.valid_at', '$value', operator, provider)

    if operator in (ComparisonOperator.is_null, ComparisonOperator.is_not_null):
        assert query == f'(e.valid_at {operator.value})'
        assert 'toString(' not in query
    elif provider == GraphProvider.FALKORDB:
        assert query == f'(toString(e.valid_at) {operator.value} $value)'
    else:
        assert 'toString(' not in query
        assert query == f'(e.valid_at {operator.value} $value)'


@pytest.mark.parametrize('operator', list(ComparisonOperator))
def test_date_filter_query_constructor_without_provider_is_unwrapped(operator):
    query = date_filter_query_constructor('e.valid_at', '$value', operator)

    assert 'toString(' not in query
    if operator in (ComparisonOperator.is_null, ComparisonOperator.is_not_null):
        assert query == f'(e.valid_at {operator.value})'
    else:
        assert query == f'(e.valid_at {operator.value} $value)'


@pytest.mark.parametrize('provider', PROVIDERS)
@pytest.mark.parametrize('field', ['valid_at', 'invalid_at', 'created_at', 'expired_at'])
def test_edge_search_filter_query_constructor_date_fields(provider, field):
    when = datetime(2025, 1, 1, tzinfo=timezone.utc)
    filters = SearchFilters(
        **{
            field: [
                [
                    DateFilter(
                        date=when,
                        comparison_operator=ComparisonOperator.less_than_equal,
                    )
                ]
            ]
        }
    )

    filter_queries, filter_params = edge_search_filter_query_constructor(filters, provider)
    joined = ' '.join(filter_queries)

    if provider == GraphProvider.FALKORDB:
        assert f'toString(e.{field}) <= ${field}_0' in joined
    else:
        assert 'toString(' not in joined
        assert f'e.{field} <= ${field}_0' in joined
    assert filter_params[f'{field}_0'] == when


def _indexed_property_names() -> set[str]:
    names: set[str] = set()
    for statement in get_range_indices(GraphProvider.FALKORDB):
        match = _INDEX_ON_RE.search(statement)
        assert match is not None, statement
        names.update(_PROPERTY_RE.findall(match.group(1)))
    assert names
    return names


def _range_comparison_patterns(indexed_properties: set[str]):
    alternatives = '|'.join(
        sorted((re.escape(name) for name in indexed_properties), key=len, reverse=True)
    )
    property_expr = rf'(?:[A-Za-z_]\w*\.)?(?:{alternatives})'
    left = re.compile(rf'(?<![\w.]){property_expr}\s*{_RANGE_OPERATOR}')
    right = re.compile(rf'{_RANGE_OPERATOR}\s*{property_expr}(?![\w])')
    return left, right


def _scan_text_for_bare_range(text: str, indexed_properties: set[str]) -> list[tuple[int, str]]:
    left, right = _range_comparison_patterns(indexed_properties)
    findings: list[tuple[int, str]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split('#', 1)[0]
        if left.search(line) or right.search(line):
            findings.append((line_number, raw_line.strip()))
    return findings


def test_bare_range_comparison_detector_flags_bad_and_accepts_wrapped():
    indexed_properties = _indexed_property_names()

    bad = "cursor_clause = 'AND e.uuid < $uuid' if uuid_cursor else ''"
    assert _scan_text_for_bare_range(bad, indexed_properties)

    bad_reversed = "clause = '$cursor > e.uuid'"
    assert _scan_text_for_bare_range(bad_reversed, indexed_properties)

    wrapped = "cursor_clause = 'AND toString(e.uuid) < $uuid' if uuid_cursor else ''"
    assert _scan_text_for_bare_range(wrapped, indexed_properties) == []

    assert _scan_text_for_bare_range('WHERE e.uuid <> $uuid', indexed_properties) == []
    assert (
        _scan_text_for_bare_range(
            'MATCH (n:Entity {uuid: $u})<-[e:RELATES_TO]-()', indexed_properties
        )
        == []
    )
    assert (
        _scan_text_for_bare_range(
            'MATCH ()-[e:RELATES_TO]->(n:Entity {uuid: $u})', indexed_properties
        )
        == []
    )


def test_falkordb_operations_never_bare_range_compare_indexed_properties():
    indexed_properties = _indexed_property_names()
    ops_dir = (
        Path(__file__).resolve().parents[1] / 'graphiti_core' / 'driver' / 'falkordb' / 'operations'
    )
    files = sorted(ops_dir.glob('*.py'))
    assert files
    assert any(path.name == 'entity_node_ops.py' for path in files)

    findings: list[str] = []
    for path in files:
        text = path.read_text(encoding='utf-8')
        for line_number, line in _scan_text_for_bare_range(text, indexed_properties):
            findings.append(f'{path.name}:{line_number}: {line}')

    assert findings == []
