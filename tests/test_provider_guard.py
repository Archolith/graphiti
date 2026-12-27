import ast
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).parent.parent


def check_for_neo4j_only_conditionals(file_path: Path, function_names: list[str]):
    """Check for conditionals that use GraphProvider.NEO4J but not GraphProvider.FALKORDB"""

    source = file_path.read_text(encoding='utf-8')
    tree = ast.parse(source)

    problematic_conditionals = []
    found = set()

    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in function_names
        ):
            found.add(node.name)
            for child in ast.walk(node):
                if isinstance(child, (ast.If, ast.IfExp)):
                    condition_source = ast.unparse(child.test)

                    has_neo4j = 'GraphProvider.NEO4J' in condition_source
                    has_falkordb = 'GraphProvider.FALKORDB' in condition_source

                    if has_neo4j and not has_falkordb:
                        problematic_conditionals.append(
                            {
                                'function': node.name,
                                'condition': condition_source,
                                'line': child.lineno,
                            }
                        )

    assert found == set(function_names), 'Update the guard when save paths move'
    return problematic_conditionals


@pytest.mark.parametrize(
    ('path', 'names'),
    [
        ('edges.py', ['save', 'save_entity_edge', 'save_entity_edge_rows']),
        ('utils/bulk_utils.py', ['update_entity_edges_tx', 'add_nodes_and_edges_bulk_tx']),
    ],
)
def test_shared_save_paths(path, names):
    problems = check_for_neo4j_only_conditionals(ROOT_DIR / 'graphiti_core' / path, names)
    assert not problems, f'Review Neo4j-only save logic in {path}: {problems}'


def test_guard_catches_async_regression(tmp_path):
    source = tmp_path / 'regression.py'
    source.write_text(
        'async def save(driver):\n    if driver.provider == GraphProvider.NEO4J:\n        restore()\n'
    )
    assert check_for_neo4j_only_conditionals(source, ['save'])[0]['line'] == 2
