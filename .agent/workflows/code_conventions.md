# Code Conventions — graphiti

## Style

- Python 3.11+ (4-space indentation, single quotes, 100-character lines — enforced via Ruff config in `pyproject.toml`).
- Run `make format` (Ruff import sorting + canonical formatting) before committing.
- Run `make lint` (Ruff + Pyright over `graphiti_core`) before submitting.

## Naming

- Modules, files, functions: `snake_case`.
- Pydantic models: `PascalCase` with explicit type hints.
- Tests: files `test_<feature>.py`; integration test files use the `_int` suffix (e.g. `test_node_int.py`).

## File Organization

- Core library: `graphiti_core/` (domain modules plus `driver/`, `llm_client/`, `embedder/`, `cross_encoder/`,
  `search/`, `namespaces/`, `telemetry/`, `prompts/`, `utils/`).
- Side-effectful code stays in drivers/adapters (`graphiti_core/driver`, `graphiti_core/cross_encoder`,
  `graphiti_core/utils`); keep helpers elsewhere pure.
- Service adapters: `server/graph_service/`; MCP integration: `mcp_server/` (own test suite under `mcp_server/tests/`).
- Specs: `spec/`; type signatures: `signatures/`; upstream 1.0 migration notes: `MIGRATION.md`.

## Testing

- Pytest with `asyncio_mode = auto` (async tests run without decorators).
- Unit only: `make test` (sets `DISABLE_FALKORDB=1 DISABLE_NEPTUNE=1`, excludes `@pytest.mark.integration`).
- Targeted: `uv run pytest tests/path/test_file.py`.
- Integration tests are marked `@pytest.mark.integration` and gated out of default runs. The fork's `*_int.py` tests
  need a disposable Neo4j (`GRAPHITI_SAVE_TEST_NEO4J_URI`) or `falkordblite`; CI runs them in
  `.github/workflows/menhir-compatibility.yml`.
- Set `GRAPHITI_TELEMETRY_ENABLED=false` when running anything to avoid PostHog network calls.
- No-DB unit gate (CI): `DISABLE_NEO4J=1 DISABLE_FALKORDB=1 DISABLE_NEPTUNE=1` plus the `--ignore` list from
  `.github/workflows/unit_tests.yml`. The fork's own offline run is
  `uv run pytest tests -q -n auto -m "not integration" --ignore=tests/evals`.

## Fork Rules

- Branch: `menhir/main` is the release base; `menhir/v1` was the 1.0.1 port, now merged. Work in isolated worktrees;
  the canonical clone stays on `main`.
- Baseline: upstream `getzep/graphiti` tag `v1.0.1`, commit `946db6b`.
- Never blindly merge upstream `main` into the maintenance line; cherry-pick/rebase deliberately in a separate
  worktree and pass gates before a release.
- Every `git log` needs `-n N`.
- Label every fork customization commit exactly one of: `upstream bug fix` | `Menhir policy divergence` |
  `provider compatibility` | `temporary workaround`.
