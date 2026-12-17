# Contributing to ToolSonar

Thank you for contributing to ToolSonar. The codebase uses a modular plugin layout so new readers and redactors can be added as isolated files.

## Claiming Issues & PR Rules

- Comment `/assign` on an open issue to claim it (maximum 2 open assigned issues per contributor). Comment `/unassign` if you need to step back.
- Inactive assigned issues receive a reminder at 12 hours and are automatically unassigned at 24 hours unless a pull request is linked with `Closes #<number>`.
- Contributors may open up to 5 pull requests per 24 hours on this repository to keep reviews focused and fair.
- Fill out the pull request template completely, ensure CI (`ruff check .` and `pytest`) passes, and wait for maintainer approval before squash-merging.

## Development Setup

1. Create a virtual environment and install development dependencies using `uv`:
   ```bash
   uv sync --extra dev
   ```
   (Alternatively, with standard `pip`: `pip install -e ".[dev]"`.)

2. Run the test suite:
   ```bash
   uv run pytest
   ```

3. Run the linter:
   ```bash
   uv run ruff check .
   ```

## Adding Plugins

ToolSonar automatically discovers and loads standalone Python modules from two packages:

- `src/toolsonar/readers/`: Parsers that normalize an input config or `tools/list` payload into ToolSonar's snapshot schema. Each module should expose `read_mcp_config(file_path: str | Path) -> dict[str, Any]`.
- `src/toolsonar/redactors/`: Functions that scrub sensitive patterns before snapshots are written. Each module should expose `redact_sensitive_data(text: str) -> str`.

To add a plugin:

1. Add a new `.py` file inside `src/toolsonar/readers/` or `src/toolsonar/redactors/`.
2. Implement the expected function signature with Python 3.11+ type hints.
3. Add unit tests under `tests/`.
4. Verify `ruff check .` and `pytest` pass before opening a pull request.

## Code Standards

- Use Python 3.11+ type annotations on functions and methods.
- Keep docstrings concise and accurate.
- Ensure `ruff check .` and `pytest` pass cleanly.
- Never commit real credentials or secrets in tests or fixtures; use synthetic test values only.
