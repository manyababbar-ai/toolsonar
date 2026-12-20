"""Unit tests for .toolsonar.yaml discovery, validation, and CLI fallback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolsonar.cli import app
from toolsonar.config import ToolSonarConfig, discover_config, load_config

runner = CliRunner()


def test_missing_config_returns_empty_defaults(tmp_path: Path) -> None:
    assert discover_config(tmp_path) is None
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.chdir(tmp_path)
    try:
        assert load_config() == ToolSonarConfig()
    finally:
        monkeypatch.undo()
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does-not-exist.yaml")


def test_load_config_parses_documented_fields(tmp_path: Path) -> None:
    config_file = tmp_path / ".toolsonar.yaml"
    config_file.write_text(
        "snapshot: examples/demo_v1.json\n"
        "threshold: 0.5\n"
        "tests: examples/routing_tests.yaml\n"
        "baseline: examples/demo_v1.json\n",
        encoding="utf-8",
    )

    config = load_config(config_file)
    assert config == ToolSonarConfig(
        snapshot="examples/demo_v1.json",
        threshold=0.5,
        tests="examples/routing_tests.yaml",
        baseline="examples/demo_v1.json",
        path=str(config_file),
    )


def test_discover_config_walks_up_directories(tmp_path: Path) -> None:
    nested = tmp_path / "project" / "src" / "package"
    nested.mkdir(parents=True)
    config_file = tmp_path / "project" / ".toolsonar.yaml"
    config_file.write_text("snapshot: demo.json\n", encoding="utf-8")

    assert discover_config(nested) == config_file


def test_missing_config_preserves_cli_behavior(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert load_config() == ToolSonarConfig()
    demo = Path(__file__).resolve().parents[1] / "examples" / "demo_v1.json"
    result = runner.invoke(app, ["xray", str(demo)])
    assert result.exit_code == 0
    assert "Tool Schema Token X-ray" in result.output


def test_cli_uses_config_defaults_and_explicit_flags_override(
    tmp_path: Path, monkeypatch
) -> None:
    snapshot = tmp_path / "custom.json"
    snapshot.write_text(
        '{"server_name":"cfg","version":"1.0.0","tools":[{"name":"only_tool",'
        '"description":"One tool only.","inputSchema":{"type":"object"}}]}',
        encoding="utf-8",
    )
    (tmp_path / ".toolsonar.yaml").write_text(
        f"snapshot: {snapshot}\nthreshold: 0.9\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    from_config = runner.invoke(app, ["scan"])
    assert from_config.exit_code == 0
    assert "only_tool" not in from_config.output
    assert "No confusable tool soup detected" in from_config.output

    override = runner.invoke(
        app,
        [
            "scan",
            str(Path(__file__).resolve().parents[1] / "examples" / "demo_v2.json"),
            "--threshold",
            "0.65",
        ],
    )
    assert override.exit_code == 0
    assert "search_database" in override.output


@pytest.mark.parametrize(
    ("content", "error_type", "message"),
    [
        ("threshold: 1.5\n", ValueError, "between 0 and 1"),
        ("threshold: true\n", ValueError, "number between 0 and 1"),
        ("snapshot: ''\n", ValueError, "non-empty string"),
        ("unknown_field: 1\n", ValueError, "Unknown config field"),
        ("- just\n- a list\n", TypeError, "YAML mapping"),
        ("snapshot: [unterminated\n", ValueError, "Invalid YAML"),
    ],
)
def test_invalid_config_raises_clear_error(
    tmp_path: Path, content: str, error_type: type[Exception], message: str
) -> None:
    config_file = tmp_path / ".toolsonar.yaml"
    config_file.write_text(content, encoding="utf-8")
    with pytest.raises(error_type, match=message):
        load_config(config_file)


def test_cli_reports_invalid_config_with_exit_code(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / ".toolsonar.yaml").write_text("threshold: 2\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["scan", "examples/demo_v1.json"])
    assert result.exit_code == 1
    assert "Error running scan" in result.output


def test_config_relative_paths_resolve_from_parent_config_directory(
    tmp_path: Path, monkeypatch
) -> None:
    project = tmp_path / "project"
    examples = project / "examples"
    examples.mkdir(parents=True)
    repo_examples = Path(__file__).resolve().parents[1] / "examples"
    for name in ("demo_v1.json", "routing_tests.yaml"):
        (examples / name).write_bytes((repo_examples / name).read_bytes())
    (project / ".toolsonar.yaml").write_text(
        "snapshot: examples/demo_v1.json\n"
        "tests: examples/routing_tests.yaml\n"
        "baseline: examples/demo_v1.json\n",
        encoding="utf-8",
    )
    nested = project / "src" / "package"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    expected_snapshot = project / "examples" / "demo_v1.json"
    xray = runner.invoke(app, ["xray", "--json"])
    assert xray.exit_code == 0, xray.output
    xray_payload = json.loads(xray.output)
    assert Path(xray_payload["snapshot"]) == expected_snapshot
    assert Path(xray_payload["baseline"]["path"]) == expected_snapshot

    scan = runner.invoke(app, ["scan", "--json"])
    assert scan.exit_code == 0, scan.output
    assert Path(json.loads(scan.output)["snapshot"]) == expected_snapshot

    routing = runner.invoke(app, ["test", "--json"])
    assert routing.exit_code == 0, routing.output
    routing_payload = json.loads(routing.output)
    assert Path(routing_payload["snapshot"]) == expected_snapshot
    assert Path(routing_payload["tests"]) == project / "examples" / "routing_tests.yaml"
    assert Path(routing_payload["baseline"]) == expected_snapshot


def test_pre_commit_hooks_defined() -> None:
    hooks = Path(".pre-commit-hooks.yaml").read_text(encoding="utf-8")
    assert "id: toolsonar-scan" in hooks
    assert "id: toolsonar-test" in hooks
