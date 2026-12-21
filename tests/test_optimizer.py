"""Tests for schema optimization with zero-flip routing verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolsonar.cli import app
from toolsonar.optimizer import (
    optimize_snapshot_data,
    optimize_snapshot_file,
    verify_routing,
)

runner = CliRunner()


def test_optimize_demo_v2_saves_tokens_without_flips(tmp_path: Path) -> None:
    source = Path("examples/demo_v2.json")
    original_bytes = source.read_bytes()
    output = tmp_path / "optimized.json"

    report = optimize_snapshot_file(
        source, output_path=output, tests_path="examples/routing_tests.yaml"
    )

    assert source.read_bytes() == original_bytes
    assert output.exists()
    assert report["tokens_after"] < report["tokens_before"]
    assert report["tokens_saved"] > 0
    assert report["percent_reduction"] > 0
    assert report["routing_flips"] == []

    optimized = json.loads(output.read_text(encoding="utf-8"))
    assert len(optimized["tools"]) == 4
    original = json.loads(original_bytes)
    assert optimized["server_name"] == original["server_name"]


def test_cleans_descriptions_and_strips_non_essential_schema_metadata() -> None:
    snapshot = {
        "server_name": "test",
        "version": "1.0.0",
        "tools": [
            {
                "name": "fetch_weather",
                "description": (
                    "  Please fetch weather details for a city.  "
                    "Fetch weather details for a city.  Simply ignore duplicates.  "
                ),
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "title": "Weather input",
                    "type": "object",
                    "properties": {
                        "city_name": {
                            "type": "string",
                            "title": "City name",
                            "description": "The unique city name",
                            "examples": ["Paris"],
                        }
                    },
                },
            }
        ],
    }

    optimized, report = optimize_snapshot_data(snapshot)

    assert "Please" not in optimized["tools"][0]["description"]
    assert "Simply" not in optimized["tools"][0]["description"]
    assert optimized["tools"][0]["description"].lower().count("fetch weather") == 1
    schema = optimized["tools"][0]["inputSchema"]
    assert "$schema" not in schema
    assert "title" not in schema
    assert "title" not in schema["properties"]["city_name"]
    assert "examples" not in schema["properties"]["city_name"]
    assert "description" not in schema["properties"]["city_name"]
    assert report["tokens_after"] < report["tokens_before"]
    # Input snapshot must not be mutated in memory.
    assert snapshot["tools"][0]["description"].startswith("  Please")
    assert snapshot["tools"][0]["inputSchema"]["title"] == "Weather input"


def test_keep_schema_metadata_preserves_title_fields() -> None:
    snapshot = {
        "tools": [
            {
                "name": "tool_a",
                "description": " Please search things. ",
                "inputSchema": {"type": "object", "title": "Search input"},
            }
        ]
    }
    optimized, _ = optimize_snapshot_data(snapshot, strip_schema_metadata=False)
    assert optimized["tools"][0]["inputSchema"]["title"] == "Search input"
    assert optimized["tools"][0]["description"] == "search things."


def _write_snapshot(path: Path, tools: list[dict[str, object]]) -> None:
    path.write_text(
        json.dumps({"server_name": "flip-test", "version": "1.0.0", "tools": tools}),
        encoding="utf-8",
    )


def test_verify_routing_detects_description_flip(tmp_path: Path) -> None:
    snapshot = {
        "server_name": "flip-test",
        "version": "1.0.0",
        "tools": [
            {
                "name": "other_tool",
                "description": "Handles unrelated tasks.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "email_tool",
                "description": "Send email. Please please.",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ],
    }
    tests_file = tmp_path / "tests.yaml"
    tests_file.write_text(
        "tests:\n  - query: 'please'\n    expected_tool: 'email_tool'\n",
        encoding="utf-8",
    )
    optimized, _ = optimize_snapshot_data(snapshot)
    flips = verify_routing(snapshot, optimized, tests_file)
    assert len(flips) == 1
    assert flips[0]["query"] == "please"
    assert flips[0]["original_routed"] == "email_tool"
    assert flips[0]["optimized_routed"] == "other_tool"


def test_cli_optimize_reports_savings_and_does_not_mutate_input(tmp_path: Path) -> None:
    source = Path("examples/demo_v2.json")
    original_bytes = source.read_bytes()
    output = tmp_path / "out.json"

    result = runner.invoke(
        app,
        [
            "optimize",
            str(source),
            "-o",
            str(output),
            "--tests",
            "examples/routing_tests.yaml",
        ],
    )
    assert result.exit_code == 0
    assert "Saved" in result.output
    assert "tokens" in result.output
    assert "0 routing flips" in result.output
    assert output.exists()
    assert source.read_bytes() == original_bytes


def test_cli_optimize_aborts_without_writing_on_routing_flip(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "snapshot.json"
    _write_snapshot(
        snapshot_path,
        [
            {
                "name": "other_tool",
                "description": "Handles unrelated tasks.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "email_tool",
                "description": "Send email. Please please.",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ],
    )
    tests_file = tmp_path / "tests.yaml"
    tests_file.write_text(
        "tests:\n  - query: 'please'\n    expected_tool: 'email_tool'\n",
        encoding="utf-8",
    )
    output = tmp_path / "should_not_exist.json"

    result = runner.invoke(
        app,
        [
            "optimize",
            str(snapshot_path),
            "-o",
            str(output),
            "--tests",
            str(tests_file),
        ],
    )
    assert result.exit_code == 1
    assert "routing flip" in result.output
    assert not output.exists()


def test_optimize_rejects_identical_input_and_output_path(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "snapshot.json"
    _write_snapshot(
        source,
        [
            {
                "name": "email_tool",
                "description": " Please send email. ",
                "inputSchema": {"type": "object", "properties": {}},
            }
        ],
    )
    original_bytes = source.read_bytes()
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="must differ"):
        optimize_snapshot_file("snapshot.json", output_path=source.resolve())

    assert source.read_bytes() == original_bytes


def test_cli_optimize_rejects_equivalent_output_path_and_preserves_source(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "snapshot.json"
    _write_snapshot(
        source,
        [
            {
                "name": "email_tool",
                "description": " Please send email. ",
                "inputSchema": {"type": "object", "properties": {}},
            }
        ],
    )
    original_bytes = source.read_bytes()
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app,
        ["optimize", "snapshot.json", "-o", str(source.resolve())],
    )

    assert result.exit_code == 1
    assert "must differ" in result.output
    assert source.read_bytes() == original_bytes
