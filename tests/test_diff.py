"""Unit and CLI tests for structural snapshot diffing."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from toolsonar.cli import app
from toolsonar.diff import diff_snapshots, format_diff_markdown

runner = CliRunner()


def _write_snapshot(path: Path, tools: list[dict[str, object]]) -> Path:
    path.write_text(
        json.dumps({"server_name": "diff-test", "version": "1.0.0", "tools": tools}),
        encoding="utf-8",
    )
    return path


def test_diff_snapshots_reports_added_removed_description_and_schema_changes(
    tmp_path: Path,
) -> None:
    old = _write_snapshot(
        tmp_path / "old.json",
        [
            {
                "name": "search_records",
                "description": "Search archived records.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "legacy": {"type": "boolean"},
                        "filters": {
                            "type": "object",
                            "properties": {
                                "limit": {"type": "integer"},
                                "offset": {"type": "integer"},
                            },
                            "required": ["limit"],
                        },
                    },
                    "required": ["query", "legacy"],
                },
            },
            {"name": "obsolete_tool", "description": "Old tool."},
        ],
    )
    new = _write_snapshot(
        tmp_path / "new.json",
        [
            {
                "name": "search_records",
                "description": "Search archived records with pagination.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "filters": {
                            "type": "object",
                            "properties": {
                                "limit": {"type": "integer"},
                                "offset": {"type": "integer"},
                            },
                            "required": ["limit", "offset"],
                        },
                        "format": {"type": "string"},
                    },
                    "required": ["query", "format"],
                },
            },
            {"name": "query_db_records", "description": "New tool."},
        ],
    )

    report = diff_snapshots(old, new)

    assert report["has_changes"] is True
    assert report["added_tools"] == ["query_db_records"]
    assert report["removed_tools"] == ["obsolete_tool"]
    assert report["description_changes"] == [
        {
            "tool": "search_records",
            "old_description": "Search archived records.",
            "new_description": "Search archived records with pagination.",
        }
    ]
    assert report["schema_changes"] == [
        {
            "tool": "search_records",
            "added_parameters": ["format"],
            "removed_parameters": ["legacy"],
            "newly_required": ["filters.offset", "format"],
            "no_longer_required": ["legacy"],
        }
    ]

    markdown = format_diff_markdown(report)
    assert "## ToolSonar Snapshot Diff" in markdown
    assert "`query_db_records`" in markdown
    assert "`obsolete_tool`" in markdown
    assert "**Newly required:** `filters.offset`, `format`" in markdown
    assert "\x1b[" not in markdown


def test_diff_snapshots_detects_no_changes(tmp_path: Path) -> None:
    snapshot = _write_snapshot(
        tmp_path / "same.json",
        [{"name": "search_records", "description": "Search records."}],
    )
    report = diff_snapshots(snapshot, snapshot)
    assert report["has_changes"] is False
    assert report["added_tools"] == []
    assert report["removed_tools"] == []
    assert report["description_changes"] == []
    assert report["schema_changes"] == []
    assert "No structural snapshot changes detected." in format_diff_markdown(report)


def test_cli_diff_examples_json_and_markdown() -> None:
    json_result = runner.invoke(
        app,
        ["diff", "examples/demo_v1.json", "examples/demo_v2.json", "--format", "json"],
    )
    assert json_result.exit_code == 0
    report = json.loads(json_result.stdout)
    assert "query_db_records" in report["added_tools"]
    assert len(report["description_changes"]) >= 1

    markdown_result = runner.invoke(
        app,
        ["diff", "examples/demo_v1.json", "examples/demo_v2.json", "--format", "markdown"],
    )
    assert markdown_result.exit_code == 0
    assert "## ToolSonar Snapshot Diff" in markdown_result.stdout
    assert "query_db_records" in markdown_result.stdout
    assert "\x1b[" not in markdown_result.stdout


def test_cli_diff_default_table_and_invalid_format() -> None:
    result = runner.invoke(
        app,
        ["diff", "examples/demo_v1.json", "examples/demo_v2.json"],
    )
    assert result.exit_code == 0
    assert "ToolSonar Snapshot Diff" in result.output
    assert "query_db_records" in result.output

    invalid = runner.invoke(
        app,
        ["diff", "examples/demo_v1.json", "examples/demo_v2.json", "--format", "xml"],
    )
    assert invalid.exit_code == 1
    assert "Unsupported format" in invalid.output

    missing = runner.invoke(
        app,
        ["diff", "missing-old.json", "examples/demo_v2.json"],
    )
    assert missing.exit_code == 1
    assert "Error running diff" in missing.output
