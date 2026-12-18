"""Unit tests for SARIF 2.1.0 export of tool-soup scan findings."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from toolsonar.cli import app
from toolsonar.exporters.sarif import TOOL_SOUP_RULE_ID, format_scan_sarif

runner = CliRunner()


def test_format_scan_sarif_schema_and_results(tmp_path: Path) -> None:
    source = tmp_path / "snapshot.json"
    pairs = [
        {
            "tool_a": "search_database",
            "tool_b": "query_db_records",
            "score": 0.838,
            "raw_score": 0.91,
            "reason": "High description overlap between tools.",
        }
    ]

    sarif = format_scan_sarif(pairs, source)

    assert sarif["version"] == "2.1.0"
    assert sarif["$schema"] == "https://json.schemastore.org/sarif-2.1.0.json"
    assert len(sarif["runs"]) == 1

    run = sarif["runs"][0]
    driver = run["tool"]["driver"]
    assert driver["name"] == "ToolSonar"
    assert driver["rules"][0]["id"] == TOOL_SOUP_RULE_ID

    assert len(run["results"]) == 1
    result = run["results"][0]
    assert result["ruleId"] == TOOL_SOUP_RULE_ID
    assert result["level"] == "warning"
    assert "search_database" in result["message"]["text"]
    assert "query_db_records" in result["message"]["text"]
    location = result["locations"][0]["physicalLocation"]
    assert location["artifactLocation"]["uri"] == str(source)
    assert location["region"]["startLine"] == 1
    assert result["properties"]["similarity"] == 0.838


def test_format_scan_sarif_empty_pairs() -> None:
    sarif = format_scan_sarif([], "examples/demo_v1.json")
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["results"] == []
    json.dumps(sarif)


def test_cli_scan_sarif_prints_valid_json() -> None:
    result = runner.invoke(
        app,
        ["scan", "examples/demo_v2.json", "--format", "sarif"],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["version"] == "2.1.0"
    assert payload["runs"][0]["tool"]["driver"]["name"] == "ToolSonar"
    assert len(payload["runs"][0]["results"]) == 1


def test_cli_scan_sarif_fail_on_soup_and_output_file(tmp_path: Path) -> None:
    out_path = tmp_path / "reports" / "scan.sarif"
    result = runner.invoke(
        app,
        [
            "scan",
            "examples/demo_v2.json",
            "--format",
            "sarif",
            "--fail-on-soup",
            "--output",
            str(out_path),
        ],
    )
    assert result.exit_code == 1
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["version"] == "2.1.0"
    assert len(payload["runs"][0]["results"]) == 1


def test_cli_scan_default_table_output_unchanged() -> None:
    result = runner.invoke(app, ["scan", "examples/demo_v1.json"])
    assert result.exit_code == 0
    assert "Scanning for confusable tool soup" in result.output
    assert "No confusable tool soup detected" in result.output


def test_cli_scan_rejects_unknown_format() -> None:
    result = runner.invoke(
        app,
        ["scan", "examples/demo_v1.json", "--format", "xml"],
    )
    assert result.exit_code == 1
    assert "Unsupported format" in result.output
