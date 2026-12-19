"""CLI tests for structured --json output across xray, scan, and test."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from toolsonar.cli import app

runner = CliRunner()


def test_xray_json_output_is_parseable() -> None:
    result = runner.invoke(app, ["xray", "examples/demo_v1.json", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["snapshot"].endswith("demo_v1.json")
    assert payload["total_tokens"] > 0
    assert len(payload["tools"]) == 3
    assert "Tool Schema Token X-ray" not in result.output


def test_scan_json_output_is_parseable_and_respects_fail_on_soup() -> None:
    clean = runner.invoke(app, ["scan", "examples/demo_v1.json", "--json"])
    assert clean.exit_code == 0
    clean_payload = json.loads(clean.output)
    assert clean_payload["count"] == 0
    assert clean_payload["pairs"] == []

    warn = runner.invoke(
        app,
        ["scan", "examples/demo_v2.json", "--json", "--fail-on-soup"],
    )
    assert warn.exit_code == 1
    warn_payload = json.loads(warn.output)
    assert warn_payload["count"] >= 1
    assert any(
        pair["tool_a"] == "search_database" and pair["tool_b"] == "query_db_records"
        for pair in warn_payload["pairs"]
    )


def test_test_json_output_is_parseable_and_respects_fail_on_regression() -> None:
    result = runner.invoke(
        app,
        [
            "test",
            "examples/demo_v2.json",
            "examples/routing_tests.yaml",
            "--baseline",
            "examples/demo_v1.json",
            "--json",
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["total_tests"] >= 1
    assert "flips" in payload
    assert "## ToolSonar Routing Regression Report" not in result.output

    failing = runner.invoke(
        app,
        [
            "test",
            "examples/demo_v2.json",
            "examples/routing_tests.yaml",
            "--baseline",
            "examples/demo_v1.json",
            "--json",
            "--fail-on-regression",
        ],
    )
    assert failing.exit_code == 1
    json.loads(failing.output)


def test_non_json_outputs_remain_unchanged() -> None:
    xray_result = runner.invoke(app, ["xray", "examples/demo_v1.json"])
    assert xray_result.exit_code == 0
    assert "Tool Schema Token X-ray" in xray_result.output

    scan_result = runner.invoke(app, ["scan", "examples/demo_v1.json"])
    assert scan_result.exit_code == 0
    assert "No confusable tool soup detected" in scan_result.output

    test_result = runner.invoke(
        app, ["test", "examples/demo_v1.json", "examples/routing_tests.yaml"]
    )
    assert test_result.exit_code == 0
    assert "ToolSonar Routing Regression Report" in test_result.output


def test_json_flag_works_with_config_defaults(tmp_path: Path, monkeypatch) -> None:
    demo = Path(__file__).resolve().parents[1] / "examples" / "demo_v1.json"
    (tmp_path / ".toolsonar.yaml").write_text(f"snapshot: {demo}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["xray", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["total_tokens"] > 0
