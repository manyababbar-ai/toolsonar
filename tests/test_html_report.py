"""Unit and CLI tests for self-contained HTML report export."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from toolsonar.cli import app
from toolsonar.reporters.html import render_html_report

runner = CliRunner()


def test_render_html_report_is_self_contained_and_offline() -> None:
    report = render_html_report("examples/demo_v2.json")

    assert report.startswith("<!DOCTYPE html>")
    assert "ToolSonar Report" in report
    assert "Total Tokens" in report
    assert "Confusable Pairs" in report
    assert "Passed / Failed Tests" in report
    assert "Estimated Cost" in report
    assert "Confusable Tool Soup Warnings" not in report
    assert "search_database" in report
    assert "<script" not in report
    assert "http://" not in report
    assert "https://" not in report
    assert "cdn" not in report.lower()


def test_render_html_report_includes_routing_results_and_flips() -> None:
    report = render_html_report(
        "examples/demo_v2.json",
        tests_path="examples/routing_tests.yaml",
        baseline_path="examples/demo_v1.json",
    )
    assert "PASS" in report or "FAIL" in report
    assert "Routing Flips vs Baseline" in report
    assert "Baseline Routed" in report
    assert "Current Routed" in report
    assert "dispatch" in report.lower() or "sql" in report.lower()


def test_render_html_report_escapes_untrusted_tool_and_query_text(tmp_path: Path) -> None:
    snapshot = tmp_path / "xss.json"
    snapshot.write_text(
        json.dumps(
            {
                "server_name": "xss-test",
                "version": "1.0.0",
                "tools": [
                    {
                        "name": "evil_tool",
                        "description": (
                            "<img src=x onerror=alert(1)> "
                            "Search all records with <script>alert(2)</script>"
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "q": {
                                    "type": "string",
                                    "description": "<b>bold</b> query",
                                }
                            },
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    tests = tmp_path / "tests.yaml"
    tests.write_text(
        "tests:\n"
        "  - query: 'Run <script>alert(3)</script> search'\n"
        "    expected_tool: 'evil_tool'\n",
        encoding="utf-8",
    )

    report = render_html_report(snapshot, tests_path=tests)

    assert "<img src=x onerror=alert(1)>" not in report
    assert "<script>alert(2)</script>" not in report
    assert "<script>alert(3)</script>" not in report
    assert "&lt;script&gt;alert(2)&lt;/script&gt;" in report
    assert "&lt;script&gt;alert(3)&lt;/script&gt;" in report
    assert "&lt;img src=x onerror=alert(1)&gt;" in report


def test_cli_report_writes_html_file(tmp_path: Path) -> None:
    out_path = tmp_path / "reports" / "toolsonar.html"
    result = runner.invoke(
        app,
        [
            "report",
            "examples/demo_v2.json",
            "--tests",
            "examples/routing_tests.yaml",
            "--baseline",
            "examples/demo_v1.json",
            "--html",
            str(out_path),
        ],
    )
    assert result.exit_code == 0
    assert "Saved HTML report" in result.stdout
    html_text = out_path.read_text(encoding="utf-8")
    assert html_text.startswith("<!DOCTYPE html>")
    assert "Routing Flips vs Baseline" in html_text


def test_cli_report_missing_snapshot_returns_nonzero(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["report", str(tmp_path / "missing.json"), "--html", str(tmp_path / "out.html")],
    )
    assert result.exit_code == 1
    assert "Error generating HTML report" in result.output
