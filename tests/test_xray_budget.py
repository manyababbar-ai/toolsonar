"""Unit tests for xray token budgets and baseline token deltas."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from toolsonar.budget import diff_xray, evaluate_token_budget, format_token_delta
from toolsonar.cli import app
from toolsonar.engine import xray_snapshot

runner = CliRunner()


def _write_snapshot(path: Path, tools: list[dict[str, object]]) -> Path:
    path.write_text(
        json.dumps(
            {
                "server_name": "budget-test",
                "version": "1.0.0",
                "tools": tools,
            }
        ),
        encoding="utf-8",
    )
    return path


def _tool(name: str, description: str) -> dict[str, object]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": {}},
    }


def test_evaluate_token_budget_reports_pass_and_fail() -> None:
    passed = evaluate_token_budget(100, 100)
    assert passed["within_budget"] is True
    assert passed["over_by"] == 0

    failed = evaluate_token_budget(140, 100)
    assert failed["within_budget"] is False
    assert failed["over_by"] == 40


def test_evaluate_token_budget_rejects_negative_values() -> None:
    for total, limit in [(-1, 10), (10, -1)]:
        try:
            evaluate_token_budget(total, limit)
        except ValueError:
            pass
        else:
            raise AssertionError("negative values should raise ValueError")


def test_format_token_delta_is_signed() -> None:
    assert format_token_delta(24) == "+24"
    assert format_token_delta(-12) == "-12"
    assert format_token_delta(0) == "0"


def test_diff_xray_tracks_changed_new_and_removed_tools() -> None:
    baseline = [
        {"name": "alpha", "tokens": 100},
        {"name": "beta", "tokens": 50},
        {"name": "removed", "tokens": 20},
    ]
    current = [
        {"name": "alpha", "tokens": 124},
        {"name": "beta", "tokens": 38},
        {"name": "new_tool", "tokens": 15},
    ]

    diff = diff_xray(current, baseline)
    by_name = {entry["name"]: entry for entry in diff["tools"]}

    assert by_name["alpha"]["delta"] == 24
    assert by_name["alpha"]["status"] == "changed"
    assert by_name["beta"]["delta"] == -12
    assert by_name["new_tool"]["status"] == "new"
    assert by_name["new_tool"]["delta"] is None
    assert by_name["removed"]["status"] == "removed"
    assert by_name["removed"]["delta"] == -20
    assert diff["removed_tools"] == ["removed"]
    assert diff["baseline_total_tokens"] == 170
    assert diff["current_total_tokens"] == 177
    assert diff["total_delta"] == 7


def test_cli_xray_max_tokens_exit_codes() -> None:
    results = xray_snapshot("examples/demo_v1.json")
    total = sum(int(item["tokens"]) for item in results)

    passing = runner.invoke(
        app, ["xray", "examples/demo_v1.json", "--max-tokens", str(total)]
    )
    assert passing.exit_code == 0
    assert "Token budget: PASS" in passing.output

    failing = runner.invoke(
        app, ["xray", "examples/demo_v1.json", "--max-tokens", str(total - 1)]
    )
    assert failing.exit_code == 1
    assert "Token budget: FAIL" in failing.output


def test_cli_xray_baseline_shows_token_deltas(tmp_path: Path) -> None:
    baseline = _write_snapshot(
        tmp_path / "baseline.json",
        [_tool("search_docs", "Search documentation for a keyword.")],
    )
    current = _write_snapshot(
        tmp_path / "current.json",
        [
            _tool(
                "search_docs",
                "Search documentation for a keyword with a much more verbose description.",
            ),
            _tool("new_tool", "Brand new tool."),
        ],
    )

    result = runner.invoke(
        app, ["xray", str(current), "--baseline", str(baseline), "--json"]
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    baseline_diff = payload["baseline"]
    entries = {entry["name"]: entry for entry in baseline_diff["tools"]}
    assert entries["search_docs"]["delta"] > 0
    assert entries["new_tool"]["status"] == "new"

    rich_result = runner.invoke(
        app, ["xray", str(current), "--baseline", str(baseline)]
    )
    assert rich_result.exit_code == 0
    assert "Token Delta" in rich_result.output
    assert "NEW" in rich_result.output
    assert "Token Delta vs baseline:" in rich_result.output
