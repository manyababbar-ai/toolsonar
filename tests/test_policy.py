"""Unit tests for YAML schema policy evaluation and CLI integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolsonar.cli import app
from toolsonar.policy import evaluate_policy, format_policy_report, load_policy

runner = CliRunner()


def _write_snapshot(tmp_path: Path) -> Path:
    snapshot = {
        "server_name": "policy-test",
        "version": "1.0.0",
        "tools": [
            {
                "name": "Bad-Tool",
                "description": "Deprecated hack.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "nested": {
                            "type": "object",
                            "properties": {
                                "limit": {"type": "integer", "description": ""}
                            },
                        },
                    },
                },
            },
            {
                "name": "search_records",
                "description": (
                    "Search archived records by keyword with clear pagination options."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search keyword for matching records",
                        }
                    },
                    "required": ["query"],
                },
            },
        ],
    }
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    return path


def _write_policy(tmp_path: Path) -> Path:
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        "rules:\n"
        "  min_description_length: 30\n"
        "  require_param_descriptions: true\n"
        "  allowed_name_regex: '^[a-z][a-z0-9_]*$'\n"
        "  forbidden_terms:\n"
        "    - deprecated\n"
        "    - hack\n",
        encoding="utf-8",
    )
    return policy


def test_load_policy_normalizes_rules(tmp_path: Path) -> None:
    rules = load_policy(_write_policy(tmp_path))
    assert rules["min_description_length"] == 30
    assert rules["require_param_descriptions"] is True
    assert rules["allowed_name_regex"] == "^[a-z][a-z0-9_]*$"
    assert rules["forbidden_terms"] == ["deprecated", "hack"]


def test_evaluate_policy_reports_structured_violations(tmp_path: Path) -> None:
    snapshot_path = _write_snapshot(tmp_path)
    policy_path = _write_policy(tmp_path)

    report = evaluate_policy(snapshot_path, policy_path)

    assert report["passed"] is False
    assert report["tool_count"] == 2
    assert report["violation_count"] == len(report["violations"])
    assert report["violation_count"] == 7

    bad_tool_violations = [
        violation for violation in report["violations"] if violation["tool"] == "Bad-Tool"
    ]
    rules = {violation["rule"] for violation in bad_tool_violations}
    assert rules == {
        "min_description_length",
        "allowed_name_regex",
        "forbidden_terms",
        "require_param_descriptions",
    }
    missing_params = {
        violation["parameter"]
        for violation in bad_tool_violations
        if violation["rule"] == "require_param_descriptions"
    }
    assert missing_params == {"query", "nested", "nested.limit"}

    good_tool_violations = [
        violation
        for violation in report["violations"]
        if violation["tool"] == "search_records"
    ]
    assert good_tool_violations == []


def test_evaluate_policy_accepts_top_level_rules_and_passes_clean_snapshot() -> None:
    snapshot = {
        "server_name": "clean",
        "version": "1.0.0",
        "tools": [
            {
                "name": "search_records",
                "description": "Search archived records by keyword with clear pagination options.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search keyword for matching records",
                        }
                    },
                },
            }
        ],
    }
    policy = {
        "min_description_length": 10,
        "require_param_descriptions": True,
        "forbidden_terms": ["nonexistent"],
    }
    report = evaluate_policy(snapshot, policy)
    assert report["passed"] is True
    assert report["violation_count"] == 0
    assert "No schema policy violations" in format_policy_report(report)


def test_load_policy_rejects_invalid_values(tmp_path: Path) -> None:
    invalid_policy = tmp_path / "bad.yaml"
    invalid_policy.write_text("rules:\n  allowed_name_regex: '['\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid allowed_name_regex"):
        load_policy(invalid_policy)

    invalid_min = tmp_path / "bad_min.yaml"
    invalid_min.write_text("rules:\n  min_description_length: -1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="min_description_length"):
        load_policy(invalid_min)


def test_cli_policy_command_fail_flag_and_clean_sample() -> None:
    clean = runner.invoke(
        app,
        ["policy", "examples/demo_v1.json", "examples/policy.yaml"],
    )
    assert clean.exit_code == 0
    assert "No schema policy violations detected" in clean.output


def test_cli_policy_command_exit_code(tmp_path: Path) -> None:
    snapshot_path = _write_snapshot(tmp_path)
    policy_path = _write_policy(tmp_path)

    report_only = runner.invoke(
        app,
        ["policy", str(snapshot_path), str(policy_path)],
    )
    assert report_only.exit_code == 0
    assert "Bad-Tool" in report_only.output
    assert "min_description_length" in report_only.output

    strict = runner.invoke(
        app,
        ["policy", str(snapshot_path), str(policy_path), "--fail-on-violation"],
    )
    assert strict.exit_code == 1
    assert "schema policy violation" in strict.output


def test_cli_policy_command_reports_missing_files(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["policy", str(tmp_path / "missing.json"), "examples/policy.yaml"],
    )
    assert result.exit_code == 1
    assert "Error evaluating policy" in result.output
