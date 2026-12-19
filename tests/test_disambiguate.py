"""Tests for read-only BM25 token attribution (--explain)."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from toolsonar.cli import app
from toolsonar.disambiguate import (
    explain_confusable_pairs,
    explain_routing_flips,
)

runner = CliRunner()

REQUIRED_TERMS = {"sql", "records", "database", "postgresql"}


def test_explain_confusable_pairs_identifies_shared_terms() -> None:
    explanations = explain_confusable_pairs("examples/demo_v2.json")
    assert explanations

    pair = next(
        item
        for item in explanations
        if {item["tool_a"], item["tool_b"]} == {"search_database", "query_db_records"}
    )
    assert pair["score"] >= 0.65
    terms = {item["term"] for item in pair["shared_terms"]}
    assert REQUIRED_TERMS <= terms
    assert all(item["score"] > 0 for item in pair["shared_terms"])
    assert "search_database" in pair["hint"]
    assert "query_db_records" in pair["hint"]


def test_explain_routing_flips_identifies_shared_terms() -> None:
    explanations = explain_routing_flips(
        "examples/demo_v2.json",
        "examples/routing_tests.yaml",
        baseline_path="examples/demo_v1.json",
    )
    assert explanations

    flip = next(
        item
        for item in explanations
        if {item["baseline_routed"], item["current_routed"]}
        == {"search_database", "query_db_records"}
    )
    assert flip["regression"] is True
    terms = {item["term"] for item in flip["shared_terms"]}
    assert REQUIRED_TERMS <= terms
    assert "sql statement" in flip["query"]


def test_explain_does_not_modify_snapshot(tmp_path: Path) -> None:
    snapshot = tmp_path / "demo_v2.json"
    original = Path("examples/demo_v2.json").read_bytes()
    snapshot.write_bytes(original)

    explain_confusable_pairs(snapshot)
    explain_routing_flips(
        snapshot,
        "examples/routing_tests.yaml",
        baseline_path="examples/demo_v1.json",
    )
    assert snapshot.read_bytes() == original


def test_cli_scan_explain_prints_terms_and_hint() -> None:
    result = runner.invoke(app, ["scan", "examples/demo_v2.json", "--explain"])
    assert result.exit_code == 0
    assert "BM25 Token Attribution" in result.output
    assert "search_database" in result.output
    assert "query_db_records" in result.output
    for term in REQUIRED_TERMS:
        assert term in result.output
    assert "Hint:" in result.output


def test_cli_test_explain_prints_flip_attribution() -> None:
    result = runner.invoke(
        app,
        [
            "test",
            "examples/demo_v2.json",
            "examples/routing_tests.yaml",
            "--baseline",
            "examples/demo_v1.json",
            "--explain",
        ],
    )
    assert result.exit_code == 0
    assert "Routing Flip Token Attribution" in result.output
    assert "search_database" in result.output
    assert "query_db_records" in result.output
    for term in REQUIRED_TERMS:
        assert term in result.output


def test_cli_test_explain_without_flips_reports_none() -> None:
    result = runner.invoke(
        app,
        [
            "test",
            "examples/demo_v1.json",
            "examples/routing_tests.yaml",
            "--baseline",
            "examples/demo_v1.json",
            "--explain",
        ],
    )
    assert result.exit_code == 0
    assert "No routing flips to explain." in result.output
