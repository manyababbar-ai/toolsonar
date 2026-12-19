"""Integration tests for sanitized fintech example fixtures."""

from __future__ import annotations

from pathlib import Path

from toolsonar.engine import generate_snapshot, scan_tool_soup, test_routing

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "examples" / "fintech_v1.json"
V2 = ROOT / "examples" / "fintech_v2.json"
ROUTING_TESTS = ROOT / "examples" / "fintech_routing_tests.yaml"


def test_fintech_fixtures_have_expected_tool_and_query_counts() -> None:
    snap_v1 = generate_snapshot(V1)
    snap_v2 = generate_snapshot(V2)

    assert len(snap_v1["tools"]) >= 6
    assert len(snap_v2["tools"]) == len(snap_v1["tools"]) + 1
    assert len(test_routing(V1, ROUTING_TESTS)["results"]) in range(6, 9)


def test_fintech_snapshot_scrubs_synthetic_secrets_and_pii(tmp_path: Path) -> None:
    output_path = tmp_path / "fintech_clean.json"
    snapshot = generate_snapshot(V2, output_path)
    serialized = output_path.read_text(encoding="utf-8")

    assert "sk_live_synthetic_fintech_0001" not in serialized
    assert "_fintech_0001" not in serialized
    assert "synthetic_fintech" not in serialized
    assert "Aadhaar 1234 5678 9012" not in serialized
    assert "SyntheticFintechKey1234567890" not in serialized
    assert "[REDACTED_API_KEY]" in serialized
    assert "[REDACTED_AADHAAR]" in serialized
    assert "[REDACTED]" in serialized

    profile_tool = next(tool for tool in snapshot["tools"] if tool["name"] == "get_customer_profile")
    assert "[REDACTED_API_KEY]" in profile_tool["description"]
    assert (
        "[REDACTED_AADHAAR]"
        in profile_tool["inputSchema"]["properties"]["customer_id"]["description"]
    )


def test_fintech_scan_and_routing_are_deterministic() -> None:
    assert scan_tool_soup(V1, threshold=0.65) == []
    pairs_v2_first = scan_tool_soup(V2, threshold=0.65)
    pairs_v2_second = scan_tool_soup(V2, threshold=0.65)
    assert pairs_v2_first == pairs_v2_second
    assert len(pairs_v2_first) >= 1

    baseline_report = test_routing(V1, ROUTING_TESTS)
    assert baseline_report["total_tests"] == 8
    assert baseline_report["passed_tests"] == 8

    current_report = test_routing(V2, ROUTING_TESTS, baseline_path=V1)
    assert current_report["total_tests"] == 8
    assert len(current_report["flips"]) >= 1
    assert any(flip["regression"] for flip in current_report["flips"])

    regression = next(flip for flip in current_report["flips"] if flip["regression"])
    assert regression["query"] == "Run a sql statement to query recent ledger rows"
    assert regression["expected"] == "search_transactions"
    assert regression["baseline_routed"] == "search_transactions"
    assert regression["current_routed"] == "query_ledger_entries"
