"""Unit tests for ToolSonar core engine and plugin architecture."""

import json
import sys
from pathlib import Path

from toolsonar import readers, redactors
from toolsonar.engine import (
    format_routing_markdown,
    generate_snapshot,
    load_plugins,
    scan_tool_soup,
    test_routing,
    xray_snapshot,
)
from toolsonar.redactors.api_key_redactor import redact_sensitive_data


def test_redactor_plugin_synthetic_ids() -> None:
    dirty = (
        "Token sk_live_000000test123, auth Bearer synthetic_token_abc.123, "
        "and Aadhaar 1234 5678 9012 or 123456789012."
    )
    clean = redact_sensitive_data(dirty)
    assert "sk_live_000000test123" not in clean
    assert "synthetic_token_abc.123" not in clean
    assert "1234 5678 9012" not in clean
    assert "123456789012" not in clean
    assert clean.count("[REDACTED_API_KEY]") == 2
    assert clean.count("[REDACTED_AADHAAR]") == 2


def test_aadhaar_redactor_preserves_digits_inside_spaced_iban() -> None:
    iban = "IT00 X000 0000 0000 0000 0000 0000"
    dirty = f"IBAN {iban} and Aadhaar 1234 5678 9012."
    clean = redact_sensitive_data(dirty)
    assert clean == f"IBAN {iban} and Aadhaar [REDACTED_AADHAAR]."
    assert clean.count("[REDACTED_AADHAAR]") == 1


def test_spaced_iban_redacts_as_one_value_not_iban_plus_aadhaar(tmp_path: Path) -> None:
    snapshot_data = {
        "server_name": "iban-regression",
        "version": "1.0.0",
        "tools": [
            {
                "name": "verify_bank_account",
                "description": "Verify IBAN IT00 X000 0000 0000 0000 0000 0000.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tax_id": {
                            "type": "string",
                            "description": "Standalone Aadhaar 1234 5678 9012.",
                        }
                    },
                },
            }
        ],
    }
    path = tmp_path / "iban_regression.json"
    path.write_text(json.dumps(snapshot_data), encoding="utf-8")

    result = generate_snapshot(path)

    description = result["tools"][0]["description"]
    tax_description = result["tools"][0]["inputSchema"]["properties"]["tax_id"][
        "description"
    ]
    assert description == "Verify IBAN [REDACTED_IBAN]."
    assert "[REDACTED_AADHAAR]" not in description
    assert "IT00" not in description
    assert "0000" not in description
    assert tax_description == "Standalone Aadhaar [REDACTED_AADHAAR]."


def test_dynamic_plugin_loading(tmp_path: Path, monkeypatch) -> None:
    custom_redactor_dir = tmp_path / "custom_redactors"
    custom_redactor_dir.mkdir()
    (custom_redactor_dir / "custom_mask.py").write_text(
        "def redact_sensitive_data(text: str) -> str:\n"
        "    return text.replace('SECRET_VAL', '[MASKED]')\n",
        encoding="utf-8",
    )

    custom_reader_dir = tmp_path / "custom_readers"
    custom_reader_dir.mkdir()
    (custom_reader_dir / "custom_reader.py").write_text(
        "from pathlib import Path\n"
        "def read_mcp_config(path: str | Path) -> dict:\n"
        "    return {'server_name': 'custom', 'version': '1.0', 'tools': []}\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        redactors, "__path__", [*redactors.__path__, str(custom_redactor_dir)]
    )
    monkeypatch.setattr(
        readers, "__path__", [*readers.__path__, str(custom_reader_dir)]
    )
    sys.modules.pop("toolsonar.redactors.custom_mask", None)
    sys.modules.pop("toolsonar.readers.custom_reader", None)

    loaded_redactors, loaded_readers = load_plugins()
    assert len(loaded_redactors) >= 2
    assert len(loaded_readers) >= 2
    assert any(fn("has SECRET_VAL") == "has [MASKED]" for fn in loaded_redactors)


def test_snapshot_generation_and_redaction(tmp_path: Path) -> None:
    out_v1 = tmp_path / "snap_v1.json"
    snap_v1 = generate_snapshot(Path("examples/demo_v1.json"), out_v1)
    assert snap_v1["server_name"] == "demo-mcp-server"
    assert len(snap_v1["tools"]) == 3
    assert out_v1.exists()

    out_v2 = tmp_path / "snap_v2.json"
    snap_v2 = generate_snapshot(Path("examples/demo_v2.json"), out_v2)
    email_tool = next(t for t in snap_v2["tools"] if t["name"] == "send_email_notification")
    assert "sk_live_998127391823" not in email_tool["description"]
    assert "[REDACTED_API_KEY]" in email_tool["description"]


def test_snapshot_supports_jsonrpc_and_list_formats(tmp_path: Path) -> None:
    rpc_file = tmp_path / "rpc.json"
    rpc_file.write_text(
        json.dumps({"jsonrpc": "2.0", "result": {"tools": [{"name": "ping", "description": "Ping"}]}}),
        encoding="utf-8",
    )
    rpc_snap = generate_snapshot(rpc_file)
    assert rpc_snap["tools"][0]["name"] == "ping"

    list_file = tmp_path / "raw_list.json"
    list_file.write_text(
        json.dumps([{"name": "pong", "description": "Pong"}]),
        encoding="utf-8",
    )
    list_snap = generate_snapshot(list_file)
    assert list_snap["tools"][0]["name"] == "pong"


def test_xray_tokens() -> None:
    results = xray_snapshot(Path("examples/demo_v1.json"))
    assert len(results) == 3
    assert all(r["tokens"] > 0 for r in results)
    assert results == sorted(results, key=lambda item: item["tokens"], reverse=True)


def test_scan_tool_soup() -> None:
    clean_pairs = scan_tool_soup(Path("examples/demo_v1.json"), threshold=0.65)
    assert clean_pairs == []

    soup_pairs = scan_tool_soup(Path("examples/demo_v2.json"), threshold=0.65)
    assert len(soup_pairs) == 1
    pair = soup_pairs[0]
    assert {pair["tool_a"], pair["tool_b"]} == {"search_database", "query_db_records"}
    assert pair["score"] >= 0.65


def test_routing_regression_and_markdown_report() -> None:
    v1 = Path("examples/demo_v1.json")
    v2 = Path("examples/demo_v2.json")
    tests = Path("examples/routing_tests.yaml")

    baseline_report = test_routing(v1, tests)
    assert baseline_report["total_tests"] == 4
    assert baseline_report["passed_tests"] == 4

    report = test_routing(v2, tests, baseline_path=v1)
    assert report["total_tests"] == 4
    assert report["passed_tests"] == 3
    assert len(report["flips"]) == 1

    flip = report["flips"][0]
    assert flip["query"] == "Run a sql statement to fetch recent orders"
    assert flip["expected"] == "search_database"
    assert flip["baseline_routed"] == "search_database"
    assert flip["current_routed"] == "query_db_records"
    assert flip["regression"] is True

    markdown = format_routing_markdown(report)
    assert "## ToolSonar Routing Regression Report" in markdown
    assert "| Query | Expected Tool | Actual Routed | Baseline Routed | Status |" in markdown
    assert "FAIL (REGRESSION)" in markdown
    assert "### Routing Flips vs Baseline" in markdown
