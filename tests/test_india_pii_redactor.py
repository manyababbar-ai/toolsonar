"""Unit tests for the India PII redactor plugin."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolsonar.engine import generate_snapshot
from toolsonar.redactors.india_pii_redactor import redact_sensitive_data


def test_redacts_synthetic_pan() -> None:
    clean = redact_sensitive_data("Customer PAN ABCDE1234F is on file.")
    assert clean == "Customer PAN [REDACTED_PAN] is on file."


def test_redacts_synthetic_gstin_without_leaving_pan() -> None:
    clean = redact_sensitive_data("GSTIN 27ABCDE1234F1Z5 verified.")
    assert clean == "GSTIN [REDACTED_GSTIN] verified."
    assert "[REDACTED_PAN]" not in clean


@pytest.mark.parametrize(
    "vpa",
    [
        "synthetic.user@okaxis",
        "synthetic@ybl",
        "synthetic.pay@paytm",
        "synthetic_1@upi",
        "synthetic-2@oksbi",
        "UPPER.CASE@OKAXIS",
    ],
)
def test_redacts_common_upi_handles(vpa: str) -> None:
    clean = redact_sensitive_data(f"Pay to {vpa} today.")
    assert clean == "Pay to [REDACTED_UPI] today."
    assert vpa not in clean


def test_preserves_normal_text_and_standard_domain_emails() -> None:
    normal = (
        "Send a summary to support@example.com or user@company.org. "
        "Invoice number 1234567890 and normal description text stay unchanged."
    )
    assert redact_sensitive_data(normal) == normal
    assert redact_sensitive_data("user@okaxis.com") == "user@okaxis.com"


def test_non_string_value_is_returned_unchanged() -> None:
    value = 12345
    assert redact_sensitive_data(value) == value  # type: ignore[arg-type]


def test_generate_snapshot_auto_applies_india_redactor_recursively(tmp_path: Path) -> None:
    snapshot_data = {
        "server_name": "india-test",
        "version": "1.0.0",
        "tools": [
            {
                "name": "verify_customer",
                "description": "Verify PAN ABCDE1234F and GSTIN 27ABCDE1234F1Z5.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "payment": {
                            "type": "string",
                            "description": "UPI ID synthetic.user@okaxis",
                        }
                    },
                },
            }
        ],
    }
    path = tmp_path / "india_snapshot.json"
    path.write_text(json.dumps(snapshot_data), encoding="utf-8")

    result = generate_snapshot(path)

    serialized = json.dumps(result)
    assert "ABCDE1234F" not in serialized
    assert "27ABCDE1234F1Z5" not in serialized
    assert "synthetic.user@okaxis" not in serialized
    assert "[REDACTED_PAN]" in result["tools"][0]["description"]
    assert "[REDACTED_GSTIN]" in result["tools"][0]["description"]
    assert (
        "[REDACTED_UPI]"
        in result["tools"][0]["inputSchema"]["properties"]["payment"]["description"]
    )
