"""Unit tests for the EU/US PII redactor plugin."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolsonar.engine import generate_snapshot
from toolsonar.redactors.eu_us_pii_redactor import redact_sensitive_data


def test_redacts_synthetic_ibans_spaced_and_compact() -> None:
    spaced = "IBAN DE89 3704 0044 0532 0130 00 on file."
    compact = "IBAN GB29NWBK60161331926819 on file."

    assert redact_sensitive_data(spaced) == "IBAN [REDACTED_IBAN] on file."
    assert redact_sensitive_data(compact) == "IBAN [REDACTED_IBAN] on file."


def test_redacts_synthetic_us_ssn() -> None:
    clean = redact_sensitive_data("SSN 123-45-6789 should not be stored.")
    assert clean == "SSN [REDACTED_SSN] should not be stored."


def test_redacts_email_addresses() -> None:
    clean = redact_sensitive_data(
        "Contact synthetic.user@example.com or ops@example.org for help."
    )
    assert clean == "Contact [REDACTED_EMAIL] or [REDACTED_EMAIL] for help."


def test_preserves_normal_text_and_boundary_cases() -> None:
    normal = (
        "Order 1234567890 shipped on 2026-12-18 to a local warehouse. "
        "Reference AB12CD34EF56 and short code 123-45-678 are not IBANs or SSNs."
    )
    assert redact_sensitive_data(normal) == normal


def test_non_string_value_is_returned_unchanged() -> None:
    value = 12345
    assert redact_sensitive_data(value) == value  # type: ignore[arg-type]


def test_generate_snapshot_auto_applies_eu_us_redactor_recursively(tmp_path: Path) -> None:
    snapshot_data = {
        "server_name": "pii-test",
        "version": "1.0.0",
        "tools": [
            {
                "name": "submit_profile",
                "description": "Store IBAN DE89 3704 0044 0532 0130 00 and SSN 123-45-6789.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "email": {
                            "type": "string",
                            "description": "Owner synthetic.user@example.com",
                        }
                    },
                },
            }
        ],
    }
    path = tmp_path / "pii_snapshot.json"
    snapshot_clean = tmp_path / "clean.json"
    path.write_text(json.dumps(snapshot_data), encoding="utf-8")

    result = generate_snapshot(path, snapshot_clean)

    serialized = json.dumps(result)
    assert "DE89 3704 0044 0532 0130 00" not in serialized
    assert "123-45-6789" not in serialized
    assert "synthetic.user@example.com" not in serialized
    assert "[REDACTED_IBAN]" in result["tools"][0]["description"]
    assert "[REDACTED_SSN]" in result["tools"][0]["description"]
    assert (
        "[REDACTED_EMAIL]"
        in result["tools"][0]["inputSchema"]["properties"]["email"]["description"]
    )
    assert snapshot_clean.exists()


@pytest.mark.parametrize(
    "dirty,expected",
    [
        ("DE89 3704 0044 0532 0130 00", "[REDACTED_IBAN]"),
        ("123-45-6789", "[REDACTED_SSN]"),
        ("person@example.net", "[REDACTED_EMAIL]"),
    ],
)
def test_each_pattern_is_redacted(dirty: str, expected: str) -> None:
    assert redact_sensitive_data(dirty) == expected
