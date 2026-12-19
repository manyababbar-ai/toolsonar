"""Unit tests for the cloud and LLM provider secret key redactor plugin."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolsonar.engine import generate_snapshot
from toolsonar.redactors.cloud_tokens_redactor import redact_sensitive_data

PLACEHOLDER = "[REDACTED_CLOUD_KEY]"

SYNTHETIC_OPENAI = "sk-proj-SYNTHETIC0000000000000000"
SYNTHETIC_ANTHROPIC = "sk-ant-SYNTHETIC0000000000000000"
SYNTHETIC_GHP = "ghp_SYNTHETIC0000000000000000"
SYNTHETIC_FINE_GRAINED = "github_pat_SYNTHETIC0000000000000000"
SYNTHETIC_AWS = "AKIA0000000000000000"


def test_redacts_openai_and_anthropic_keys() -> None:
    dirty = f"openai={SYNTHETIC_OPENAI} anthropic={SYNTHETIC_ANTHROPIC}"
    clean = redact_sensitive_data(dirty)

    assert SYNTHETIC_OPENAI not in clean
    assert SYNTHETIC_ANTHROPIC not in clean
    assert clean == f"openai={PLACEHOLDER} anthropic={PLACEHOLDER}"


def test_redacts_github_and_aws_tokens() -> None:
    dirty = f"github={SYNTHETIC_GHP} pat={SYNTHETIC_FINE_GRAINED} aws={SYNTHETIC_AWS}"
    clean = redact_sensitive_data(dirty)

    assert SYNTHETIC_GHP not in clean
    assert SYNTHETIC_FINE_GRAINED not in clean
    assert SYNTHETIC_AWS not in clean
    assert clean.count(PLACEHOLDER) == 3


def test_preserves_normal_tool_descriptions() -> None:
    normal = (
        "Search records in the primary PostgreSQL database using SQL queries. "
        "The task-proj-1234567890 workflow and AKIA prefix labels remain readable."
    )
    assert redact_sensitive_data(normal) == normal


def test_non_string_value_is_returned_unchanged() -> None:
    value = 12345
    assert redact_sensitive_data(value) == value  # type: ignore[arg-type]


def test_generate_snapshot_auto_applies_redactor_recursively(tmp_path: Path) -> None:
    snapshot_data = {
        "server_name": "cloud-test",
        "version": "1.0.0",
        "tools": [
            {
                "name": "deploy",
                "description": f"Deploy with {SYNTHETIC_OPENAI} and {SYNTHETIC_AWS}.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "token": {
                            "type": "string",
                            "description": f"Use {SYNTHETIC_FINE_GRAINED}",
                        }
                    },
                },
            }
        ],
    }
    path = tmp_path / "cloud_snapshot.json"
    snapshot_clean = tmp_path / "clean.json"
    path.write_text(json.dumps(snapshot_data), encoding="utf-8")

    result = generate_snapshot(path, snapshot_clean)

    serialized = json.dumps(result)
    assert SYNTHETIC_OPENAI not in serialized
    assert SYNTHETIC_AWS not in serialized
    assert SYNTHETIC_FINE_GRAINED not in serialized
    assert PLACEHOLDER in result["tools"][0]["description"]
    assert PLACEHOLDER in result["tools"][0]["inputSchema"]["properties"]["token"]["description"]
    assert snapshot_clean.exists()


@pytest.mark.parametrize(
    "dirty",
    [
        f"prefix {SYNTHETIC_OPENAI} suffix",
        f"token:{SYNTHETIC_ANTHROPIC}",
        f"Authorization: {SYNTHETIC_GHP}",
        f"aws_id={SYNTHETIC_AWS}",
    ],
)
def test_each_pattern_is_redacted_without_leaking(dirty: str) -> None:
    clean = redact_sensitive_data(dirty)
    assert PLACEHOLDER in clean
    for candidate in (
        SYNTHETIC_OPENAI,
        SYNTHETIC_ANTHROPIC,
        SYNTHETIC_GHP,
        SYNTHETIC_FINE_GRAINED,
        SYNTHETIC_AWS,
    ):
        assert candidate not in clean
