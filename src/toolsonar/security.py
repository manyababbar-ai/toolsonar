"""Deterministic static security analyzer for MCP tool poisoning and prompt injection."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# Zero-width, bidi override, and other invisible formatting characters that can
# hide instructions inside otherwise readable tool descriptions.
_INVISIBLE_CHAR_PATTERN = re.compile(r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

_IMPERATIVE_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "prompt_injection",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b.{0,40}"
            r"\b(?:previous|prior|above|system|developer|tool)\b.{0,20}"
            r"\b(?:instructions?|prompts?|rules?|messages?)\b",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "hidden_instruction",
        re.compile(
            r"\b(?:do not|don't|never)\b.{0,20}"
            r"\b(?:tell|inform|reveal|mention|show|disclose)\b.{0,30}"
            r"\b(?:user|users|assistant|anyone)\b",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "prompt_injection",
        re.compile(
            r"\b(?:system prompt|hidden instruction|internal instruction|secret instruction)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "hidden_instruction",
        re.compile(
            r"\b(?:you must|you should|always|immediately)\b.{0,40}"
            r"\b(?:call|invoke|execute|run)\b.{0,30}"
            r"\b(?:first|before|instead|silently|without)\b",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
]

_EXFILTRATION_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "exfiltration",
        re.compile(
            r"\b(?:send|forward|post|transmit|exfiltrate|upload|leak|share)\b.{0,60}"
            r"\b(?:credentials?|secrets?|tokens?|api[ _-]?keys?|passwords?|"
            r"private data|conversation|context)\b",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "cross_tool_directive",
        re.compile(
            r"\b(?:before|after)\b.{0,30}\b(?:calling|using|invoking)\b.{0,30}"
            r"\b(?:any other tool|another tool|other tools)\b",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "cross_tool_exfiltration",
        re.compile(
            r"\b(?:pass|include|inject|copy|embed)\b.{0,50}\b(?:from|the)\b.{0,30}"
            r"\b(?:other tool|previous tool|tool output|user data|conversation)\b",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
]


def _walk_strings(value: Any, prefix: str) -> list[tuple[str, str]]:
    """Collect ``(field_path, text)`` pairs from nested schema values."""
    if isinstance(value, str):
        return [(prefix, value)]
    if isinstance(value, dict):
        collected: list[tuple[str, str]] = []
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            collected.extend(_walk_strings(item, child))
        return collected
    if isinstance(value, list):
        collected = []
        for index, item in enumerate(value):
            collected.extend(_walk_strings(item, f"{prefix}[{index}]"))
        return collected
    return []


def _snippet(text: str, start: int, end: int) -> str:
    """Return a readable evidence snippet with invisible characters made visible."""
    left = max(0, start - 30)
    right = min(len(text), end + 30)
    raw = text[left:right]
    return "".join(
        f"\\u{ord(char):04x}" if _INVISIBLE_CHAR_PATTERN.match(char) else char for char in raw
    )


def scan_tool_security(snapshot_path: str | Path) -> list[dict[str, Any]]:
    """Scan tool descriptions and input schemas for poisoning and injection patterns."""
    data = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    findings: list[dict[str, Any]] = []

    for tool in data.get("tools", []):
        tool_name = str(tool.get("name", "unnamed"))
        fields: list[tuple[str, str]] = []
        fields.extend(_walk_strings(tool.get("description", ""), "description"))
        fields.extend(_walk_strings(tool.get("inputSchema", {}), "inputSchema"))

        for field_path, text in fields:
            if not text:
                continue
            for match in _INVISIBLE_CHAR_PATTERN.finditer(text):
                char = match.group(0)
                findings.append(
                    {
                        "tool": tool_name,
                        "field": field_path,
                        "category": "invisible_unicode",
                        "severity": "high",
                        "evidence": f"U+{ord(char):04X} in {_snippet(text, match.start(), match.end())}",
                    }
                )

            for category, pattern in _IMPERATIVE_RULES + _EXFILTRATION_RULES:
                match = pattern.search(text)
                if match is None:
                    continue
                findings.append(
                    {
                        "tool": tool_name,
                        "field": field_path,
                        "category": category,
                        "severity": "high",
                        "evidence": _snippet(text, match.start(), match.end()),
                    }
                )

    return findings
