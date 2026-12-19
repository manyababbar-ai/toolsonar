"""Redactor plugin for cloud and LLM provider secret keys."""

from __future__ import annotations

import re

_PLACEHOLDER = "[REDACTED_CLOUD_KEY]"

_PATTERNS = (
    # OpenAI and Anthropic keys, including newer prefixed formats.
    re.compile(r"\bsk-(?:proj|ant|svcacct|admin|org)-[A-Za-z0-9_-]{4,}(?![A-Za-z0-9_-])"),
    # Legacy OpenAI-style keys that use hyphens rather than sk_live/sk_test.
    re.compile(r"\bsk-[A-Za-z0-9]{16,}(?![A-Za-z0-9])"),
    # GitHub fine-grained personal access tokens.
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{6,}(?![A-Za-z0-9_])"),
    # GitHub classic personal access tokens and related OAuth/service tokens.
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{6,}(?![A-Za-z0-9])"),
    # AWS access key IDs.
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{8,}(?![A-Z0-9])"),
)


def redact_sensitive_data(text: str) -> str:
    """Scrub cloud and LLM provider secret keys with a deterministic placeholder."""
    if not isinstance(text, str):
        return text

    redacted = text
    for pattern in _PATTERNS:
        redacted = pattern.sub(_PLACEHOLDER, redacted)
    return redacted
