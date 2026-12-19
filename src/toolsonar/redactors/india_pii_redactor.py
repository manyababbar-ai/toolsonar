"""Redactor plugin for Indian financial and tax identifiers (PAN, GSTIN, UPI)."""

from __future__ import annotations

import re

_UPI_PATTERN = re.compile(
    r"\b[A-Za-z0-9._-]+@(?:okaxis|okhdfcbank|okicici|oksbi|ybl|paytm|upi|apl|axl|ibl|jio)\b"
    r"(?!\.[A-Za-z])",
    flags=re.IGNORECASE,
)
_GSTIN_PATTERN = re.compile(
    r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]\b"
)
_PAN_PATTERN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")


def redact_sensitive_data(text: str) -> str:
    """Scrub Indian PAN, GSTIN, and common UPI VPA handles."""
    if not isinstance(text, str):
        return text

    redacted = _UPI_PATTERN.sub("[REDACTED_UPI]", text)
    redacted = _GSTIN_PATTERN.sub("[REDACTED_GSTIN]", redacted)
    redacted = _PAN_PATTERN.sub("[REDACTED_PAN]", redacted)
    return redacted
