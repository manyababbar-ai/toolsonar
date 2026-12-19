"""Standard redactor plugin for synthetic API keys, bearer tokens, and Aadhaar IDs."""

import re

from toolsonar.redactors.eu_us_pii_redactor import _IBAN_PATTERN

_API_KEY_PATTERN = re.compile(
    r"(sk_(?:live|test)_[a-zA-Z0-9]+|Bearer\s+[a-zA-Z0-9\-\._~\+\/]+=*)"
)
_GENERIC_KEY_PATTERN = re.compile(
    r"(api[_-]?key\s*[:=]\s*['\"]?[a-zA-Z0-9\-_]{16,}['\"]?)",
    flags=re.IGNORECASE,
)
# Match 12-digit Aadhaar-format IDs. A replacement callback skips matches that
# are inside a spaced IBAN so the EU/US redactor can handle the whole IBAN.
_AADHAAR_PATTERN = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b(?!\s?\d)")


def _redact_aadhaar(text: str, match: re.Match[str]) -> str:
    """Redact a standalone Aadhaar ID while preserving IBAN digit groups."""
    if any(
        iban.start() <= match.start() and match.end() <= iban.end()
        for iban in _IBAN_PATTERN.finditer(text)
    ):
        return match.group(0)
    return "[REDACTED_AADHAAR]"


def redact_sensitive_data(text: str) -> str:
    """Scrub synthetic API keys, bearer tokens, and 12-digit Aadhaar-format IDs."""
    if not isinstance(text, str):
        return text

    text = _API_KEY_PATTERN.sub("[REDACTED_API_KEY]", text)
    text = _GENERIC_KEY_PATTERN.sub("api_key=[REDACTED]", text)
    text = _AADHAAR_PATTERN.sub(lambda match: _redact_aadhaar(text, match), text)
    return text
