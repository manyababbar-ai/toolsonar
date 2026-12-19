"""Standard redactor plugin for synthetic API keys, bearer tokens, and Aadhaar IDs."""

import re

_API_KEY_PATTERN = re.compile(
    r"(sk_(?:live|test)_[a-zA-Z0-9_-]+|Bearer\s+[a-zA-Z0-9\-\._~\+\/]+=*)"
)
_GENERIC_KEY_PATTERN = re.compile(
    r"(api[_-]?key\s*[:=]\s*['\"]?[a-zA-Z0-9\-_]{16,}['\"]?)",
    flags=re.IGNORECASE,
)
_AADHAAR_PATTERN = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")


def redact_sensitive_data(text: str) -> str:
    """Scrub synthetic API keys, bearer tokens, and 12-digit Aadhaar-format IDs."""
    if not isinstance(text, str):
        return text

    text = _API_KEY_PATTERN.sub("[REDACTED_API_KEY]", text)
    text = _GENERIC_KEY_PATTERN.sub("api_key=[REDACTED]", text)
    text = _AADHAAR_PATTERN.sub("[REDACTED_AADHAAR]", text)
    return text
