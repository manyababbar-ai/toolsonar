"""Redactor plugin for EU IBANs, US SSNs, and email addresses."""

from __future__ import annotations

import re

_IBAN_COUNTRIES = (
    "AD|AE|AL|AT|AZ|BA|BE|BG|BH|BR|BY|CH|CR|CY|CZ|DE|DK|DO|EE|ES|FI|FO|FR|GB|"
    "GE|GI|GL|GR|GT|HR|HU|IE|IL|IQ|IS|IT|JO|KW|KZ|LB|LC|LI|LT|LU|LV|MC|MD|ME|"
    "MK|MR|MT|MU|NL|NO|PK|PL|PS|PT|QA|RO|RS|SA|SC|SE|SI|SK|SM|ST|TL|TN|TR|UA|"
    "VA|VG|XK"
)
_IBAN_PATTERN = re.compile(
    rf"\b(?:{_IBAN_COUNTRIES})[0-9]{{2}}"
    r"(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b",
    flags=re.IGNORECASE,
)
_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def redact_sensitive_data(text: str) -> str:
    """Scrub EU IBANs, US SSNs, and email addresses with deterministic placeholders."""
    if not isinstance(text, str):
        return text

    redacted = _IBAN_PATTERN.sub("[REDACTED_IBAN]", text)
    redacted = _SSN_PATTERN.sub("[REDACTED_SSN]", redacted)
    redacted = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", redacted)
    return redacted
