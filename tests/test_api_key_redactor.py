"""Regression tests for Stripe-style synthetic API key redaction."""

from __future__ import annotations

from toolsonar.redactors.api_key_redactor import redact_sensitive_data


def test_redacts_full_stripe_key_with_underscores() -> None:
    dirty = "Legacy demo token sk_live_synthetic_fintech_0001"
    clean = redact_sensitive_data(dirty)

    assert clean == "Legacy demo token [REDACTED_API_KEY]"
    assert "sk_live_synthetic_fintech_0001" not in clean
    assert "_fintech_0001" not in clean


def test_redacts_test_mode_stripe_key_with_underscores() -> None:
    dirty = "token=sk_test_synthetic_billing_0002;"
    clean = redact_sensitive_data(dirty)

    assert clean == "token=[REDACTED_API_KEY];"
    assert "synthetic_billing_0002" not in clean
