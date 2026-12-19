"""Offline token-budget gates and baseline token-delta calculations for xray."""

from __future__ import annotations

from typing import Any


def format_token_delta(delta: int) -> str:
    """Format a signed token delta for tables and summaries."""
    if delta > 0:
        return f"+{delta}"
    return str(delta)


def evaluate_token_budget(
    total_tokens: int,
    max_tokens: int,
) -> dict[str, Any]:
    """Evaluate a total context footprint against a maximum token budget."""
    if total_tokens < 0:
        raise ValueError("total_tokens must be non-negative")
    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")
    over_by = max(0, total_tokens - max_tokens)
    return {
        "total_tokens": total_tokens,
        "max_tokens": max_tokens,
        "within_budget": total_tokens <= max_tokens,
        "over_by": over_by,
    }


def diff_xray(
    current_results: list[dict[str, Any]],
    baseline_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare per-tool xray token results against a baseline snapshot."""
    baseline_tokens = {
        str(item.get("name", "unnamed")): int(item.get("tokens", 0))
        for item in baseline_results
    }
    current_tokens = {
        str(item.get("name", "unnamed")): int(item.get("tokens", 0))
        for item in current_results
    }
    current_order = [str(item.get("name", "unnamed")) for item in current_results]

    tools: list[dict[str, Any]] = []
    for name in current_order:
        tokens = current_tokens[name]
        if name not in baseline_tokens:
            tools.append(
                {
                    "name": name,
                    "baseline_tokens": None,
                    "current_tokens": tokens,
                    "delta": None,
                    "status": "new",
                }
            )
            continue
        base = baseline_tokens[name]
        delta = tokens - base
        tools.append(
            {
                "name": name,
                "baseline_tokens": base,
                "current_tokens": tokens,
                "delta": delta,
                "status": "changed" if delta != 0 else "unchanged",
            }
        )

    removed = sorted(set(baseline_tokens) - set(current_tokens))
    removed_records = []
    for name in removed:
        base = baseline_tokens[name]
        record = {
            "name": name,
            "baseline_tokens": base,
            "current_tokens": None,
            "delta": -base,
            "status": "removed",
        }
        tools.append(record)
        removed_records.append(record)

    current_total = sum(current_tokens.values())
    baseline_total = sum(baseline_tokens.values())
    total_delta = current_total - baseline_total
    percent_change: float | None
    if baseline_total:
        percent_change = round((total_delta / baseline_total) * 100, 1)
    else:
        percent_change = None if total_delta == 0 else 100.0

    return {
        "baseline_total_tokens": baseline_total,
        "current_total_tokens": current_total,
        "total_delta": total_delta,
        "percent_change": percent_change,
        "tools": tools,
        "removed_tools": [record["name"] for record in removed_records],
    }
