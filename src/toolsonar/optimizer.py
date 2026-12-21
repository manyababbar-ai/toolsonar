"""Schema optimization with optional zero-flip routing verification."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import tiktoken
import yaml

from toolsonar.engine import _evaluate_queries

_FILLER_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bin order to\b", re.IGNORECASE), "to"),
    (re.compile(r"\bmake sure to\b", re.IGNORECASE), " "),
    (re.compile(r"\bbe sure to\b", re.IGNORECASE), " "),
    (re.compile(r"\bit is important to note that\b", re.IGNORECASE), " "),
    (re.compile(r"\bnote that\b", re.IGNORECASE), " "),
    (re.compile(r"\bas an ai(?: language model)?\b", re.IGNORECASE), " "),
    (re.compile(r"\bthis tool allows you to\b", re.IGNORECASE), " "),
    (re.compile(r"\bthis tool is designed to\b", re.IGNORECASE), " "),
    (re.compile(r"\byou can use this tool to\b", re.IGNORECASE), " "),
    (re.compile(r"\bplease\b", re.IGNORECASE), " "),
    (re.compile(r"\bkindly\b", re.IGNORECASE), " "),
    (re.compile(r"\bsimply\b", re.IGNORECASE), " "),
    (re.compile(r"\bbasically\b", re.IGNORECASE), " "),
    (re.compile(r"\bactually\b", re.IGNORECASE), " "),
    (re.compile(r"\bjust\b", re.IGNORECASE), " "),
    (re.compile(r"\bdetails\b", re.IGNORECASE), " "),
    (re.compile(r"\ban email message\b", re.IGNORECASE), "an email"),
    (re.compile(r"\brecords and rows\b", re.IGNORECASE), "records"),
]

_NON_ESSENTIAL_SCHEMA_KEYS = frozenset(
    {"title", "example", "examples", "$schema", "$id", "$comment"}
)
_GENERIC_DESCRIPTION_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "for",
        "id",
        "identifier",
        "is",
        "of",
        "or",
        "string",
        "the",
        "this",
        "to",
        "unique",
        "value",
    }
)


class RoutingFlipError(ValueError):
    """Raised when optimization causes routing tests to flip."""

    def __init__(self, flips: list[dict[str, Any]]) -> None:
        self.flips = flips
        queries = ", ".join(str(flip["query"]) for flip in flips[:3])
        super().__init__(f"Optimization caused {len(flips)} routing flip(s): {queries}")


def _token_encoder() -> Any:
    try:
        return tiktoken.encoding_for_model("gpt-4o")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_snapshot_tokens(snapshot: dict[str, Any]) -> int:
    """Count schema tokens using the same per-tool method as xray."""
    enc = _token_encoder()
    return sum(
        len(enc.encode(json.dumps(tool, indent=2)))
        for tool in snapshot.get("tools", [])
    )


def _clean_description(text: str) -> str:
    cleaned = text.strip()
    for pattern, replacement in _FILLER_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"(?<=[.!?])\s*\.", ".", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]
    deduped: list[str] = []
    seen: set[str] = set()
    for sentence in sentences:
        key = sentence.lower().rstrip(".")
        if key in seen:
            continue
        seen.add(key)
        deduped.append(sentence)
    result = " ".join(deduped).strip()
    return re.sub(r"\s+", " ", result)


def _split_words(name: str) -> set[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return {part for part in re.split(r"[^a-zA-Z0-9]+", spaced.lower()) if part}


def _is_redundant_property_description(prop_name: str, description: str) -> bool:
    prop_words = _split_words(prop_name)
    desc_words = set(re.findall(r"[a-z0-9]+", description.lower()))
    meaningful = desc_words - _GENERIC_DESCRIPTION_WORDS
    return meaningful <= prop_words


def _strip_schema_metadata(schema: Any) -> Any:
    if isinstance(schema, dict):
        cleaned: dict[str, Any] = {}
        props = schema.get("properties")
        for key, value in schema.items():
            if key in _NON_ESSENTIAL_SCHEMA_KEYS:
                continue
            cleaned[key] = _strip_schema_metadata(value)
        if isinstance(props, dict) and isinstance(cleaned.get("properties"), dict):
            cleaned_props: dict[str, Any] = {}
            for prop_name, prop_value in cleaned["properties"].items():
                if (
                    isinstance(prop_value, dict)
                    and isinstance(prop_value.get("description"), str)
                    and _is_redundant_property_description(
                        str(prop_name), prop_value["description"]
                    )
                ):
                    prop_value = dict(prop_value)
                    prop_value.pop("description", None)
                cleaned_props[str(prop_name)] = prop_value
            cleaned["properties"] = cleaned_props
        return cleaned
    if isinstance(schema, list):
        return [_strip_schema_metadata(item) for item in schema]
    return schema


def optimize_snapshot_data(
    snapshot: dict[str, Any],
    strip_schema_metadata: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return an optimized snapshot copy and a before/after token savings report."""
    optimized = copy.deepcopy(snapshot)
    tools = optimized.get("tools", [])
    for tool in tools:
        if isinstance(tool.get("description"), str):
            tool["description"] = _clean_description(tool["description"])
        if strip_schema_metadata and isinstance(tool.get("inputSchema"), dict):
            tool["inputSchema"] = _strip_schema_metadata(tool["inputSchema"])

    tokens_before = count_snapshot_tokens(snapshot)
    tokens_after = count_snapshot_tokens(optimized)
    tokens_saved = tokens_before - tokens_after
    percent_reduction = (
        round((tokens_saved / tokens_before) * 100, 1) if tokens_before else 0.0
    )
    report = {
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "tokens_saved": tokens_saved,
        "percent_reduction": percent_reduction,
        "tools_before": len(snapshot.get("tools", [])),
        "tools_after": len(optimized.get("tools", [])),
    }
    return optimized, report


def verify_routing(
    original_snapshot: dict[str, Any],
    optimized_snapshot: dict[str, Any],
    tests_path: str | Path,
) -> list[dict[str, Any]]:
    """Compare routing outcomes before/after optimization and return any flips."""
    tests_data = yaml.safe_load(Path(tests_path).read_text(encoding="utf-8")) or {}
    queries = tests_data.get("tests", [])
    original_results = _evaluate_queries(original_snapshot.get("tools", []), queries)
    optimized_results = _evaluate_queries(optimized_snapshot.get("tools", []), queries)
    flips: list[dict[str, Any]] = []
    for before, after in zip(original_results, optimized_results):
        if before["actual_tool"] == after["actual_tool"]:
            continue
        flips.append(
            {
                "query": after["query"],
                "expected_tool": after["expected_tool"],
                "original_routed": before["actual_tool"],
                "optimized_routed": after["actual_tool"],
                "regression": not after["passed"],
            }
        )
    return flips


def optimize_snapshot_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    tests_path: str | Path | None = None,
    strip_schema_metadata: bool = True,
    abort_on_flip: bool = True,
) -> dict[str, Any]:
    """Optimize a snapshot file without mutating it, optionally verifying routing."""
    source = Path(input_path)
    if output_path is not None and Path(output_path).resolve() == source.resolve():
        raise ValueError(
            "Output path must differ from input path; refusing to overwrite source snapshot"
        )
    original = json.loads(source.read_text(encoding="utf-8"))
    optimized, report = optimize_snapshot_data(
        original, strip_schema_metadata=strip_schema_metadata
    )

    flips: list[dict[str, Any]] = []
    if tests_path is not None:
        flips = verify_routing(original, optimized, tests_path)
    report["routing_flips"] = flips

    should_write = output_path is not None and not (flips and abort_on_flip)
    if output_path is not None and should_write:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(optimized, indent=2) + "\n", encoding="utf-8"
        )
    report["output_written"] = should_write
    if flips and abort_on_flip:
        raise RoutingFlipError(flips)
    return report
