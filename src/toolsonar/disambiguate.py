"""Read-only BM25 token attribution for confusable tool pairs and routing flips."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from toolsonar.engine import (
    _PositiveBM25,
    _tokenize,
    scan_tool_soup,
    test_routing,
)

_BM25_K1 = 1.5
_BM25_B = 0.75


def _document_term_contributions(
    query_tokens: list[str],
    doc_tokens: list[str],
    bm25: _PositiveBM25,
) -> dict[str, float]:
    """Compute each query term's BM25 contribution to one document score."""
    doc_tf = Counter(doc_tokens)
    query_tf = Counter(query_tokens)
    doc_len = len(doc_tokens)
    avgdl = bm25.avgdl or 1.0
    contributions: dict[str, float] = {}
    for term, query_count in query_tf.items():
        tf = doc_tf.get(term, 0)
        if tf <= 0:
            continue
        idf = float(bm25.idf.get(term, 0.0))
        denom = tf + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * doc_len / avgdl)
        score = idf * (tf * (_BM25_K1 + 1.0) / denom) * query_count
        contributions[term] = score
    return contributions


def _surface_labels(texts: list[str]) -> dict[str, str]:
    """Map normalized BM25 terms back to readable original surface forms."""
    frequencies: dict[str, Counter[str]] = {}
    for text in texts:
        for raw in re.findall(r"[a-z0-9]+", text.lower()):
            normalized = _tokenize(raw)
            if len(normalized) != 1:
                continue
            frequencies.setdefault(normalized[0], Counter())[raw] += 1
    labels: dict[str, str] = {}
    for normalized, counts in frequencies.items():
        labels[normalized] = max(
            counts.items(), key=lambda item: (item[1], len(item[0]), item[0])
        )[0]
    return labels


def _shared_term_scores(
    tokens_a: list[str],
    tokens_b: list[str],
    bm25: _PositiveBM25,
    texts: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Rank terms shared by two tool documents by combined BM25 contribution."""
    a_to_b = _document_term_contributions(tokens_a, tokens_b, bm25)
    b_to_a = _document_term_contributions(tokens_b, tokens_a, bm25)
    shared = set(a_to_b) & set(b_to_a)
    labels = _surface_labels(texts or [])
    ranked = sorted(
        (
            {
                "term": labels.get(term, term),
                "normalized_term": term,
                "score": round(a_to_b[term] + b_to_a[term], 4),
            }
            for term in shared
        ),
        key=lambda item: (-item["score"], item["normalized_term"]),
    )
    return ranked


def _explanation_hint(tool_a: str, tool_b: str, terms: list[dict[str, Any]]) -> str:
    if not terms:
        return f"'{tool_a}' and '{tool_b}' share no high-weight description terms."
    top_terms = ", ".join(item["term"] for item in terms[:4])
    return (
        f"Differentiate '{tool_a}' and '{tool_b}' by replacing shared terms "
        f"({top_terms}) with tool-specific vocabulary."
    )


def explain_confusable_pairs(
    snapshot_path: str | Path,
    threshold: float = 0.65,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Explain which shared BM25 terms drive each confusable tool pair."""
    pairs = scan_tool_soup(snapshot_path, threshold=threshold)
    if not pairs:
        return []

    data = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    tools = data.get("tools", [])
    corpus = [_tokenize(tool.get("description", "")) for tool in tools]
    if not any(corpus):
        return []
    bm25 = _PositiveBM25(corpus)
    index_by_name = {
        str(tool.get("name", "unnamed")): index for index, tool in enumerate(tools)
    }

    explanations: list[dict[str, Any]] = []
    for pair in pairs:
        name_a = pair["tool_a"]
        name_b = pair["tool_b"]
        idx_a = index_by_name.get(name_a)
        idx_b = index_by_name.get(name_b)
        if idx_a is None or idx_b is None:
            continue
        cross_texts = [
            f"{name_a} {tools[idx_a].get('description', '')}",
            f"{name_b} {tools[idx_b].get('description', '')}",
        ]
        terms = _shared_term_scores(
            corpus[idx_a], corpus[idx_b], bm25, texts=cross_texts
        )[:top_n]
        explanations.append(
            {
                "tool_a": name_a,
                "tool_b": name_b,
                "score": pair["score"],
                "shared_terms": terms,
                "hint": _explanation_hint(name_a, name_b, terms),
            }
        )
    return explanations


def explain_routing_flips(
    snapshot_path: str | Path,
    tests_path: str | Path,
    baseline_path: str | Path | None = None,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Explain shared BM25 terms behind routing flips against a baseline snapshot."""
    report = test_routing(snapshot_path, tests_path, baseline_path=baseline_path)
    flips = report.get("flips", [])
    if not flips:
        return []

    current_data = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    current_tools = current_data.get("tools", [])
    current_corpus = [
        _tokenize(f"{tool.get('name', '')} {tool.get('description', '')}")
        for tool in current_tools
    ]
    if not any(current_corpus):
        return []
    bm25 = _PositiveBM25(current_corpus)
    current_by_name = {
        str(tool.get("name", "unnamed")): index for index, tool in enumerate(current_tools)
    }
    current_texts = [
        f"{tool.get('name', '')} {tool.get('description', '')}" for tool in current_tools
    ]

    baseline_corpus: list[list[str]] = []
    baseline_by_name: dict[str, int] = {}
    baseline_texts: list[str] = []
    if baseline_path is not None:
        base_tools = json.loads(Path(baseline_path).read_text(encoding="utf-8")).get(
            "tools", []
        )
        baseline_corpus = [
            _tokenize(f"{tool.get('name', '')} {tool.get('description', '')}")
            for tool in base_tools
        ]
        baseline_texts = [
            f"{tool.get('name', '')} {tool.get('description', '')}" for tool in base_tools
        ]
        baseline_by_name = {
            str(tool.get("name", "unnamed")): index for index, tool in enumerate(base_tools)
        }

    explanations: list[dict[str, Any]] = []
    for flip in flips:
        baseline_name = str(flip.get("baseline_routed", ""))
        current_name = str(flip.get("current_routed", ""))
        current_idx = current_by_name.get(current_name)
        baseline_idx = baseline_by_name.get(baseline_name)

        tokens_current = current_corpus[current_idx] if current_idx is not None else []
        if baseline_idx is not None and baseline_idx < len(baseline_corpus):
            tokens_baseline = baseline_corpus[baseline_idx]
        elif baseline_name in current_by_name:
            tokens_baseline = current_corpus[current_by_name[baseline_name]]
        else:
            tokens_baseline = []

        cross_texts: list[str] = []
        if current_idx is not None:
            cross_texts.append(current_texts[current_idx])
        if baseline_idx is not None and baseline_idx < len(baseline_texts):
            cross_texts.append(baseline_texts[baseline_idx])
        elif baseline_name in current_by_name:
            cross_texts.append(current_texts[current_by_name[baseline_name]])
        terms = _shared_term_scores(
            tokens_current, tokens_baseline, bm25, texts=cross_texts
        )[:top_n]
        explanations.append(
            {
                "query": flip["query"],
                "expected_tool": flip.get("expected", ""),
                "baseline_routed": baseline_name,
                "current_routed": current_name,
                "regression": bool(flip.get("regression", False)),
                "shared_terms": terms,
                "hint": _explanation_hint(baseline_name, current_name, terms),
            }
        )
    return explanations
