"""Default zero-dependency BM25 routing backend."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from rank_bm25 import BM25Okapi

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
        "you",
    }
)


class PositiveBM25(BM25Okapi):
    """BM25Okapi variant with Lucene-style non-negative IDF for small tool corpora."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))


# Backward-compatible names used by existing internal imports.
_PositiveBM25 = PositiveBM25


def tokenize(text: str) -> list[str]:
    """Tokenize text into normalized lowercase terms suitable for small-corpus BM25."""
    raw_terms = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [term for term in raw_terms if term not in _STOPWORDS]
    terms = filtered if filtered else raw_terms

    normalized: list[str] = []
    for term in terms:
        if len(term) > 4 and term.endswith("ies"):
            normalized.append(term[:-3] + "y")
        elif len(term) > 3 and term.endswith("s") and not term.endswith("ss"):
            normalized.append(term[:-1])
        else:
            normalized.append(term)
    return normalized


_tokenize = tokenize


def _tool_text(tool: dict[str, Any]) -> str:
    return f"{tool.get('name', '')} {tool.get('description', '')}"


def _tool_description(tool: dict[str, Any]) -> str:
    return str(tool.get("description", ""))


class BM25Backend:
    """Default offline BM25 routing and confusable-pair scoring backend."""

    name = "bm25"

    def score_tools(
        self,
        tools: Sequence[dict[str, Any]],
        query: str,
    ) -> list[float]:
        if not tools:
            return []
        tool_docs = [tokenize(_tool_text(tool)) for tool in tools]
        if not any(tool_docs):
            return [0.0 for _ in tools]
        bm25 = PositiveBM25(tool_docs)
        scores = bm25.get_scores(tokenize(query))
        return [float(score) for score in scores]

    def _all_pair_scores(
        self,
        tools: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if len(tools) < 2:
            return []
        corpus = [tokenize(_tool_description(tool)) for tool in tools]
        if not any(corpus):
            return []
        bm25 = PositiveBM25(corpus)
        all_scores = [bm25.get_scores(tokens) if tokens else None for tokens in corpus]

        rows: list[dict[str, Any]] = []
        for i, tool_a in enumerate(tools):
            scores_a = all_scores[i]
            if scores_a is None or scores_a[i] <= 0:
                sym_norm = 0.0
                raw_score = 0.0
            else:
                sym_norm = 0.0
                raw_score = 0.0
            for j in range(i + 1, len(tools)):
                scores_b = all_scores[j]
                if (
                    scores_a is not None
                    and scores_a[i] > 0
                    and scores_b is not None
                    and scores_b[j] > 0
                ):
                    norm_ab = float(scores_a[j] / scores_a[i])
                    norm_ba = float(scores_b[i] / scores_b[j])
                    sym_norm = 0.5 * (norm_ab + norm_ba)
                    raw_score = 0.5 * (float(scores_a[j]) + float(scores_b[i]))
                tool_b = tools[j]
                name_a = str(tool_a.get("name", "unnamed"))
                name_b = str(tool_b.get("name", "unnamed"))
                rows.append(
                    {
                        "index_a": i,
                        "index_b": j,
                        "tool_a": name_a,
                        "tool_b": name_b,
                        "score": round(sym_norm, 3),
                        "raw_score": round(raw_score, 3),
                        "reason": (
                            f"High description overlap between '{name_a}' and '{name_b}'."
                        ),
                    }
                )
        return rows

    def score_pairs(
        self,
        tools: Sequence[dict[str, Any]],
        threshold: float = 0.65,
    ) -> list[dict[str, Any]]:
        pairs: list[dict[str, Any]] = []
        for row in self._all_pair_scores(tools):
            if row["score"] < threshold or row["raw_score"] <= 0:
                continue
            pairs.append(
                {
                    "tool_a": row["tool_a"],
                    "tool_b": row["tool_b"],
                    "score": row["score"],
                    "raw_score": row["raw_score"],
                    "reason": row["reason"],
                }
            )
        pairs.sort(key=lambda pair: pair["score"], reverse=True)
        return pairs
