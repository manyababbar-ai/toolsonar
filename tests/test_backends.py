"""Tests for pluggable routing backends (BM25 default and optional hybrid RRF)."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from toolsonar.backends import (
    BM25Backend,
    HybridBackend,
    PositiveBM25,
    RoutingBackend,
    resolve_backend,
    tokenize,
)
from toolsonar.cli import app
from toolsonar.engine import scan_tool_soup, test_routing

runner = CliRunner()


class KeywordEmbedder:
    """Deterministic offline embedder based on fixed keyword indicators."""

    dimensions = ("database", "postgresql", "sql", "email", "user", "profile")

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [
            [1.0 if word in text.lower() else 0.0 for word in self.dimensions]
            for text in texts
        ]


def test_backend_protocol_and_resolution() -> None:
    bm25 = resolve_backend("bm25")
    assert isinstance(bm25, RoutingBackend)
    assert isinstance(bm25, BM25Backend)
    assert bm25.name == "bm25"

    custom = KeywordEmbedder()
    hybrid = resolve_backend("hybrid", embedder=custom)
    assert isinstance(hybrid, RoutingBackend)
    assert isinstance(hybrid, HybridBackend)
    assert hybrid.name == "hybrid"
    assert resolve_backend(hybrid) is hybrid
    assert resolve_backend(bm25) is bm25

    with pytest.raises(ValueError, match="Unknown routing backend 'nope'"):
        resolve_backend("nope")
    with pytest.raises(TypeError, match="RoutingBackend instance"):
        resolve_backend(object())  # type: ignore[arg-type]


def test_extracted_bm25_helpers_preserve_engine_exports() -> None:
    from toolsonar.engine import _PositiveBM25, _tokenize

    assert _PositiveBM25 is PositiveBM25
    assert _tokenize is tokenize
    assert tokenize("Find records using SQL queries.") == [
        "find",
        "record",
        "using",
        "sql",
        "query",
    ]
    bm25 = PositiveBM25([["sql", "query"], ["email", "send"]])
    scores = bm25.get_scores(["sql"])
    assert scores[0] > scores[1] >= 0


def test_default_bm25_matches_existing_examples_exactly() -> None:
    assert scan_tool_soup("examples/demo_v1.json") == []

    pairs = scan_tool_soup("examples/demo_v2.json")
    assert pairs == [
        {
            "tool_a": "search_database",
            "tool_b": "query_db_records",
            "score": 0.838,
            "raw_score": 5.88,
            "reason": (
                "High description overlap between 'search_database' and 'query_db_records'."
            ),
        }
    ]

    routing = test_routing(
        "examples/demo_v2.json",
        "examples/routing_tests.yaml",
        baseline_path="examples/demo_v1.json",
    )
    assert routing["total_tests"] == 4
    assert routing["passed_tests"] == 3
    assert routing["flips"] == [
        {
            "query": "Run a sql statement to fetch recent orders",
            "expected": "search_database",
            "baseline_routed": "search_database",
            "current_routed": "query_db_records",
            "regression": True,
        }
    ]
    assert scan_tool_soup("examples/demo_v2.json", backend=BM25Backend()) == pairs
    assert (
        test_routing(
            "examples/demo_v2.json",
            "examples/routing_tests.yaml",
            baseline_path="examples/demo_v1.json",
            backend=BM25Backend(),
        )
        == routing
    )


def test_hybrid_score_tools_uses_embedding_similarity_and_rrf() -> None:
    tools = [
        {
            "name": "send_email_notification",
            "description": "Send an email to a recipient.",
        },
        {
            "name": "search_database",
            "description": "Search database records with SQL.",
        },
    ]
    hybrid = HybridBackend(embedder=KeywordEmbedder())

    scores = hybrid.score_tools(tools, "send email")

    assert len(scores) == len(tools)
    assert scores[0] > scores[1]
    assert all(score > 0 for score in scores)
    assert hybrid.bm25_weight == 1.0
    assert hybrid.vector_weight == 1.0
    assert hybrid.rrf_k == 60


def test_hybrid_score_pairs_returns_bm25_and_vector_components() -> None:
    hybrid = HybridBackend(embedder=KeywordEmbedder(), rrf_k=60)

    pairs = hybrid.score_pairs(
        json.loads(Path("examples/demo_v2.json").read_text(encoding="utf-8"))["tools"]
    )

    top = pairs[0]
    assert {top["tool_a"], top["tool_b"]} == {"search_database", "query_db_records"}
    assert top["score"] == 1.0
    assert top["bm25_score"] == 0.838
    assert top["vector_similarity"] == 1.0
    assert "RRF overlap" in top["reason"]
    assert "description_overlap" in top


def test_hybrid_accepts_callable_embedder_and_validates_vectors() -> None:
    tools = [{"name": "alpha", "description": "one"}, {"name": "beta", "description": "two"}]

    def embed(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "alpha" in text else [0.0, 1.0] for text in texts]

    hybrid = HybridBackend(embedder=embed)
    scores = hybrid.score_tools(tools, "alpha")
    assert len(scores) == 2
    assert scores[0] > scores[1]

    def bad_embed(texts: list[str]) -> list[list[float]]:
        return [[1.0]] * (len(texts) - 1)

    with pytest.raises(ValueError, match="one vector per input text"):
        HybridBackend(embedder=bad_embed).score_tools(tools, "alpha")

    with pytest.raises(ValueError, match="non-empty numeric lists"):
        HybridBackend(embedder=lambda texts: [[] for _ in texts]).score_tools(
            tools, "alpha"
        )


def test_hybrid_missing_optional_dependency_has_clear_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    backend = HybridBackend()
    tools = [{"name": "tool", "description": "demo"}]
    with pytest.raises(RuntimeError, match=r"pip install -e '\.\[embeddings\]'"):
        backend.score_tools(tools, "demo")


def test_hybrid_embedding_class_returns_vectors(monkeypatch) -> None:
    class FakeSentenceTransformer:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def encode(
            self, texts: list[str], normalize_embeddings: bool = False
        ) -> list[list[float]]:
            assert normalize_embeddings is True
            return [[float(len(text)), 1.0] for text in texts]

    fake_module = type(
        "FakeModule",
        (),
        {"SentenceTransformer": FakeSentenceTransformer},
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    backend = HybridBackend()
    scores = backend.score_tools(
        [{"name": "a", "description": "longer tool text"}],
        "short",
    )
    assert len(scores) == 1
    assert scores[0] > 0


def test_cli_scan_and_test_support_backend_option(monkeypatch) -> None:
    bm25_scan = runner.invoke(
        app, ["scan", "examples/demo_v2.json", "--backend", "bm25"]
    )
    assert bm25_scan.exit_code == 0
    assert "search_database" in bm25_scan.output
    assert "query_db_records" in bm25_scan.output

    bm25_test = runner.invoke(
        app,
        [
            "test",
            "examples/demo_v2.json",
            "examples/routing_tests.yaml",
            "--baseline",
            "examples/demo_v1.json",
            "--backend",
            "bm25",
        ],
    )
    assert bm25_test.exit_code == 0
    assert "Routing Regression Report" in bm25_test.output

    bad_scan = runner.invoke(
        app, ["scan", "examples/demo_v2.json", "--backend", "nope"]
    )
    assert bad_scan.exit_code == 1
    assert "Unknown routing backend 'nope'" in bad_scan.output

    bad_test = runner.invoke(
        app,
        [
            "test",
            "examples/demo_v2.json",
            "examples/routing_tests.yaml",
            "--backend",
            "nope",
        ],
    )
    assert bad_test.exit_code == 1
    assert "Unknown routing backend 'nope'" in bad_test.output

    monkeypatch.setattr(
        "toolsonar.backends.hybrid_backend._SentenceTransformerEmbedder",
        KeywordEmbedder,
    )
    hybrid_scan = runner.invoke(
        app, ["scan", "examples/demo_v2.json", "--backend", "hybrid"]
    )
    assert hybrid_scan.exit_code == 0
    assert "Found 2 confusable tool pair(s)" in hybrid_scan.output

    hybrid_test = runner.invoke(
        app,
        [
            "test",
            "examples/demo_v2.json",
            "examples/routing_tests.yaml",
            "--backend",
            "hybrid",
        ],
    )
    assert hybrid_test.exit_code == 0
    assert "Routing Regression Report" in hybrid_test.output


def test_custom_backend_object_can_drive_engine() -> None:
    class FixedBackend:
        name = "fixed"

        def score_tools(
            self, tools: Sequence[dict[str, Any]], query: str
        ) -> list[float]:
            return [float(index) for index, _ in enumerate(tools)]

        def score_pairs(
            self, tools: Sequence[dict[str, Any]], threshold: float = 0.65
        ) -> list[dict[str, Any]]:
            if len(tools) < 2 or threshold > 1.0:
                return []
            return [{"tool_a": "a", "tool_b": "b", "score": 0.9}]

    backend = FixedBackend()
    assert isinstance(backend, RoutingBackend)
    assert scan_tool_soup("examples/demo_v2.json", backend=backend) == [
        {"tool_a": "a", "tool_b": "b", "score": 0.9}
    ]
    routing = test_routing(
        "examples/demo_v2.json",
        "examples/routing_tests.yaml",
        backend=backend,
    )
    assert routing["total_tests"] == 4
    assert all(result["actual_tool"] == "send_email_notification" for result in routing["results"])
