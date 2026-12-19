"""Routing backend implementations and resolution helpers."""

from __future__ import annotations

from typing import Any

from toolsonar.backends.base import RoutingBackend
from toolsonar.backends.bm25_backend import BM25Backend, PositiveBM25, tokenize
from toolsonar.backends.hybrid_backend import HybridBackend

AVAILABLE_BACKENDS = ("bm25", "hybrid")


def resolve_backend(
    backend: str | RoutingBackend = "bm25",
    **kwargs: Any,
) -> RoutingBackend:
    """Resolve a backend name or return an already-constructed backend instance."""
    if isinstance(backend, str):
        if backend == "bm25":
            return BM25Backend()
        if backend == "hybrid":
            return HybridBackend(**kwargs)
        available = ", ".join(AVAILABLE_BACKENDS)
        raise ValueError(
            f"Unknown routing backend '{backend}'. Available backends: {available}"
        )
    if hasattr(backend, "score_tools") and hasattr(backend, "score_pairs"):
        return backend
    raise TypeError("backend must be 'bm25', 'hybrid', or a RoutingBackend instance")


__all__ = [
    "AVAILABLE_BACKENDS",
    "BM25Backend",
    "HybridBackend",
    "PositiveBM25",
    "RoutingBackend",
    "resolve_backend",
    "tokenize",
]
