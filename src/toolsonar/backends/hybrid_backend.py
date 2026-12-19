"""Optional hybrid BM25 + local embedding routing backend via RRF fusion."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

from toolsonar.backends.bm25_backend import BM25Backend, _tool_text


class Embedder(Protocol):
    """Minimal embedder interface accepted by the hybrid backend."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one numeric vector per input text."""
        ...


class _SentenceTransformerEmbedder:
    """Lazy local embedder backed by the optional sentence-transformers extra."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "The hybrid routing backend requires the optional 'embeddings' "
                    "dependencies. Install them with: pip install -e '.[embeddings]'"
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()
        return _normalize_embedding_output(vectors, len(texts))


def _normalize_embedding_output(
    raw: Any,
    expected_count: int,
) -> list[list[float]]:
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, list) or len(raw) != expected_count:
        raise ValueError(
            "Embedder must return one vector per input text "
            f"(expected {expected_count})"
        )
    vectors: list[list[float]] = []
    dimension: int | None = None
    for item in raw:
        if hasattr(item, "tolist"):
            item = item.tolist()
        if not isinstance(item, (list, tuple)) or not item:
            raise ValueError("Embedder vectors must be non-empty numeric lists")
        vector = [float(value) for value in item]
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise ValueError("Embedder returned vectors with inconsistent dimensions")
        vectors.append(vector)
    return vectors


def _embed_texts(embedder: Any, texts: list[str]) -> list[list[float]]:
    if hasattr(embedder, "embed"):
        raw = embedder.embed(texts)
    elif callable(embedder):
        raw = embedder(texts)
    else:
        raise TypeError("embedder must be callable or provide an embed(texts) method")
    return _normalize_embedding_output(raw, len(texts))


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding vectors must have matching dimensions")
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


class HybridBackend:
    """BM25 + local vector similarity backend fused with Reciprocal Rank Fusion."""

    name = "hybrid"

    def __init__(
        self,
        embedder: Embedder | Callable[[list[str]], list[list[float]]] | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
    ) -> None:
        self.embedder = embedder if embedder is not None else _SentenceTransformerEmbedder()
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.bm25 = BM25Backend()

    def _fuse_scores(
        self,
        bm25_scores: list[float],
        vector_scores: list[float],
    ) -> list[float]:
        count = len(bm25_scores)
        if count == 0:
            return []
        bm25_order = sorted(range(count), key=lambda idx: (-bm25_scores[idx], idx))
        vector_order = sorted(range(count), key=lambda idx: (-vector_scores[idx], idx))
        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        vector_ranks = {idx: rank + 1 for rank, idx in enumerate(vector_order)}
        return [
            self.bm25_weight / (self.rrf_k + bm25_ranks[idx])
            + self.vector_weight / (self.rrf_k + vector_ranks[idx])
            for idx in range(count)
        ]

    def score_tools(
        self,
        tools: Sequence[dict[str, Any]],
        query: str,
    ) -> list[float]:
        if not tools:
            return []
        bm25_scores = self.bm25.score_tools(tools, query)
        query_vector = _embed_texts(self.embedder, [query])[0]
        tool_vectors = _embed_texts(
            self.embedder, [_tool_text(tool) for tool in tools]
        )
        vector_scores = [
            _cosine_similarity(query_vector, vector) for vector in tool_vectors
        ]
        return self._fuse_scores(bm25_scores, vector_scores)

    def score_pairs(
        self,
        tools: Sequence[dict[str, Any]],
        threshold: float = 0.65,
    ) -> list[dict[str, Any]]:
        rows = self.bm25._all_pair_scores(tools)
        if not rows:
            return []
        vectors = _embed_texts(
            self.embedder, [_tool_text(tool) for tool in tools]
        )
        bm25_scores = [float(row["score"]) for row in rows]
        vector_similarities: list[float] = []
        for row in rows:
            similarity = _cosine_similarity(
                vectors[row["index_a"]], vectors[row["index_b"]]
            )
            vector_similarities.append(similarity)

        count = len(rows)
        bm25_order = sorted(range(count), key=lambda i: (-bm25_scores[i], i))
        vector_order = sorted(
            range(count), key=lambda i: (-vector_similarities[i], i)
        )
        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        vector_ranks = {idx: rank + 1 for rank, idx in enumerate(vector_order)}
        rrf_scores = [
            self.bm25_weight / (self.rrf_k + bm25_ranks[idx])
            + self.vector_weight / (self.rrf_k + vector_ranks[idx])
            for idx in range(count)
        ]
        minimum = min(rrf_scores)
        maximum = max(rrf_scores)
        span = maximum - minimum

        pairs: list[dict[str, Any]] = []
        for index, row in enumerate(rows):
            normalized = 1.0 if span == 0 else (rrf_scores[index] - minimum) / span
            if normalized < threshold:
                continue
            name_a = row["tool_a"]
            name_b = row["tool_b"]
            pairs.append(
                {
                    "tool_a": name_a,
                    "tool_b": name_b,
                    "score": round(normalized, 3),
                    "raw_score": round(rrf_scores[index], 5),
                    "reason": (
                        "Hybrid BM25 + local embedding RRF overlap between "
                        f"'{name_a}' and '{name_b}'."
                    ),
                    "bm25_score": round(bm25_scores[index], 3),
                    "vector_similarity": round(vector_similarities[index], 3),
                    "description_overlap": row["reason"],
                }
            )
        pairs.sort(key=lambda pair: pair["score"], reverse=True)
        return pairs
