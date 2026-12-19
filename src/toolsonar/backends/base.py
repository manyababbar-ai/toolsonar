"""Pluggable routing backend protocol for ToolSonar."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class RoutingBackend(Protocol):
    """Protocol implemented by tool-routing and pair-similarity backends."""

    name: str

    def score_tools(
        self,
        tools: Sequence[dict[str, Any]],
        query: str,
    ) -> list[float]:
        """Return one relevance score per tool for the routing query."""
        ...

    def score_pairs(
        self,
        tools: Sequence[dict[str, Any]],
        threshold: float = 0.65,
    ) -> list[dict[str, Any]]:
        """Return confusable tool pair reports meeting the similarity threshold."""
        ...
