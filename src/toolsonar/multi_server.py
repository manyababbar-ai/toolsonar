"""Multi-server snapshot ingestion, tool shadowing, and cross-server collision analysis."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from toolsonar.engine import _PositiveBM25, _tokenize

SnapshotInput = str | Path


def _snapshot_tools(merged_or_tools: dict[str, Any] | Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(merged_or_tools, dict):
        return [tool for tool in merged_or_tools.get("tools", []) if isinstance(tool, dict)]
    return [tool for tool in merged_or_tools if isinstance(tool, dict)]


def expand_snapshot_paths(inputs: Sequence[SnapshotInput]) -> list[Path]:
    """Expand file and directory snapshot inputs into a deterministic list of files."""
    if isinstance(inputs, (str, Path)):
        inputs = [inputs]
    expanded: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Snapshot input not found: {path}")
        if path.is_dir():
            directory_files = sorted(
                candidate
                for candidate in path.glob("*.json")
                if candidate.is_file()
            )
            if not directory_files:
                raise ValueError(f"No snapshot JSON files found in directory: {path}")
            expanded.extend(directory_files)
        else:
            expanded.append(path)
    if not expanded:
        raise ValueError("At least one snapshot input is required")
    return expanded


def load_snapshots(inputs: Sequence[SnapshotInput]) -> list[dict[str, Any]]:
    """Load one or more snapshot files/directories, recording source path metadata."""
    snapshots: list[dict[str, Any]] = []
    for path in expand_snapshot_paths(inputs):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid snapshot JSON in {path}: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("tools"), list):
            raise ValueError(  # noqa: TRY004
                f"Unsupported snapshot JSON structure in {path}"
            )
        server_name = str(data.get("server_name") or path.stem)
        snapshots.append(
            {
                "server_name": server_name,
                "version": str(data.get("version", "1.0.0")),
                "tools": data["tools"],
                "source_path": str(path),
            }
        )
    return snapshots


def merge_snapshots(snapshots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Merge snapshots while tagging each tool with its source server provenance."""
    merged_tools: list[dict[str, Any]] = []
    server_names: list[str] = []
    snapshot_summaries: list[dict[str, Any]] = []

    for index, snapshot in enumerate(snapshots):
        server_name = str(snapshot.get("server_name") or f"server_{index + 1}")
        server_names.append(server_name)
        tools = snapshot.get("tools", [])
        tool_count = 0
        if isinstance(tools, list):
            for raw_tool in tools:
                if not isinstance(raw_tool, dict):
                    continue
                tool = dict(raw_tool)
                name = str(tool.get("name", "unnamed"))
                tool["server_name"] = server_name
                tool["qualified_name"] = f"{server_name}:{name}"
                if snapshot.get("source_path"):
                    tool["source_path"] = str(snapshot["source_path"])
                merged_tools.append(tool)
                tool_count += 1
        snapshot_summaries.append(
            {
                "server_name": server_name,
                "version": str(snapshot.get("version", "1.0.0")),
                "source_path": str(snapshot.get("source_path", "")),
                "tool_count": tool_count,
            }
        )

    return {
        "server_name": "multi-server",
        "version": "multi-server",
        "servers": server_names,
        "snapshots": snapshot_summaries,
        "tools": merged_tools,
    }


def _origin(tool: dict[str, Any]) -> str:
    qualified = tool.get("qualified_name")
    if isinstance(qualified, str) and qualified:
        return qualified
    name = str(tool.get("name", "unnamed"))
    server = str(tool.get("server_name", "unknown-server"))
    return f"{server}:{name}"


def detect_name_collisions(
    merged_or_tools: dict[str, Any] | Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect exact tool-name collisions and identify which server pairs collide."""
    tools = _snapshot_tools(merged_or_tools)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tool in tools:
        grouped[str(tool.get("name", "unnamed"))].append(tool)

    collisions: list[dict[str, Any]] = []
    for name in sorted(grouped):
        matches = grouped[name]
        if len(matches) < 2:
            continue
        origins = [_origin(tool) for tool in matches]
        servers = [str(tool.get("server_name", "unknown-server")) for tool in matches]
        server_pairs: list[dict[str, Any]] = []
        for left in range(len(matches)):
            for right in range(left + 1, len(matches)):
                server_pairs.append(
                    {
                        "server_a": servers[left],
                        "server_b": servers[right],
                        "origin_a": origins[left],
                        "origin_b": origins[right],
                    }
                )
        collisions.append(
            {
                "tool_name": name,
                "origins": origins,
                "servers": servers,
                "server_pairs": server_pairs,
                "reason": (
                    f"Exact tool name '{name}' exposed by multiple servers: "
                    + ", ".join(origins)
                ),
            }
        )
    return collisions


def detect_cross_server_overlaps(
    merged_or_tools: dict[str, Any] | Sequence[dict[str, Any]],
    threshold: float = 0.65,
) -> list[dict[str, Any]]:
    """Flag high BM25 description overlap between tools from different servers."""
    tools = _snapshot_tools(merged_or_tools)
    if len(tools) < 2:
        return []

    corpus = [_tokenize(str(tool.get("description", ""))) for tool in tools]
    if not any(corpus):
        return []

    bm25 = _PositiveBM25(corpus)
    all_scores = [bm25.get_scores(tokens) if tokens else None for tokens in corpus]
    overlaps: list[dict[str, Any]] = []

    for i, tool_a in enumerate(tools):
        scores_a = all_scores[i]
        if scores_a is None or scores_a[i] <= 0:
            continue
        server_a = str(tool_a.get("server_name", "unknown-server"))
        for j in range(i + 1, len(tools)):
            tool_b = tools[j]
            server_b = str(tool_b.get("server_name", "unknown-server"))
            if server_a == server_b:
                continue
            scores_b = all_scores[j]
            if scores_b is None or scores_b[j] <= 0:
                continue
            sym_norm = 0.5 * (
                float(scores_a[j] / scores_a[i]) + float(scores_b[i] / scores_b[j])
            )
            if sym_norm < threshold:
                continue
            origin_a = _origin(tool_a)
            origin_b = _origin(tool_b)
            raw_score = 0.5 * (float(scores_a[j]) + float(scores_b[i]))
            overlaps.append(
                {
                    "tool_a": origin_a,
                    "tool_b": origin_b,
                    "name_a": str(tool_a.get("name", "unnamed")),
                    "name_b": str(tool_b.get("name", "unnamed")),
                    "server_a": server_a,
                    "server_b": server_b,
                    "score": round(sym_norm, 3),
                    "raw_score": round(raw_score, 3),
                    "reason": (
                        f"Cross-server description overlap between "
                        f"'{origin_a}' and '{origin_b}'."
                    ),
                }
            )

    overlaps.sort(key=lambda pair: (-pair["score"], pair["tool_a"], pair["tool_b"]))
    return overlaps


def analyze_multi_server(
    inputs: Sequence[SnapshotInput],
    threshold: float = 0.65,
) -> dict[str, Any]:
    """Load, merge, and analyze multiple snapshots for shadowing and cross-server soup."""
    snapshots = load_snapshots(inputs)
    merged = merge_snapshots(snapshots)
    name_collisions = detect_name_collisions(merged)
    cross_server_overlaps = detect_cross_server_overlaps(merged, threshold=threshold)
    return {
        "servers": merged["servers"],
        "snapshots": merged["snapshots"],
        "snapshot": merged,
        "tools": merged["tools"],
        "name_collisions": name_collisions,
        "cross_server_overlaps": cross_server_overlaps,
        "has_collisions": bool(name_collisions or cross_server_overlaps),
    }


def _route_merged_queries(
    tools: list[dict[str, Any]],
    queries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not tools:
        return [
            {
                "query": query.get("query", ""),
                "expected_tool": query.get("expected_tool", ""),
                "actual_tool": "",
                "actual_server": "",
                "actual_name": "",
                "passed": False,
                "score": 0.0,
            }
            for query in queries
        ]

    tool_docs = [
        _tokenize(f"{tool.get('name', '')} {tool.get('description', '')}")
        for tool in tools
    ]
    bm25 = _PositiveBM25(tool_docs)
    results: list[dict[str, Any]] = []
    for query in queries:
        query_text = str(query.get("query", ""))
        expected = str(query.get("expected_tool", ""))
        scores = bm25.get_scores(_tokenize(query_text))
        best_index = int(scores.argmax()) if len(scores) > 0 else 0
        tool = tools[best_index]
        bare_name = str(tool.get("name", ""))
        server_name = str(tool.get("server_name", "unknown-server"))
        origin = _origin(tool)
        if ":" in expected:
            passed = origin == expected
        else:
            passed = bare_name == expected or origin == expected
        results.append(
            {
                "query": query_text,
                "expected_tool": expected,
                "actual_tool": origin,
                "actual_server": server_name,
                "actual_name": bare_name,
                "passed": passed,
                "score": round(float(scores[best_index]), 3) if len(scores) > 0 else 0.0,
            }
        )
    return results


def test_multi_server_routing(
    inputs: Sequence[SnapshotInput],
    tests_path: str | Path,
    baseline_inputs: Sequence[SnapshotInput] | None = None,
) -> dict[str, Any]:
    """Evaluate routing tests on merged servers with qualified origin reports."""
    merged = merge_snapshots(load_snapshots(inputs))
    tools = merged["tools"]

    tests_data = yaml.safe_load(Path(tests_path).read_text(encoding="utf-8")) or {}
    queries = tests_data.get("tests", [])

    current_results = _route_merged_queries(tools, queries)
    flips: list[dict[str, Any]] = []
    has_baseline = False

    if baseline_inputs is not None:
        baseline_merged = merge_snapshots(load_snapshots(baseline_inputs))
        baseline_results = _route_merged_queries(baseline_merged["tools"], queries)
        has_baseline = True
        for current, baseline in zip(current_results, baseline_results, strict=False):
            current["baseline_tool"] = baseline["actual_tool"]
            current["baseline_server"] = baseline["actual_server"]
            current["flipped"] = current["actual_tool"] != baseline["actual_tool"]
            if current["flipped"]:
                flips.append(
                    {
                        "query": current["query"],
                        "expected": current["expected_tool"],
                        "baseline_routed": baseline["actual_tool"],
                        "current_routed": current["actual_tool"],
                        "baseline_server": baseline["actual_server"],
                        "current_server": current["actual_server"],
                        "regression": not current["passed"],
                    }
                )

    return {
        "total_tests": len(queries),
        "passed_tests": sum(1 for result in current_results if result["passed"]),
        "has_baseline": has_baseline,
        "results": current_results,
        "flips": flips,
        "servers": merged["servers"],
        "snapshots": merged["snapshots"],
        "multi_server": True,
    }


test_multi_server_routing.__test__ = False
