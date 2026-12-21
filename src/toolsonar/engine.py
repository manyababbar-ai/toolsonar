"""Core engine for ToolSonar: Snapshot, X-ray, Scan, and Routing Regression Testing."""

import importlib
import json
import pkgutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import tiktoken
import yaml

from toolsonar import readers, redactors
from toolsonar.backends import resolve_backend
from toolsonar.backends.base import RoutingBackend
from toolsonar.backends.bm25_backend import PositiveBM25 as _PositiveBM25
from toolsonar.backends.bm25_backend import tokenize as _tokenize

RedactorFn = Callable[[str], str]
ReaderFn = Callable[[str | Path], dict[str, Any]]

__all__ = [
    "ReaderFn",
    "RedactorFn",
    "_PositiveBM25",
    "_evaluate_queries",
    "_tokenize",
    "format_routing_markdown",
    "generate_snapshot",
    "load_plugins",
    "scan_tool_soup",
    "test_routing",
    "xray_snapshot",
]


def load_plugins() -> tuple[list[RedactorFn], list[ReaderFn]]:
    """Dynamically discover and load standalone plugin modules from redactors/ and readers/."""
    loaded_redactors: list[RedactorFn] = []
    for _, module_name, _ in sorted(pkgutil.iter_modules(redactors.__path__), key=lambda m: m[1]):
        mod = importlib.import_module(f"toolsonar.redactors.{module_name}")
        fn = getattr(mod, "redact_sensitive_data", None)
        if callable(fn):
            loaded_redactors.append(fn)

    loaded_readers: list[ReaderFn] = []
    for _, module_name, _ in sorted(pkgutil.iter_modules(readers.__path__), key=lambda m: m[1]):
        mod = importlib.import_module(f"toolsonar.readers.{module_name}")
        fn = getattr(mod, "read_mcp_config", None)
        if callable(fn):
            loaded_readers.append(fn)

    return loaded_redactors, loaded_readers


def _redact_value(value: Any, redactor_fns: list[RedactorFn]) -> Any:
    """Recursively apply all redactors to strings inside dicts and lists."""
    if isinstance(value, str):
        result = value
        for redact in redactor_fns:
            result = redact(result)
        return result
    if isinstance(value, dict):
        return {k: _redact_value(v, redactor_fns) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(item, redactor_fns) for item in value]
    return value


def _clean_and_write_snapshot(
    data: dict[str, Any],
    output_path: str | Path | None,
    redactor_fns: list[RedactorFn],
) -> dict[str, Any]:
    """Apply active redactors to tools and optionally write a clean snapshot."""
    cleaned_tools = [_redact_value(tool, redactor_fns) for tool in data.get("tools", [])]
    snapshot: dict[str, Any] = {
        "server_name": data.get("server_name", "mcp-server"),
        "version": data.get("version", "1.0.0"),
        "tools": cleaned_tools,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")

    return snapshot


def generate_snapshot(
    input_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read an MCP configuration, apply redactor plugins, and write a clean snapshot."""
    loaded_redactors, loaded_readers = load_plugins()

    data: dict[str, Any] | None = None
    last_error: Exception | None = None
    for reader in loaded_readers:
        try:
            data = reader(input_path)
            break
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            last_error = exc

    if data is None:
        if last_error is not None:
            raise last_error
        data = json.loads(Path(input_path).read_text(encoding="utf-8"))

    return _clean_and_write_snapshot(data, output_path, loaded_redactors)


def generate_snapshot_from_command(
    command: str | list[str],
    output_path: str | Path | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Capture tools/list from a local MCP stdio server and redact before writing."""
    from toolsonar.readers.mcp_stdio_reader import capture_mcp_stdio

    data = capture_mcp_stdio(command, timeout=timeout)
    loaded_redactors, _ = load_plugins()
    return _clean_and_write_snapshot(data, output_path, loaded_redactors)


def xray_snapshot(snapshot_path: str | Path) -> list[dict[str, Any]]:
    """Calculate per-tool schema token cost using an offline tiktoken encoder."""
    data = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    tools = data.get("tools", [])

    try:
        enc = tiktoken.encoding_for_model("gpt-4o")
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")

    results: list[dict[str, Any]] = []
    for tool in tools:
        schema_str = json.dumps(tool, indent=2)
        results.append(
            {
                "name": tool.get("name", "unnamed"),
                "tokens": len(enc.encode(schema_str)),
                "description": tool.get("description", ""),
            }
        )

    results.sort(key=lambda item: item["tokens"], reverse=True)
    return results


def scan_tool_soup(
    snapshot_path: str | Path,
    threshold: float = 0.65,
    backend: str | RoutingBackend = "bm25",
) -> list[dict[str, Any]]:
    """Run description similarity across tools and flag confusable pairs."""
    data = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    tools = data.get("tools", [])
    if len(tools) < 2:
        return []

    active_backend = resolve_backend(backend) if isinstance(backend, str) else backend
    return active_backend.score_pairs(tools, threshold=threshold)


def _evaluate_queries(
    tools: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    backend: str | RoutingBackend = "bm25",
) -> list[dict[str, Any]]:
    """Route each YAML test query to its top-scoring tool using a routing backend."""
    if not tools:
        return [
            {
                "query": q.get("query", ""),
                "expected_tool": q.get("expected_tool", ""),
                "actual_tool": "",
                "passed": False,
                "score": 0.0,
            }
            for q in queries
        ]

    active_backend = resolve_backend(backend) if isinstance(backend, str) else backend
    eval_results: list[dict[str, Any]] = []
    for q in queries:
        query_text = q.get("query", "")
        expected = q.get("expected_tool", "")

        scores = active_backend.score_tools(tools, query_text)
        best_idx = (
            max(range(len(scores)), key=lambda index: scores[index]) if scores else 0
        )
        actual_tool = tools[best_idx].get("name", "") if tools else ""

        eval_results.append(
            {
                "query": query_text,
                "expected_tool": expected,
                "actual_tool": actual_tool,
                "passed": actual_tool == expected,
                "score": round(float(scores[best_idx]), 3) if scores else 0.0,
            }
        )

    return eval_results


def test_routing(
    snapshot_path: str | Path,
    tests_path: str | Path,
    baseline_path: str | Path | None = None,
    backend: str | RoutingBackend = "bm25",
) -> dict[str, Any]:
    """Evaluate YAML routing queries and detect routing flips against a baseline snapshot."""
    snap_data = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    tools = snap_data.get("tools", [])

    tests_data = yaml.safe_load(Path(tests_path).read_text(encoding="utf-8")) or {}
    queries = tests_data.get("tests", [])

    active_backend = resolve_backend(backend) if isinstance(backend, str) else backend
    current_results = _evaluate_queries(tools, queries, backend=active_backend)

    flips: list[dict[str, Any]] = []
    has_baseline = False
    if baseline_path is not None:
        base_path = Path(baseline_path)
        if not base_path.exists():
            raise FileNotFoundError(f"Baseline snapshot not found: {base_path}")
        has_baseline = True
        base_data = json.loads(base_path.read_text(encoding="utf-8"))
        base_tools = base_data.get("tools", [])
        baseline_results = _evaluate_queries(
            base_tools, queries, backend=active_backend
        )

        for cur, base in zip(current_results, baseline_results):
            cur["baseline_tool"] = base["actual_tool"]
            cur["flipped"] = cur["actual_tool"] != base["actual_tool"]
            if cur["flipped"]:
                flips.append(
                    {
                        "query": cur["query"],
                        "expected": cur["expected_tool"],
                        "baseline_routed": base["actual_tool"],
                        "current_routed": cur["actual_tool"],
                        "regression": not cur["passed"],
                    }
                )

    return {
        "total_tests": len(queries),
        "passed_tests": sum(1 for r in current_results if r["passed"]),
        "has_baseline": has_baseline,
        "results": current_results,
        "flips": flips,
    }


test_routing.__test__ = False


def _escape_md(text: str) -> str:
    """Escape pipe characters so Markdown table cells stay well-formed."""
    return text.replace("|", "\\|").replace("\n", " ")


def format_routing_markdown(report: dict[str, Any]) -> str:
    """Format a routing test report as clean GitHub-flavored Markdown for PR comments."""
    total = report["total_tests"]
    passed = report["passed_tests"]
    flips = report.get("flips", [])
    has_baseline = report.get("has_baseline", False)

    regressions = sum(1 for f in flips if f["regression"])
    lines = ["## ToolSonar Routing Regression Report", ""]

    if has_baseline:
        lines.append(
            f"**Summary:** {passed}/{total} tests passed | "
            f"{len(flips)} routing flip(s) detected ({regressions} regression(s))"
        )
    else:
        lines.append(f"**Summary:** {passed}/{total} tests passed")

    lines.append("")

    if has_baseline:
        lines.append("| Query | Expected Tool | Actual Routed | Baseline Routed | Status |")
        lines.append("| --- | --- | --- | --- | --- |")
    else:
        lines.append("| Query | Expected Tool | Actual Routed | Status |")
        lines.append("| --- | --- | --- | --- |")

    for result in report["results"]:
        query = _escape_md(result["query"])
        expected = f"`{result['expected_tool']}`"
        actual = f"`{result['actual_tool']}`" if result["actual_tool"] else "`<none>`"

        if result["passed"]:
            status = "PASS (FIXED)" if result.get("flipped") else "PASS"
        elif result.get("flipped"):
            status = "FAIL (REGRESSION)"
        else:
            status = "FAIL"

        if has_baseline:
            baseline = (
                f"`{result.get('baseline_tool', '')}`"
                if result.get("baseline_tool")
                else "`<none>`"
            )
            lines.append(f"| {query} | {expected} | {actual} | {baseline} | {status} |")
        else:
            lines.append(f"| {query} | {expected} | {actual} | {status} |")

    if has_baseline:
        lines.append("")
        if flips:
            lines.append("### Routing Flips vs Baseline")
            lines.append("")
            for flip in flips:
                kind = "Regression" if flip["regression"] else "Fixed"
                lines.append(f"- **Query:** `{flip['query']}`")
                lines.append(
                    f"  - **Expected:** `{flip['expected']}` | "
                    f"**Baseline:** `{flip['baseline_routed']}` -> "
                    f"**Current:** `{flip['current_routed']}` ({kind})"
                )
        else:
            lines.append("No routing flips detected against baseline.")

    return "\n".join(lines)
