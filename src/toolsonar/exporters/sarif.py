"""SARIF 2.1.0 export for ToolSonar tool-soup scan findings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from toolsonar import __version__

SARIF_VERSION = "2.1.0"
SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
TOOL_SOUP_RULE_ID = "toolsonar.tool-soup"


def _normalize_source_uri(
    source_path: str | Path,
    base_dir: str | Path | None = None,
) -> str:
    """Return a repository-relative, POSIX-style SARIF artifact URI."""
    path = Path(source_path)
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    if path.is_absolute():
        resolved = path.resolve()
        base_resolved = base.resolve()
        try:
            path = resolved.relative_to(base_resolved)
        except ValueError:
            try:
                path = Path(os.path.relpath(resolved, base_resolved))
            except ValueError:
                # e.g. different Windows drives: keep the absolute path.
                path = resolved
    return path.as_posix().replace("\\", "/")


def format_scan_sarif(
    pairs: list[dict[str, Any]],
    source_path: str | Path,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return tool-soup scan findings as a SARIF 2.1.0 document."""
    source = _normalize_source_uri(source_path, base_dir)
    results: list[dict[str, Any]] = []
    for pair in pairs:
        tool_a = str(pair.get("tool_a", "unnamed"))
        tool_b = str(pair.get("tool_b", "unnamed"))
        score = pair.get("score", 0.0)
        reason = str(pair.get("reason", "Confusable tool descriptions detected."))
        results.append(
            {
                "ruleId": TOOL_SOUP_RULE_ID,
                "level": "warning",
                "message": {
                    "text": (
                        f"Confusable MCP tools '{tool_a}' and '{tool_b}' "
                        f"(similarity {score}): {reason}"
                    )
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": source},
                            "region": {"startLine": 1},
                        }
                    }
                ],
                "properties": {
                    "toolA": tool_a,
                    "toolB": tool_b,
                    "similarity": score,
                },
            }
        )

    return {
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "ToolSonar",
                        "informationUri": "https://github.com/manyababbar-ai/toolsonar",
                        "version": __version__,
                        "rules": [
                            {
                                "id": TOOL_SOUP_RULE_ID,
                                "name": "ConfusableToolSoup",
                                "shortDescription": {
                                    "text": "Confusable MCP tool descriptions"
                                },
                                "fullDescription": {
                                    "text": (
                                        "ToolSonar detected MCP tools whose descriptions "
                                        "are highly similar and may be routed ambiguously."
                                    )
                                },
                                "defaultConfiguration": {"level": "warning"},
                                "helpUri": (
                                    "https://github.com/manyababbar-ai/toolsonar"
                                ),
                            }
                        ],
                    }
                },
                "results": results,
            }
        ],
    }
