"""SARIF 2.1.0 export for ToolSonar tool-soup scan findings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from toolsonar import __version__

SARIF_VERSION = "2.1.0"
SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
TOOL_SOUP_RULE_ID = "toolsonar.tool-soup"


def format_scan_sarif(
    pairs: list[dict[str, Any]],
    source_path: str | Path,
) -> dict[str, Any]:
    """Return tool-soup scan findings as a SARIF 2.1.0 document."""
    source = str(Path(source_path))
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
