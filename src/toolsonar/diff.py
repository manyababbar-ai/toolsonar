"""Structural snapshot diffing for MCP tool definitions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_tools(snapshot_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load tools from a snapshot JSON file keyed by tool name."""
    path = Path(snapshot_path)
    if not path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    tools = data.get("tools", [])
    if not isinstance(tools, list):
        raise TypeError(f"Snapshot tools must be a list: {path}")
    return {
        str(tool.get("name", "unnamed")): tool
        for tool in tools
        if isinstance(tool, dict)
    }


def _collect_parameters(schema: Any, prefix: str = "") -> dict[str, dict[str, Any]]:
    """Collect nested inputSchema parameter definitions keyed by dotted path."""
    if not isinstance(schema, dict):
        return {}
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return {}

    parameters: dict[str, dict[str, Any]] = {}
    for name, definition in properties.items():
        full_name = f"{prefix}.{name}" if prefix else str(name)
        parameters[full_name] = definition if isinstance(definition, dict) else {}
        parameters.update(_collect_parameters(definition, full_name))
    return parameters


def _collect_required(schema: Any, prefix: str = "") -> set[str]:
    """Collect required parameter paths across nested inputSchema objects."""
    if not isinstance(schema, dict):
        return set()

    required_names = schema.get("required", [])
    required: set[str] = set()
    if isinstance(required_names, list):
        for name in required_names:
            if isinstance(name, str):
                required.add(f"{prefix}.{name}" if prefix else name)

    properties = schema.get("properties")
    if isinstance(properties, dict):
        for name, definition in properties.items():
            full_name = f"{prefix}.{name}" if prefix else str(name)
            required.update(_collect_required(definition, full_name))
    return required


def diff_snapshots(
    old_path: str | Path,
    new_path: str | Path,
) -> dict[str, Any]:
    """Compute structural schema changes between two snapshot files."""
    old_tools = _load_tools(old_path)
    new_tools = _load_tools(new_path)
    old_names = set(old_tools)
    new_names = set(new_tools)

    added_tools = sorted(new_names - old_names)
    removed_tools = sorted(old_names - new_names)

    description_changes: list[dict[str, str]] = []
    schema_changes: list[dict[str, Any]] = []
    for name in sorted(old_names & new_names):
        old_tool = old_tools[name]
        new_tool = new_tools[name]
        old_description = str(old_tool.get("description", "") or "")
        new_description = str(new_tool.get("description", "") or "")
        if old_description != new_description:
            description_changes.append(
                {
                    "tool": name,
                    "old_description": old_description,
                    "new_description": new_description,
                }
            )

        old_params = _collect_parameters(old_tool.get("inputSchema", {}))
        new_params = _collect_parameters(new_tool.get("inputSchema", {}))
        old_required = _collect_required(old_tool.get("inputSchema", {}))
        new_required = _collect_required(new_tool.get("inputSchema", {}))

        added_parameters = sorted(set(new_params) - set(old_params))
        removed_parameters = sorted(set(old_params) - set(new_params))
        newly_required = sorted(new_required - old_required)
        no_longer_required = sorted(old_required - new_required)

        if added_parameters or removed_parameters or newly_required or no_longer_required:
            schema_changes.append(
                {
                    "tool": name,
                    "added_parameters": added_parameters,
                    "removed_parameters": removed_parameters,
                    "newly_required": newly_required,
                    "no_longer_required": no_longer_required,
                }
            )

    return {
        "old_snapshot": str(Path(old_path)),
        "new_snapshot": str(Path(new_path)),
        "added_tools": added_tools,
        "removed_tools": removed_tools,
        "description_changes": description_changes,
        "schema_changes": schema_changes,
        "has_changes": bool(
            added_tools or removed_tools or description_changes or schema_changes
        ),
    }


def _escape_md(text: str) -> str:
    """Escape Markdown table-sensitive characters."""
    return text.replace("|", "\\|").replace("\n", " ")


def format_diff_markdown(report: dict[str, Any]) -> str:
    """Render a structural snapshot diff as clean Markdown without ANSI codes."""
    lines = ["## ToolSonar Snapshot Diff", ""]
    summary = (
        f"**Summary:** {len(report['added_tools'])} added tool(s) | "
        f"{len(report['removed_tools'])} removed tool(s) | "
        f"{len(report['description_changes'])} description change(s) | "
        f"{len(report['schema_changes'])} schema change(s)"
    )
    lines.append(summary)
    lines.append("")

    if not report["has_changes"]:
        lines.append("No structural snapshot changes detected.")
        return "\n".join(lines)

    if report["added_tools"]:
        lines.append("### Added Tools")
        lines.append("")
        for name in report["added_tools"]:
            lines.append(f"- `{name}`")
        lines.append("")

    if report["removed_tools"]:
        lines.append("### Removed Tools")
        lines.append("")
        for name in report["removed_tools"]:
            lines.append(f"- `{name}`")
        lines.append("")

    if report["description_changes"]:
        lines.append("### Description Changes")
        lines.append("")
        for change in report["description_changes"]:
            lines.append(f"#### `{change['tool']}`")
            old_desc = _escape_md(change["old_description"])
            new_desc = _escape_md(change["new_description"])
            lines.append(f"- **Old:** {old_desc}")
            lines.append(f"- **New:** {new_desc}")
            lines.append("")

    if report["schema_changes"]:
        lines.append("### Input Schema Changes")
        lines.append("")
        for change in report["schema_changes"]:
            lines.append(f"#### `{change['tool']}`")
            if change["added_parameters"]:
                params = ", ".join(f"`{p}`" for p in change["added_parameters"])
                lines.append(f"- **Added parameters:** {params}")
            if change["removed_parameters"]:
                params = ", ".join(f"`{p}`" for p in change["removed_parameters"])
                lines.append(f"- **Removed parameters:** {params}")
            if change["newly_required"]:
                params = ", ".join(f"`{p}`" for p in change["newly_required"])
                lines.append(f"- **Newly required:** {params}")
            if change["no_longer_required"]:
                params = ", ".join(f"`{p}`" for p in change["no_longer_required"])
                lines.append(f"- **No longer required:** {params}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
