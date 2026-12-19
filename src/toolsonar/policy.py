"""Offline YAML schema policy evaluation for ToolSonar snapshots."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml


def _normalize_rules(data: Any) -> dict[str, Any]:
    """Validate and normalize a parsed policy document into recognized rules."""
    if not isinstance(data, dict):
        raise TypeError("Policy file must contain a YAML mapping")

    raw_rules = data.get("rules", data)
    if not isinstance(raw_rules, dict):
        raise TypeError("Policy 'rules' entry must be a mapping")

    rules: dict[str, Any] = {}

    if "min_description_length" in raw_rules:
        value = raw_rules["min_description_length"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("min_description_length must be a non-negative integer")
        rules["min_description_length"] = value

    if "require_param_descriptions" in raw_rules:
        value = raw_rules["require_param_descriptions"]
        if not isinstance(value, bool):
            raise ValueError("require_param_descriptions must be a boolean")
        rules["require_param_descriptions"] = value

    if "allowed_name_regex" in raw_rules:
        value = raw_rules["allowed_name_regex"]
        if not isinstance(value, str):
            raise ValueError("allowed_name_regex must be a string")
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"Invalid allowed_name_regex: {exc}") from exc
        rules["allowed_name_regex"] = value

    if "forbidden_terms" in raw_rules:
        value = raw_rules["forbidden_terms"]
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list) or not all(
            isinstance(term, str) for term in value
        ):
            raise ValueError("forbidden_terms must be a list of strings")
        rules["forbidden_terms"] = [term for term in value if term]

    return rules


def load_policy(policy_path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML schema policy file."""
    path = Path(policy_path)
    if not path.exists():
        raise FileNotFoundError(f"Policy file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return _normalize_rules(data)


def _load_snapshot(
    snapshot: str | Path | dict[str, Any],
) -> tuple[dict[str, Any], str]:
    if isinstance(snapshot, dict):
        return snapshot, "<memory>"
    path = Path(snapshot)
    if not path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Snapshot must be a JSON object: {path}")
    return data, str(path)


def _iter_parameters(schema: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield schema parameter names and definitions recursively."""
    if not isinstance(schema, dict):
        return
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return
    for name, definition in properties.items():
        full_name = f"{prefix}.{name}" if prefix else str(name)
        yield full_name, definition
        yield from _iter_parameters(definition, full_name)


def evaluate_policy(
    snapshot: str | Path | dict[str, Any],
    policy: str | Path | dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a parsed or on-disk policy against a snapshot."""
    snapshot_data, snapshot_label = _load_snapshot(snapshot)
    rules = load_policy(policy) if not isinstance(policy, dict) else _normalize_rules(policy)
    tools = snapshot_data.get("tools", [])
    if not isinstance(tools, list):
        tools = []

    min_length = rules.get("min_description_length")
    require_param_descriptions = rules.get("require_param_descriptions", False)
    allowed_name_regex = rules.get("allowed_name_regex")
    name_pattern = re.compile(allowed_name_regex) if allowed_name_regex else None
    forbidden_terms = rules.get("forbidden_terms", [])

    violations: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        name = str(tool.get("name", "unnamed"))
        description = str(tool.get("description", "") or "")
        stripped_description = description.strip()

        if min_length is not None and len(stripped_description) < min_length:
            violations.append(
                {
                    "tool": name,
                    "rule": "min_description_length",
                    "message": (
                        f"Tool '{name}' description length "
                        f"{len(stripped_description)} is below minimum {min_length}."
                    ),
                }
            )

        if name_pattern is not None and name_pattern.fullmatch(name) is None:
            violations.append(
                {
                    "tool": name,
                    "rule": "allowed_name_regex",
                    "message": (
                        f"Tool '{name}' does not match allowed name pattern "
                        f"'{allowed_name_regex}'."
                    ),
                }
            )

        normalized_description = description.casefold()
        for term in forbidden_terms:
            if term.casefold() in normalized_description:
                violations.append(
                    {
                        "tool": name,
                        "rule": "forbidden_terms",
                        "message": (
                            f"Tool '{name}' description contains forbidden term '{term}'."
                        ),
                    }
                )

        if require_param_descriptions:
            schema = tool.get("inputSchema", {})
            for parameter_name, definition in _iter_parameters(schema):
                description_value = (
                    definition.get("description")
                    if isinstance(definition, dict)
                    else None
                )
                if (
                    not isinstance(description_value, str)
                    or not description_value.strip()
                ):
                    violations.append(
                        {
                            "tool": name,
                            "rule": "require_param_descriptions",
                            "parameter": parameter_name,
                            "message": (
                                f"Tool '{name}' parameter '{parameter_name}' "
                                "is missing a description."
                            ),
                        }
                    )

    return {
        "snapshot": snapshot_label,
        "tool_count": len(tools),
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
    }


def format_policy_report(report: dict[str, Any]) -> str:
    """Render a concise human-readable policy evaluation report."""
    if report["passed"]:
        return (
            f"No schema policy violations detected across "
            f"{report['tool_count']} tool(s)."
        )
    lines = [
        (
            f"Found {report['violation_count']} schema policy violation(s) across "
            f"{report['tool_count']} tool(s):"
        )
    ]
    for violation in report["violations"]:
        lines.append(f"- {violation['rule']}: {violation['message']}")
    return "\n".join(lines)
