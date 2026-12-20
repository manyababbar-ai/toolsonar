"""Project configuration discovery and validation for ToolSonar."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILENAME = ".toolsonar.yaml"

_SNAPSHOT_KEYS = ("snapshot", "snapshot_path")
_THRESHOLD_KEYS = ("threshold", "scan_threshold")
_TESTS_KEYS = ("tests", "routing_tests", "tests_file")
_BASELINE_KEYS = ("baseline", "baseline_path")
_ALLOWED_KEYS = set(_SNAPSHOT_KEYS + _THRESHOLD_KEYS + _TESTS_KEYS + _BASELINE_KEYS)


@dataclass(frozen=True)
class ToolSonarConfig:
    """Validated defaults loaded from a ``.toolsonar.yaml`` project file."""

    snapshot: str | None = None
    threshold: float | None = None
    tests: str | None = None
    baseline: str | None = None
    path: str | None = None

    @property
    def base_dir(self) -> Path:
        """Directory that relative config paths are resolved against."""
        if self.path is None:
            return Path.cwd()
        return Path(self.path).resolve().parent


def discover_config(start_dir: str | Path | None = None) -> Path | None:
    """Find the nearest ``.toolsonar.yaml`` walking up from ``start_dir``."""
    start = Path(start_dir) if start_dir is not None else Path.cwd()
    search_dir = start if start.is_dir() else start.parent
    for directory in (search_dir, *search_dir.parents):
        candidate = directory / CONFIG_FILENAME
        if candidate.is_file():
            return candidate
    return None


def _pick_string(raw: dict[str, Any], keys: tuple[str, ...], field_name: str) -> str | None:
    for key in keys:
        if key in raw:
            value = raw[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Config field '{key}' must be a non-empty string")
            return value.strip()
    return None


def _pick_threshold(raw: dict[str, Any]) -> float | None:
    for key in _THRESHOLD_KEYS:
        if key in raw:
            value = raw[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Config field '{key}' must be a number between 0 and 1")
            threshold = float(value)
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(f"Config field '{key}' must be between 0 and 1")
            return threshold
    return None


def load_config(config_path: str | Path | None = None) -> ToolSonarConfig:
    """Load and validate project defaults, returning an empty config if absent."""
    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
    else:
        discovered = discover_config()
        if discovered is None:
            return ToolSonarConfig()
        path = discovered

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in config {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise TypeError(f"Config file must contain a YAML mapping: {path}")

    unknown = sorted(str(key) for key in data if key not in _ALLOWED_KEYS)
    if unknown:
        allowed = ", ".join(sorted(_ALLOWED_KEYS))
        raise ValueError(
            f"Unknown config field(s): {', '.join(unknown)}. Supported fields: {allowed}"
        )

    return ToolSonarConfig(
        snapshot=_pick_string(data, _SNAPSHOT_KEYS, "snapshot"),
        threshold=_pick_threshold(data),
        tests=_pick_string(data, _TESTS_KEYS, "tests"),
        baseline=_pick_string(data, _BASELINE_KEYS, "baseline"),
        path=str(path),
    )
