"""Tests for multi-server snapshot ingestion, shadowing, and collision analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from toolsonar.cli import app
from toolsonar.multi_server import (
    analyze_multi_server,
    detect_cross_server_overlaps,
    detect_name_collisions,
    expand_snapshot_paths,
    load_snapshots,
    merge_snapshots,
    test_multi_server_routing,
)

runner = CliRunner()


def _write_snapshot(path: Path, server_name: str, tools: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "server_name": server_name,
                "version": "1.0.0",
                "tools": tools,
            }
        ),
        encoding="utf-8",
    )
    return path


def _tool(name: str, description: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": {}},
    }


def _collision_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    server_a = _write_snapshot(
        tmp_path / "server_a.json",
        "server_a",
        [
            _tool(
                "shared_tool",
                "Search customer records in the primary PostgreSQL database using SQL queries.",
            ),
            _tool("unique_a", "Send email notifications to registered users."),
        ],
    )
    server_b = _write_snapshot(
        tmp_path / "server_b.json",
        "server_b",
        [
            _tool(
                "shared_tool",
                "Query customer records in the primary PostgreSQL database using SQL search "
                "statements.",
            ),
            _tool(
                "mirror_tool",
                "Search customer records in the primary PostgreSQL database using SQL queries.",
            ),
        ],
    )
    return server_a, server_b


def _routing_fixtures(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    v1a = _write_snapshot(
        tmp_path / "v1a.json",
        "server_a",
        [_tool("lookup", "Search database records.")],
    )
    v1b = _write_snapshot(
        tmp_path / "v1b.json",
        "server_b",
        [_tool("send_mail", "Send email notifications.")],
    )
    v2b = _write_snapshot(
        tmp_path / "v2b.json",
        "server_b",
        [_tool("lookup", "Find order records in database using SQL query.")],
    )
    tests = tmp_path / "routing.yaml"
    tests.write_text(
        "tests:\n"
        "  - query: 'find order records in database sql'\n"
        "    expected_tool: 'server_a:lookup'\n",
        encoding="utf-8",
    )
    return v1a, v1b, v2b, tests


def test_expand_snapshot_paths_files_directory_and_errors(tmp_path: Path) -> None:
    first = _write_snapshot(tmp_path / "z.json", "z", [_tool("t", "desc")])
    second = _write_snapshot(tmp_path / "a.json", "a", [_tool("t", "desc")])
    assert expand_snapshot_paths([first, second]) == [first, second]

    snapshots_dir = tmp_path / "snaps"
    snapshots_dir.mkdir()
    b_file = _write_snapshot(snapshots_dir / "b.json", "b", [_tool("t", "desc")])
    a_file = _write_snapshot(snapshots_dir / "a.json", "a", [_tool("t", "desc")])
    assert expand_snapshot_paths([snapshots_dir]) == [a_file, b_file]

    with pytest.raises(FileNotFoundError, match="Snapshot input not found"):
        expand_snapshot_paths([tmp_path / "missing.json"])

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No snapshot JSON files found"):
        expand_snapshot_paths([empty])


def test_load_and_merge_snapshots_preserves_server_provenance(tmp_path: Path) -> None:
    server_a, server_b = _collision_fixtures(tmp_path)
    snapshots = load_snapshots([server_a, server_b])
    assert [snapshot["server_name"] for snapshot in snapshots] == ["server_a", "server_b"]

    original_snapshot = snapshots[0]
    original_tool = original_snapshot["tools"][0]
    merged = merge_snapshots(snapshots)
    assert merged["server_name"] == "multi-server"
    assert merged["servers"] == ["server_a", "server_b"]
    assert [item["server_name"] for item in merged["snapshots"]] == [
        "server_a",
        "server_b",
    ]
    assert len(merged["tools"]) == 4
    origins = {tool["qualified_name"] for tool in merged["tools"]}
    assert origins == {
        "server_a:shared_tool",
        "server_a:unique_a",
        "server_b:shared_tool",
        "server_b:mirror_tool",
    }
    assert all(tool["server_name"] in {"server_a", "server_b"} for tool in merged["tools"])
    # Source snapshots are not mutated while tagging provenance.
    assert "server_name" not in original_tool
    assert "qualified_name" not in original_tool


def test_detect_name_collisions_reports_origins_and_server_pairs(tmp_path: Path) -> None:
    server_a, server_b = _collision_fixtures(tmp_path)
    merged = merge_snapshots(load_snapshots([server_a, server_b]))

    collisions = detect_name_collisions(merged)

    assert len(collisions) == 1
    collision = collisions[0]
    assert collision["tool_name"] == "shared_tool"
    assert collision["origins"] == [
        "server_a:shared_tool",
        "server_b:shared_tool",
    ]
    assert collision["servers"] == ["server_a", "server_b"]
    assert collision["server_pairs"] == [
        {
            "server_a": "server_a",
            "server_b": "server_b",
            "origin_a": "server_a:shared_tool",
            "origin_b": "server_b:shared_tool",
        }
    ]
    assert "server_a:shared_tool" in collision["reason"]
    assert "server_b:shared_tool" in collision["reason"]


def test_detect_cross_server_overlaps_only_reports_cross_server_pairs(
    tmp_path: Path,
) -> None:
    server_a = _write_snapshot(
        tmp_path / "server_a.json",
        "server_a",
        [
            _tool("alpha", "Search customer records using SQL queries in PostgreSQL."),
            _tool("beta", "Search customer records using SQL queries in PostgreSQL."),
        ],
    )
    server_b = _write_snapshot(
        tmp_path / "server_b.json",
        "server_b",
        [_tool("gamma", "Search customer records using SQL queries in PostgreSQL.")],
    )
    merged = merge_snapshots(load_snapshots([server_a, server_b]))

    overlaps = detect_cross_server_overlaps(merged, threshold=0.65)

    assert overlaps
    assert all(pair["server_a"] != pair["server_b"] for pair in overlaps)
    assert all(":" in pair["tool_a"] and ":" in pair["tool_b"] for pair in overlaps)
    pair_keys = {(pair["tool_a"], pair["tool_b"]) for pair in overlaps}
    assert ("server_a:alpha", "server_b:gamma") in pair_keys
    assert ("server_a:beta", "server_b:gamma") in pair_keys
    assert ("server_a:alpha", "server_a:beta") not in pair_keys
    assert all(pair["score"] >= 0.65 for pair in overlaps)
    assert overlaps == sorted(
        overlaps, key=lambda pair: (-pair["score"], pair["tool_a"], pair["tool_b"])
    )
    assert detect_cross_server_overlaps(merged, threshold=1.1) == []


def test_analyze_multi_server_accepts_directory(tmp_path: Path) -> None:
    server_a, server_b = _collision_fixtures(tmp_path)
    snaps = tmp_path / "snaps"
    snaps.mkdir()
    server_a.rename(snaps / "server_a.json")
    server_b.rename(snaps / "server_b.json")

    analysis = analyze_multi_server([snaps])

    assert analysis["servers"] == ["server_a", "server_b"]
    assert analysis["has_collisions"] is True
    assert analysis["name_collisions"][0]["origins"] == [
        "server_a:shared_tool",
        "server_b:shared_tool",
    ]
    overlap_origins = {
        (pair["tool_a"], pair["tool_b"]) for pair in analysis["cross_server_overlaps"]
    }
    assert ("server_a:shared_tool", "server_b:mirror_tool") in overlap_origins
    assert ("server_a:shared_tool", "server_b:shared_tool") in overlap_origins


def test_test_multi_server_routing_reports_qualified_origins_and_flips(
    tmp_path: Path,
) -> None:
    v1a, v1b, v2b, tests = _routing_fixtures(tmp_path)

    report = test_multi_server_routing(
        [v1a, v2b],
        tests,
        baseline_inputs=[v1a, v1b],
    )

    assert report["multi_server"] is True
    assert report["servers"] == ["server_a", "server_b"]
    assert report["total_tests"] == 1
    assert report["passed_tests"] == 0
    assert report["has_baseline"] is True
    result = report["results"][0]
    assert result["actual_tool"] == "server_b:lookup"
    assert result["actual_server"] == "server_b"
    assert result["actual_name"] == "lookup"
    assert result["baseline_tool"] == "server_a:lookup"
    assert result["flipped"] is True
    assert result["passed"] is False
    assert report["flips"] == [
        {
            "query": "find order records in database sql",
            "expected": "server_a:lookup",
            "baseline_routed": "server_a:lookup",
            "current_routed": "server_b:lookup",
            "baseline_server": "server_a",
            "current_server": "server_b",
            "regression": True,
        }
    ]


def test_multi_server_routing_accepts_bare_and_qualified_expected_names(
    tmp_path: Path,
) -> None:
    v1a, _v1b, v2b, _ = _routing_fixtures(tmp_path)
    bare_tests = tmp_path / "bare.yaml"
    bare_tests.write_text(
        "tests:\n"
        "  - query: 'find order records in database sql'\n"
        "    expected_tool: 'lookup'\n"
        "  - query: 'send email notification'\n"
        "    expected_tool: 'server_b:send_mail'\n",
        encoding="utf-8",
    )

    report = test_multi_server_routing(
        [v1a, v2b, tmp_path / "v1b.json"],
        bare_tests,
    )

    assert report["passed_tests"] == 2
    assert report["results"][0]["actual_tool"] == "server_b:lookup"
    assert report["results"][1]["actual_tool"] == "server_b:send_mail"
    assert report["flips"] == []


def test_cli_scan_multi_server_files_and_directory(tmp_path: Path) -> None:
    server_a, server_b = _collision_fixtures(tmp_path)

    single = runner.invoke(app, ["scan", str(server_b)])
    assert single.exit_code == 0
    assert "No confusable tool soup detected" in single.output or "server_b:" not in single.output

    multi = runner.invoke(app, ["scan", str(server_a), str(server_b)])
    assert multi.exit_code == 0
    assert "Loaded 2 server(s): server_a, server_b" in multi.output
    assert "server_a:shared_tool" in multi.output
    assert "server_b:shared_tool" in multi.output
    assert "server_b:mirror_tool" in multi.output
    assert "server_a vs server_b" in multi.output
    assert "1 exact name collision(s) and 2 cross-server overlap(s)" in multi.output

    snapshots_dir = tmp_path / "snaps"
    snapshots_dir.mkdir()
    server_a.rename(snapshots_dir / "server_a.json")
    server_b.rename(snapshots_dir / "server_b.json")
    directory = runner.invoke(app, ["scan", str(snapshots_dir)])
    assert directory.exit_code == 0
    assert "server_a:shared_tool" in directory.output
    assert "server_b:shared_tool" in directory.output

    strict = runner.invoke(
        app, ["scan", str(snapshots_dir), "--fail-on-soup"]
    )
    assert strict.exit_code == 1


def test_cli_scan_multi_server_clean_and_errors(tmp_path: Path) -> None:
    server_a = _write_snapshot(
        tmp_path / "a.json", "server_a", [_tool("weather", "Fetch weather forecasts.")]
    )
    server_b = _write_snapshot(
        tmp_path / "b.json", "server_b", [_tool("email", "Send email notifications.")]
    )
    clean = runner.invoke(app, ["scan", str(server_a), str(server_b)])
    assert clean.exit_code == 0
    assert "No cross-server tool name collisions or confusable soup detected." in clean.output

    missing = runner.invoke(app, ["scan", str(tmp_path / "missing.json")])
    assert missing.exit_code == 1
    assert "Error running scan" in missing.output

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty = runner.invoke(app, ["scan", str(empty_dir)])
    assert empty.exit_code == 1
    assert "No snapshot JSON files found in directory" in empty.output


def test_cli_test_multi_server_reports_origin_flips(tmp_path: Path) -> None:
    v1a, v1b, v2b, tests = _routing_fixtures(tmp_path)
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    v1a.rename(baseline_dir / "server_a.json")
    v1b.rename(baseline_dir / "server_b.json")
    v1a = baseline_dir / "server_a.json"
    v1b = baseline_dir / "server_b.json"
    md_out = tmp_path / "report.md"

    result = runner.invoke(
        app,
        [
            "test",
            str(v1a),
            str(v2b),
            str(tests),
            "--baseline",
            str(baseline_dir),
            "--fail-on-regression",
            "--output",
            str(md_out),
        ],
    )
    assert result.exit_code == 1
    assert "server_a:lookup" in result.output
    assert "server_b:lookup" in result.output
    assert "Routing Flips vs Baseline" in result.output
    assert "FAIL (REGRESSION)" in result.output
    assert md_out.exists()
    markdown = md_out.read_text(encoding="utf-8")
    assert "server_a:lookup" in markdown
    assert "server_b:lookup" in markdown

    relaxed = runner.invoke(
        app,
        [
            "test",
            str(v1a),
            str(v2b),
            str(tests),
            "--baseline",
            str(v1a),
            "--baseline",
            str(v1b),
        ],
    )
    assert relaxed.exit_code == 0
    assert "server_a:lookup" in relaxed.output
    assert "server_b:lookup" in relaxed.output


def test_cli_test_multi_server_argument_errors(tmp_path: Path) -> None:
    v1a, _, v2b, tests = _routing_fixtures(tmp_path)

    too_few = runner.invoke(app, ["test", str(v1a)])
    assert too_few.exit_code == 1
    assert "Provide at least one snapshot input" in too_few.output

    missing_baseline = runner.invoke(
        app,
        [
            "test",
            str(v1a),
            str(v2b),
            str(tests),
            "--baseline",
            str(tmp_path / "missing.json"),
        ],
    )
    assert missing_baseline.exit_code == 1
    assert "Snapshot input not found" in missing_baseline.output


def test_cli_single_snapshot_outputs_remain_backward_compatible() -> None:
    scan_result = runner.invoke(app, ["scan", "examples/demo_v2.json"])
    assert scan_result.exit_code == 0
    assert "Found 1 confusable tool pair(s)" in scan_result.output
    assert "Cross-Server" not in scan_result.output

    test_result = runner.invoke(
        app,
        [
            "test",
            "examples/demo_v2.json",
            "examples/routing_tests.yaml",
            "--baseline",
            "examples/demo_v1.json",
        ],
    )
    assert test_result.exit_code == 0
    assert "FAIL (REGRESSION)" in test_result.output
    assert "query_db_records" in test_result.output
    assert "server_name" not in test_result.output
