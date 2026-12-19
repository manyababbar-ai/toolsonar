"""Self-contained offline HTML report rendering for ToolSonar."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from toolsonar.engine import scan_tool_soup, test_routing, xray_snapshot

# Illustrative blended input-token price for the offline cost KPI card.
ESTIMATED_COST_PER_MILLION_USD = 2.50

_CSS = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body {
  margin: 0; padding: 2rem; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  line-height: 1.5; background: #f6f8fb; color: #172026;
}
main { max-width: 1100px; margin: 0 auto; }
h1 { margin: 0 0 0.25rem; font-size: 2rem; }
h2 { margin: 2rem 0 0.75rem; font-size: 1.25rem; }
.subtitle { margin: 0 0 1.5rem; color: #51606d; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 1rem; }
.card {
  background: #fff; border: 1px solid #dbe3ec; border-radius: 12px; padding: 1rem;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
}
.label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: #51606d; }
.value { font-size: 1.7rem; font-weight: 700; margin-top: 0.15rem; }
.panel { background: #fff; border: 1px solid #dbe3ec; border-radius: 12px; padding: 1rem; }
table { width: 100%; border-collapse: collapse; background: #fff; }
th, td { text-align: left; padding: 0.6rem 0.7rem; border-bottom: 1px solid #e6ecf3; vertical-align: top; }
th { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.03em; color: #51606d; }
.bar-row { display: grid; grid-template-columns: minmax(150px, 240px) 1fr 70px; gap: 0.75rem; align-items: center; padding: 0.45rem 0; }
.bar-track { height: 12px; background: #e8eef5; border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; background: #2563eb; border-radius: 999px; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.pass { color: #18794e; font-weight: 600; }
.fail { color: #b42318; font-weight: 600; }
.muted { color: #6b7a89; }
@media (prefers-color-scheme: dark) {
  body { background: #0f1419; color: #e6edf3; }
  .subtitle, .label, th, .muted { color: #9aa8b6; }
  .card, .panel, table { background: #161d24; border-color: #2a333d; }
  th, td { border-bottom-color: #2a333d; }
  .bar-track { background: #26313c; }
}
"""


def _e(value: Any) -> str:
    """Escape a value for safe insertion into HTML text or attributes."""
    return escape(str(value), quote=True)


def _kpi(label: str, value: str) -> str:
    return (
        '<div class="card">'
        f'<div class="label">{_e(label)}</div>'
        f'<div class="value">{_e(value)}</div>'
        "</div>"
    )


def _render_token_chart(xray: list[dict[str, Any]]) -> str:
    if not xray:
        return '<p class="muted">No tools found in snapshot.</p>'
    max_tokens = max(int(item.get("tokens", 0)) for item in xray) or 1
    rows = []
    for item in xray:
        tokens = int(item.get("tokens", 0))
        width = min(100.0, (tokens / max_tokens) * 100.0)
        name = _e(item.get("name", "unnamed"))
        description = _e(item.get("description", "") or "")
        rows.append(
            '<div class="bar-row">'
            f"<div><strong>{name}</strong>"
            f'<div class="muted">{description}</div></div>'
            '<div class="bar-track">'
            f'<div class="bar-fill" style="width: {width:.1f}%"></div>'
            "</div>"
            f'<div class="num">{tokens}</div>'
            "</div>"
        )
    return "".join(rows)


def _render_soup_table(pairs: list[dict[str, Any]]) -> str:
    if not pairs:
        return '<p class="muted">No confusable tool soup detected.</p>'
    rows = []
    for pair in pairs:
        rows.append(
            "<tr>"
            f"<td>{_e(pair.get('tool_a', ''))}</td>"
            f"<td>{_e(pair.get('tool_b', ''))}</td>"
            f"<td class=\"num\">{_e(pair.get('score', ''))}</td>"
            f"<td>{_e(pair.get('reason', ''))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Tool A</th><th>Tool B</th><th>Similarity</th><th>Reason</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _render_routing_table(report: dict[str, Any], has_baseline: bool) -> str:
    results = report.get("results", [])
    if not results:
        return '<p class="muted">No routing tests executed.</p>'
    if has_baseline:
        header = (
            "<tr><th>Query</th><th>Expected</th><th>Actual</th>"
            "<th>Baseline</th><th>Status</th></tr>"
        )
    else:
        header = "<tr><th>Query</th><th>Expected</th><th>Actual</th><th>Status</th></tr>"

    rows = []
    for item in results:
        passed = bool(item.get("passed"))
        status = "PASS" if passed else "FAIL"
        if item.get("flipped"):
            status += " (regression)" if passed is False else " (fixed)"
        css = "pass" if passed else "fail"
        cells = [
            f"<td>{_e(item.get('query', ''))}</td>",
            f"<td>{_e(item.get('expected_tool', ''))}</td>",
            f"<td>{_e(item.get('actual_tool', ''))}</td>",
        ]
        if has_baseline:
            cells.append(f"<td>{_e(item.get('baseline_tool', ''))}</td>")
        cells.append(f'<td class="{css}">{_e(status)}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        "<table><thead>"
        + header
        + "</thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _render_flips_table(flips: list[dict[str, Any]]) -> str:
    if not flips:
        return '<p class="muted">No routing flips detected against baseline.</p>'
    rows = []
    for flip in flips:
        kind = "Regression" if flip.get("regression") else "Fixed"
        css = "fail" if flip.get("regression") else "pass"
        rows.append(
            "<tr>"
            f"<td>{_e(flip.get('query', ''))}</td>"
            f"<td>{_e(flip.get('expected', ''))}</td>"
            f"<td>{_e(flip.get('baseline_routed', ''))}</td>"
            f"<td>{_e(flip.get('current_routed', ''))}</td>"
            f'<td class="{css}">{_e(kind)}</td>'
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Query</th><th>Expected</th><th>Baseline Routed</th>"
        "<th>Current Routed</th><th>Kind</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def render_html_report(
    snapshot_path: str | Path,
    tests_path: str | Path | None = None,
    baseline_path: str | Path | None = None,
    threshold: float = 0.65,
) -> str:
    """Render a self-contained offline HTML report for a snapshot and optional tests."""
    xray = xray_snapshot(snapshot_path)
    pairs = scan_tool_soup(snapshot_path, threshold=threshold)
    routing = (
        test_routing(snapshot_path, tests_path, baseline_path=baseline_path)
        if tests_path is not None
        else None
    )

    total_tokens = sum(int(item.get("tokens", 0)) for item in xray)
    estimated_cost = total_tokens / 1_000_000 * ESTIMATED_COST_PER_MILLION_USD

    if routing is not None:
        passed = int(routing.get("passed_tests", 0))
        total = int(routing.get("total_tests", 0))
        tests_kpi = f"{passed}/{total} passed ({total - passed} failed)"
        has_baseline = bool(routing.get("has_baseline"))
        routing_html = _render_routing_table(routing, has_baseline)
        flips_html = (
            _render_flips_table(routing.get("flips", []))
            if has_baseline
            else '<p class="muted">Provide a baseline snapshot to compare routing flips.</p>'
        )
    else:
        tests_kpi = "N/A (no tests file)"
        routing_html = '<p class="muted">No routing tests file provided.</p>'
        flips_html = '<p class="muted">No routing tests file provided.</p>'

    kpis = "".join(
        [
            _kpi("Total Tokens", str(total_tokens)),
            _kpi("Confusable Pairs", str(len(pairs))),
            _kpi("Passed / Failed Tests", tests_kpi),
            _kpi("Estimated Cost", f"${estimated_cost:.4f}"),
        ]
    )
    source_name = _e(snapshot_path)
    cost_note = _e(
        f"Estimated at ${ESTIMATED_COST_PER_MILLION_USD:.2f} per 1M input tokens "
        f"(threshold {threshold})."
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ToolSonar Report - {source_name}</title>
<style>{_CSS}</style>
</head>
<body>
<main>
<h1>ToolSonar Report</h1>
<p class="subtitle">Snapshot: {source_name} &middot; {cost_note}</p>
<section class="kpis">{kpis}</section>
<h2>Token X-ray</h2>
<section class="panel">{_render_token_chart(xray)}</section>
<h2>Confusable Tool Pairs</h2>
<section class="panel">{_render_soup_table(pairs)}</section>
<h2>Routing Test Results</h2>
<section class="panel">{routing_html}</section>
<h2>Routing Flips vs Baseline</h2>
<section class="panel">{flips_html}</section>
</main>
</body>
</html>
"""
