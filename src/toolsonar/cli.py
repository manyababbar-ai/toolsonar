"""Typer CLI interface for ToolSonar."""

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from toolsonar.cost import (
    DEFAULT_CALLS_PER_DAY,
    DEFAULT_MODEL,
    estimate_monthly_cost,
)
from toolsonar.engine import (
    format_routing_markdown,
    generate_snapshot,
    scan_tool_soup,
    test_routing,
    xray_snapshot,
)

app = typer.Typer(
    name="toolsonar",
    help="Catch MCP tool-routing regressions and confusable tool soup.",
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)


@app.command("report")
def cmd_report(
    snapshot_file: Annotated[
        Path,
        typer.Argument(help="Path to toolsonar snapshot JSON."),
    ],
    html_out: Annotated[
        Path,
        typer.Option("--html", help="Path to write the self-contained HTML report."),
    ] = Path("toolsonar-report.html"),
    tests_file: Annotated[
        Path | None,
        typer.Option("--tests", help="Optional YAML routing tests file."),
    ] = None,
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", "-b", help="Optional baseline snapshot for flip analysis."),
    ] = None,
    threshold: Annotated[
        float,
        typer.Option("--threshold", "-t", help="Similarity threshold for tool soup detection."),
    ] = 0.65,
) -> None:
    """Export an offline self-contained HTML report of xray, soup, and routing results."""
    from toolsonar.reporters.html import render_html_report

    try:
        rendered = render_html_report(
            snapshot_file,
            tests_path=tests_file,
            baseline_path=baseline,
            threshold=threshold,
        )
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(rendered, encoding="utf-8")
    except Exception as exc:
        err_console.print(f"[bold red]Error generating HTML report:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    typer.echo(f"Saved HTML report to {html_out}")


def _resolve_path(
    explicit: Path | None,
    config_value: str | None,
    config_base_dir: Path | None = None,
) -> Path | None:
    """Return an explicit CLI path or a config path relative to the config file."""
    if explicit is not None:
        return explicit
    if config_value:
        candidate = Path(config_value)
        if not candidate.is_absolute() and config_base_dir is not None:
            return config_base_dir / candidate
        return candidate
    return None


def _require_path(value: Path | None, label: str, config_key: str) -> Path:
    if value is None:
        raise ValueError(
            f"{label} is required (pass it on the command line or set "
            f"'{config_key}' in .toolsonar.yaml)"
        )
    return value


@app.command("snapshot")
def cmd_snapshot(
    input_file: Annotated[
        Path,
        typer.Argument(help="Path to MCP tools/list JSON or server config."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to save clean JSON snapshot."),
    ] = Path("snapshot.json"),
) -> None:
    """Read MCP tools/list JSON and save a sanitized, clean snapshot."""
    console.print(f"[bold cyan]Generating snapshot from {input_file}...[/bold cyan]")
    try:
        snapshot = generate_snapshot(input_file, output)
    except Exception as exc:
        err_console.print(f"[bold red]Error generating snapshot:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    tool_count = len(snapshot.get("tools", []))
    console.print(f"[bold green]Saved snapshot to {output}[/bold green] ({tool_count} tools)")


@app.command("xray")
def cmd_xray(
    snapshot_file: Annotated[
        Path | None,
        typer.Argument(help="Path to toolsonar snapshot JSON."),
    ] = None,
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model pricing tier for monthly cost estimate."),
    ] = DEFAULT_MODEL,
    calls_per_day: Annotated[
        int,
        typer.Option(
            "--calls-per-day",
            help="Estimated API calls per day for monthly cost estimate.",
        ),
    ] = DEFAULT_CALLS_PER_DAY,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Fail with exit code 1 if total tokens exceed limit."),
    ] = None,
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", "-b", help="Baseline snapshot for per-tool token deltas."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print pure JSON output without Rich formatting."),
    ] = False,
) -> None:
    """Print per-tool schema token cost using offline tokenizer."""
    if not json_output:
        console.print(f"[bold cyan]Running Token X-ray on {snapshot_file}...[/bold cyan]")
    try:
        from toolsonar.budget import diff_xray, evaluate_token_budget
        from toolsonar.config import load_config

        config = load_config()
        resolved_snapshot = _require_path(
            _resolve_path(snapshot_file, config.snapshot, config.base_dir),
            "Snapshot path",
            "snapshot",
        )
        resolved_baseline = _resolve_path(baseline, config.baseline, config.base_dir)
        if max_tokens is not None and max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")

        results = xray_snapshot(resolved_snapshot)
        # Validate pricing inputs even when the snapshot has zero tools.
        estimate_monthly_cost(0, calls_per_day, model)
        baseline_results = (
            xray_snapshot(resolved_baseline) if resolved_baseline is not None else None
        )
        diff = diff_xray(results, baseline_results) if baseline_results is not None else None
    except Exception as exc:
        err_console.print(f"[bold red]Error running X-ray:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    tool_rows: list[dict[str, Any]] = []
    total_tokens = 0
    for item in results:
        tokens = int(item["tokens"])
        total_tokens += tokens
        tool_rows.append(
            {
                "name": item["name"],
                "tokens": tokens,
                "estimated_monthly_cost": estimate_monthly_cost(tokens, calls_per_day, model),
                "description": item["description"],
            }
        )

    total_monthly_cost = estimate_monthly_cost(total_tokens, calls_per_day, model)
    budget = evaluate_token_budget(total_tokens, max_tokens) if max_tokens is not None else None

    if json_output:
        payload: dict[str, Any] = {
            "snapshot": str(resolved_snapshot),
            "model": model,
            "calls_per_day": calls_per_day,
            "total_tokens": total_tokens,
            "estimated_monthly_cost": total_monthly_cost,
            "tools": tool_rows,
        }
        if budget is not None:
            payload["budget"] = budget
        if diff is not None:
            payload["baseline"] = {
                "path": str(resolved_baseline),
                **diff,
            }
        typer.echo(json.dumps(payload, indent=2))
        if budget is not None and not budget["within_budget"]:
            raise typer.Exit(code=1)
        return

    table = Table(title="Tool Schema Token X-ray")
    table.add_column("Tool Name", style="cyan", no_wrap=True)
    table.add_column("Token Cost", justify="right", style="magenta")
    table.add_column("Est. Monthly Cost", justify="right", style="green")
    if diff is not None:
        table.add_column("Token Delta", justify="right", style="yellow")
    table.add_column("Description Preview", style="dim")

    diff_by_name = (
        {entry["name"]: entry for entry in diff["tools"]} if diff is not None else {}
    )
    for item in results:
        monthly_cost = estimate_monthly_cost(item["tokens"], calls_per_day, model)
        desc = item["description"]
        preview = desc[:60] + ("..." if len(desc) > 60 else "")
        row = [
            item["name"],
            str(item["tokens"]),
            f"${monthly_cost:,.2f}",
        ]
        if diff is not None:
            delta_entry = diff_by_name[item["name"]]
            if delta_entry["status"] == "new":
                delta_text = "NEW"
            else:
                delta_text = f"{delta_entry['delta']:+d}"
            row.append(delta_text)
        row.append(preview)
        table.add_row(*row)

    if diff is not None:
        for entry in diff["tools"]:
            if entry["status"] != "removed":
                continue
            table.add_row(
                entry["name"],
                "0",
                "$0.00",
                f"REMOVED ({entry['delta']:+d})",
                "Present only in baseline snapshot",
            )

    console.print(table)
    console.print(
        f"\n[bold]Total Context Footprint:[/bold] "
        f"[magenta]{total_tokens} tokens[/magenta] across {len(results)} tools."
    )
    console.print(
        f"[bold]Estimated Monthly Cost:[/bold] "
        f"[green]${total_monthly_cost:,.2f}[/green] "
        f"for '{model}' at {calls_per_day} calls/day (30 days)."
    )

    if diff is not None:
        percent = diff["percent_change"]
        percent_text = f"{percent:+.1f}%" if percent is not None else "n/a"
        console.print(
            f"[bold]Token Delta vs baseline:[/bold] "
            f"[yellow]{diff['total_delta']:+d} tokens[/yellow] "
            f"({percent_text}) from {diff['baseline_total_tokens']} baseline tokens."
        )

    if budget is not None:
        if budget["within_budget"]:
            console.print(
                f"[bold green]Token budget: PASS[/bold green] "
                f"({total_tokens} / {budget['max_tokens']} tokens)"
            )
        else:
            console.print(
                f"[bold red]Token budget: FAIL[/bold red] "
                f"({total_tokens} / {budget['max_tokens']} tokens, "
                f"{budget['over_by']} over limit)"
            )
            raise typer.Exit(code=1)


@app.command("scan")
def cmd_scan(
    snapshot_file: Annotated[
        Path | None,
        typer.Argument(help="Path to toolsonar snapshot JSON."),
    ] = None,
    threshold: Annotated[
        float | None,
        typer.Option("--threshold", "-t", help="Similarity threshold for tool soup detection."),
    ] = None,
    fail_on_soup: Annotated[
        bool,
        typer.Option("--fail-on-soup", help="Exit with code 1 if confusable tool pairs are found."),
    ] = False,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Routing backend: bm25 (default) or hybrid."),
    ] = "bm25",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print pure JSON output without Rich formatting."),
    ] = False,
) -> None:
    """Run BM25 similarity across tool descriptions and flag confusable pairs (tool soup)."""
    try:
        from toolsonar.config import load_config

        config = load_config()
        resolved_snapshot = _require_path(
            _resolve_path(snapshot_file, config.snapshot, config.base_dir),
            "Snapshot path",
            "snapshot",
        )
        resolved_threshold = (
            threshold
            if threshold is not None
            else (config.threshold if config.threshold is not None else 0.65)
        )
    except Exception as exc:
        err_console.print(f"[bold red]Error running scan:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if not json_output:
        console.print(
            f"[bold cyan]Scanning for confusable tool soup in {resolved_snapshot} "
            f"(threshold: {resolved_threshold})...[/bold cyan]"
        )
    try:
        pairs = scan_tool_soup(resolved_snapshot, threshold=resolved_threshold, backend=backend)
    except Exception as exc:
        err_console.print(f"[bold red]Error running scan:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        payload = {
            "snapshot": str(resolved_snapshot),
            "threshold": resolved_threshold,
            "count": len(pairs),
            "pairs": pairs,
        }
        typer.echo(json.dumps(payload, indent=2))
        if fail_on_soup and pairs:
            raise typer.Exit(code=1)
        return

    if not pairs:
        console.print(
            "[bold green]No confusable tool soup detected. Clean schema separation.[/bold green]"
        )
        return

    table = Table(title="Confusable Tool Soup Warnings")
    table.add_column("Tool A", style="cyan")
    table.add_column("Tool B", style="yellow")
    table.add_column("Similarity", justify="right", style="magenta")
    table.add_column("Reason", style="dim")

    for pair in pairs:
        table.add_row(pair["tool_a"], pair["tool_b"], str(pair["score"]), pair["reason"])

    console.print(table)
    console.print(
        f"\n[bold yellow]Found {len(pairs)} confusable tool pair(s).[/bold yellow] "
        "Consider clarifying descriptions."
    )
    if fail_on_soup:
        raise typer.Exit(code=1)


@app.command("diff")
def cmd_diff(
    old_snapshot: Annotated[
        Path,
        typer.Argument(help="Path to the baseline snapshot JSON."),
    ],
    new_snapshot: Annotated[
        Path,
        typer.Argument(help="Path to the updated snapshot JSON."),
    ],
    output_format: Annotated[
        str,
        typer.Option("--format", help="Output format: table, markdown, or json."),
    ] = "table",
) -> None:
    """Compare two snapshots and report structural tool and schema changes."""
    if output_format not in {"table", "markdown", "json"}:
        err_console.print(
            f"[bold red]Unsupported format:[/bold red] {output_format}. "
            "Expected 'table', 'markdown', or 'json'."
        )
        raise typer.Exit(code=1)

    from toolsonar.diff import diff_snapshots, format_diff_markdown

    try:
        report = diff_snapshots(old_snapshot, new_snapshot)
    except Exception as exc:
        err_console.print(f"[bold red]Error running diff:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if output_format == "json":
        import json

        typer.echo(json.dumps(report, indent=2))
        return

    if output_format == "markdown":
        typer.echo(format_diff_markdown(report), nl=False)
        return

    if not report["has_changes"]:
        console.print("[bold green]No structural snapshot changes detected.[/bold green]")
        return

    table = Table(title="ToolSonar Snapshot Diff")
    table.add_column("Change", style="cyan")
    table.add_column("Tool", style="yellow")
    table.add_column("Details", style="dim")

    for name in report["added_tools"]:
        table.add_row("Added tool", name, "")
    for name in report["removed_tools"]:
        table.add_row("Removed tool", name, "")
    for change in report["description_changes"]:
        table.add_row("Description changed", change["tool"], "Tool description updated")
    for change in report["schema_changes"]:
        parts: list[str] = []
        if change["added_parameters"]:
            parts.append("added: " + ", ".join(change["added_parameters"]))
        if change["removed_parameters"]:
            parts.append("removed: " + ", ".join(change["removed_parameters"]))
        if change["newly_required"]:
            parts.append("required: " + ", ".join(change["newly_required"]))
        if change["no_longer_required"]:
            parts.append("optional: " + ", ".join(change["no_longer_required"]))
        table.add_row("Schema changed", change["tool"], "; ".join(parts))

    console.print(table)


@app.command("test")
def cmd_test(
    snapshot_file: Annotated[
        Path | None,
        typer.Argument(help="Path to toolsonar snapshot JSON."),
    ] = None,
    tests_file: Annotated[
        Path | None,
        typer.Argument(help="Path to YAML routing tests file."),
    ] = None,
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", "-b", help="Path to baseline snapshot for regression comparison."),
    ] = None,
    fail_on_regression: Annotated[
        bool,
        typer.Option(
            "--fail-on-regression",
            help="Exit with code 1 if routing tests fail or regress against baseline.",
        ),
    ] = False,
    markdown_out: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to write the Markdown report."),
    ] = None,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Routing backend: bm25 (default) or hybrid."),
    ] = "bm25",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print pure JSON output without Markdown formatting."),
    ] = False,
) -> None:
    """Evaluate YAML routing queries and print a Markdown PR comment flip report."""
    try:
        from toolsonar.config import load_config

        config = load_config()
        resolved_snapshot = _require_path(
            _resolve_path(snapshot_file, config.snapshot, config.base_dir),
            "Snapshot path",
            "snapshot",
        )
        resolved_tests = _require_path(
            _resolve_path(tests_file, config.tests, config.base_dir),
            "Routing tests path",
            "tests",
        )
        resolved_baseline = _resolve_path(baseline, config.baseline, config.base_dir)
        report = test_routing(
            resolved_snapshot,
            resolved_tests,
            baseline_path=resolved_baseline,
            backend=backend,
        )
    except Exception as exc:
        err_console.print(f"[bold red]Error running tests:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    markdown_report = format_routing_markdown(report)
    if json_output:
        payload = {
            "snapshot": str(resolved_snapshot),
            "tests": str(resolved_tests),
            "baseline": str(resolved_baseline) if resolved_baseline is not None else None,
            **report,
        }
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(markdown_report)

    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(markdown_report + "\n", encoding="utf-8")

    has_regression = any(f["regression"] for f in report["flips"])
    has_failure = report["passed_tests"] < report["total_tests"]
    if fail_on_regression and (has_regression or has_failure):
        raise typer.Exit(code=1)


@app.command("policy")
def cmd_policy(
    snapshot_file: Annotated[
        Path,
        typer.Argument(help="Path to toolsonar snapshot JSON."),
    ],
    policy_file: Annotated[
        Path,
        typer.Argument(help="Path to YAML schema policy file."),
    ],
    fail_on_violation: Annotated[
        bool,
        typer.Option(
            "--fail-on-violation",
            help="Exit with code 1 if schema policy violations are found.",
        ),
    ] = False,
) -> None:
    """Evaluate YAML schema policy rules against a snapshot."""
    from toolsonar.policy import evaluate_policy, format_policy_report

    console.print(
        f"[bold cyan]Evaluating schema policy {policy_file} "
        f"against {snapshot_file}...[/bold cyan]"
    )
    try:
        report = evaluate_policy(snapshot_file, policy_file)
    except Exception as exc:
        err_console.print(f"[bold red]Error evaluating policy:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    typer.echo(format_policy_report(report))
    if fail_on_violation and not report["passed"]:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
