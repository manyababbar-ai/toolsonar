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


def _resolve_path(explicit: Path | None, config_value: str | None) -> Path | None:
    """Return an explicit CLI path or fall back to a configured path string."""
    if explicit is not None:
        return explicit
    if config_value:
        return Path(config_value)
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
            _resolve_path(snapshot_file, config.snapshot),
            "Snapshot path",
            "snapshot",
        )
        resolved_baseline = _resolve_path(baseline, config.baseline)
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
            _resolve_path(snapshot_file, config.snapshot),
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
        pairs = scan_tool_soup(resolved_snapshot, threshold=resolved_threshold)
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
            _resolve_path(snapshot_file, config.snapshot),
            "Snapshot path",
            "snapshot",
        )
        resolved_tests = _require_path(
            _resolve_path(tests_file, config.tests),
            "Routing tests path",
            "tests",
        )
        resolved_baseline = _resolve_path(baseline, config.baseline)
        report = test_routing(
            resolved_snapshot,
            resolved_tests,
            baseline_path=resolved_baseline,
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


if __name__ == "__main__":
    app()
