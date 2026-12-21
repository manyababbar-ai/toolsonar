"""Typer CLI interface for ToolSonar."""

import json
from pathlib import Path
from typing import Annotated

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
    generate_snapshot_from_command,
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


@app.command("snapshot")
def cmd_snapshot(
    input_file: Annotated[
        Path | None,
        typer.Argument(help="Path to MCP tools/list JSON or server config."),
    ] = None,
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to save clean JSON snapshot."),
    ] = Path("snapshot.json"),
    from_cmd: Annotated[
        str | None,
        typer.Option(
            "--from-cmd",
            help="Command line for a local MCP stdio server to capture tools/list from.",
        ),
    ] = None,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Timeout in seconds for MCP stdio capture."),
    ] = 10.0,
) -> None:
    """Read MCP tools/list JSON/config or a stdio server command and save a clean snapshot."""
    if from_cmd is not None:
        source_label = f"command {from_cmd}"
    elif input_file is not None:
        source_label = str(input_file)
    else:
        err_console.print(
            "[bold red]Error generating snapshot:[/bold red] "
            "Provide an input file or --from-cmd."
        )
        raise typer.Exit(code=1)

    console.print(f"[bold cyan]Generating snapshot from {source_label}...[/bold cyan]")
    try:
        if from_cmd is not None:
            snapshot = generate_snapshot_from_command(
                from_cmd, output, timeout=timeout
            )
        else:
            assert input_file is not None
            snapshot = generate_snapshot(input_file, output)
    except Exception as exc:
        err_console.print(f"[bold red]Error generating snapshot:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    tool_count = len(snapshot.get("tools", []))
    console.print(f"[bold green]Saved snapshot to {output}[/bold green] ({tool_count} tools)")


@app.command("xray")
def cmd_xray(
    snapshot_file: Annotated[
        Path,
        typer.Argument(help="Path to toolsonar snapshot JSON."),
    ],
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
) -> None:
    """Print per-tool schema token cost using offline tokenizer."""
    console.print(f"[bold cyan]Running Token X-ray on {snapshot_file}...[/bold cyan]")
    try:
        results = xray_snapshot(snapshot_file)
        # Validate pricing inputs even when the snapshot has zero tools.
        estimate_monthly_cost(0, calls_per_day, model)
    except Exception as exc:
        err_console.print(f"[bold red]Error running X-ray:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Tool Schema Token X-ray")
    table.add_column("Tool Name", style="cyan", no_wrap=True)
    table.add_column("Token Cost", justify="right", style="magenta")
    table.add_column("Est. Monthly Cost", justify="right", style="green")
    table.add_column("Description Preview", style="dim")

    total_tokens = 0
    for item in results:
        total_tokens += item["tokens"]
        monthly_cost = estimate_monthly_cost(item["tokens"], calls_per_day, model)
        desc = item["description"]
        preview = desc[:60] + ("..." if len(desc) > 60 else "")
        table.add_row(
            item["name"],
            str(item["tokens"]),
            f"${monthly_cost:,.2f}",
            preview,
        )

    total_monthly_cost = estimate_monthly_cost(total_tokens, calls_per_day, model)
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


@app.command("scan")
def cmd_scan(
    snapshot_file: Annotated[
        Path,
        typer.Argument(help="Path to toolsonar snapshot JSON."),
    ],
    threshold: Annotated[
        float,
        typer.Option("--threshold", "-t", help="Similarity threshold for tool soup detection."),
    ] = 0.65,
    fail_on_soup: Annotated[
        bool,
        typer.Option("--fail-on-soup", help="Exit with code 1 if confusable tool pairs are found."),
    ] = False,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Routing backend: bm25 (default) or hybrid."),
    ] = "bm25",
    output_format: Annotated[
        str,
        typer.Option("--format", help="Output format: table or sarif."),
    ] = "table",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to write SARIF output."),
    ] = None,
) -> None:
    """Run BM25 similarity across tool descriptions and flag confusable pairs (tool soup)."""
    if output_format not in {"table", "sarif"}:
        err_console.print(
            f"[bold red]Unsupported format:[/bold red] {output_format}. "
            "Expected 'table' or 'sarif'."
        )
        raise typer.Exit(code=1)

    if output_format == "table":
        console.print(
            f"[bold cyan]Scanning for confusable tool soup in {snapshot_file} "
            f"(threshold: {threshold})...[/bold cyan]"
        )
    try:
        pairs = scan_tool_soup(snapshot_file, threshold=threshold, backend=backend)
    except Exception as exc:
        err_console.print(f"[bold red]Error running scan:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if output_format == "sarif":
        from toolsonar.exporters.sarif import format_scan_sarif

        rendered = json.dumps(
            format_scan_sarif(pairs, snapshot_file),
            indent=2,
        )
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered + "\n", encoding="utf-8")
        else:
            typer.echo(rendered)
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
        Path,
        typer.Argument(help="Path to toolsonar snapshot JSON."),
    ],
    tests_file: Annotated[
        Path,
        typer.Argument(help="Path to YAML routing tests file."),
    ],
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
) -> None:
    """Evaluate YAML routing queries and print a Markdown PR comment flip report."""
    try:
        report = test_routing(
            snapshot_file, tests_file, baseline_path=baseline, backend=backend
        )
    except Exception as exc:
        err_console.print(f"[bold red]Error running tests:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    markdown_report = format_routing_markdown(report)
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


@app.command("optimize")
def cmd_optimize(
    snapshot_file: Annotated[
        Path,
        typer.Argument(help="Path to toolsonar snapshot JSON to optimize."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to write the optimized snapshot JSON."),
    ] = Path("optimized_snapshot.json"),
    tests_file: Annotated[
        Path | None,
        typer.Option(
            "--tests",
            help="Path to YAML routing tests for zero-flip verification.",
        ),
    ] = None,
    strip_schema_metadata: Annotated[
        bool,
        typer.Option(
            "--strip-schema-metadata/--keep-schema-metadata",
            help="Remove non-essential/redundant schema metadata from the output.",
        ),
    ] = True,
) -> None:
    """Shrink verbose tool descriptions/schema metadata with optional zero-flip check."""
    from toolsonar.optimizer import RoutingFlipError, optimize_snapshot_file

    console.print(f"[bold cyan]Optimizing snapshot {snapshot_file}...[/bold cyan]")
    try:
        report = optimize_snapshot_file(
            snapshot_file,
            output_path=output,
            tests_path=tests_file,
            strip_schema_metadata=strip_schema_metadata,
        )
    except RoutingFlipError as exc:
        err_console.print(
            f"[bold red]Optimization aborted: {len(exc.flips)} routing flip(s) "
            "detected. Output was not written.[/bold red]"
        )
        for flip in exc.flips:
            err_console.print(
                f"  - Query: {flip['query']} | expected: {flip['expected_tool']} | "
                f"original: {flip['original_routed']} -> "
                f"optimized: {flip['optimized_routed']}"
            )
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        err_console.print(f"[bold red]Error optimizing snapshot:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    flips = report.get("routing_flips", [])
    console.print(
        f"[bold green]Saved {report['percent_reduction']:.1f}% tokens | "
        f"{len(flips)} routing flips[/bold green]"
    )
    console.print(
        f"Before: {report['tokens_before']} tokens -> "
        f"After: {report['tokens_after']} tokens "
        f"(saved {report['tokens_saved']} tokens)"
    )
    console.print(f"[bold green]Wrote optimized snapshot to {output}[/bold green]")


if __name__ == "__main__":
    app()
