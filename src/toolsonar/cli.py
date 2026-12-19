"""Typer CLI interface for ToolSonar."""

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
    scan_tool_soup,
    test_routing,
    xray_snapshot,
)
from toolsonar.multi_server import analyze_multi_server, test_multi_server_routing

app = typer.Typer(
    name="toolsonar",
    help="Catch MCP tool-routing regressions and confusable tool soup.",
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)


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
    snapshot_paths: Annotated[
        list[Path],
        typer.Argument(
            help="One or more snapshot files, or a directory containing snapshot JSON files."
        ),
    ],
    threshold: Annotated[
        float,
        typer.Option("--threshold", "-t", help="Similarity threshold for tool soup detection."),
    ] = 0.65,
    fail_on_soup: Annotated[
        bool,
        typer.Option("--fail-on-soup", help="Exit with code 1 if confusable tool pairs are found."),
    ] = False,
) -> None:
    """Run BM25 similarity across tool descriptions and flag confusable pairs (tool soup)."""
    if not snapshot_paths:
        err_console.print("[bold red]Error running scan:[/bold red] Provide a snapshot input.")
        raise typer.Exit(code=1)

    is_multi_server = len(snapshot_paths) > 1 or snapshot_paths[0].is_dir()
    if is_multi_server:
        _run_multi_server_scan(snapshot_paths, threshold, fail_on_soup)
        return

    snapshot_file = snapshot_paths[0]
    console.print(
        f"[bold cyan]Scanning for confusable tool soup in {snapshot_file} "
        f"(threshold: {threshold})...[/bold cyan]"
    )
    try:
        pairs = scan_tool_soup(snapshot_file, threshold=threshold)
    except Exception as exc:
        err_console.print(f"[bold red]Error running scan:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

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


def _run_multi_server_scan(
    snapshot_paths: list[Path],
    threshold: float,
    fail_on_soup: bool,
) -> None:
    labels = ", ".join(str(path) for path in snapshot_paths)
    console.print(
        f"[bold cyan]Scanning for cross-server collisions across {labels} "
        f"(threshold: {threshold})...[/bold cyan]"
    )
    try:
        analysis = analyze_multi_server(snapshot_paths, threshold=threshold)
    except Exception as exc:
        err_console.print(f"[bold red]Error running scan:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    servers = ", ".join(analysis["servers"])
    console.print(
        f"[bold]Loaded {len(analysis['servers'])} server(s):[/bold] {servers}"
    )

    name_collisions = analysis["name_collisions"]
    overlaps = analysis["cross_server_overlaps"]
    if not name_collisions and not overlaps:
        console.print(
            "[bold green]No cross-server tool name collisions or confusable soup detected.[/bold green]"
        )
        return

    if name_collisions:
        collision_table = Table(title="Cross-Server Tool Name Shadowing")
        collision_table.add_column("Tool Name", style="cyan")
        collision_table.add_column("Origins", style="yellow")
        collision_table.add_column("Colliding Server Pairs", style="dim")
        for collision in name_collisions:
            origins = ", ".join(collision["origins"])
            server_pairs = ", ".join(
                f"{pair['server_a']} vs {pair['server_b']}"
                for pair in collision["server_pairs"]
            )
            collision_table.add_row(collision["tool_name"], origins, server_pairs)
        console.print(collision_table)

    if overlaps:
        overlap_table = Table(title="Cross-Server Confusable Tool Soup Warnings")
        overlap_table.add_column("Tool A", style="cyan", no_wrap=True)
        overlap_table.add_column("Tool B", style="yellow", no_wrap=True)
        overlap_table.add_column("Similarity", justify="right", style="magenta", no_wrap=True)
        for pair in overlaps:
            overlap_table.add_row(
                pair["tool_a"], pair["tool_b"], str(pair["score"])
            )
        console.print(overlap_table)

    console.print(
        f"\n[bold yellow]Found {len(name_collisions)} exact name collision(s) and "
        f"{len(overlaps)} cross-server overlap(s).[/bold yellow]"
    )
    if fail_on_soup:
        raise typer.Exit(code=1)


@app.command("test")
def cmd_test(
    paths: Annotated[
        list[Path],
        typer.Argument(
            help="One or more snapshot inputs (files or directory), followed by the YAML tests file."
        ),
    ],
    baseline: Annotated[
        list[Path] | None,
        typer.Option(
            "--baseline",
            "-b",
            help="Baseline snapshot file/directory (repeat option for multiple baselines).",
        ),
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
) -> None:
    """Evaluate YAML routing queries and print a Markdown PR comment flip report."""
    if len(paths) < 2:
        err_console.print(
            "[bold red]Error running tests:[/bold red] "
            "Provide at least one snapshot input followed by the routing tests YAML file."
        )
        raise typer.Exit(code=1)

    tests_file = paths[-1]
    snapshot_inputs = paths[:-1]
    baseline_inputs = baseline if baseline else None
    is_single_file = (
        len(snapshot_inputs) == 1
        and not snapshot_inputs[0].is_dir()
        and (
            baseline_inputs is None
            or (len(baseline_inputs) == 1 and not baseline_inputs[0].is_dir())
        )
    )

    try:
        if is_single_file:
            baseline_path = (
                baseline_inputs[0] if baseline_inputs is not None else None
            )
            report = test_routing(
                snapshot_inputs[0], tests_file, baseline_path=baseline_path
            )
        else:
            report = test_multi_server_routing(
                snapshot_inputs, tests_file, baseline_inputs=baseline_inputs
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


if __name__ == "__main__":
    app()
