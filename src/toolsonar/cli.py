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
from toolsonar.disambiguate import explain_confusable_pairs, explain_routing_flips
from toolsonar.engine import (
    format_routing_markdown,
    generate_snapshot,
    scan_tool_soup,
    test_routing,
    xray_snapshot,
)
from toolsonar.security import scan_tool_security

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
    security: Annotated[
        bool,
        typer.Option(
            "--security",
            help="Also scan tool descriptions and schemas for poisoning/injection patterns.",
        ),
    ] = False,
    fail_on_security: Annotated[
        bool,
        typer.Option(
            "--fail-on-security",
            help=(
                "Run the security scan and exit with code 1 if tool-poisoning or "
                "prompt-injection patterns are found."
            ),
        ),
    ] = False,
    explain: Annotated[
        bool,
        typer.Option(
            "--explain",
            help="Show read-only BM25 token attribution for confusable tool pairs.",
        ),
    ] = False,
) -> None:
    """Run BM25 similarity across tool descriptions and flag confusable pairs (tool soup)."""
    console.print(
        f"[bold cyan]Scanning for confusable tool soup in {snapshot_file} "
        f"(threshold: {threshold})...[/bold cyan]"
    )
    try:
        pairs = scan_tool_soup(snapshot_file, threshold=threshold, backend=backend)
        run_security = security or fail_on_security
        security_findings = scan_tool_security(snapshot_file) if run_security else []
        pair_explanations = (
            explain_confusable_pairs(snapshot_file, threshold=threshold)
            if explain and pairs
            else []
        )
    except Exception as exc:
        err_console.print(f"[bold red]Error running scan:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if not pairs:
        console.print(
            "[bold green]No confusable tool soup detected. Clean schema separation.[/bold green]"
        )
    else:
        table = Table(title="Confusable Tool Soup Warnings")
        table.add_column("Tool A", style="cyan")
        table.add_column("Tool B", style="yellow")
        table.add_column("Similarity", justify="right", style="magenta")
        table.add_column("Reason", style="dim")

        for pair in pairs:
            table.add_row(
                pair["tool_a"], pair["tool_b"], str(pair["score"]), pair["reason"]
            )

        console.print(table)
        console.print(
            f"\n[bold yellow]Found {len(pairs)} confusable tool pair(s).[/bold yellow] "
            "Consider clarifying descriptions."
        )

        if explain:
            console.print("\n[bold]BM25 Token Attribution (--explain)[/bold]")
            for explanation in pair_explanations:
                terms = ", ".join(
                    f"{item['term']} ({item['score']})"
                    for item in explanation["shared_terms"]
                )
                console.print(
                    f"[cyan]{explanation['tool_a']}[/cyan] vs "
                    f"[yellow]{explanation['tool_b']}[/yellow]: "
                    f"{terms or 'no shared weighted terms'}"
                )
                console.print(f"  [dim]Hint: {explanation['hint']}[/dim]")

    if security or fail_on_security:
        if security_findings:
            security_table = Table(title="Tool Poisoning / Prompt Injection Findings")
            security_table.add_column("Tool", style="cyan")
            security_table.add_column("Field", style="yellow")
            security_table.add_column("Category", style="magenta")
            security_table.add_column("Severity")
            security_table.add_column("Evidence", style="dim")
            for finding in security_findings:
                security_table.add_row(
                    finding["tool"],
                    finding["field"],
                    finding["category"],
                    finding["severity"],
                    finding["evidence"],
                )
            console.print(security_table)
            console.print(
                f"\n[bold red]Found {len(security_findings)} security finding(s).[/bold red]"
            )
        else:
            console.print(
                "[bold green]No tool-poisoning or prompt-injection patterns "
                "detected.[/bold green]"
            )

    if fail_on_soup and pairs:
        raise typer.Exit(code=1)
    if fail_on_security and security_findings:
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
    explain: Annotated[
        bool,
        typer.Option(
            "--explain",
            help="Show shared BM25 token attribution behind routing flips.",
        ),
    ] = False,
) -> None:
    """Evaluate YAML routing queries and print a Markdown PR comment flip report."""
    try:
        report = test_routing(
            snapshot_file, tests_file, baseline_path=baseline, backend=backend
        )
        explanations = (
            explain_routing_flips(snapshot_file, tests_file, baseline_path=baseline)
            if explain
            else []
        )
    except Exception as exc:
        err_console.print(f"[bold red]Error running tests:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    markdown_report = format_routing_markdown(report)
    typer.echo(markdown_report)

    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(markdown_report + "\n", encoding="utf-8")

    if explain:
        console.print("\n[bold]Routing Flip Token Attribution (--explain)[/bold]")
        if not explanations:
            console.print("No routing flips to explain.")
        for explanation in explanations:
            terms = ", ".join(
                f"{item['term']} ({item['score']})"
                for item in explanation["shared_terms"]
            )
            console.print(
                f"[cyan]{explanation['baseline_routed']}[/cyan] -> "
                f"[yellow]{explanation['current_routed']}[/yellow] for query "
                f"'{explanation['query']}': {terms or 'no shared weighted terms'}"
            )
            console.print(f"  [dim]Hint: {explanation['hint']}[/dim]")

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
