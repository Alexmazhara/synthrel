"""
Command line interface for SynthRel data generator.
"""
from pathlib import Path
import time
from typing import Optional
import typer
import yaml
from rich.console import Console
from rich.table import Table

from synthrel.core.graph import SchemaDependencyGraph
from synthrel.core.models import (
    DatabaseSchemaConfig,
    TemporalDependencyConfig,
    TemporalOffsetConfig,
)
from synthrel.core.temporal import TemporalEngine
from synthrel.generators.distributions import DistributionSampler

app = typer.Typer(
    name="synthrel",
    help="Synthetic Relational Data Generator for DBMS Stress-Testing",
    add_completion=False,
)
console = Console()


def load_config(config_path: Path) -> DatabaseSchemaConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return DatabaseSchemaConfig.model_validate(data)


@app.command()
def validate(
    config_file: Path = typer.Argument(
        Path("configs/ecommerce_rules.yaml"),
        help="Path to YAML schema configuration",
    )
):
    """
    Validates YAML schema configuration, references, column types, and checks for cycles in DAG.
    """
    console.print(f"[bold blue]Loading configuration from:[/bold blue] {config_file}")
    try:
        config = load_config(config_file)
        graph = SchemaDependencyGraph(config)
        generation_order = graph.get_generation_order()

        console.print("[bold green]SUCCESS: Configuration is valid and DAG is acyclic![/bold green]\n")

        table = Table(title="Topological Generation Order")
        table.add_column("Step", justify="right", style="cyan")
        table.add_column("Table", style="magenta")
        table.add_column("Rows", justify="right", style="green")
        table.add_column("Predecessors (Must exist first)", style="yellow")

        for idx, table_name in enumerate(generation_order, start=1):
            rows = config.tables[table_name].target_rows
            preds = ", ".join(graph.get_dependencies_for_table(table_name)) or "None (Root)"
            table.add_row(str(idx), table_name, f"{rows:,}", preds)

        console.print(table)

    except Exception as e:
        console.print(f"[bold red]Validation failed:[/bold red] {e}")
        raise typer.Exit(code=1)


@app.command()
def export_mermaid(
    config_file: Path = typer.Argument(
        Path("configs/ecommerce_rules.yaml"),
        help="Path to YAML schema configuration",
    )
):
    """
    Exports the dependency graph to Mermaid markdown.
    """
    config = load_config(config_file)
    graph = SchemaDependencyGraph(config)
    console.print(graph.to_mermaid())


@app.command()
def verify_temporal_cascade(
    samples: int = typer.Option(10000, help="Number of records to simulate in temporal cascade")
):
    """
    Demonstrates and mathematically verifies a 4-level temporal cascade:
    Customer.created_at -> Order.created_at -> Payment.date -> Shipment.shipped_at -> Shipment.delivered_at
    """
    console.print(f"[bold blue]Simulating temporal cascade on {samples:,} records...[/bold blue]")
    t_start_gen = time.perf_counter()
    sampler = DistributionSampler(seed=42)
    engine = TemporalEngine(sampler)

    cust_created = engine.generate_timeline(
        "2023-01-01T00:00:00", "2024-01-01T00:00:00", samples, distribution="poisson_timeline"
    )

    order_cfg = TemporalDependencyConfig(
        parent_field="customers.created_at",
        offset=TemporalOffsetConfig(
            distribution="exponential", min_seconds=3600, scale_seconds=604800, max_seconds=31536000
        ),
    )
    order_created = engine.apply_temporal_offset(cust_created, order_cfg)

    pay_cfg = TemporalDependencyConfig(
        parent_field="orders.created_at",
        offset=TemporalOffsetConfig(
            distribution="exponential", min_seconds=60, scale_seconds=1800, max_seconds=172800
        ),
    )
    payment_dates = engine.apply_temporal_offset(order_created, pay_cfg)

    ship_cfg = TemporalDependencyConfig(
        parent_field="payments.payment_date",
        offset=TemporalOffsetConfig(
            distribution="normal", min_seconds=7200, mean_seconds=86400, std_seconds=28800, max_seconds=432000
        ),
    )
    shipped_at = engine.apply_temporal_offset(payment_dates, ship_cfg)

    deliv_cfg = TemporalDependencyConfig(
        parent_field="shipments.shipped_at",
        offset=TemporalOffsetConfig(
            distribution="normal", min_seconds=86400, mean_seconds=259200, std_seconds=86400, max_seconds=1209600
        ),
    )
    delivered_at = engine.apply_temporal_offset(shipped_at, deliv_cfg)
    t_end_gen = time.perf_counter()

    t_start_val = time.perf_counter()
    ok1, v1 = engine.validate_temporal_integrity(cust_created, order_created)
    ok2, v2 = engine.validate_temporal_integrity(order_created, payment_dates)
    ok3, v3 = engine.validate_temporal_integrity(payment_dates, shipped_at)
    ok4, v4 = engine.validate_temporal_integrity(shipped_at, delivered_at)
    t_end_val = time.perf_counter()

    gen_duration = t_end_gen - t_start_gen
    val_duration = t_end_val - t_start_val
    total_timestamps = samples * 5
    throughput = total_timestamps / gen_duration if gen_duration > 0 else 0

    table = Table(title="Temporal Integrity Verification Results")
    table.add_column("Constraint Chain", style="cyan")
    table.add_column("Total Rows", justify="right")
    table.add_column("Violations", justify="right")
    table.add_column("Integrity Rate", justify="right", style="green")

    def row(label, viol):
        rate = f"{(samples - viol) / samples * 100:.2f}%"
        table.add_row(label, f"{samples:,}", str(viol), rate)

    row("Customer created <= Order created", v1)
    row("Order created <= Payment date", v2)
    row("Payment date <= Shipped at", v3)
    row("Shipped at <= Delivered at", v4)

    console.print(table)
    if ok1 and ok2 and ok3 and ok4:
        console.print("[bold green]ALL TEMPORAL INVARIANTS SATISFIED (100.00% integrity)![/bold green]")
    else:
        console.print("[bold red]FAIL: Invariants were violated![/bold red]")

    perf_table = Table(title="Benchmark Performance Metrics", show_header=True)
    perf_table.add_column("Metric", style="yellow")
    perf_table.add_column("Value", justify="right", style="cyan")
    perf_table.add_row("Total Events Generated (5 levels)", f"{total_timestamps:,}")
    perf_table.add_row("Generation Time", f"{gen_duration:.4f} sec ({gen_duration * 1000:.1f} ms)")
    perf_table.add_row("Throughput (Generation Speed)", f"{throughput:,.0f} timestamps/sec")
    perf_table.add_row("Integrity Verification Time", f"{val_duration:.4f} sec ({val_duration * 1000:.1f} ms)")
    console.print("\n", perf_table)


@app.command()
def generate(
    config_file: Path = typer.Argument(
        Path("configs/ecommerce_rules.yaml"),
        help="Path to YAML schema configuration",
    ),
    output_dir: Path = typer.Option(
        Path("output"), "--output-dir", "-o", help="Directory to save generated CSV files"
    ),
    scale: float = typer.Option(
        1.0, "--scale", "-s", help="Scale factor multiplier for row counts (e.g. 0.1, 1.0, 10.0)"
    ),
    batch_size: int = typer.Option(
        50000, "--batch-size", "-b", help="Chunk size for streaming generation"
    ),
    shuffle_dates: bool = typer.Option(
        False, "--shuffle-dates", help="A/B experiment mode: shuffle timestamps while preserving FKs"
    ),
    stream_to_pg: bool = typer.Option(
        False, "--stream-to-pg", help="Stream generated batches directly to PostgreSQL COPY without CSV files"
    ),
    sql_schema: Path = typer.Option(
        Path("schemas/ecommerce_schema.sql"), "--schema", help="DDL SQL file (used with --stream-to-pg)"
    ),
    dbname: str = typer.Option("postgres", "--dbname", help="PostgreSQL database name"),
    user: str = typer.Option("postgres", "--user", "-u", help="PostgreSQL username"),
    password: Optional[str] = typer.Option(None, "--password", "-p", help="PostgreSQL password"),
    host: str = typer.Option("localhost", "--host", "-h", help="PostgreSQL host"),
    port: int = typer.Option(5432, "--port", help="PostgreSQL port"),
):
    """
    Generates full synthetic relational dataset in chunked batches (to CSV or directly to PostgreSQL COPY).
    """
    from synthrel.generators.table_generator import TableDataGenerator
    from synthrel.loaders.csv_exporter import CsvExporter
    from synthrel.loaders.pg_loader import PostgreSQLLoader

    console.print(f"[bold blue]Loading configuration from:[/bold blue] {config_file}")
    console.print(
        f"[bold cyan]Scale:[/bold cyan] {scale}x | [bold cyan]Batch Size:[/bold cyan] {batch_size:,} | "
        f"[bold cyan]Shuffle Dates:[/bold cyan] {shuffle_dates}\n"
    )

    config = load_config(config_file)
    graph = SchemaDependencyGraph(config)
    generation_order = graph.get_generation_order()

    generator = TableDataGenerator(
        config=config, scale=scale, shuffle_dates=shuffle_dates, batch_size=batch_size
    )

    pg_loader: Optional[PostgreSQLLoader] = None
    if stream_to_pg:
        pg_pass = password if password is not None else typer.prompt("PostgreSQL Password", hide_input=True)
        pg_loader = PostgreSQLLoader(dbname=dbname, user=user, password=pg_pass, host=host, port=port)
        if sql_schema.exists():
            console.print(f"[bold yellow]Applying DDL schema from:[/bold yellow] {sql_schema.name}...")
            pg_loader.execute_sql_file(sql_schema)
            console.print("[bold green]Schema applied![/bold green]\n")

    exporter = None if stream_to_pg else CsvExporter(output_dir=output_dir)

    summary_table = Table(
        title=f"Dataset Generation Summary ({'PostgreSQL Stream' if stream_to_pg else 'CSV'}, Scale: {scale}x)"
    )
    summary_table.add_column("Step", justify="right", style="cyan")
    summary_table.add_column("Table", style="magenta")
    summary_table.add_column("Rows", justify="right", style="green")
    summary_table.add_column("Size / Target", justify="right", style="yellow")
    summary_table.add_column("Time", justify="right", style="blue")

    total_rows = 0
    total_bytes = 0
    completed_tables = set()
    deferred_orders_data = None
    t_global_start = time.perf_counter()

    for idx, table_name in enumerate(generation_order, start=1):
        # Two-phase handling for orders + order_items in CSV mode so orders.total_amount is exact
        if not stream_to_pg and table_name == "orders" and "order_items" in generation_order:
            with console.status("[bold green]Generating 'orders' (Phase 1)...[/bold green]"):
                deferred_orders_data = generator.generate_table("orders")
                completed_tables.add("orders")
            continue

        if not stream_to_pg and table_name == "order_items" and deferred_orders_data is not None:
            t_t0 = time.perf_counter()
            with console.status("[bold green]Streaming 'order_items' & finalizing 'orders.total_amount'...[/bold green]"):
                csv_items, r_items, b_items, _ = exporter.export_table_batches(
                    "order_items", generator.iter_table_batches("order_items", batch_size=batch_size)
                )
                deferred_orders_data["total_amount"] = generator.context["orders"]["total_amount"]
                csv_orders, r_orders, b_orders, _ = exporter.export_table(
                    "orders", deferred_orders_data, chunk_size=batch_size
                )
                deferred_orders_data = None
            dt = time.perf_counter() - t_t0
            total_rows += r_orders + r_items
            total_bytes += b_orders + b_items
            completed_tables.add("order_items")
            generator.release_unused_context(completed_tables)

            summary_table.add_row(
                str(idx - 1),
                "orders",
                f"{r_orders:,}",
                f"{b_orders / (1024 * 1024):.2f} MB",
                "-",
            )
            summary_table.add_row(
                str(idx),
                "order_items",
                f"{r_items:,}",
                f"{b_items / (1024 * 1024):.2f} MB",
                f"{dt:.3f} s",
            )
            continue

        t_t0 = time.perf_counter()
        with console.status(f"[bold green]Processing '{table_name}'...[/bold green]"):
            batches = generator.iter_table_batches(table_name, batch_size=batch_size)
            if stream_to_pg and pg_loader is not None:
                rows, dt = pg_loader.stream_table_batches(table_name, batches)
                size_str = f"PG: {dbname}"
                if table_name == "order_items":
                    # Sync orders.total_amount in PostgreSQL after order_items finishes
                    pg_loader.execute_sql(
                        "UPDATE orders o SET total_amount = sub.s "
                        "FROM (SELECT order_id, ROUND(SUM(quantity * unit_price), 2) AS s "
                        "FROM order_items GROUP BY order_id) sub WHERE o.id = sub.order_id;"
                    )
            else:
                csv_path, rows, file_size, _ = exporter.export_table_batches(table_name, batches)
                dt = time.perf_counter() - t_t0
                total_bytes += file_size
                size_str = (
                    f"{file_size / (1024 * 1024):.2f} MB"
                    if file_size >= 1024 * 1024
                    else f"{file_size / 1024:.1f} KB"
                )

            total_rows += rows
            completed_tables.add(table_name)
            generator.release_unused_context(completed_tables)
            summary_table.add_row(str(idx), table_name, f"{rows:,}", size_str, f"{dt:.3f} s")

    overall_duration = time.perf_counter() - t_global_start
    console.print(summary_table)

    overall_speed = total_rows / overall_duration if overall_duration > 0 else 0
    console.print("\n[bold green]GENERATION COMPLETE![/bold green]")
    console.print(f"  • [bold]Total Rows:[/bold] {total_rows:,} across {len(generation_order)} tables")
    if not stream_to_pg:
        console.print(f"  • [bold]Total Disk Size:[/bold] {total_bytes / (1024 * 1024):.2f} MB")
        console.print(f"  • [bold]Destination:[/bold] [link=file:///{output_dir.resolve()}]{output_dir.resolve()}[/link]")
    console.print(f"  • [bold]Overall Time:[/bold] {overall_duration:.3f} seconds ({overall_speed:,.0f} rows/sec)")


@app.command()
def verify_data(
    config_file: Path = typer.Argument(
        Path("configs/ecommerce_rules.yaml"),
        help="Path to YAML schema configuration",
    ),
    data_dir: Path = typer.Option(
        Path("output"), "--data-dir", "-d", help="Directory containing generated CSV files"
    ),
    report_path: Path = typer.Option(
        Path("report/validation.md"), "--report", "-r", help="Path to save Markdown validation report"
    ),
):
    """
    Verifies PK, UNIQUE, all Foreign Keys, status rules, temporal chains, and amount consistency on generated CSVs.
    """
    from synthrel.validation import DatasetValidator

    console.print(f"[bold blue]Verifying dataset in:[/bold blue] {data_dir}")
    config = load_config(config_file)
    validator = DatasetValidator(config=config, data_dir=data_dir)
    all_passed, checks = validator.run_all_checks()
    validator.write_markdown_report(report_path)

    table = Table(title="Dataset Integrity Verification Report")
    table.add_column("Category", style="cyan")
    table.add_column("Check", style="white")
    table.add_column("Rows", justify="right")
    table.add_column("Violations", justify="right")
    table.add_column("Status", justify="center")

    for c in checks:
        status = "[bold green]PASS[/bold green]" if c["passed"] else "[bold red]FAIL[/bold red]"
        table.add_row(c["category"], c["check"], f"{c['total']:,}", f"{c['violations']:,}", status)

    console.print(table)
    console.print(f"\n[bold cyan]Markdown report saved to:[/bold cyan] {report_path}")

    if all_passed:
        console.print("[bold green]ALL INTEGRITY CHECKS PASSED (0 violations)![/bold green]")
    else:
        console.print("[bold red]SOME CHECKS FAILED![/bold red]")
        raise typer.Exit(code=1)


@app.command()
def bench(
    config_file: Path = typer.Argument(
        Path("configs/ecommerce_rules.yaml"),
        help="Path to YAML schema configuration",
    ),
    presets: str = typer.Option(
        "10k,100k,1m", "--presets", help="Comma-separated scale presets (10k,100k,1m,10m)"
    ),
    repeats: int = typer.Option(3, "--repeats", "-n", help="Number of repeats per preset"),
    batch_size: int = typer.Option(50000, "--batch-size", "-b", help="Streaming batch size"),
    out_dir: Path = typer.Option(Path("benchmarks"), "--out-dir", help="Output directory for reports"),
):
    """
    Runs repeatable throughput & memory benchmarks across 10^4 - 10^7 row presets.
    Outputs benchmarks/results.md and benchmarks/results.json.
    """
    from synthrel.benchmark import run_benchmark_suite, save_benchmark_reports

    preset_list = [p.strip() for p in presets.split(",") if p.strip()]
    console.print(f"[bold blue]Running SynthRel Benchmark Suite[/bold blue] (presets={preset_list}, repeats={repeats})\n")

    config = load_config(config_file)
    results = run_benchmark_suite(
        config=config,
        presets=preset_list,
        repeats=repeats,
        batch_size=batch_size,
    )
    md_path, json_path = save_benchmark_reports(results, out_dir=out_dir)

    table = Table(title="Benchmark Summary (Averaged)")
    table.add_column("Preset", style="cyan")
    table.add_column("Total Rows", justify="right", style="green")
    table.add_column("Gen Time", justify="right")
    table.add_column("CSV Time", justify="right")
    table.add_column("E2E Time", justify="right", style="yellow")
    table.add_column("E2E Speed", justify="right", style="bold green")
    table.add_column("Peak RAM", justify="right", style="magenta")

    for r in results:
        table.add_row(
            f"{r['preset']} ({r['scale']}x)",
            f"{r['total_rows']:,}",
            f"{r['gen_time_sec']:.3f} s",
            f"{r['csv_time_sec']:.3f} s",
            f"{r['e2e_time_sec']:.3f} s",
            f"{r['e2e_rows_per_sec']:,.0f} rows/s",
            f"{r['peak_ram_mb']:.1f} MB",
        )

    console.print(table)
    console.print(f"\n[bold cyan]Reports saved:[/bold cyan] {md_path} and {json_path}")


@app.command()
def load_pg(
    config_file: Path = typer.Argument(
        Path("configs/ecommerce_rules.yaml"),
        help="Path to YAML schema configuration",
    ),
    data_dir: Path = typer.Option(
        Path("output"), "--data-dir", "-d", help="Directory containing generated CSV files"
    ),
    sql_schema: Path = typer.Option(
        Path("schemas/ecommerce_schema.sql"), "--schema", help="DDL SQL file to apply before loading"
    ),
    dbname: str = typer.Option("postgres", "--dbname", help="PostgreSQL database name"),
    user: str = typer.Option("postgres", "--user", "-u", help="PostgreSQL username"),
    password: str = typer.Option("", "--password", "-p", prompt=True, hide_input=True, help="PostgreSQL password"),
    host: str = typer.Option("localhost", "--host", "-h", help="PostgreSQL host"),
    port: int = typer.Option(5432, "--port", help="PostgreSQL port"),
):
    """
    Applies DDL schema and loads generated CSV files into PostgreSQL using high-speed COPY protocol.
    """
    from synthrel.loaders.pg_loader import PostgreSQLLoader

    console.print(f"[bold blue]Connecting to PostgreSQL:[/bold blue] {user}@{host}:{port}/{dbname}")
    loader = PostgreSQLLoader(dbname=dbname, user=user, password=password, host=host, port=port)

    if sql_schema.exists():
        console.print(f"[bold yellow]Applying DDL schema from:[/bold yellow] {sql_schema.name}...")
        try:
            loader.execute_sql_file(sql_schema)
            console.print("[bold green]Schema successfully applied (tables recreated)![/bold green]\n")
        except Exception as e:
            console.print(f"[bold red]Failed to apply DDL schema:[/bold red] {e}")
            raise typer.Exit(code=1)

    config = load_config(config_file)
    graph = SchemaDependencyGraph(config)
    generation_order = graph.get_generation_order()

    load_table = Table(title=f"PostgreSQL COPY Streaming Summary ({dbname})")
    load_table.add_column("Step", justify="right", style="cyan")
    load_table.add_column("Table", style="magenta")
    load_table.add_column("Rows in DB", justify="right", style="green")
    load_table.add_column("Load Time", justify="right", style="blue")
    load_table.add_column("Throughput", justify="right", style="yellow")

    total_rows = 0
    total_time = 0.0

    for idx, table_name in enumerate(generation_order, start=1):
        csv_file = data_dir / f"{table_name}.csv"
        if not csv_file.exists():
            console.print(f"[yellow]Warning: CSV for '{table_name}' not found at {csv_file}. Skipping...[/yellow]")
            continue

        with console.status(f"[bold green]Streaming '{csv_file.name}' into PostgreSQL via COPY...[/bold green]"):
            try:
                count, duration = loader.load_table_csv(table_name, csv_file)
                total_rows += count
                total_time += duration
                speed = count / duration if duration > 0 else 0
                load_table.add_row(str(idx), table_name, f"{count:,}", f"{duration:.3f} s", f"{speed:,.0f} rows/s")
            except Exception as e:
                console.print(f"[bold red]Error streaming into '{table_name}':[/bold red] {e}")
                raise typer.Exit(code=1)

    console.print(load_table)
    overall_speed = total_rows / total_time if total_time > 0 else 0
    console.print(f"\n[bold green]ALL DATA SUCCESSFULLY LOADED INTO POSTGRESQL![/bold green]")
    console.print(f"  • [bold]Total Rows Loaded:[/bold] {total_rows:,}")
    console.print(f"  • [bold]Total Streaming Time:[/bold] {total_time:.3f} sec ({overall_speed:,.0f} rows/sec)\n")


if __name__ == "__main__":
    app()
