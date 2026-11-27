"""
Command line interface for SynthRel data generator.
"""
from pathlib import Path
import time
import typer
import yaml
from rich.console import Console
from rich.table import Table

from synthrel.core.models import DatabaseSchemaConfig
from synthrel.core.graph import SchemaDependencyGraph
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
    Validates YAML schema configuration and checks for cycles in dependency graph.
    """
    console.print(f"[bold blue]Loading configuration from:[/bold blue] {config_file}")
    try:
        config = load_config(config_file)
        graph = SchemaDependencyGraph(config)
        cycles = graph.detect_cycles()

        if cycles:
            console.print("[bold red]ERROR: Cyclic dependencies detected:[/bold red]")
            for cycle in cycles:
                console.print(f"  [red]->[/red] {' -> '.join(cycle + [cycle[0]])}")
            raise typer.Exit(code=1)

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
    mermaid_code = graph.to_mermaid()
    console.print(mermaid_code)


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

    # 1. Customers
    cust_created = engine.generate_timeline("2023-01-01T00:00:00", "2024-01-01T00:00:00", samples)

    # 2. Orders (exponential offset, min 1h, scale 7d)
    from synthrel.core.models import TemporalDependencyConfig, TemporalOffsetConfig
    order_cfg = TemporalDependencyConfig(
        parent_field="customers.created_at",
        offset=TemporalOffsetConfig(distribution="exponential", min_seconds=3600, scale_seconds=604800, max_seconds=31536000)
    )
    order_created = engine.apply_temporal_offset(cust_created, order_cfg)

    # 3. Payments (exponential offset, min 1m, scale 30m)
    pay_cfg = TemporalDependencyConfig(
        parent_field="orders.created_at",
        offset=TemporalOffsetConfig(distribution="exponential", min_seconds=60, scale_seconds=1800, max_seconds=172800)
    )
    payment_dates = engine.apply_temporal_offset(order_created, pay_cfg)

    # 4. Shipments: shipped_at (normal offset, min 2h, mean 24h)
    ship_cfg = TemporalDependencyConfig(
        parent_field="payments.payment_date",
        offset=TemporalOffsetConfig(distribution="normal", min_seconds=7200, mean_seconds=86400, std_seconds=28800, max_seconds=432000)
    )
    shipped_at = engine.apply_temporal_offset(payment_dates, ship_cfg)

    # 5. Shipments: delivered_at (normal offset, min 1d, mean 3d)
    deliv_cfg = TemporalDependencyConfig(
        parent_field="shipments.shipped_at",
        offset=TemporalOffsetConfig(distribution="normal", min_seconds=86400, mean_seconds=259200, std_seconds=86400, max_seconds=1209600)
    )
    delivered_at = engine.apply_temporal_offset(shipped_at, deliv_cfg)
    t_end_gen = time.perf_counter()

    # Verification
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

    # Performance Benchmark Summary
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
        Path("output"),
        "--output-dir",
        "-o",
        help="Directory to save generated CSV files",
    ),
    scale: float = typer.Option(
        1.0,
        "--scale",
        "-s",
        help="Scale factor multiplier for row counts (e.g. 0.1, 1.0, 10.0)",
    ),
):
    """
    Generates full synthetic relational dataset in CSV format with referential and temporal integrity.
    """
    from synthrel.generators.table_generator import TableDataGenerator
    from synthrel.loaders.csv_exporter import CsvExporter

    console.print(f"[bold blue]Loading configuration from:[/bold blue] {config_file}")
    console.print(f"[bold cyan]Scale Factor:[/bold cyan] {scale}x | [bold cyan]Output Directory:[/bold cyan] {output_dir.resolve()}\n")

    config = load_config(config_file)
    graph = SchemaDependencyGraph(config)
    generation_order = graph.get_generation_order()

    generator = TableDataGenerator(config=config, scale=scale)
    exporter = CsvExporter(output_dir=output_dir)

    summary_table = Table(title=f"Dataset Generation Summary (Scale: {scale}x)")
    summary_table.add_column("Step", justify="right", style="cyan")
    summary_table.add_column("Table", style="magenta")
    summary_table.add_column("Rows", justify="right", style="green")
    summary_table.add_column("File Size", justify="right", style="yellow")
    summary_table.add_column("Time", justify="right", style="blue")
    summary_table.add_column("CSV Output File", style="white")

    total_rows = 0
    total_bytes = 0
    total_time = 0.0

    t_global_start = time.perf_counter()

    for idx, table_name in enumerate(generation_order, start=1):
        with console.status(f"[bold green]Generating table '{table_name}'...[/bold green]"):
            table_data = generator.generate_table(table_name)
            csv_path, rows, file_size, duration = exporter.export_table(table_name, table_data)

            total_rows += rows
            total_bytes += file_size
            total_time += duration

            size_str = f"{file_size / (1024 * 1024):.2f} MB" if file_size >= 1024 * 1024 else f"{file_size / 1024:.1f} KB"
            time_str = f"{duration:.3f} s"

            summary_table.add_row(
                str(idx),
                table_name,
                f"{rows:,}",
                size_str,
                time_str,
                csv_path.name,
            )

    t_global_end = time.perf_counter()
    overall_duration = t_global_end - t_global_start

    console.print(summary_table)

    total_size_mb = total_bytes / (1024 * 1024)
    overall_speed = total_rows / overall_duration if overall_duration > 0 else 0

    console.print("\n[bold green]GENERATION COMPLETE![/bold green]")
    console.print(f"  • [bold]Total Rows Generated:[/bold] {total_rows:,} rows across {len(generation_order)} tables")
    console.print(f"  • [bold]Total Disk Size:[/bold] {total_size_mb:.2f} MB")
    console.print(f"  • [bold]Overall Time:[/bold] {overall_duration:.3f} seconds ({overall_speed:,.0f} rows/sec)")
    console.print(f"  • [bold]Destination:[/bold] [link=file:///{output_dir.resolve()}]{output_dir.resolve()}[/link]")


@app.command()
def load_pg(
    config_file: Path = typer.Argument(
        Path("configs/ecommerce_rules.yaml"),
        help="Path to YAML schema configuration",
    ),
    data_dir: Path = typer.Option(
        Path("output"),
        "--data-dir",
        "-d",
        help="Directory containing generated CSV files",
    ),
    sql_schema: Path = typer.Option(
        Path("schemas/ecommerce_schema.sql"),
        "--schema",
        help="DDL SQL file to apply before loading",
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

    # 1. Apply DDL
    if sql_schema.exists():
        console.print(f"[bold yellow]Applying DDL schema from:[/bold yellow] {sql_schema.name}...")
        try:
            loader.execute_sql_file(sql_schema)
            console.print("[bold green]Schema successfully applied (tables recreated)![/bold green]\n")
        except Exception as e:
            console.print(f"[bold red]Failed to apply DDL schema:[/bold red] {e}")
            raise typer.Exit(code=1)

    # 2. Load tables in topological order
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

                load_table.add_row(
                    str(idx),
                    table_name,
                    f"{count:,}",
                    f"{duration:.3f} s",
                    f"{speed:,.0f} rows/s",
                )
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
