"""
Benchmark harness for SynthRel (synthrel bench).
Measures end-to-end Generation, CSV Export, and optional PostgreSQL COPY throughput
across 10^4, 10^5, 10^6, and 10^7 row presets with multiple repeats.
Outputs Markdown (benchmarks/results.md) and JSON (benchmarks/results.json).
"""
import json
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from synthrel.core.graph import SchemaDependencyGraph
from synthrel.core.models import DatabaseSchemaConfig
from synthrel.generators.table_generator import TableDataGenerator
from synthrel.loaders.csv_exporter import CsvExporter
from synthrel.loaders.pg_loader import PostgreSQLLoader


PRESET_SCALES: Dict[str, float] = {
    "10k": 0.032,
    "100k": 0.32,
    "1m": 3.2,
    "10m": 32.0,
}


def run_single_benchmark(
    config: DatabaseSchemaConfig,
    scale: float,
    output_dir: Path,
    batch_size: int = 50_000,
    pg_loader: Optional[PostgreSQLLoader] = None,
    sql_schema: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs one full end-to-end generation + CSV export (+ optional PG COPY) pass."""
    graph = SchemaDependencyGraph(config)
    generation_order = graph.get_generation_order()

    tracemalloc.start()
    generator = TableDataGenerator(config=config, scale=scale, batch_size=batch_size)
    exporter = CsvExporter(output_dir=output_dir)

    total_rows = 0
    gen_time = 0.0
    csv_time = 0.0
    pg_time = 0.0
    total_bytes = 0

    completed_tables = set()
    deferred_orders_data: Optional[Dict[str, np.ndarray]] = None
    csv_paths: Dict[str, Path] = {}

    for table_name in generation_order:
        if table_name == "orders" and "order_items" in generation_order:
            t0 = time.perf_counter()
            deferred_orders_data = generator.generate_table("orders")
            gen_time += time.perf_counter() - t0
            completed_tables.add("orders")
            continue

        if table_name == "order_items" and deferred_orders_data is not None:
            # Generate & stream order_items in batches while accumulating orders.total_amount
            t_gen_start = time.perf_counter()
            batches = list(generator.iter_table_batches("order_items", batch_size=batch_size))
            t_gen_end = time.perf_counter()
            gen_time += t_gen_end - t_gen_start

            # Finalize orders.total_amount from two-phase aggregate
            deferred_orders_data["total_amount"] = generator.context["orders"]["total_amount"]

            p_orders, r_orders, b_orders, dt_orders = exporter.export_table(
                "orders", deferred_orders_data, chunk_size=batch_size
            )
            csv_paths["orders"] = p_orders
            total_rows += r_orders
            total_bytes += b_orders
            csv_time += dt_orders
            deferred_orders_data = None

            p_items, r_items, b_items, dt_items = exporter.export_table_batches(
                "order_items", batches
            )
            csv_paths["order_items"] = p_items
            total_rows += r_items
            total_bytes += b_items
            csv_time += dt_items
            completed_tables.add("order_items")
            generator.release_unused_context(completed_tables)
            continue

        # Standard chunked generation -> CSV
        t_g0 = time.perf_counter()
        batches = list(generator.iter_table_batches(table_name, batch_size=batch_size))
        gen_time += time.perf_counter() - t_g0

        p_tbl, r_tbl, b_tbl, dt_tbl = exporter.export_table_batches(table_name, batches)
        csv_paths[table_name] = p_tbl
        total_rows += r_tbl
        total_bytes += b_tbl
        csv_time += dt_tbl
        completed_tables.add(table_name)
        generator.release_unused_context(completed_tables)

    if pg_loader is not None:
        if sql_schema and sql_schema.exists():
            pg_loader.execute_sql_file(sql_schema)
        t_pg0 = time.perf_counter()
        for table_name in generation_order:
            if table_name in csv_paths:
                pg_loader.load_table_csv(table_name, csv_paths[table_name])
        pg_time = time.perf_counter() - t_pg0

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    end_to_end_csv = gen_time + csv_time
    end_to_end_all = end_to_end_csv + pg_time

    return {
        "total_rows": total_rows,
        "disk_mb": round(total_bytes / (1024 * 1024), 2),
        "gen_time_sec": round(gen_time, 4),
        "csv_time_sec": round(csv_time, 4),
        "pg_time_sec": round(pg_time, 4),
        "e2e_time_sec": round(end_to_end_all, 4),
        "gen_rows_per_sec": round(total_rows / gen_time, 0) if gen_time > 0 else 0,
        "e2e_rows_per_sec": round(total_rows / end_to_end_all, 0) if end_to_end_all > 0 else 0,
        "peak_ram_mb": round(peak_mem_bytes / (1024 * 1024), 2),
    }


def run_benchmark_suite(
    config: DatabaseSchemaConfig,
    presets: List[str],
    repeats: int = 3,
    batch_size: int = 50_000,
    pg_loader: Optional[PostgreSQLLoader] = None,
    sql_schema: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Executes benchmark presets with `repeats` runs each and aggregates averages."""
    results: List[Dict[str, Any]] = []

    for preset in presets:
        if preset not in PRESET_SCALES:
            raise ValueError(f"Unknown preset '{preset}'. Available: {list(PRESET_SCALES.keys())}")
        scale = PRESET_SCALES[preset]
        runs: List[Dict[str, Any]] = []

        for _ in range(repeats):
            with tempfile.TemporaryDirectory() as tmpdir:
                run_res = run_single_benchmark(
                    config=config,
                    scale=scale,
                    output_dir=Path(tmpdir),
                    batch_size=batch_size,
                    pg_loader=pg_loader,
                    sql_schema=sql_schema,
                )
                runs.append(run_res)

        avg = {
            "preset": preset,
            "scale": scale,
            "repeats": repeats,
            "total_rows": runs[0]["total_rows"],
            "disk_mb": runs[0]["disk_mb"],
            "gen_time_sec": round(float(np.mean([r["gen_time_sec"] for r in runs])), 4),
            "csv_time_sec": round(float(np.mean([r["csv_time_sec"] for r in runs])), 4),
            "pg_time_sec": round(float(np.mean([r["pg_time_sec"] for r in runs])), 4),
            "e2e_time_sec": round(float(np.mean([r["e2e_time_sec"] for r in runs])), 4),
            "gen_rows_per_sec": round(float(np.mean([r["gen_rows_per_sec"] for r in runs])), 0),
            "e2e_rows_per_sec": round(float(np.mean([r["e2e_rows_per_sec"] for r in runs])), 0),
            "peak_ram_mb": round(float(np.max([r["peak_ram_mb"] for r in runs])), 2),
        }
        results.append(avg)

    return results


def save_benchmark_reports(results: List[Dict[str, Any]], out_dir: Path = Path("benchmarks")) -> Tuple[Path, Path]:
    """Saves benchmark results to benchmarks/results.md and benchmarks/results.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results.json"
    md_path = out_dir / "results.md"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    has_pg = any(r["pg_time_sec"] > 0 for r in results)
    lines = [
        "# SynthRel Benchmark Results",
        "",
        "| Preset | Total Rows | Disk (MB) | Gen Time (s) | CSV Time (s) | PG COPY (s) | E2E Time (s) | E2E Speed (rows/s) | Peak RAM (MB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        pg_str = f"{r['pg_time_sec']:.3f}" if has_pg else "N/A"
        lines.append(
            f"| {r['preset']} (`{r['scale']}x`) | {r['total_rows']:,} | {r['disk_mb']:.2f} | "
            f"{r['gen_time_sec']:.3f} | {r['csv_time_sec']:.3f} | {pg_str} | "
            f"{r['e2e_time_sec']:.3f} | {r['e2e_rows_per_sec']:,.0f} | {r['peak_ram_mb']:.1f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, json_path
