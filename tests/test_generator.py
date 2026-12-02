from collections import Counter
from pathlib import Path
import pytest
import yaml

from synthrel.core.graph import SchemaDependencyGraph
from synthrel.core.models import (
    ColumnConfig,
    DatabaseSchemaConfig,
    ForeignKeyConfig,
    TableConfig,
)
from synthrel.generators.table_generator import TableDataGenerator
from synthrel.loaders.csv_exporter import CsvExporter
from synthrel.validation import DatasetValidator


def test_full_dataset_generation_and_validation(tmp_path: Path):
    """
    Tests full generation pipeline on scale=0.05 (two-phase orders/order_items,
    batch CSV export) and verifies all 8 tables via DatasetValidator:
    PK, UNIQUE, all FKs, status rules, temporal chains, and amount consistency.
    """
    config_path = Path("configs/ecommerce_rules.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    config = DatabaseSchemaConfig.model_validate(data)

    graph = SchemaDependencyGraph(config)
    generation_order = graph.get_generation_order()

    generator = TableDataGenerator(config=config, scale=0.05, batch_size=500)
    exporter = CsvExporter(output_dir=tmp_path)

    deferred_orders = None
    completed = set()
    for table_name in generation_order:
        if table_name == "orders":
            deferred_orders = generator.generate_table("orders")
            completed.add("orders")
            continue
        if table_name == "order_items" and deferred_orders is not None:
            exporter.export_table_batches(
                "order_items", generator.iter_table_batches("order_items", batch_size=500)
            )
            deferred_orders["total_amount"] = generator.context["orders"]["total_amount"]
            exporter.export_table("orders", deferred_orders, chunk_size=500)
            completed.add("order_items")
            generator.release_unused_context(completed)
            continue

        exporter.export_table_batches(
            table_name, generator.iter_table_batches(table_name, batch_size=500)
        )
        completed.add(table_name)
        generator.release_unused_context(completed)

    validator = DatasetValidator(config=config, data_dir=tmp_path)
    all_passed, checks = validator.run_all_checks()
    failed = [c for c in checks if not c["passed"]]
    assert all_passed, f"Validation failed checks: {failed}"


def test_cardinality_range_bounds():
    """Tests that cardinality_range strictly respects min_per_parent and max_per_parent."""
    cfg = DatabaseSchemaConfig(
        name="card_test",
        tables={
            "orders": TableConfig(
                target_rows=100,
                columns={"id": ColumnConfig(type="autoincrement")},
            ),
            "items": TableConfig(
                target_rows=300,
                columns={"id": ColumnConfig(type="autoincrement")},
                foreign_keys={
                    "order_id": ForeignKeyConfig(
                        references="orders.id",
                        distribution="cardinality_range",
                        min_per_parent=1,
                        max_per_parent=5,
                    )
                },
            ),
        },
    )
    gen = TableDataGenerator(cfg)
    gen.generate_table("orders")
    items = gen.generate_table("items")
    counts = Counter(items["order_id"].tolist())
    assert len(counts) == 100
    assert all(1 <= cnt <= 5 for cnt in counts.values())


def test_unique_parent_strict_overflow_raises():
    """Tests that unique_parent raises ValueError when n_rows > n_parents."""
    cfg = DatabaseSchemaConfig(
        name="unique_fail",
        tables={
            "orders": TableConfig(
                target_rows=10,
                columns={"id": ColumnConfig(type="autoincrement")},
            ),
            "payments": TableConfig(
                target_rows=15,
                columns={"id": ColumnConfig(type="autoincrement")},
                foreign_keys={
                    "order_id": ForeignKeyConfig(
                        references="orders.id", distribution="unique_parent"
                    )
                },
            ),
        },
    )
    gen = TableDataGenerator(cfg)
    gen.generate_table("orders")
    with pytest.raises(ValueError, match="unique_parent violation"):
        gen.generate_table("payments")


def test_shuffle_dates_ab_mode(tmp_path: Path):
    """Tests that shuffle_dates=True preserves FKs while breaking temporal causality."""
    config_path = Path("configs/ecommerce_rules.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    config = DatabaseSchemaConfig.model_validate(data)

    gen = TableDataGenerator(config=config, scale=0.05, shuffle_dates=True)
    exporter = CsvExporter(output_dir=tmp_path)
    for t in SchemaDependencyGraph(config).get_generation_order():
        exporter.export_table(t, gen.generate_table(t))

    validator = DatasetValidator(config=config, data_dir=tmp_path)
    all_passed, checks = validator.run_all_checks()
    assert not all_passed
    fk_checks = [c for c in checks if c["category"] == "FK"]
    assert all(c["passed"] for c in fk_checks)
    temporal_checks = [c for c in checks if c["category"] == "Temporal"]
    assert any(not c["passed"] for c in temporal_checks)
