import csv
from pathlib import Path
import pytest
import yaml

from synthrel.core.models import DatabaseSchemaConfig
from synthrel.generators.table_generator import TableDataGenerator
from synthrel.loaders.csv_exporter import CsvExporter


def test_full_dataset_generation_and_export(tmp_path: Path):
    """
    Tests full generation pipeline on small scale and verifies that CSV files
    are created with correct schemas and consistent FK references.
    """
    config_path = Path("configs/ecommerce_rules.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    config = DatabaseSchemaConfig.model_validate(data)

    scale = 0.05  # 5% scale for ultra-fast test
    generator = TableDataGenerator(config=config, scale=scale)
    exporter = CsvExporter(output_dir=tmp_path)

    expected_tables = ["categories", "customers", "products", "orders", "order_items", "payments", "shipments", "reviews"]

    for table_name in expected_tables:
        table_data = generator.generate_table(table_name)
        csv_path, rows, file_size, duration = exporter.export_table(table_name, table_data)
        
        assert csv_path.exists()
        assert file_size > 0
        assert rows > 0

    # Read back customers and orders to verify foreign key and temporal integrity
    customers_map = {}
    with open(tmp_path / "customers.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            customers_map[r["id"]] = r["created_at"]

    with open(tmp_path / "orders.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            cid = r["customer_id"]
            # All customer_ids in orders MUST exist in customers
            assert cid in customers_map

            # Temporal integrity: order.created_at >= customer.created_at
            cust_created = customers_map[cid]
            order_created = r["created_at"]
            assert order_created >= cust_created
