"""
Post-generation dataset validator (synthrel verify-data).
Verifies PK/UNIQUE uniqueness, all Foreign Keys, status rules,
within-table & cross-table temporal invariants, and amount consistency.
Writes a detailed Markdown report to report/validation.md.
"""
import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from synthrel.core.models import DatabaseSchemaConfig
from synthrel.core.temporal import TemporalEngine


def _load_csv_columns(csv_path: Path) -> Dict[str, List[str]]:
    """Loads a CSV file into a dict of column_name -> list of string values."""
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols: Dict[str, List[str]] = {field: [] for field in (reader.fieldnames or [])}
        for row in reader:
            for k, v in row.items():
                cols[k].append(v)
    return cols


class DatasetValidator:
    """Validates generated CSV files against schema & dependency rules."""

    def __init__(self, config: DatabaseSchemaConfig, data_dir: Path):
        self.config = config
        self.data_dir = data_dir
        self.tables_data: Dict[str, Dict[str, List[str]]] = {}
        self.checks: List[Dict[str, Any]] = []

    def _record(self, category: str, check_name: str, total: int, violations: int) -> None:
        self.checks.append(
            {
                "category": category,
                "check": check_name,
                "total": total,
                "violations": violations,
                "passed": violations == 0,
            }
        )

    def run_all_checks(self) -> Tuple[bool, List[Dict[str, Any]]]:
        """Loads all CSVs and runs PK, UNIQUE, FK, Temporal, and Amount checks."""
        for table_name in self.config.tables:
            csv_path = self.data_dir / f"{table_name}.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"Missing CSV file for table '{table_name}': {csv_path}")
            self.tables_data[table_name] = _load_csv_columns(csv_path)

        # 1. PK & UNIQUE checks
        known_unique_cols = {
            ("categories", "name"),
            ("products", "sku"),
            ("customers", "email"),
            ("shipments", "tracking_number"),
        }
        for table_name, table_cfg in self.config.tables.items():
            tdata = self.tables_data[table_name]
            pk_col = table_cfg.primary_key
            pk_vals = tdata[pk_col]
            pk_violations = len(pk_vals) - len(set(pk_vals))
            self._record("PK", f"{table_name}.{pk_col} unique", len(pk_vals), pk_violations)

            for col_name, col_cfg in table_cfg.columns.items():
                if col_cfg.unique or (table_name, col_name) in known_unique_cols:
                    vals = tdata[col_name]
                    u_viol = len(vals) - len(set(vals))
                    self._record("UNIQUE", f"{table_name}.{col_name} unique", len(vals), u_viol)

        # 2. Foreign Key & filter_parent checks
        for table_name, table_cfg in self.config.tables.items():
            tdata = self.tables_data[table_name]
            for fk_col, fk_cfg in table_cfg.foreign_keys.items():
                p_table, p_col = fk_cfg.references.split(".")
                p_data = self.tables_data[p_table]
                parent_set = set(p_data[p_col])
                child_vals = tdata[fk_col]

                fk_viol = sum(1 for v in child_vals if v not in parent_set)
                self._record(
                    "FK",
                    f"{table_name}.{fk_col} -> {fk_cfg.references}",
                    len(child_vals),
                    fk_viol,
                )

                if fk_cfg.distribution == "unique_parent":
                    dup_viol = len(child_vals) - len(set(child_vals))
                    self._record(
                        "FK (1:1)",
                        f"{table_name}.{fk_col} unique_parent",
                        len(child_vals),
                        dup_viol,
                    )

                if fk_cfg.filter_parent:
                    p_lookup = {
                        p_id: idx for idx, p_id in enumerate(p_data[p_col])
                    }
                    cond_viol = 0
                    for v in child_vals:
                        idx = p_lookup.get(v)
                        if idx is None:
                            cond_viol += 1
                            continue
                        for c_col, c_val in fk_cfg.filter_parent.items():
                            if p_data[c_col][idx] != str(c_val):
                                cond_viol += 1
                                break
                    self._record(
                        "Status Rule",
                        f"{table_name}.{fk_col} satisfies {fk_cfg.filter_parent}",
                        len(child_vals),
                        cond_viol,
                    )

        # 3. Temporal Integrity checks
        for table_name, table_cfg in self.config.tables.items():
            tdata = self.tables_data[table_name]
            for col_name, col_cfg in table_cfg.columns.items():
                if not col_cfg.temporal_dependency:
                    continue
                dep = col_cfg.temporal_dependency
                p_table, p_col = dep.parent_field.split(".")
                child_ts = np.array(tdata[col_name], dtype="datetime64[s]")

                if p_table == table_name:
                    parent_ts = np.array(tdata[p_col], dtype="datetime64[s]")
                else:
                    matched_fk = None
                    for fk_col, fk_def in table_cfg.foreign_keys.items():
                        if fk_def.references.startswith(p_table + "."):
                            matched_fk = fk_col
                            break
                    if not matched_fk:
                        self._record(
                            "Temporal",
                            f"{table_name}.{col_name} {dep.relation} {dep.parent_field}",
                            len(child_ts),
                            len(child_ts),
                        )
                        continue

                    p_data = self.tables_data[p_table]
                    p_pk_col = self.config.tables[p_table].primary_key
                    p_ts_map = dict(zip(p_data[p_pk_col], p_data[p_col]))
                    parent_ts = np.array(
                        [p_ts_map[fk_val] for fk_val in tdata[matched_fk]],
                        dtype="datetime64[s]",
                    )

                _, viol = TemporalEngine.validate_temporal_integrity(
                    parent_ts, child_ts, relation=dep.relation
                )
                self._record(
                    "Temporal",
                    f"{table_name}.{col_name} ({dep.relation}) {dep.parent_field}",
                    len(child_ts),
                    viol,
                )

        # 4. Amount Consistency checks (orders.total_amount & payments.amount)
        if "orders" in self.tables_data and "order_items" in self.tables_data:
            orders_data = self.tables_data["orders"]
            items_data = self.tables_data["order_items"]
            expected_totals: Dict[str, float] = {oid: 0.0 for oid in orders_data["id"]}
            for oid, qty_s, price_s in zip(
                items_data["order_id"], items_data["quantity"], items_data["unit_price"]
            ):
                expected_totals[oid] += float(qty_s) * float(price_s)

            amt_viol = 0
            for oid, amt_s in zip(orders_data["id"], orders_data["total_amount"]):
                if abs(float(amt_s) - round(expected_totals[oid], 2)) > 0.02:
                    amt_viol += 1
            self._record(
                "Amounts",
                "orders.total_amount == SUM(order_items.quantity * unit_price)",
                len(orders_data["id"]),
                amt_viol,
            )

            if "payments" in self.tables_data:
                pay_data = self.tables_data["payments"]
                order_amt_map = dict(zip(orders_data["id"], orders_data["total_amount"]))
                pay_viol = 0
                for oid, p_amt in zip(pay_data["order_id"], pay_data["amount"]):
                    if abs(float(p_amt) - float(order_amt_map[oid])) > 0.02:
                        pay_viol += 1
                self._record(
                    "Amounts",
                    "payments.amount == orders.total_amount",
                    len(pay_data["id"]),
                    pay_viol,
                )

        all_passed = all(c["passed"] for c in self.checks)
        return all_passed, self.checks

    def write_markdown_report(self, report_path: Path) -> None:
        """Writes validation results to a Markdown report file."""
        report_path.parent.mkdir(parents=True, exist_ok=True)
        total_checks = len(self.checks)
        passed_checks = sum(1 for c in self.checks if c["passed"])
        lines = [
            f"# Data Integrity Validation Report (`{self.config.name}`)",
            "",
            f"- **Data Directory:** `{self.data_dir}`",
            f"- **Checks Passed:** {passed_checks} / {total_checks}",
            "",
            "| Category | Check | Total Rows | Violations | Status |",
            "| :--- | :--- | ---: | ---: | :---: |",
        ]
        for c in self.checks:
            status = "PASS" if c["passed"] else "FAIL"
            lines.append(
                f"| {c['category']} | `{c['check']}` | {c['total']:,} | {c['violations']:,} | {status} |"
            )
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
