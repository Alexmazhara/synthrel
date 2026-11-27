"""
Relational Table Data Generator.
Generates full profile records preserving foreign keys, distributions, and temporal integrity.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional
import numpy as np
from mimesis import Person, Text
from mimesis.locales import Locale

from synthrel.core.models import (
    ColumnConfig,
    DatabaseSchemaConfig,
    ForeignKeyConfig,
    TableConfig,
)
from synthrel.core.temporal import TemporalEngine
from synthrel.generators.distributions import DistributionSampler


class TableDataGenerator:
    """
    Generates tabular relational data for each table in topological order.
    Maintains a parent buffer to resolve foreign keys and cross-table temporal dependencies.
    """

    def __init__(self, config: DatabaseSchemaConfig, scale: float = 1.0):
        self.config = config
        self.scale = max(0.01, scale)
        self.sampler = DistributionSampler(seed=config.global_settings.seed)
        self.temporal_engine = TemporalEngine(self.sampler)
        self.person = Person(Locale.EN)
        self.text = Text(Locale.EN)
        
        # Buffer storing metadata of generated tables for child lookups
        # Format: { table_name: { "id": np.ndarray, "created_at": np.ndarray, ... } }
        self.context: Dict[str, Dict[str, Any]] = {}

    def get_scaled_row_count(self, target_rows: int) -> int:
        """Applies scale factor to target row count."""
        scaled = int(target_rows * self.scale)
        return max(1, scaled)

    def generate_table(self, table_name: str) -> Dict[str, np.ndarray]:
        """
        Generates all columns for the specified table.
        Returns a dict mapping column_name -> 1D array/list of values.
        """
        table_cfg = self.config.tables[table_name]
        n_rows = self.get_scaled_row_count(table_cfg.target_rows)
        data: Dict[str, Any] = {}

        # 1. Primary Key (autoincrement)
        pk_col = table_cfg.primary_key
        data[pk_col] = np.arange(1, n_rows + 1, dtype=np.int64)

        # 2. Foreign Keys Resolution
        fk_parent_indices: Dict[str, np.ndarray] = {}
        for col_name, fk_cfg in table_cfg.foreign_keys.items():
            parent_table, parent_col = fk_cfg.references.split(".")
            parent_ctx = self.context.get(parent_table)
            if not parent_ctx:
                raise ValueError(f"Parent table '{parent_table}' has not been generated yet for '{table_name}.{col_name}'!")

            parent_ids = parent_ctx[parent_col]
            n_parents = len(parent_ids)

            if fk_cfg.distribution == "unique_parent":
                # 1:1 relationship (slice first n_rows or sample without replacement)
                if n_rows <= n_parents:
                    indices = np.arange(n_rows)
                else:
                    indices = self.sampler.rng.choice(n_parents, size=n_rows, replace=True)
            elif fk_cfg.distribution == "zipf":
                alpha = fk_cfg.alpha or 1.5
                indices = self.sampler.sample_zipf(n_items=n_parents, size=n_rows, alpha=alpha)
            else:
                indices = self.sampler.rng.integers(0, n_parents, size=n_rows)

            fk_parent_indices[col_name] = indices
            data[col_name] = parent_ids[indices]

        # 3. Regular Columns & Temporal Cascades
        for col_name, col_cfg in table_cfg.columns.items():
            if col_name == pk_col or col_name in table_cfg.foreign_keys:
                continue

            # Case A: Cross-table or within-table Temporal Dependency
            if col_cfg.temporal_dependency:
                dep = col_cfg.temporal_dependency
                parent_table, parent_field = dep.parent_field.split(".")
                
                if parent_table == table_name:
                    # Within-table dependency (e.g. shipments.delivered_at >= shipments.shipped_at)
                    parent_ts = data[parent_field]
                else:
                    # Cross-table dependency
                    # Find corresponding foreign key pointing to parent_table
                    matched_fk = None
                    for fk_col, fk_def in table_cfg.foreign_keys.items():
                        if fk_def.references.startswith(parent_table + "."):
                            matched_fk = fk_col
                            break

                    if matched_fk and matched_fk in fk_parent_indices:
                        parent_idx = fk_parent_indices[matched_fk]
                        parent_ts = self.context[parent_table][parent_field][parent_idx]
                    else:
                        # Fallback: sample uniform parent timestamps
                        parent_all_ts = self.context[parent_table][parent_field]
                        parent_ts = self.sampler.rng.choice(parent_all_ts, size=n_rows)

                child_ts = self.temporal_engine.apply_temporal_offset(parent_ts, dep)
                data[col_name] = child_ts

            # Case B: Base Datetime
            elif col_cfg.type == "datetime":
                start_iso = col_cfg.range[0] if col_cfg.range else self.config.global_settings.default_start_time
                end_iso = col_cfg.range[1] if col_cfg.range else self.config.global_settings.default_end_time
                data[col_name] = self.temporal_engine.generate_timeline(start_iso, end_iso, n_rows)

            # Case C: Categorical with weights
            elif col_cfg.type == "categorical":
                if table_name == "categories" and col_name == "name":
                    # Guarantee unique category names for any scale
                    base_cats = col_cfg.values or ["General"]
                    names = []
                    for i in range(n_rows):
                        base = base_cats[i % len(base_cats)]
                        sub = i // len(base_cats)
                        names.append(f"{base} #{sub + 1}" if sub > 0 else base)
                    data[col_name] = np.array(names, dtype=object)
                else:
                    data[col_name] = self.sampler.sample_choice(
                        choices=col_cfg.values or ["default"],
                        size=n_rows,
                        weights=col_cfg.weights,
                    )

            # Case D: Numeric / Lognormal price
            elif col_cfg.type == "numeric":
                min_val = col_cfg.min if col_cfg.min is not None else 1.0
                max_val = col_cfg.max if col_cfg.max is not None else 1000.0
                if col_cfg.distribution == "lognormal":
                    raw = self.sampler.rng.lognormal(mean=3.5, sigma=0.8, size=n_rows)
                    scaled = np.clip(raw, min_val, max_val)
                    data[col_name] = np.round(scaled, 2)
                else:
                    raw = self.sampler.rng.uniform(min_val, max_val, size=n_rows)
                    data[col_name] = np.round(raw, 2)

            # Case E: Integer with weights
            elif col_cfg.type == "integer":
                min_i = int(col_cfg.min if col_cfg.min is not None else 1)
                max_i = int(col_cfg.max if col_cfg.max is not None else 10)
                choices = list(range(min_i, max_i + 1))
                weights = col_cfg.weights if col_cfg.weights and len(col_cfg.weights) == len(choices) else None
                data[col_name] = self.sampler.sample_choice(choices=choices, size=n_rows, weights=weights)

            # Case F: Unique Code (e.g. SKU-10023, TRK-98213)
            elif col_cfg.type == "unique_code":
                prefix = col_cfg.prefix or "CODE-"
                data[col_name] = np.array([f"{prefix}{100000 + i}" for i in range(n_rows)], dtype=object)

            # Case G: Person Name (Mimesis)
            elif col_cfg.type == "person_name":
                # Sample pool for speed if large n_rows
                pool_size = min(n_rows, 5000)
                names_pool = [self.person.full_name() for _ in range(pool_size)]
                indices = self.sampler.rng.integers(0, pool_size, size=n_rows)
                data[col_name] = np.array([names_pool[i] for i in indices], dtype=object)

            # Case H: Email
            elif col_cfg.type == "email":
                pool_size = min(n_rows, 5000)
                emails_pool = [self.person.email() for _ in range(pool_size)]
                indices = self.sampler.rng.integers(0, pool_size, size=n_rows)
                data[col_name] = np.array([f"user{i}_{emails_pool[indices[i]]}" for i in range(n_rows)], dtype=object)

            # Case I: Product Title
            elif col_cfg.type == "product_name":
                adjectives = ["Pro", "Ultra", "Max", "Air", "Classic", "Smart", "Eco", "Premium", "Compact", "Gaming"]
                nouns = ["Phone", "Laptop", "Watch", "Headphones", "Speaker", "Monitor", "Keyboard", "Backpack", "Shoes", "Desk"]
                adj_arr = self.sampler.rng.choice(adjectives, size=n_rows)
                noun_arr = self.sampler.rng.choice(nouns, size=n_rows)
                data[col_name] = np.array([f"{adj_arr[i]} {noun_arr[i]}" for i in range(n_rows)], dtype=object)

            # Case J: Text / Comment
            elif col_cfg.type == "text":
                comments = [
                    "Excellent quality, highly recommended!",
                    "Fast delivery, meets all expectations.",
                    "Good value for money.",
                    "Average product, nothing special.",
                    "Decent packaging and fast customer service.",
                    "Five stars, very satisfied with the purchase.",
                ]
                data[col_name] = self.sampler.rng.choice(comments, size=n_rows)

            # Case K: Inherited value from parent
            elif col_cfg.type == "inherit":
                parent_table, parent_field = col_cfg.from_field.split(".")
                matched_fk = None
                for fk_col, fk_def in table_cfg.foreign_keys.items():
                    if fk_def.references.startswith(parent_table + "."):
                        matched_fk = fk_col
                        break
                if matched_fk and matched_fk in fk_parent_indices:
                    parent_idx = fk_parent_indices[matched_fk]
                    data[col_name] = self.context[parent_table][parent_field][parent_idx]
                else:
                    data[col_name] = np.round(self.sampler.rng.uniform(10.0, 500.0, size=n_rows), 2)

            # Case L: Calculated Aggregate (e.g. orders.total_amount)
            elif col_cfg.type == "calculated_aggregate":
                # Simulated realistic order amounts
                data[col_name] = np.round(self.sampler.rng.uniform(25.0, 1500.0, size=n_rows), 2)

            else:
                data[col_name] = np.array([f"val_{i}" for i in range(n_rows)], dtype=object)

        # Store in context buffer for dependent child tables
        self.context[table_name] = data
        return data
