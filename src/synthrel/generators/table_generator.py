"""
Relational Table Data Generator.
Generates full profile records preserving foreign keys, distributions,
within-table/cross-table temporal integrity, amount consistency, and chunked streaming.
"""
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
import numpy as np
from mimesis import Person
from mimesis.locales import Locale

from synthrel.core.graph import SchemaDependencyGraph
from synthrel.core.models import ColumnConfig, DatabaseSchemaConfig, TableConfig
from synthrel.core.temporal import TemporalEngine
from synthrel.generators.distributions import DistributionSampler


class TableDataGenerator:
    """
    Generates tabular relational data for each table in topological order.
    Maintains a minimal parent context buffer to resolve foreign keys,
    cross-table temporal dependencies, and two-phase aggregates.
    """

    def __init__(
        self,
        config: DatabaseSchemaConfig,
        scale: float = 1.0,
        shuffle_dates: Optional[bool] = None,
        batch_size: int = 50_000,
    ):
        self.config = config
        self.scale = max(0.01, scale)
        self.batch_size = max(1, batch_size)
        self.shuffle_dates = (
            shuffle_dates if shuffle_dates is not None else config.global_settings.shuffle_dates
        )
        self.graph = SchemaDependencyGraph(config)
        self.sampler = DistributionSampler(seed=config.global_settings.seed)
        self.temporal_engine = TemporalEngine(self.sampler)
        self.person = Person(Locale.EN)

        # Pre-build Mimesis pools as NumPy string arrays for vectorized indexing
        pool_n = 5000
        self._names_pool = np.array([self.person.full_name() for _ in range(pool_n)], dtype=str)
        self._email_suffix_pool = np.array(
            ["_" + self.person.email() for _ in range(pool_n)], dtype=str
        )
        self._prod_adj = np.array(
            ["Pro", "Ultra", "Max", "Air", "Classic", "Smart", "Eco", "Premium", "Compact", "Gaming"],
            dtype=str,
        )
        self._prod_noun = np.array(
            ["Phone", "Laptop", "Watch", "Headphones", "Speaker", "Monitor", "Keyboard", "Backpack", "Shoes", "Desk"],
            dtype=str,
        )
        self._comments_pool = np.array(
            [
                "Excellent quality, highly recommended!",
                "Fast delivery, meets all expectations.",
                "Good value for money.",
                "Average product, nothing special.",
                "Decent packaging and fast customer service.",
                "Five stars, very satisfied with the purchase.",
            ],
            dtype=str,
        )

        # Minimal parent lookup buffer: { table_name: { col_name: np.ndarray } }
        self.context: Dict[str, Dict[str, np.ndarray]] = {}
        self._needed_context_cols = self._compute_needed_context_columns()

    def _compute_needed_context_columns(self) -> Dict[str, Set[str]]:
        """Determines which columns of each parent table are needed by downstream tables."""
        needed: Dict[str, Set[str]] = {t: set() for t in self.config.tables}
        for table_name, table_cfg in self.config.tables.items():
            for fk_col, fk_cfg in table_cfg.foreign_keys.items():
                p_table, p_col = fk_cfg.references.split(".")
                needed[p_table].add(p_col)
                if fk_cfg.filter_parent:
                    for cond_col in fk_cfg.filter_parent.keys():
                        needed[p_table].add(cond_col)
                if fk_cfg.align_with:
                    anchor_table = table_cfg.foreign_keys[fk_cfg.align_with].references.split(".")[0]
                    needed[anchor_table].add(fk_col)
            for col_cfg in table_cfg.columns.values():
                if col_cfg.temporal_dependency:
                    p_table, p_col = col_cfg.temporal_dependency.parent_field.split(".")
                    if p_table != table_name:
                        needed[p_table].add(p_col)
                if col_cfg.from_field:
                    f_table, f_col = col_cfg.from_field.split(".")
                    if f_table != table_name:
                        needed[f_table].add(f_col)
        return needed

    def release_unused_context(self, completed_tables: Set[str]) -> None:
        """Frees parent context arrays once all dependent child tables are generated."""
        for parent_table in list(self.context.keys()):
            dependents = set(self.graph.get_dependents_for_table(parent_table))
            if dependents.issubset(completed_tables):
                del self.context[parent_table]

    def get_scaled_row_count(self, target_rows: int) -> int:
        """Applies scale factor to target row count."""
        return max(1, int(target_rows * self.scale))

    def _resolve_foreign_keys(
        self, table_name: str, table_cfg: TableConfig, n_rows: int
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Resolves all foreign keys for `table_name` in topological `align_with` order.
        Returns: (fk_values_dict, fk_parent_indices_dict)
        """
        fk_order = self.graph.get_fk_generation_order(table_name)
        fk_values: Dict[str, np.ndarray] = {}
        fk_parent_indices: Dict[str, np.ndarray] = {}

        for col_name in fk_order:
            fk_cfg = table_cfg.foreign_keys[col_name]
            parent_table, parent_col = fk_cfg.references.split(".")
            parent_ctx = self.context.get(parent_table)
            if not parent_ctx:
                raise ValueError(
                    f"Parent table '{parent_table}' has not been generated yet for '{table_name}.{col_name}'!"
                )

            if fk_cfg.align_with:
                anchor_fk = fk_cfg.align_with
                anchor_table = table_cfg.foreign_keys[anchor_fk].references.split(".")[0]
                anchor_idx = fk_parent_indices[anchor_fk]
                aligned_pks = self.context[anchor_table][col_name][anchor_idx]
                fk_values[col_name] = aligned_pks
                # Parent PKs are 1-based sequential (1..N)
                fk_parent_indices[col_name] = aligned_pks - 1
                continue

            parent_ids = parent_ctx[parent_col]
            n_total_parents = len(parent_ids)

            if fk_cfg.filter_parent:
                mask = np.ones(n_total_parents, dtype=bool)
                for cond_col, cond_val in fk_cfg.filter_parent.items():
                    mask &= (parent_ctx[cond_col] == cond_val)
                eligible_indices = np.flatnonzero(mask)
            else:
                eligible_indices = np.arange(n_total_parents, dtype=np.int64)

            n_eligible = len(eligible_indices)
            if n_eligible == 0:
                raise ValueError(
                    f"No eligible parent rows in '{parent_table}' matching {fk_cfg.filter_parent} "
                    f"for '{table_name}.{col_name}'"
                )

            if fk_cfg.distribution == "unique_parent":
                if n_rows > n_eligible:
                    raise ValueError(
                        f"unique_parent violation on '{table_name}.{col_name}': "
                        f"requested {n_rows} rows, but only {n_eligible} eligible parents exist in '{parent_table}'."
                    )
                chosen_pos = self.sampler.rng.choice(n_eligible, size=n_rows, replace=False)
                indices = eligible_indices[chosen_pos]
            elif fk_cfg.distribution == "cardinality_range":
                min_p = fk_cfg.min_per_parent if fk_cfg.min_per_parent is not None else 1
                max_p = fk_cfg.max_per_parent if fk_cfg.max_per_parent is not None else 5
                local_idx = self.sampler.sample_cardinality_range(
                    n_parents=n_eligible,
                    target_rows=n_rows,
                    min_per_parent=min_p,
                    max_per_parent=max_p,
                )
                indices = eligible_indices[local_idx]
            elif fk_cfg.distribution == "zipf":
                alpha = fk_cfg.alpha or 1.5
                local_idx = self.sampler.sample_zipf(n_items=n_eligible, size=n_rows, alpha=alpha)
                indices = eligible_indices[local_idx]
            else:
                local_idx = self.sampler.rng.integers(0, n_eligible, size=n_rows, dtype=np.int64)
                indices = eligible_indices[local_idx]

            fk_parent_indices[col_name] = indices
            fk_values[col_name] = parent_ids[indices]

        return fk_values, fk_parent_indices

    def _generate_column_chunk(
        self,
        table_name: str,
        table_cfg: TableConfig,
        col_name: str,
        col_cfg: ColumnConfig,
        n_chunk: int,
        row_offset: int,
        total_rows: int,
        chunk_data: Dict[str, np.ndarray],
        fk_parent_indices_chunk: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Generates a single column chunk of length `n_chunk` using vectorized NumPy ops."""
        if col_cfg.temporal_dependency:
            dep = col_cfg.temporal_dependency
            parent_table, parent_field = dep.parent_field.split(".")

            if parent_table == table_name:
                parent_ts = chunk_data[parent_field]
            else:
                matched_fk = None
                for fk_col, fk_def in table_cfg.foreign_keys.items():
                    if fk_def.references.startswith(parent_table + "."):
                        matched_fk = fk_col
                        break
                if not matched_fk or matched_fk not in fk_parent_indices_chunk:
                    raise ValueError(
                        f"Missing Foreign Key in '{table_name}' pointing to '{parent_table}' "
                        f"for temporal dependency '{dep.parent_field}'"
                    )
                parent_idx = fk_parent_indices_chunk[matched_fk]
                parent_ts = self.context[parent_table][parent_field][parent_idx]

            ts = self.temporal_engine.apply_temporal_offset(parent_ts, dep)
            return self.temporal_engine.shuffle_timestamps(ts) if self.shuffle_dates else ts

        if col_cfg.type == "datetime":
            start_iso = col_cfg.range[0] if col_cfg.range else self.config.global_settings.default_start_time
            end_iso = col_cfg.range[1] if col_cfg.range else self.config.global_settings.default_end_time
            ts = self.temporal_engine.generate_timeline(
                start_iso,
                end_iso,
                n_chunk,
                distribution=col_cfg.distribution or "uniform",
                peak_hour=col_cfg.peak_hour,
                amplitude=col_cfg.amplitude,
                pause_windows=col_cfg.pause_windows,
            )
            return self.temporal_engine.shuffle_timestamps(ts) if self.shuffle_dates else ts

        if col_cfg.type == "categorical":
            if col_cfg.unique or (table_name == "categories" and col_name == "name"):
                base_vals = np.array(col_cfg.values or ["General"], dtype=str)
                ids = np.arange(row_offset, row_offset + n_chunk, dtype=np.int64)
                base_idx = ids % len(base_vals)
                sub_idx = ids // len(base_vals)
                base_arr = base_vals[base_idx]
                suffix_arr = np.where(
                    sub_idx > 0,
                    np.char.add(" #", (sub_idx + 1).astype(str)),
                    "",
                )
                return np.char.add(base_arr, suffix_arr)
            return self.sampler.sample_choice(
                choices=col_cfg.values or ["default"],
                size=n_chunk,
                weights=col_cfg.weights,
            )

        if col_cfg.type == "numeric":
            min_val = col_cfg.min if col_cfg.min is not None else 1.0
            max_val = col_cfg.max if col_cfg.max is not None else 1000.0
            if col_cfg.distribution == "lognormal":
                raw = self.sampler.rng.lognormal(mean=3.5, sigma=0.8, size=n_chunk)
                return np.round(np.clip(raw, min_val, max_val), 2)
            return np.round(self.sampler.rng.uniform(min_val, max_val, size=n_chunk), 2)

        if col_cfg.type == "integer":
            min_i = int(col_cfg.min if col_cfg.min is not None else 1)
            max_i = int(col_cfg.max if col_cfg.max is not None else 10)
            choices = list(range(min_i, max_i + 1))
            weights = col_cfg.weights if col_cfg.weights and len(col_cfg.weights) == len(choices) else None
            return self.sampler.sample_choice(choices=choices, size=n_chunk, weights=weights)

        if col_cfg.type == "unique_code":
            prefix = col_cfg.prefix or "CODE-"
            nums = np.arange(100000 + row_offset, 100000 + row_offset + n_chunk, dtype=np.int64).astype(str)
            return np.char.add(prefix, nums)

        if col_cfg.type == "person_name":
            indices = self.sampler.rng.integers(0, len(self._names_pool), size=n_chunk)
            return self._names_pool[indices]

        if col_cfg.type == "email":
            indices = self.sampler.rng.integers(0, len(self._email_suffix_pool), size=n_chunk)
            ids = np.arange(row_offset, row_offset + n_chunk, dtype=np.int64).astype(str)
            return np.char.add(np.char.add("user", ids), self._email_suffix_pool[indices])

        if col_cfg.type == "product_name":
            adj = self._prod_adj[self.sampler.rng.integers(0, len(self._prod_adj), size=n_chunk)]
            noun = self._prod_noun[self.sampler.rng.integers(0, len(self._prod_noun), size=n_chunk)]
            return np.char.add(np.char.add(adj, " "), noun)

        if col_cfg.type == "text":
            indices = self.sampler.rng.integers(0, len(self._comments_pool), size=n_chunk)
            return self._comments_pool[indices]

        if col_cfg.type == "inherit":
            parent_table, parent_field = col_cfg.from_field.split(".")
            matched_fk = None
            for fk_col, fk_def in table_cfg.foreign_keys.items():
                if fk_def.references.startswith(parent_table + "."):
                    matched_fk = fk_col
                    break
            if not matched_fk or matched_fk not in fk_parent_indices_chunk:
                raise ValueError(
                    f"Missing Foreign Key in '{table_name}' pointing to '{parent_table}' "
                    f"for inherit field '{col_cfg.from_field}'"
                )
            parent_idx = fk_parent_indices_chunk[matched_fk]
            return self.context[parent_table][parent_field][parent_idx]

        if col_cfg.type == "calculated_aggregate":
            return np.zeros(n_chunk, dtype=np.float64)

        nums = np.arange(row_offset, row_offset + n_chunk, dtype=np.int64).astype(str)
        return np.char.add("val_", nums)

    def _apply_two_phase_aggregates(
        self, table_name: str, data_or_chunk: Dict[str, np.ndarray], fk_indices: Dict[str, np.ndarray]
    ) -> None:
        """
        Accumulates child line totals (e.g., order_items.quantity * unit_price)
        into parent calculated_aggregate columns (e.g., orders.total_amount).
        """
        if table_name == "order_items" and "orders" in self.context:
            order_idx = fk_indices["order_id"]
            line_totals = data_or_chunk["quantity"] * data_or_chunk["unit_price"]
            n_orders = len(self.context["orders"]["id"])
            added = np.bincount(order_idx, weights=line_totals, minlength=n_orders)
            self.context["orders"]["total_amount"] = np.round(
                self.context["orders"]["total_amount"] + added, 2
            )

    def generate_table(self, table_name: str) -> Dict[str, np.ndarray]:
        """
        Generates all columns for `table_name` in topological column order.
        Stores minimal required columns in `self.context`.
        """
        table_cfg = self.config.tables[table_name]
        n_rows = self.get_scaled_row_count(table_cfg.target_rows)
        pk_col = table_cfg.primary_key
        col_order = self.graph.get_column_generation_order(table_name)

        data: Dict[str, np.ndarray] = {}
        data[pk_col] = np.arange(1, n_rows + 1, dtype=np.int64)

        fk_values, fk_parent_indices = self._resolve_foreign_keys(table_name, table_cfg, n_rows)
        for fk_col, fk_arr in fk_values.items():
            data[fk_col] = fk_arr

        for col_name in col_order:
            if col_name == pk_col or col_name in table_cfg.foreign_keys:
                continue
            col_cfg = table_cfg.columns[col_name]
            data[col_name] = self._generate_column_chunk(
                table_name=table_name,
                table_cfg=table_cfg,
                col_name=col_name,
                col_cfg=col_cfg,
                n_chunk=n_rows,
                row_offset=0,
                total_rows=n_rows,
                chunk_data=data,
                fk_parent_indices_chunk=fk_parent_indices,
            )

        # Store needed columns in context
        ctx_cols = self._needed_context_cols.get(table_name, set()) | {pk_col}
        # Also keep calculated_aggregate columns so they can be updated in Phase 2
        for c_name, c_cfg in table_cfg.columns.items():
            if c_cfg.type == "calculated_aggregate":
                ctx_cols.add(c_name)
        self.context[table_name] = {c: data[c] for c in ctx_cols if c in data}

        self._apply_two_phase_aggregates(table_name, data, fk_parent_indices)
        return data

    def iter_table_batches(
        self, table_name: str, batch_size: Optional[int] = None
    ) -> Iterator[Dict[str, np.ndarray]]:
        """
        Chunked generator yielding batches of `batch_size` rows to bound memory usage.
        """
        b_size = batch_size or self.batch_size
        table_cfg = self.config.tables[table_name]
        n_rows = self.get_scaled_row_count(table_cfg.target_rows)
        pk_col = table_cfg.primary_key
        col_order = self.graph.get_column_generation_order(table_name)

        fk_values, fk_parent_indices = self._resolve_foreign_keys(table_name, table_cfg, n_rows)
        ctx_cols = self._needed_context_cols.get(table_name, set()) | {pk_col}
        for c_name, c_cfg in table_cfg.columns.items():
            if c_cfg.type == "calculated_aggregate":
                ctx_cols.add(c_name)

        # Pre-allocate only the minimal context arrays needed by child tables
        ctx_store: Dict[str, np.ndarray] = {}
        if pk_col in ctx_cols:
            ctx_store[pk_col] = np.arange(1, n_rows + 1, dtype=np.int64)
        for fk_col in table_cfg.foreign_keys:
            if fk_col in ctx_cols:
                ctx_store[fk_col] = fk_values[fk_col]

        # Pre-allocate other context columns if needed by children
        context_lists: Dict[str, List[np.ndarray]] = {
            c: [] for c in ctx_cols if c not in ctx_store
        }

        for start in range(0, n_rows, b_size):
            end = min(start + b_size, n_rows)
            n_chunk = end - start

            chunk_data: Dict[str, np.ndarray] = {}
            chunk_data[pk_col] = np.arange(start + 1, end + 1, dtype=np.int64)

            fk_idx_chunk: Dict[str, np.ndarray] = {}
            for fk_col, fk_arr in fk_values.items():
                chunk_data[fk_col] = fk_arr[start:end]
                fk_idx_chunk[fk_col] = fk_parent_indices[fk_col][start:end]

            for col_name in col_order:
                if col_name == pk_col or col_name in table_cfg.foreign_keys:
                    continue
                col_cfg = table_cfg.columns[col_name]
                col_chunk = self._generate_column_chunk(
                    table_name=table_name,
                    table_cfg=table_cfg,
                    col_name=col_name,
                    col_cfg=col_cfg,
                    n_chunk=n_chunk,
                    row_offset=start,
                    total_rows=n_rows,
                    chunk_data=chunk_data,
                    fk_parent_indices_chunk=fk_idx_chunk,
                )
                chunk_data[col_name] = col_chunk
                if col_name in context_lists:
                    context_lists[col_name].append(col_chunk)

            self._apply_two_phase_aggregates(table_name, chunk_data, fk_idx_chunk)
            yield chunk_data

        for c, parts in context_lists.items():
            if parts:
                ctx_store[c] = np.concatenate(parts)
        self.context[table_name] = ctx_store
