"""
High-speed CSV streaming exporter.
"""
import csv
import os
import time
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np


class CsvExporter:
    """Exports generated in-memory tabular data into clean CSV files for DBMS loading."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_table(self, table_name: str, data: Dict[str, np.ndarray]) -> Tuple[Path, int, int, float]:
        """
        Exports a single table to CSV.
        Returns: (file_path, row_count, file_size_bytes, duration_sec)
        """
        t0 = time.perf_counter()
        file_path = self.output_dir / f"{table_name}.csv"
        columns = list(data.keys())
        n_rows = len(next(iter(data.values())))

        # Format numpy datetime64 arrays to standard ISO strings
        formatted_cols: Dict[str, Any] = {}
        for col in columns:
            arr = data[col]
            if np.issubdtype(arr.dtype, np.datetime64):
                # Convert datetime64[s] to string format 'YYYY-MM-DD HH:MM:SS'
                # np.datetime_as_string is extremely fast
                formatted_cols[col] = np.datetime_as_string(arr, unit="s")
            else:
                formatted_cols[col] = arr

        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(columns)

            # Fast row-wise streaming
            # Pre-extract column iterators
            col_data = [formatted_cols[c] for c in columns]
            for row_idx in range(n_rows):
                writer.writerow([col[row_idx] for col in col_data])

        duration = time.perf_counter() - t0
        file_size = os.path.getsize(file_path)
        return file_path, n_rows, file_size, duration
