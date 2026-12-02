"""
High-speed batch CSV streaming exporter.
Uses vectorized formatting and chunked string-join writes instead of row-by-row csv.writer.
"""
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
import numpy as np


def _format_column_for_csv(arr: np.ndarray) -> List[str]:
    """Converts a NumPy column array into CSV-safe strings in bulk."""
    if np.issubdtype(arr.dtype, np.datetime64):
        return np.datetime_as_string(arr, unit="s").tolist()
    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer):
        return arr.astype(str).tolist()
    # String / object columns: quote only if comma, quote, or newline present
    vals = arr.tolist()
    out: List[str] = []
    for v in vals:
        s = "" if v is None else str(v)
        if "," in s or '"' in s or "\n" in s:
            s = '"' + s.replace('"', '""') + '"'
        out.append(s)
    return out


def format_batch_to_csv_lines(batch: Dict[str, np.ndarray], include_header: bool = False) -> str:
    """Formats a batch dict into a single CSV string block."""
    columns = list(batch.keys())
    formatted_cols = [_format_column_for_csv(batch[c]) for c in columns]
    lines: List[str] = []
    if include_header:
        lines.append(",".join(columns))
    # zip(*formatted_cols) in CPython is C-level fast
    lines.extend(",".join(row) for row in zip(*formatted_cols))
    return "\n".join(lines) + "\n"


class CsvExporter:
    """Exports generated tabular data into clean CSV files using fast batch writes."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_table(
        self,
        table_name: str,
        data: Dict[str, np.ndarray],
        chunk_size: int = 50_000,
    ) -> Tuple[Path, int, int, float]:
        """
        Exports a single in-memory table to CSV in fast chunks.
        Returns: (file_path, row_count, file_size_bytes, duration_sec)
        """
        t0 = time.perf_counter()
        file_path = self.output_dir / f"{table_name}.csv"
        columns = list(data.keys())
        n_rows = len(next(iter(data.values())))

        with open(file_path, "w", newline="", encoding="utf-8") as f:
            for start in range(0, n_rows, chunk_size):
                end = min(start + chunk_size, n_rows)
                chunk = {c: data[c][start:end] for c in columns}
                f.write(format_batch_to_csv_lines(chunk, include_header=(start == 0)))

        duration = time.perf_counter() - t0
        file_size = os.path.getsize(file_path)
        return file_path, n_rows, file_size, duration

    def export_table_batches(
        self,
        table_name: str,
        batches: Iterable[Dict[str, np.ndarray]],
    ) -> Tuple[Path, int, int, float]:
        """
        Streams an iterator of batch dicts directly to CSV on disk.
        Returns: (file_path, total_rows, file_size_bytes, duration_sec)
        """
        t0 = time.perf_counter()
        file_path = self.output_dir / f"{table_name}.csv"
        total_rows = 0

        with open(file_path, "w", newline="", encoding="utf-8") as f:
            for idx, batch in enumerate(batches):
                n_chunk = len(next(iter(batch.values())))
                total_rows += n_chunk
                f.write(format_batch_to_csv_lines(batch, include_header=(idx == 0)))

        duration = time.perf_counter() - t0
        file_size = os.path.getsize(file_path)
        return file_path, total_rows, file_size, duration
