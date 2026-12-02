"""
PostgreSQL fast loader using native COPY streaming protocol.
Supports both loading from CSV files and direct in-memory batch streaming.
"""
import time
from pathlib import Path
from typing import Dict, Iterable, Tuple
import numpy as np
import psycopg
from psycopg import sql

from synthrel.loaders.csv_exporter import format_batch_to_csv_lines


class PostgreSQLLoader:
    """Loads generated datasets into PostgreSQL using native COPY FROM STDIN."""

    def __init__(
        self,
        dbname: str = "postgres",
        user: str = "postgres",
        password: str = "",
        host: str = "localhost",
        port: int = 5432,
    ):
        self.conn_info = {
            "dbname": dbname,
            "user": user,
            "password": password,
            "host": host,
            "port": port,
        }

    def execute_sql_file(self, sql_path: Path) -> None:
        """Executes a DDL SQL file to recreate tables and indexes."""
        with open(sql_path, "r", encoding="utf-8") as f:
            ddl_content = f.read()

        with psycopg.connect(**self.conn_info, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(ddl_content)

    def execute_sql(self, query_str: str) -> None:
        """Executes an arbitrary SQL statement (e.g. post-load aggregate sync)."""
        with psycopg.connect(**self.conn_info, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(query_str)

    def load_table_csv(self, table_name: str, csv_path: Path) -> Tuple[int, float]:
        """
        Loads a single table CSV using PostgreSQL COPY FROM STDIN.
        Returns: (rows_loaded, duration_sec)
        """
        t0 = time.perf_counter()
        query = sql.SQL("COPY {} FROM STDIN WITH (FORMAT csv, HEADER true)").format(
            sql.Identifier(table_name)
        )

        with psycopg.connect(**self.conn_info, autocommit=True) as conn:
            with conn.cursor() as cur:
                with cur.copy(query) as copy:
                    with open(csv_path, "r", encoding="utf-8") as f:
                        while data := f.read(65536):
                            copy.write(data)

                cur.execute(sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier(table_name)))
                count = cur.fetchone()[0]

        duration = time.perf_counter() - t0
        return count, duration

    def stream_table_batches(
        self,
        table_name: str,
        batches: Iterable[Dict[str, np.ndarray]],
    ) -> Tuple[int, float]:
        """
        Streams generated in-memory batches directly into PostgreSQL via COPY FROM STDIN
        without creating intermediate CSV files on disk.
        Returns: (rows_loaded, duration_sec)
        """
        t0 = time.perf_counter()
        total_rows = 0

        with psycopg.connect(**self.conn_info, autocommit=True) as conn:
            with conn.cursor() as cur:
                first_batch = True
                copy_ctx = None
                try:
                    for batch in batches:
                        n_chunk = len(next(iter(batch.values())))
                        total_rows += n_chunk
                        if first_batch:
                            cols = [sql.Identifier(c) for c in batch.keys()]
                            query = sql.SQL(
                                "COPY {} ({}) FROM STDIN WITH (FORMAT csv, HEADER true)"
                            ).format(sql.Identifier(table_name), sql.SQL(", ").join(cols))
                            copy_ctx = cur.copy(query)
                            copy_ctx.__enter__()
                            csv_block = format_batch_to_csv_lines(batch, include_header=True)
                            first_batch = False
                        else:
                            csv_block = format_batch_to_csv_lines(batch, include_header=False)
                        copy_ctx.write(csv_block)
                finally:
                    if copy_ctx is not None:
                        copy_ctx.__exit__(None, None, None)

        duration = time.perf_counter() - t0
        return total_rows, duration
