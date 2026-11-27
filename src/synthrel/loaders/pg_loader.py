"""
PostgreSQL fast loader using native COPY streaming protocol.
"""
import time
from pathlib import Path
from typing import List, Tuple
import psycopg
from psycopg import sql

from synthrel.core.models import DatabaseSchemaConfig
from synthrel.core.graph import SchemaDependencyGraph


class PostgreSQLLoader:
    """Loads generated CSV datasets into PostgreSQL using native COPY protocol."""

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

    def load_table_csv(self, table_name: str, csv_path: Path) -> Tuple[int, float]:
        """
        Loads a single table CSV using PostgreSQL COPY FROM STDIN with binary/text streaming.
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
                        # Stream in 64KB blocks for maximum network/IO speed
                        while data := f.read(65536):
                            copy.write(data)

                # Get row count from database
                cur.execute(sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier(table_name)))
                count = cur.fetchone()[0]

        duration = time.perf_counter() - t0
        return count, duration
