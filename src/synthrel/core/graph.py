"""
Dependency graph analysis and topological sorting for relational schemas and within-table columns.
"""
from typing import Dict, List
import networkx as nx

from synthrel.core.models import DatabaseSchemaConfig


class SchemaDependencyGraph:
    """
    Constructs a Directed Acyclic Graph (DAG) representing:
    1. Foreign Key dependencies between tables (Parent -> Child).
    2. Cross-table Temporal dependencies (Parent event -> Child event).
    3. Inherit dependencies (from_field).
    """

    def __init__(self, config: DatabaseSchemaConfig):
        self.config = config
        self.graph = nx.DiGraph()
        self._build_graph()

    def _build_graph(self) -> None:
        for table_name in self.config.tables.keys():
            self.graph.add_node(table_name)

        for table_name, table_cfg in self.config.tables.items():
            for col_name, fk_cfg in table_cfg.foreign_keys.items():
                parent_table = fk_cfg.references.split(".")[0]
                if parent_table != table_name:
                    self.graph.add_edge(parent_table, table_name, kind="foreign_key", col=col_name)

            for col_name, col_cfg in table_cfg.columns.items():
                if col_cfg.temporal_dependency:
                    parent_table = col_cfg.temporal_dependency.parent_field.split(".")[0]
                    if parent_table != table_name:
                        self.graph.add_edge(parent_table, table_name, kind="temporal", col=col_name)

                if col_cfg.from_field:
                    parent_table = col_cfg.from_field.split(".")[0]
                    if parent_table != table_name:
                        self.graph.add_edge(parent_table, table_name, kind="inherit", col=col_name)

    def validate_schema_links(self) -> None:
        """
        Ensures every cross-table temporal dependency and inherit rule has an explicit
        foreign key link to the parent table (preventing random timestamp fallbacks).
        """
        for table_name, table_cfg in self.config.tables.items():
            fk_parent_tables = {
                fk_cfg.references.split(".")[0]
                for fk_cfg in table_cfg.foreign_keys.values()
            }
            for col_name, col_cfg in table_cfg.columns.items():
                if col_cfg.temporal_dependency:
                    parent_table = col_cfg.temporal_dependency.parent_field.split(".")[0]
                    if parent_table != table_name and parent_table not in fk_parent_tables:
                        raise ValueError(
                            f"Cross-table temporal dependency '{table_name}.{col_name}' -> "
                            f"'{col_cfg.temporal_dependency.parent_field}' has no Foreign Key "
                            f"in '{table_name}' referencing '{parent_table}'."
                        )
                if col_cfg.from_field:
                    parent_table = col_cfg.from_field.split(".")[0]
                    if parent_table != table_name and parent_table not in fk_parent_tables:
                        raise ValueError(
                            f"Inherit column '{table_name}.{col_name}' -> '{col_cfg.from_field}' "
                            f"has no Foreign Key in '{table_name}' referencing '{parent_table}'."
                        )

    def detect_cycles(self) -> List[List[str]]:
        """Finds any circular dependencies that would break topological order."""
        try:
            return list(nx.simple_cycles(self.graph))
        except Exception:
            return []

    def get_generation_order(self) -> List[str]:
        """
        Calculates the topological order for table generation.
        Raises ValueError if cyclic dependencies or missing FK links are detected.
        """
        self.validate_schema_links()
        cycles = self.detect_cycles()
        if cycles:
            cycle_desc = " -> ".join(cycles[0] + [cycles[0][0]])
            raise ValueError(
                f"Cyclic dependency detected in schema graph: {cycle_desc}. "
                "Circular dependencies must be resolved via nullable fields or deferrable constraints."
            )
        return list(nx.topological_sort(self.graph))

    def get_column_generation_order(self, table_name: str) -> List[str]:
        """
        Computes topological order for columns within a single table,
        respecting within-table temporal_dependency chains.
        """
        table_cfg = self.config.tables[table_name]
        col_graph = nx.DiGraph()
        for col_name in table_cfg.columns.keys():
            col_graph.add_node(col_name)

        for col_name, col_cfg in table_cfg.columns.items():
            if col_cfg.temporal_dependency:
                p_table, p_col = col_cfg.temporal_dependency.parent_field.split(".")
                if p_table == table_name:
                    col_graph.add_edge(p_col, col_name)

        cycles = list(nx.simple_cycles(col_graph))
        if cycles:
            cycle_desc = " -> ".join(cycles[0] + [cycles[0][0]])
            raise ValueError(
                f"Within-table cyclic temporal dependency in '{table_name}': {cycle_desc}"
            )
        return list(nx.topological_sort(col_graph))

    def get_fk_generation_order(self, table_name: str) -> List[str]:
        """
        Orders foreign keys so that any FK using `align_with` is resolved after its anchor FK.
        """
        table_cfg = self.config.tables[table_name]
        fk_graph = nx.DiGraph()
        for fk_col in table_cfg.foreign_keys.keys():
            fk_graph.add_node(fk_col)
        for fk_col, fk_cfg in table_cfg.foreign_keys.items():
            if fk_cfg.align_with:
                fk_graph.add_edge(fk_cfg.align_with, fk_col)
        cycles = list(nx.simple_cycles(fk_graph))
        if cycles:
            cycle_desc = " -> ".join(cycles[0] + [cycles[0][0]])
            raise ValueError(f"Cyclic align_with dependency in '{table_name}': {cycle_desc}")
        return list(nx.topological_sort(fk_graph))

    def get_dependencies_for_table(self, table_name: str) -> List[str]:
        """Returns direct parents (tables that must be generated before this table)."""
        return list(self.graph.predecessors(table_name))

    def get_dependents_for_table(self, table_name: str) -> List[str]:
        """Returns direct children (tables that depend on this table)."""
        return list(self.graph.successors(table_name))

    def to_mermaid(self) -> str:
        """Exports the graph to Mermaid markdown format for documentation/thesis."""
        lines = ["flowchart TD"]
        for node in self.graph.nodes():
            row_count = self.config.tables[node].target_rows
            lines.append(f'    {node}["{node}<br/>({row_count:,} rows)"]')

        for u, v, data in self.graph.edges(data=True):
            kind = data.get("kind", "")
            col = data.get("col", "")
            label = f"{kind}: {col}" if col else kind
            lines.append(f'    {u} -->|"{label}"| {v}')

        return "\n".join(lines)
