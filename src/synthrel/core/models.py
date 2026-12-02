"""
Pydantic models for configuration, schema definition, and dependency rules.
Includes strict cross-reference and column-type validation.
"""
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field, model_validator


ALLOWED_COLUMN_TYPES = {
    "autoincrement",
    "datetime",
    "numeric",
    "integer",
    "categorical",
    "email",
    "person_name",
    "product_name",
    "text",
    "unique_code",
    "inherit",
    "calculated_aggregate",
}


class TemporalOffsetConfig(BaseModel):
    distribution: Literal["constant", "uniform", "exponential", "normal"] = "uniform"
    min_seconds: int = Field(default=0, ge=0)
    max_seconds: int = Field(default=86400, ge=0)
    scale_seconds: Optional[int] = Field(default=None, gt=0)
    mean_seconds: Optional[int] = Field(default=None, ge=0)
    std_seconds: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_bounds(self) -> "TemporalOffsetConfig":
        if self.max_seconds < self.min_seconds:
            raise ValueError(
                f"max_seconds ({self.max_seconds}) must be >= min_seconds ({self.min_seconds})"
            )
        return self


class TemporalDependencyConfig(BaseModel):
    parent_field: str  # e.g., "orders.created_at" or "shipments.shipped_at"
    relation: Literal["greater_or_equal", "greater", "less_or_equal", "less"] = "greater_or_equal"
    offset: Optional[TemporalOffsetConfig] = None

    @model_validator(mode="after")
    def check_parent_field_format(self) -> "TemporalDependencyConfig":
        if "." not in self.parent_field or len(self.parent_field.split(".")) != 2:
            raise ValueError(
                f"temporal_dependency.parent_field '{self.parent_field}' must be in 'table.column' format"
            )
        return self


class ColumnConfig(BaseModel):
    type: str
    unique: bool = False
    nullable: bool = False
    values: Optional[List[Any]] = None
    weights: Optional[List[float]] = None
    min: Optional[Union[int, float]] = None
    max: Optional[Union[int, float]] = None
    prefix: Optional[str] = None
    range: Optional[List[str]] = None
    distribution: Optional[str] = None
    from_field: Optional[str] = None
    aggregate_from: Optional[str] = None
    temporal_dependency: Optional[TemporalDependencyConfig] = None
    # Inhomogeneous Poisson timeline parameters
    peak_hour: int = Field(default=20, ge=0, le=23)
    trough_hour: int = Field(default=4, ge=0, le=23)
    amplitude: float = Field(default=0.75, ge=0.0, le=0.95)
    pause_windows: Optional[List[List[str]]] = None

    @model_validator(mode="after")
    def validate_column_definition(self) -> "ColumnConfig":
        if self.type not in ALLOWED_COLUMN_TYPES:
            raise ValueError(
                f"Unknown column type '{self.type}'. Allowed types: {sorted(ALLOWED_COLUMN_TYPES)}"
            )
        if self.type == "inherit":
            if not self.from_field or "." not in self.from_field:
                raise ValueError("Column with type='inherit' must specify 'from_field' as 'table.column'")
        if self.weights is not None:
            if any(w < 0 for w in self.weights):
                raise ValueError("Column weights cannot be negative")
            if sum(self.weights) <= 0:
                raise ValueError("Column weights must sum to > 0")
            if self.values is not None and len(self.weights) != len(self.values):
                raise ValueError(
                    f"Length of weights ({len(self.weights)}) must match length of values ({len(self.values)})"
                )
        if self.range is not None and len(self.range) != 2:
            raise ValueError("Column 'range' must contain exactly 2 ISO datetime strings [start, end]")
        return self


class ForeignKeyConfig(BaseModel):
    references: str  # e.g., "customers.id"
    distribution: Literal["uniform", "zipf", "cardinality_range", "unique_parent"] = "uniform"
    alpha: Optional[float] = Field(default=1.5, gt=1.0)  # Zipf parameter (> 1.0 for np.random.zipf)
    min_per_parent: Optional[int] = Field(default=1, ge=0)
    max_per_parent: Optional[int] = Field(default=5, ge=1)
    filter_parent: Optional[Dict[str, Any]] = None
    align_with: Optional[str] = None  # FK name in same table to align parent entity with

    @model_validator(mode="after")
    def validate_fk_definition(self) -> "ForeignKeyConfig":
        if "." not in self.references or len(self.references.split(".")) != 2:
            raise ValueError(
                f"Foreign key references '{self.references}' must be in 'table.column' format"
            )
        if (
            self.distribution == "cardinality_range"
            and self.min_per_parent is not None
            and self.max_per_parent is not None
            and self.max_per_parent < self.min_per_parent
        ):
            raise ValueError(
                f"max_per_parent ({self.max_per_parent}) must be >= min_per_parent ({self.min_per_parent})"
            )
        return self


class TableConfig(BaseModel):
    target_rows: int = Field(default=1000, gt=0)
    primary_key: str = "id"
    foreign_keys: Dict[str, ForeignKeyConfig] = Field(default_factory=dict)
    columns: Dict[str, ColumnConfig] = Field(default_factory=dict)


class GlobalSettings(BaseModel):
    seed: int = 42
    default_start_time: str = "2023-01-01T00:00:00"
    default_end_time: str = "2025-01-01T00:00:00"
    shuffle_dates: bool = False


class DatabaseSchemaConfig(BaseModel):
    version: str = "1.0"
    name: str
    description: Optional[str] = None
    global_settings: GlobalSettings = Field(default_factory=GlobalSettings)
    tables: Dict[str, TableConfig]

    @model_validator(mode="after")
    def validate_cross_table_references(self) -> "DatabaseSchemaConfig":
        if not self.tables:
            raise ValueError("Schema must define at least one table")

        def _has_column(table_name: str, col_name: str) -> bool:
            t = self.tables[table_name]
            return (
                col_name == t.primary_key
                or col_name in t.columns
                or col_name in t.foreign_keys
            )

        for table_name, table_cfg in self.tables.items():
            # Check primary key exists in columns
            if table_cfg.primary_key not in table_cfg.columns:
                raise ValueError(
                    f"Table '{table_name}' primary_key '{table_cfg.primary_key}' not found in columns"
                )

            # Check foreign keys
            for fk_col, fk_cfg in table_cfg.foreign_keys.items():
                ref_table, ref_col = fk_cfg.references.split(".")
                if ref_table not in self.tables:
                    raise ValueError(
                        f"Foreign key '{table_name}.{fk_col}' references unknown table '{ref_table}'"
                    )
                if not _has_column(ref_table, ref_col):
                    raise ValueError(
                        f"Foreign key '{table_name}.{fk_col}' references unknown column '{fk_cfg.references}'"
                    )
                if fk_cfg.align_with is not None and fk_cfg.align_with not in table_cfg.foreign_keys:
                    raise ValueError(
                        f"Foreign key '{table_name}.{fk_col}' align_with='{fk_cfg.align_with}' "
                        f"is not a defined foreign key in '{table_name}'"
                    )
                if fk_cfg.filter_parent:
                    for cond_col in fk_cfg.filter_parent.keys():
                        if not _has_column(ref_table, cond_col):
                            raise ValueError(
                                f"Foreign key '{table_name}.{fk_col}' filter_parent references "
                                f"unknown column '{ref_table}.{cond_col}'"
                            )

            # Check columns' temporal_dependency, from_field, aggregate_from
            for col_name, col_cfg in table_cfg.columns.items():
                if col_cfg.temporal_dependency:
                    p_table, p_col = col_cfg.temporal_dependency.parent_field.split(".")
                    if p_table not in self.tables:
                        raise ValueError(
                            f"Temporal dependency on '{table_name}.{col_name}' references "
                            f"unknown table '{p_table}'"
                        )
                    if not _has_column(p_table, p_col):
                        raise ValueError(
                            f"Temporal dependency on '{table_name}.{col_name}' references "
                            f"unknown column '{col_cfg.temporal_dependency.parent_field}'"
                        )

                if col_cfg.from_field:
                    f_table, f_col = col_cfg.from_field.split(".")
                    if f_table not in self.tables:
                        raise ValueError(
                            f"Inherit column '{table_name}.{col_name}' references unknown table '{f_table}'"
                        )
                    if not _has_column(f_table, f_col):
                        raise ValueError(
                            f"Inherit column '{table_name}.{col_name}' references "
                            f"unknown column '{col_cfg.from_field}'"
                        )

                if col_cfg.aggregate_from:
                    agg_table = col_cfg.aggregate_from.split(".")[0]
                    if agg_table not in self.tables:
                        raise ValueError(
                            f"Aggregate column '{table_name}.{col_name}' references "
                            f"unknown table '{agg_table}'"
                        )

        return self
