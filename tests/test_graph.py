import pytest
import numpy as np
from pydantic import ValidationError

from synthrel.core.models import (
    ColumnConfig,
    DatabaseSchemaConfig,
    TableConfig,
    ForeignKeyConfig,
    TemporalDependencyConfig,
    TemporalOffsetConfig,
)
from synthrel.core.graph import SchemaDependencyGraph
from synthrel.core.temporal import TemporalEngine
from synthrel.generators.distributions import DistributionSampler


def _base_cols():
    return {"id": ColumnConfig(type="autoincrement")}


def test_topological_sort_linear():
    """Tests simple linear A -> B -> C dependency."""
    cfg = DatabaseSchemaConfig(
        name="test_schema",
        tables={
            "c": TableConfig(
                columns=_base_cols(),
                foreign_keys={"b_id": ForeignKeyConfig(references="b.id")},
            ),
            "a": TableConfig(columns=_base_cols()),
            "b": TableConfig(
                columns=_base_cols(),
                foreign_keys={"a_id": ForeignKeyConfig(references="a.id")},
            ),
        },
    )
    graph = SchemaDependencyGraph(cfg)
    assert graph.get_generation_order() == ["a", "b", "c"]


def test_cyclic_dependency_detection():
    """Tests that cyclic dependencies are caught."""
    cfg = DatabaseSchemaConfig(
        name="cyclic_schema",
        tables={
            "orders": TableConfig(
                columns=_base_cols(),
                foreign_keys={"shipment_id": ForeignKeyConfig(references="shipments.id")},
            ),
            "shipments": TableConfig(
                columns=_base_cols(),
                foreign_keys={"order_id": ForeignKeyConfig(references="orders.id")},
            ),
        },
    )
    graph = SchemaDependencyGraph(cfg)
    assert len(graph.detect_cycles()) > 0
    with pytest.raises(ValueError, match="Cyclic dependency detected"):
        graph.get_generation_order()


def test_config_validation_catches_typos():
    """Tests that Pydantic & Graph validation catch unknown types and bad references."""
    with pytest.raises(ValidationError, match="Unknown column type"):
        ColumnConfig(type="nonexistent_type")

    with pytest.raises(ValidationError, match="references unknown table"):
        DatabaseSchemaConfig(
            name="bad_fk",
            tables={
                "orders": TableConfig(
                    columns=_base_cols(),
                    foreign_keys={"cust_id": ForeignKeyConfig(references="missing_table.id")},
                )
            },
        )

    with pytest.raises(ValidationError, match="references unknown column"):
        DatabaseSchemaConfig(
            name="bad_temporal",
            tables={
                "customers": TableConfig(columns=_base_cols()),
                "orders": TableConfig(
                    columns={
                        "id": ColumnConfig(type="autoincrement"),
                        "created_at": ColumnConfig(
                            type="datetime",
                            temporal_dependency=TemporalDependencyConfig(
                                parent_field="customers.nonexistent_col"
                            ),
                        ),
                    },
                    foreign_keys={"customer_id": ForeignKeyConfig(references="customers.id")},
                ),
            },
        )


@pytest.mark.parametrize(
    "relation",
    ["greater_or_equal", "greater", "less_or_equal", "less"],
)
def test_temporal_offset_all_relations(relation: str):
    """Tests that all 4 temporal relations (>=, >, <=, <) are strictly satisfied."""
    sampler = DistributionSampler(seed=123)
    engine = TemporalEngine(sampler)

    size = 2000
    parent_ts = engine.generate_timeline("2024-01-01T00:00:00", "2024-06-01T00:00:00", size)

    dep_cfg = TemporalDependencyConfig(
        parent_field="parent.created_at",
        relation=relation,
        offset=TemporalOffsetConfig(distribution="exponential", min_seconds=0, scale_seconds=3600),
    )
    child_ts = engine.apply_temporal_offset(parent_ts, dep_cfg)

    is_valid, violations = engine.validate_temporal_integrity(parent_ts, child_ts, relation=relation)
    assert is_valid is True
    assert violations == 0


def test_poisson_timeline_diurnal_peak():
    """Tests that inhomogeneous Poisson timeline produces an evening peak and night trough."""
    sampler = DistributionSampler(seed=42)
    engine = TemporalEngine(sampler)
    ts = engine.generate_timeline(
        "2024-01-01T00:00:00",
        "2024-02-01T00:00:00",
        size=50_000,
        distribution="poisson_timeline",
        peak_hour=20,
        amplitude=0.75,
    )
    secs = ts.astype("datetime64[s]").astype("int64")
    hours = (secs % 86400) // 3600
    counts = np.bincount(hours, minlength=24)

    # Evening peak at 20:00 must be much higher than trough 12h away (08:00) and night (04:00)
    assert counts[20] > counts[8] * 5
    assert counts[20] > counts[4] * 2.5
