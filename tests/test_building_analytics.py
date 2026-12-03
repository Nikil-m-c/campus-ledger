"""Tests for deterministic simulated building energy allocations."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from building_analytics import (
    BUILDING_ALLOCATION_COLUMNS,
    DEFAULT_BUILDINGS,
    SIMULATED_ALLOCATION_LABEL,
    allocate_building_energy,
    calculate_hourly_allocation_weights,
    summarize_building_allocations,
)


def make_ledger(rows: int = 4) -> pd.DataFrame:
    """Create campus rows with pipeline-consistent consumption and emissions."""
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="h")
    solar_self = [10.0 + index for index in range(rows)]
    grid_kwh = [30.0 + index for index in range(rows)]
    diesel_kwh = [2.0 if index % 2 else 0.0 for index in range(rows)]
    carbon_intensity = [0.5 + index * 0.1 for index in range(rows)]
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "solar_generated": [value + 100.0 for value in solar_self],
            "solar_self": solar_self,
            "solar_export": [100.0] * rows,
            "grid_kwh": grid_kwh,
            "diesel_kwh": diesel_kwh,
            "carbon_intensity": carbon_intensity,
            "consumption": [
                solar + grid + diesel
                for solar, grid, diesel in zip(solar_self, grid_kwh, diesel_kwh)
            ],
            "emissions_kg": [
                grid * intensity + diesel * 0.7
                for grid, intensity, diesel in zip(
                    grid_kwh, carbon_intensity, diesel_kwh
                )
            ],
            "source_id": [f"source-{index}" for index in range(rows)],
            "quality": ["measured", "interpolated", "estimated", "measured"][:rows],
        }
    )


def test_six_demo_buildings_have_distinct_hourly_profiles() -> None:
    """Default configuration contains six buildings with different demand shapes."""
    assert [building.name for building in DEFAULT_BUILDINGS] == [
        "Engineering Block",
        "Library",
        "Computer Labs",
        "Hostel",
        "Administration Block",
        "Canteen",
    ]
    assert len({building.hourly_profile for building in DEFAULT_BUILDINGS}) == 6
    assert all(len(building.hourly_profile) == 24 for building in DEFAULT_BUILDINGS)


def test_weights_are_normalized_and_deterministic() -> None:
    """Each hourly weight row sums to one and repeated runs are identical."""
    ledger = make_ledger()
    first = calculate_hourly_allocation_weights(ledger)
    second = calculate_hourly_allocation_weights(ledger)

    pd.testing.assert_frame_equal(first, second)
    assert first.sum(axis=1).to_numpy() == pytest.approx([1.0] * len(ledger))
    assert first.nunique(axis=0).sum() > 0


def test_allocation_reconciles_energy_emissions_and_traceability() -> None:
    """Building allocations add up to campus totals and retain parent metadata."""
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)
    totals = allocations.groupby("timestamp").agg(
        energy=("total_energy_kwh", "sum"),
        emissions=("emissions_kg", "sum"),
        solar=("solar_self_kwh", "sum"),
        grid=("grid_kwh", "sum"),
        diesel=("diesel_kwh", "sum"),
    )
    expected = ledger.set_index("timestamp")

    assert totals["energy"].to_numpy() == pytest.approx(expected["consumption"])
    assert totals["emissions"].to_numpy() == pytest.approx(expected["emissions_kg"])
    assert totals["solar"].to_numpy() == pytest.approx(expected["solar_self"])
    assert totals["grid"].to_numpy() == pytest.approx(expected["grid_kwh"])
    assert totals["diesel"].to_numpy() == pytest.approx(expected["diesel_kwh"])
    assert allocations["building"].nunique() == 6
    assert allocations["allocation_type"].eq(SIMULATED_ALLOCATION_LABEL).all()

    for row in ledger.itertuples(index=False):
        matching = allocations.loc[allocations["timestamp"].eq(row.timestamp)]
        assert matching["source_id"].eq(row.source_id).all()
        assert matching["quality"].eq(row.quality).all()


def test_exported_solar_is_not_counted_as_building_consumption() -> None:
    """Only campus solar self-consumption is allocated, never solar export."""
    ledger = make_ledger(rows=1)
    allocations = allocate_building_energy(ledger)

    assert allocations["solar_self_kwh"].sum() == pytest.approx(ledger.loc[0, "solar_self"])
    assert allocations["total_energy_kwh"].sum() == pytest.approx(
        ledger.loc[0, "consumption"]
    )
    assert allocations["total_energy_kwh"].sum() < (
        ledger.loc[0, "consumption"] + ledger.loc[0, "solar_export"]
    )


def test_building_metrics_use_allocated_energy_and_floor_area() -> None:
    """Renewable share and area intensity follow the allocated components."""
    allocations = allocate_building_energy(make_ledger())
    row = allocations.iloc[0]

    assert row["renewable_share"] == pytest.approx(
        row["solar_self_kwh"] / row["total_energy_kwh"]
    )
    assert row["energy_kwh_per_m2"] == pytest.approx(
        row["total_energy_kwh"] / row["floor_area_m2"]
    )
    assert row["emissions_kg"] == pytest.approx(
        row["grid_kwh"] * row["carbon_intensity"]
        + row["diesel_kwh"] * 0.7
    )


def test_building_summary_contains_period_totals_and_intensities() -> None:
    """Per-building summaries reconcile to the full campus reporting period."""
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)
    summary = summarize_building_allocations(allocations)

    assert len(summary) == 6
    assert summary["total_energy_kwh"].sum() == pytest.approx(
        ledger["consumption"].sum()
    )
    assert summary["emissions_kg"].sum() == pytest.approx(
        ledger["emissions_kg"].sum()
    )
    assert summary["renewable_share"].to_numpy() == pytest.approx(
        summary["solar_self_kwh"].to_numpy()
        / summary["total_energy_kwh"].to_numpy()
    )
    assert summary["energy_kwh_per_m2"].to_numpy() == pytest.approx(
        summary["total_energy_kwh"].to_numpy()
        / summary["floor_area_m2"].to_numpy()
    )


def test_custom_floor_area_changes_allocation_weights() -> None:
    """Floor area is configurable and participates in the hourly weight."""
    ledger = make_ledger(rows=1)
    default_weights = calculate_hourly_allocation_weights(ledger)
    custom_buildings = (
        replace(DEFAULT_BUILDINGS[0], floor_area_m2=DEFAULT_BUILDINGS[0].floor_area_m2 * 2),
        *DEFAULT_BUILDINGS[1:],
    )
    custom_weights = calculate_hourly_allocation_weights(ledger, custom_buildings)

    assert custom_weights.loc[0, "Engineering Block"] > default_weights.loc[
        0, "Engineering Block"
    ]
    assert custom_weights.sum(axis=1).iloc[0] == pytest.approx(1.0)


def test_repeated_allocations_are_identical() -> None:
    """Allocating the same ledger twice produces the same building rows."""
    ledger = make_ledger()
    pd.testing.assert_frame_equal(
        allocate_building_energy(ledger),
        allocate_building_energy(ledger),
    )


def test_empty_ledger_returns_empty_schema() -> None:
    """An empty but well-formed ledger produces an empty allocation frame."""
    empty = make_ledger(rows=0)

    result = allocate_building_energy(empty)

    assert result.empty
    assert tuple(result.columns) == BUILDING_ALLOCATION_COLUMNS


def test_zero_consumption_has_zero_share_and_intensity() -> None:
    """Zero energy inputs avoid division errors and produce zero derived values."""
    ledger = make_ledger(rows=1)
    for column in (
        "solar_self",
        "grid_kwh",
        "diesel_kwh",
        "carbon_intensity",
        "consumption",
        "emissions_kg",
    ):
        ledger[column] = 0.0

    allocations = allocate_building_energy(ledger)

    assert allocations["total_energy_kwh"].eq(0).all()
    assert allocations["renewable_share"].eq(0).all()
    assert allocations["emissions_kg"].eq(0).all()
    assert allocations["energy_kwh_per_m2"].eq(0).all()


def test_missing_or_invalid_required_values_are_rejected() -> None:
    """Missing and negative campus readings fail explicitly rather than hiding."""
    missing = make_ledger(rows=1)
    missing.loc[0, "grid_kwh"] = float("nan")
    with pytest.raises(ValueError, match="grid_kwh"):
        allocate_building_energy(missing)

    negative = make_ledger(rows=1)
    negative.loc[0, "diesel_kwh"] = -1.0
    negative.loc[0, "consumption"] -= 1.0
    with pytest.raises(ValueError, match="cannot contain negative"):
        allocate_building_energy(negative)


def test_inconsistent_campus_totals_and_duplicate_timestamps_are_rejected() -> None:
    """Input totals must reconcile and timestamps must identify unique hours."""
    bad_energy = make_ledger(rows=1)
    bad_energy.loc[0, "consumption"] += 1.0
    with pytest.raises(ValueError, match="consumption does not reconcile"):
        allocate_building_energy(bad_energy)

    bad_emissions = make_ledger(rows=1)
    bad_emissions.loc[0, "emissions_kg"] += 1.0
    with pytest.raises(ValueError, match="emissions do not reconcile"):
        allocate_building_energy(bad_emissions)

    duplicate = make_ledger(rows=2)
    duplicate.loc[1, "timestamp"] = duplicate.loc[0, "timestamp"]
    with pytest.raises(ValueError, match="timestamps must be unique"):
        allocate_building_energy(duplicate)


def test_invalid_building_configuration_is_rejected() -> None:
    """Invalid area and hourly profile inputs cannot create bad weights."""
    ledger = make_ledger(rows=1)
    zero_area_buildings = (
        replace(DEFAULT_BUILDINGS[0], floor_area_m2=0),
        *DEFAULT_BUILDINGS[1:],
    )
    with pytest.raises(ValueError, match="positive finite"):
        calculate_hourly_allocation_weights(ledger, zero_area_buildings)

    short_profile_buildings = (
        replace(DEFAULT_BUILDINGS[0], hourly_profile=(1.0,) * 23),
        *DEFAULT_BUILDINGS[1:],
    )
    with pytest.raises(ValueError, match="24 finite"):
        allocate_building_energy(ledger, short_profile_buildings)
