"""Calculation and traceability tests for hypothetical carbon shifting."""

from __future__ import annotations

import pandas as pd
import pytest

from building_analytics import allocate_building_energy
from simulator import ENTIRE_CAMPUS, simulate_carbon_reduction


def make_ledger(
    *,
    rows: int = 72,
    constant_intensity: bool = False,
    zero_emissions: bool = False,
) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="h")
    records: list[dict[str, object]] = []
    for index, timestamp in enumerate(timestamps):
        hour = timestamp.hour
        grid = 30.0 if hour >= 18 or hour < 6 else 12.0
        intensity = (
            0.0
            if zero_emissions
            else 0.5
            if constant_intensity
            else 0.8
            if hour >= 18 or hour < 6
            else 0.3
        )
        solar = 0.0 if hour < 9 or hour >= 17 else 5.0
        diesel = 0.0 if zero_emissions else 2.0 if hour == 22 else 0.0
        records.append(
            {
                "timestamp": timestamp,
                "solar_generated": solar,
                "solar_self": solar,
                "solar_export": 0.0,
                "grid_kwh": grid,
                "diesel_kwh": diesel,
                "carbon_intensity": intensity,
                "consumption": solar + grid + diesel,
                "emissions_kg": grid * intensity + diesel * 0.7,
                "source_id": f"grid.csv:row_{index + 1}",
                "quality": (
                    "estimated"
                    if index < 3
                    else "interpolated"
                    if index < 6
                    else "measured"
                ),
            }
        )
    return pd.DataFrame(records)


def run_scenario(
    ledger: pd.DataFrame,
    *,
    building: str = ENTIRE_CAMPUS,
    percent: float = 20.0,
) -> dict[str, object]:
    allocations = allocate_building_energy(ledger)
    return simulate_carbon_reduction(
        ledger,
        allocations,
        building=building,
        flexible_load_percent=percent,
    )


def test_scenario_calculates_hourly_reductions_and_traceability() -> None:
    ledger = make_ledger()
    result = run_scenario(ledger)

    assert result["status"] == "ready"
    pairs = result["source_destination_pairs"]
    expected_reduction = sum(
        pair["shifted_grid_kwh"]
        * (
            pair["source_carbon_intensity_kg_per_kwh"]
            - pair["destination_carbon_intensity_kg_per_kwh"]
        )
        for pair in pairs
    )
    assert result["potential_reduction_kg"] == pytest.approx(expected_reduction)
    assert result["scenario_emissions_kg"] == pytest.approx(
        result["baseline_emissions_kg"] - expected_reduction
    )
    assert result["reduction_percentage"] == pytest.approx(
        expected_reduction / result["baseline_emissions_kg"] * 100
    )
    assert result["source_ids"]
    assert result["destination_ids"]
    assert result["quality_flags"]["source"]
    assert result["quality_flags"]["destination"]
    assert all(
        pair["source_carbon_intensity_kg_per_kwh"]
        > pair["destination_carbon_intensity_kg_per_kwh"]
        for pair in pairs
    )


def test_zero_flexible_load_keeps_baseline_and_emissions_unchanged() -> None:
    result = run_scenario(make_ledger(), percent=0)

    assert result["status"] == "zero_flexible_load"
    assert result["shifted_grid_kwh"] == 0
    assert result["potential_reduction_kg"] == 0
    assert result["scenario_emissions_kg"] == result["baseline_emissions_kg"]
    assert result["scenario_energy_kwh"] == result["baseline_energy_kwh"]
    assert result["source_ids"]


def test_shifted_energy_is_bounded_and_total_energy_is_conserved() -> None:
    result = run_scenario(make_ledger(), percent=50)

    assert result["shifted_grid_kwh"] <= result["eligible_grid_kwh"]
    assert result["shifted_grid_kwh"] == pytest.approx(
        result["eligible_grid_kwh"] * 0.5
    )
    assert result["scenario_energy_kwh"] == pytest.approx(
        result["baseline_energy_kwh"]
    )
    assert result["energy_conserved"] is True
    assert sum(
        pair["shifted_grid_kwh"] for pair in result["source_destination_pairs"]
    ) == pytest.approx(result["shifted_grid_kwh"])
    assert sum(
        hour["received_grid_kwh"] for hour in result["destination_hours"]
    ) == pytest.approx(result["shifted_grid_kwh"])


def test_building_scope_uses_simulated_allocation_and_is_deterministic() -> None:
    ledger = make_ledger()
    first = run_scenario(ledger, building="Library", percent=30)
    second = run_scenario(ledger, building="Library", percent=30)

    assert first == second
    assert first["scope"] == "Library"
    assert first["status"] == "ready"
    assert "simulated allocations" in " ".join(first["assumptions"])


def test_missing_intensity_is_not_imputed_and_empty_period_is_safe() -> None:
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)
    missing_intensity = ledger.copy()
    missing_intensity["carbon_intensity"] = float("nan")
    result = simulate_carbon_reduction(
        missing_intensity,
        allocations,
        building=ENTIRE_CAMPUS,
    )
    empty = simulate_carbon_reduction(ledger.iloc[0:0])

    assert result["status"] == "unavailable_carbon_intensity"
    assert result["scenario_emissions_kg"] == result["baseline_emissions_kg"]
    assert result["potential_reduction_kg"] == 0
    assert any("no intensity is imputed" in item for item in result["limitations"])
    assert empty["status"] == "empty_period"
    assert empty["baseline_emissions_kg"] == 0
    assert empty["scenario_energy_kwh"] == 0


def test_missing_columns_and_invalid_controls_are_reported() -> None:
    ledger = make_ledger()
    missing_column = simulate_carbon_reduction(
        ledger.drop(columns=["carbon_intensity"])
    )

    assert missing_column["status"] == "unavailable"
    assert "carbon_intensity" in missing_column["reason"]
    with pytest.raises(ValueError, match="between 0 and 50"):
        run_scenario(ledger, percent=60)
    with pytest.raises(ValueError, match="negative"):
        invalid_ledger = ledger.copy()
        invalid_ledger.loc[0, "grid_kwh"] = -1
        run_scenario(invalid_ledger)


def test_no_lower_carbon_alternative_and_zero_baseline_are_safe() -> None:
    flat = run_scenario(make_ledger(constant_intensity=True))
    zero = run_scenario(make_ledger(zero_emissions=True))

    assert flat["status"] == "no_lower_carbon_alternatives"
    assert flat["potential_reduction_kg"] == 0
    assert zero["baseline_emissions_kg"] == 0
    assert zero["scenario_emissions_kg"] == 0
    assert zero["potential_reduction_kg"] == 0
    assert zero["reduction_percentage"] == 0
