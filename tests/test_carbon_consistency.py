"""Cross-module tests for the shared hourly carbon-shifting scenario."""

from __future__ import annotations

import pandas as pd
import pytest

from building_analytics import DEFAULT_BUILDINGS, allocate_building_energy
from recommendations import ALL_BUILDINGS, generate_recommendations
from simulator import ENTIRE_CAMPUS, simulate_carbon_reduction


BUILDING_NAMES = tuple(building.name for building in DEFAULT_BUILDINGS)


def make_ledger(
    *,
    rows: int = 72,
    constant_intensity: bool = False,
    zero_grid: bool = False,
) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="h")
    records: list[dict[str, object]] = []
    for index, timestamp in enumerate(timestamps):
        hour = timestamp.hour
        grid = 0.0 if zero_grid else 30.0 if hour >= 18 or hour < 6 else 12.0
        intensity = (
            0.5
            if constant_intensity
            else 0.8
            if hour >= 18 or hour < 6
            else 0.3
        )
        solar = 0.0 if zero_grid or hour < 9 or hour >= 17 else 5.0
        diesel = 0.0 if zero_grid or hour != 22 else 2.0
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


def rule_b_for_building(
    ledger: pd.DataFrame,
    allocations: pd.DataFrame,
    building: str,
    percent: float,
) -> dict[str, object] | None:
    recommendations = generate_recommendations(
        ledger,
        allocations,
        building=building,
        flexible_load_percent=percent,
    )
    return next(
        (item for item in recommendations if item["rule_id"] == "B"),
        None,
    )


@pytest.mark.parametrize("flexible_load_percent", [0, 10, 20, 50])
def test_all_buildings_match_for_full_and_partial_periods(
    flexible_load_percent: int,
) -> None:
    full_ledger = make_ledger()
    reporting_periods = (full_ledger, full_ledger.iloc[:48].copy())

    for ledger in reporting_periods:
        allocations = allocate_building_energy(ledger)
        for building in BUILDING_NAMES:
            advisor_rule = rule_b_for_building(
                ledger,
                allocations,
                building,
                flexible_load_percent,
            )
            simulator = simulate_carbon_reduction(
                ledger,
                allocations,
                building=building,
                flexible_load_percent=flexible_load_percent,
            )
            assert advisor_rule is not None
            evidence = advisor_rule["supporting_evidence"]
            advisor_reduction = float(
                advisor_rule["potential_carbon_reduction_kg"] or 0.0
            )

            assert simulator["shifted_grid_kwh"] == pytest.approx(
                evidence["shiftable_grid_kwh"]
            )
            assert simulator["potential_reduction_kg"] == pytest.approx(
                advisor_reduction
            )
            if flexible_load_percent == 0:
                assert not simulator["source_destination_pairs"]
            else:
                assert simulator["source_destination_pairs"]
            assert len(simulator["source_destination_pairs"]) == evidence[
                "source_destination_pair_count"
            ]
            assert evidence["weighted_original_carbon_intensity_kg_per_kwh"] == (
                simulator["weighted_source_carbon_intensity_kg_per_kwh"]
            )
            assert evidence["weighted_destination_carbon_intensity_kg_per_kwh"] == (
                simulator["weighted_destination_carbon_intensity_kg_per_kwh"]
            )
            assert simulator["energy_conserved"] is True
            assert simulator["scenario_energy_kwh"] == pytest.approx(
                simulator["baseline_energy_kwh"]
            )
            assert simulator["shifted_grid_kwh"] <= simulator["eligible_grid_kwh"]
            assert simulator["source_ids"]
            assert simulator["quality_flags"]["source"]
            if flexible_load_percent:
                assert simulator["destination_ids"]
                assert simulator["quality_flags"]["destination"]
            for pair in simulator["source_destination_pairs"]:
                assert pair["shifted_grid_kwh"] <= (
                    next(
                        row["grid_kwh"]
                        for row in allocations.loc[
                            allocations["building"].eq(building)
                        ].to_dict("records")
                        if row["timestamp"] == pair["source_timestamp"]
                    )
                )
                assert pair["source_id"] in set(ledger["source_id"])
                assert pair["destination_source_id"] in set(ledger["source_id"])
                assert pair["source_quality"] in set(ledger["quality"])
                assert pair["destination_quality"] in set(ledger["quality"])

            if flexible_load_percent == 0:
                assert simulator["potential_reduction_kg"] == 0
                assert advisor_rule["potential_carbon_reduction_kg"] is None
            else:
                pairs = simulator["source_destination_pairs"]
                paired_source_times = {
                    pd.Timestamp(pair["source_timestamp"]).strftime("%Y-%m-%d %H:%M")
                    for pair in pairs
                }
                paired_destination_times = {
                    pd.Timestamp(pair["destination_timestamp"]).strftime(
                        "%Y-%m-%d %H:%M"
                    )
                    for pair in pairs
                }
                assert set(evidence["source_timestamps"]).issubset(
                    paired_source_times
                )
                assert set(evidence["destination_timestamps"]).issubset(
                    paired_destination_times
                )
                assert set(evidence["source_ids"]).issubset(
                    {pair["source_id"] for pair in pairs}
                )
                assert set(evidence["destination_source_ids"]).issubset(
                    {pair["destination_source_id"] for pair in pairs}
                )
                assert evidence["source_quality_flags"] == simulator[
                    "quality_flags"
                ]["source"]
                assert evidence["destination_quality_flags"] == simulator[
                    "quality_flags"
                ]["destination"]


def test_campus_scenario_matches_sum_of_disjoint_building_scenarios() -> None:
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)
    campus = simulate_carbon_reduction(
        ledger,
        allocations,
        building=ENTIRE_CAMPUS,
        flexible_load_percent=20,
    )
    advisor_recommendations = generate_recommendations(
        ledger,
        allocations,
        building=ALL_BUILDINGS,
        flexible_load_percent=20,
    )
    rule_b = [item for item in advisor_recommendations if item["rule_id"] == "B"]
    building_simulations = [
        simulate_carbon_reduction(
            ledger,
            allocations,
            building=building,
            flexible_load_percent=20,
        )
        for building in BUILDING_NAMES
    ]

    assert len(rule_b) == len(BUILDING_NAMES)
    assert sum(item["supporting_evidence"]["shiftable_grid_kwh"] for item in rule_b) == (
        pytest.approx(campus["shifted_grid_kwh"])
    )
    assert sum(
        float(item["potential_carbon_reduction_kg"] or 0.0) for item in rule_b
    ) == pytest.approx(campus["potential_reduction_kg"])
    assert sum(item["potential_reduction_kg"] for item in building_simulations) == (
        pytest.approx(campus["potential_reduction_kg"])
    )


def test_shared_pairing_is_deterministic_across_both_callers() -> None:
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)
    first_simulation = simulate_carbon_reduction(
        ledger,
        allocations,
        building="Hostel",
        flexible_load_percent=20,
    )
    second_simulation = simulate_carbon_reduction(
        ledger,
        allocations,
        building="Hostel",
        flexible_load_percent=20,
    )
    first_advisor = rule_b_for_building(ledger, allocations, "Hostel", 20)
    second_advisor = rule_b_for_building(ledger, allocations, "Hostel", 20)

    assert first_simulation == second_simulation
    assert first_advisor == second_advisor
    assert first_advisor["potential_carbon_reduction_kg"] == pytest.approx(
        first_simulation["potential_reduction_kg"]
    )


def test_missing_intensity_is_not_imputed_by_either_module() -> None:
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)
    incomplete = ledger.copy()
    incomplete.loc[0, "carbon_intensity"] = float("nan")

    simulator = simulate_carbon_reduction(
        incomplete,
        allocations,
        building="Hostel",
        flexible_load_percent=20,
    )
    advisor = generate_recommendations(
        incomplete,
        allocations,
        building="Hostel",
        flexible_load_percent=20,
    )

    assert simulator["status"] == "ready"
    assert any("no intensity is imputed" in item for item in simulator["limitations"])
    advisor_rule = next(item for item in advisor if item["rule_id"] == "B")
    assert advisor_rule["supporting_evidence"]["source_destination_pair_count"] == len(
        simulator["source_destination_pairs"]
    )
    assert any("no intensity is imputed" in item for item in advisor_rule["limitations"])
    assert "grid.csv:row_1" not in advisor_rule["supporting_evidence"]["source_ids"]


def test_missing_all_intensity_and_unavailable_destinations_are_safe() -> None:
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)
    missing = ledger.copy()
    missing["carbon_intensity"] = float("nan")
    missing_allocations = allocations
    missing_result = simulate_carbon_reduction(
        missing,
        missing_allocations,
        building="Library",
        flexible_load_percent=20,
    )
    missing_recommendations = rule_b_for_building(
        missing,
        missing_allocations,
        "Library",
        20,
    )

    flat = make_ledger(constant_intensity=True)
    flat_allocations = allocate_building_energy(flat)
    flat_result = simulate_carbon_reduction(
        flat,
        flat_allocations,
        building="Library",
        flexible_load_percent=20,
    )
    flat_rule = rule_b_for_building(flat, flat_allocations, "Library", 20)

    assert missing_result["status"] == "unavailable_carbon_intensity"
    assert missing_result["potential_reduction_kg"] == 0
    assert missing_recommendations is None
    assert flat_result["status"] == "no_lower_carbon_alternatives"
    assert flat_result["shifted_grid_kwh"] == 0
    assert flat_rule is not None
    assert flat_rule["potential_carbon_reduction_kg"] is None
    assert flat_rule["supporting_evidence"]["shiftable_grid_kwh"] == 0


def test_zero_grid_consumption_has_no_source_hours_or_false_reduction() -> None:
    ledger = make_ledger(zero_grid=True)
    allocations = allocate_building_energy(ledger)
    result = simulate_carbon_reduction(
        ledger,
        allocations,
        building="Canteen",
        flexible_load_percent=20,
    )
    recommendations = generate_recommendations(
        ledger,
        allocations,
        building="Canteen",
        flexible_load_percent=20,
    )

    assert result["status"] == "no_eligible_source_hours"
    assert result["shifted_grid_kwh"] == 0
    assert result["potential_reduction_kg"] == 0
    assert all(item["rule_id"] != "B" for item in recommendations)
