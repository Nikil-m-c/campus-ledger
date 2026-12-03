"""Tests for deterministic, traceable sustainability recommendations."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from building_analytics import allocate_building_energy
from recommendations import (
    DEFAULT_RECOMMENDATION_CONFIG,
    generate_recommendations,
)


def make_ledger(*, rows: int = 72, positive_export: bool = False) -> pd.DataFrame:
    """Create pipeline-consistent hourly parent rows with traceable source IDs."""
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="h")
    values: list[dict[str, object]] = []
    for index, timestamp in enumerate(timestamps):
        hour = timestamp.hour
        nighttime = hour < 6 or hour >= 22
        grid = 30.0 if nighttime else 12.0
        diesel = 2.0 if hour == 22 else 0.0
        solar_generated = 10.0 if 9 <= hour < 17 else 0.0
        solar_self = min(solar_generated, grid + diesel)
        if positive_export and index == 12:
            solar_generated = 100.0
        solar_export = solar_generated - solar_self
        carbon_intensity = 0.8 if hour >= 18 or hour < 6 else 0.3
        quality = (
            "estimated"
            if index < 5
            else "interpolated"
            if index < 9
            else "measured"
        )
        values.append(
            {
                "timestamp": timestamp,
                "solar_generated": solar_generated,
                "solar_self": solar_self,
                "solar_export": solar_export,
                "grid_kwh": grid,
                "diesel_kwh": diesel,
                "carbon_intensity": carbon_intensity,
                "consumption": solar_self + grid + diesel,
                "emissions_kg": grid * carbon_intensity + diesel * 0.7,
                "source_id": f"grid.csv:row_{index + 1}",
                "quality": quality,
            }
        )
    return pd.DataFrame(values)


def test_rule_triggers_include_evidence_and_parent_traceability() -> None:
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)
    config = replace(
        DEFAULT_RECOMMENDATION_CONFIG,
        nighttime_daytime_ratio=0.1,
        minimum_nighttime_average_kwh=0.0,
        energy_intensity_ratio=1.01,
    )

    recommendations = generate_recommendations(
        ledger,
        allocations,
        config=config,
    )

    rule_ids = {item["rule_id"] for item in recommendations}
    assert {"A", "B", "C", "E", "F", "G"}.issubset(rule_ids)
    assert "D" not in rule_ids
    for item in recommendations:
        assert item["scope"]
        assert item["title"]
        assert item["detected_condition"]
        assert item["supporting_evidence"]
        assert item["suggested_action"]
        assert item["priority"]
        assert item["assumptions"]
        assert item["limitations"]
        assert set(item["parent_quality_flags"]) == {
            "measured",
            "interpolated",
            "estimated",
            "Unknown / missing",
        }
        if item["rule_id"] == "B":
            assert item["parent_records"]
            trace = item["parent_records"][0]
            assert trace["timestamp"]
            assert trace["source_id"].startswith("grid.csv:")
            assert trace["quality"] in {"estimated", "interpolated", "measured"}
            assert trace["evidence_role"] in {
                "High-carbon source period",
                "Paired lower-carbon destination period",
            }


def test_flexible_load_carbon_scenario_uses_hourly_pairs_and_is_capped() -> None:
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)
    recommendations = generate_recommendations(ledger, allocations)
    quantified = [
        item
        for item in recommendations
        if item["rule_id"] == "B"
        and item["potential_carbon_reduction_kg"] is not None
    ]

    assert quantified
    for item in quantified:
        evidence = item["supporting_evidence"]
        assert evidence["flexible_load_percent"] == 20.0
        assert evidence["shiftable_grid_kwh"] <= evidence["high_carbon_grid_kwh"]
        assert evidence["source_destination_pair_count"] > 0
        assert evidence["source_hour_count"] == evidence[
            "source_destination_pair_count"
        ]
        assert evidence["destination_hour_count"] > 0
        assert evidence["weighted_destination_carbon_intensity_kg_per_kwh"] == (
            evidence["alternative_carbon_intensity_kg_per_kwh"]
        )
        assert evidence["source_timestamps"]
        assert evidence["destination_timestamps"]
        assert evidence["source_ids"]
        assert evidence["destination_source_ids"]
        assert evidence["source_quality_flags"]
        assert evidence["destination_quality_flags"]
        assert "paired destination-hour" in evidence["calculation_formula"]
        assert item["potential_carbon_reduction_kg"] == pytest.approx(
            evidence["shiftable_grid_kwh"]
            * (
                evidence["weighted_original_carbon_intensity_kg_per_kwh"]
                - evidence["alternative_carbon_intensity_kg_per_kwh"]
            )
        )

    full_shift = generate_recommendations(
        ledger,
        allocations,
        flexible_load_percent=100,
    )
    for item in full_shift:
        if item["rule_id"] == "B":
            evidence = item["supporting_evidence"]
            assert evidence["shiftable_grid_kwh"] <= evidence["high_carbon_grid_kwh"]
            assert evidence["shiftable_grid_kwh"] == pytest.approx(
                evidence["high_carbon_grid_kwh"]
            )

    no_flexible_load = generate_recommendations(
        ledger,
        allocations,
        flexible_load_percent=0,
    )
    zero_shift_scenarios = [
        item for item in no_flexible_load if item["rule_id"] == "B"
    ]
    assert zero_shift_scenarios
    assert all(
        item["potential_carbon_reduction_kg"] is None
        and item["supporting_evidence"]["shiftable_grid_kwh"] == 0
        for item in zero_shift_scenarios
    )


def test_zero_export_does_not_create_surplus_solar_recommendation() -> None:
    ledger = make_ledger()

    recommendations = generate_recommendations(
        ledger,
        allocate_building_energy(ledger),
    )

    assert ledger["solar_export"].sum() == 0
    assert all(item["rule_id"] != "D" for item in recommendations)


def test_positive_original_ledger_export_triggers_campus_recommendation() -> None:
    ledger = make_ledger(positive_export=True)

    recommendation = next(
        item
        for item in generate_recommendations(
            ledger,
            allocate_building_energy(ledger),
        )
        if item["rule_id"] == "D"
    )

    assert recommendation["scope"] == "Campus-wide"
    assert recommendation["supporting_evidence"]["solar_export_kwh"] > 0
    assert recommendation["parent_records"][0]["source_id"].startswith("grid.csv:")


def test_missing_carbon_intensity_skips_only_quantified_grid_rule() -> None:
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)
    ledger["carbon_intensity"] = float("nan")

    recommendations = generate_recommendations(ledger, allocations)

    assert recommendations
    assert all(item["rule_id"] != "B" for item in recommendations)
    assert any(item["rule_id"] == "C" for item in recommendations)


def test_missing_solar_export_is_not_treated_as_surplus() -> None:
    ledger = make_ledger().drop(columns="solar_export")
    allocations = allocate_building_energy(ledger)

    recommendations = generate_recommendations(ledger, allocations)

    assert all(item["rule_id"] != "D" for item in recommendations)


def test_zero_consumption_and_empty_period_return_no_false_recommendations() -> None:
    ledger = make_ledger(rows=24)
    for column in (
        "solar_generated",
        "solar_self",
        "solar_export",
        "grid_kwh",
        "diesel_kwh",
        "consumption",
        "emissions_kg",
    ):
        ledger[column] = 0.0
    ledger["quality"] = "measured"
    allocations = allocate_building_energy(ledger)

    assert generate_recommendations(ledger, allocations) == []
    assert generate_recommendations(ledger.iloc[0:0]) == []


def test_nontrigger_conditions_do_not_create_night_solar_diesel_or_quality_rules() -> None:
    ledger = make_ledger()
    hours = ledger["timestamp"].dt.hour
    ledger["grid_kwh"] = hours.map(lambda hour: 1.0 if hour < 6 or hour >= 22 else 10.0)
    ledger["solar_generated"] = 0.0
    ledger["solar_self"] = 0.0
    ledger["solar_export"] = 0.0
    ledger["diesel_kwh"] = 0.0
    ledger["carbon_intensity"] = 0.5
    ledger["consumption"] = ledger["grid_kwh"]
    ledger["emissions_kg"] = ledger["grid_kwh"] * ledger["carbon_intensity"]
    ledger["quality"] = "measured"
    allocations = allocate_building_energy(ledger)
    config = replace(
        DEFAULT_RECOMMENDATION_CONFIG,
        nighttime_daytime_ratio=100.0,
    )

    recommendations = generate_recommendations(
        ledger,
        allocations,
        config=config,
    )
    rule_ids = {item["rule_id"] for item in recommendations}

    assert "A" not in rule_ids
    assert "C" not in rule_ids
    assert "D" not in rule_ids
    high_carbon = [item for item in recommendations if item["rule_id"] == "B"]
    assert high_carbon
    assert all(item["potential_carbon_reduction_kg"] is None for item in high_carbon)
    assert "E" not in rule_ids
    assert "G" not in rule_ids


def test_recommendations_are_deterministic_and_building_filter_is_respected() -> None:
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)

    first = generate_recommendations(ledger, allocations, building="Library")
    second = generate_recommendations(ledger, allocations, building="Library")

    assert first == second
    assert all(
        item["scope"] in {"Library", "Campus-wide"}
        for item in first
    )
    with pytest.raises(ValueError, match="Unknown building"):
        generate_recommendations(ledger, allocations, building="Not a building")


def test_invalid_inputs_and_flexible_percentages_are_rejected() -> None:
    ledger = make_ledger()
    allocations = allocate_building_energy(ledger)

    with pytest.raises(ValueError, match="between 0 and 100"):
        generate_recommendations(ledger, allocations, flexible_load_percent=101)
    with pytest.raises(TypeError, match="must be a number"):
        generate_recommendations(ledger, allocations, flexible_load_percent=True)
    with pytest.raises(ValueError, match="timestamps must be unique"):
        generate_recommendations(
            pd.concat([ledger, ledger.iloc[[0]]], ignore_index=True),
            allocations,
        )

    invalid_allocations = allocations.copy()
    invalid_allocations.loc[0, "grid_kwh"] = -1.0
    with pytest.raises(ValueError, match="cannot contain negative"):
        generate_recommendations(ledger, invalid_allocations)

    mismatched_allocations = allocations.copy()
    mismatched_allocations.loc[0, "source_id"] = "different-parent.csv:row_1"
    with pytest.raises(ValueError, match="does not match the parent ledger"):
        generate_recommendations(ledger, mismatched_allocations)
