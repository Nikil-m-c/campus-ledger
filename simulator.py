"""Hypothetical carbon reduction scenarios from observed hourly energy records."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from building_analytics import DEFAULT_BUILDINGS, allocate_building_energy
from carbon_scenarios import calculate_hourly_carbon_scenario


ENTIRE_CAMPUS = "Entire Campus"
DEFAULT_FLEXIBLE_LOAD_PERCENT = 20.0
MAX_FLEXIBLE_LOAD_PERCENT = 50.0
_ALLOCATION_COLUMNS = {
    "timestamp",
    "building",
    "grid_kwh",
    "total_energy_kwh",
    "emissions_kg",
}


def _result_template(
    *,
    building: str,
    flexible_load_percent: float,
    status: str,
    reason: str | None = None,
) -> dict[str, Any]:
    return {
        "scope": building,
        "status": status,
        "reason": reason,
        "flexible_load_percent": flexible_load_percent,
        "flexible_load_fraction": flexible_load_percent / 100.0,
        "baseline_emissions_kg": None,
        "scenario_emissions_kg": None,
        "potential_reduction_kg": 0.0,
        "reduction_percentage": 0.0,
        "baseline_energy_kwh": None,
        "scenario_energy_kwh": None,
        "energy_conserved": None,
        "eligible_grid_kwh": 0.0,
        "shifted_grid_kwh": 0.0,
        "high_carbon_threshold_kg_per_kwh": None,
        "lower_carbon_threshold_kg_per_kwh": None,
        "weighted_source_carbon_intensity_kg_per_kwh": None,
        "weighted_destination_carbon_intensity_kg_per_kwh": None,
        "avoided_intensity_difference_kg_per_kwh": None,
        "source_hours": [],
        "destination_hours": [],
        "source_destination_pairs": [],
        "source_ids": [],
        "destination_ids": [],
        "quality_flags": {"source": {}, "destination": {}},
        "assumptions": [
            "The selected flexible-load percentage is an illustrative scenario, "
            "not a measured flexible share.",
            "Building-level energy and emissions are simulated allocations, not "
            "independently metered building readings.",
        ],
        "limitations": [
            "This is a hypothetical scenario, not a measured or guaranteed reduction.",
            "Operational feasibility, destination-hour spare capacity, and load "
            "constraints are not validated.",
            "Hourly carbon intensity may not represent marginal grid emissions.",
            "The scenario does not assume added solar, battery storage, or avoided "
            "diesel generation.",
            "Campus-wide and building scenarios are alternatives and must not be "
            "added together as guaranteed savings.",
        ],
    }


def _numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    converted = pd.to_numeric(frame[column], errors="coerce")
    invalid_text = frame[column].notna() & converted.isna()
    if invalid_text.any():
        raise ValueError(f"{column} contains non-numeric values.")
    nonfinite = converted.notna() & ~converted.map(math.isfinite)
    if nonfinite.any():
        raise ValueError(f"{column} contains non-finite values.")
    if converted.lt(0).any():
        raise ValueError(f"{column} contains negative values.")
    return converted.astype(float)


def _complete_total(values: pd.Series) -> float | None:
    if values.empty or values.isna().any():
        return None
    return float(values.sum())


def simulate_carbon_reduction(
    ledger: pd.DataFrame,
    building_allocations: pd.DataFrame | None = None,
    *,
    building: str = ENTIRE_CAMPUS,
    flexible_load_percent: float = DEFAULT_FLEXIBLE_LOAD_PERCENT,
) -> dict[str, Any]:
    """Simulate shifting eligible grid load from high- to lower-carbon hours.

    The result is a hypothetical scenario. For a building, the energy profile is
    based on the deterministic simulated allocations supplied by
    ``allocate_building_energy``.
    """
    if not isinstance(ledger, pd.DataFrame):
        raise TypeError("ledger must be a pandas DataFrame.")
    if not isinstance(building, str) or not building.strip():
        raise ValueError("building must be a non-empty selection.")
    if isinstance(flexible_load_percent, bool) or not isinstance(
        flexible_load_percent, (int, float)
    ):
        raise TypeError("flexible_load_percent must be a number from 0 to 50.")
    flexible_load_percent = float(flexible_load_percent)
    if not math.isfinite(flexible_load_percent) or not (
        0 <= flexible_load_percent <= MAX_FLEXIBLE_LOAD_PERCENT
    ):
        raise ValueError("flexible_load_percent must be finite and between 0 and 50.")

    result = _result_template(
        building=building,
        flexible_load_percent=flexible_load_percent,
        status="unavailable",
    )
    if ledger.empty:
        result.update(
            status="empty_period",
            reason="No campus records are available in the selected reporting period.",
            baseline_emissions_kg=0.0,
            scenario_emissions_kg=0.0,
            baseline_energy_kwh=0.0,
            scenario_energy_kwh=0.0,
            energy_conserved=True,
        )
        return result

    required_ledger = {
        "timestamp",
        "source_id",
        "quality",
        "grid_kwh",
        "carbon_intensity",
        "emissions_kg",
        "consumption",
    }
    missing_columns = sorted(required_ledger.difference(ledger.columns))
    if missing_columns:
        result["reason"] = f"Ledger is missing required columns: {missing_columns}."
        return result

    parent = ledger.copy()
    parent["timestamp"] = pd.to_datetime(parent["timestamp"], errors="coerce")
    if parent["timestamp"].isna().any():
        raise ValueError("Ledger timestamps must be valid and non-missing.")
    if parent["timestamp"].duplicated().any():
        raise ValueError("Ledger timestamps must be unique.")

    parent["grid_kwh"] = _numeric_series(parent, "grid_kwh")
    parent["emissions_kg"] = _numeric_series(parent, "emissions_kg")
    parent["consumption"] = _numeric_series(parent, "consumption")
    parent["carbon_intensity"] = _numeric_series(parent, "carbon_intensity")
    campus_emissions = _complete_total(parent["emissions_kg"])
    campus_energy = _complete_total(parent["consumption"])
    if building == ENTIRE_CAMPUS:
        result["baseline_emissions_kg"] = campus_emissions
        result["baseline_energy_kwh"] = campus_energy
    if campus_emissions is None:
        result["reason"] = (
            "Baseline campus emissions are incomplete, so a scenario total cannot "
            "be calculated safely."
        )
        return result

    if building_allocations is None:
        if parent["carbon_intensity"].isna().any():
            result.update(
                status="unavailable_carbon_intensity",
                reason=(
                    "Building allocations cannot be created because parent carbon "
                    "intensity is missing; no values were imputed."
                ),
                scenario_emissions_kg=result["baseline_emissions_kg"],
                scenario_energy_kwh=result["baseline_energy_kwh"],
                energy_conserved=(
                    result["baseline_energy_kwh"] is not None
                ),
            )
            result["limitations"].append(
                "Missing parent carbon-intensity values are not imputed; no "
                "building allocations are generated for this incomplete period."
            )
            return result
        building_allocations = allocate_building_energy(parent)
    if not isinstance(building_allocations, pd.DataFrame):
        raise TypeError("building_allocations must be a pandas DataFrame.")
    missing_allocations = sorted(
        _ALLOCATION_COLUMNS.difference(building_allocations.columns)
    )
    if missing_allocations:
        result["reason"] = (
            f"Building allocations are missing required columns: {missing_allocations}."
        )
        return result

    allocations = building_allocations.copy()
    allocations["timestamp"] = pd.to_datetime(
        allocations["timestamp"], errors="coerce"
    )
    if allocations["timestamp"].isna().any():
        raise ValueError("Allocation timestamps must be valid and non-missing.")
    if allocations.duplicated(["timestamp", "building"]).any():
        raise ValueError("Allocation timestamps must be unique per building.")
    allocations["grid_kwh"] = _numeric_series(allocations, "grid_kwh")
    allocations["total_energy_kwh"] = _numeric_series(
        allocations, "total_energy_kwh"
    )
    allocations["emissions_kg"] = _numeric_series(allocations, "emissions_kg")

    building_names = set(allocations["building"].dropna().astype(str))
    if building != ENTIRE_CAMPUS and building not in building_names:
        known_buildings = sorted(
            {item.name for item in DEFAULT_BUILDINGS}.union(building_names)
        )
        raise ValueError(
            f"Unknown building selection {building!r}; expected {known_buildings}."
        )

    if building == ENTIRE_CAMPUS:
        baseline_emissions = campus_emissions
        baseline_energy = campus_energy
    else:
        selected_allocations = allocations.loc[
            allocations["building"].eq(building)
        ]
        baseline_emissions = _complete_total(selected_allocations["emissions_kg"])
        baseline_energy = _complete_total(selected_allocations["total_energy_kwh"])

    result["baseline_emissions_kg"] = baseline_emissions
    result["baseline_energy_kwh"] = baseline_energy
    result["scenario_emissions_kg"] = baseline_emissions
    result["scenario_energy_kwh"] = baseline_energy
    result["energy_conserved"] = baseline_energy is not None
    if baseline_emissions is None:
        result["reason"] = (
            "Baseline building emissions are incomplete, so a scenario total cannot "
            "be calculated safely."
        )
        return result
    scenario = calculate_hourly_carbon_scenario(
        parent,
        allocations,
        building=None if building == ENTIRE_CAMPUS else building,
        flexible_load_percent=flexible_load_percent,
    )
    reduction = float(scenario["potential_reduction_kg"])
    baseline = float(baseline_emissions)
    if reduction > baseline + 1e-8:
        raise ArithmeticError(
            "Calculated potential reduction exceeds baseline emissions."
        )
    scenario_emissions = max(0.0, baseline - reduction)
    result["source_hours"] = scenario["source_hours"]
    result["destination_hours"] = scenario["destination_hours"]
    result["source_destination_pairs"] = scenario["source_destination_pairs"]
    result["source_ids"] = scenario["source_ids"]
    result["destination_ids"] = scenario["destination_source_ids"]
    result["quality_flags"] = scenario["quality_flags"]
    result["assumptions"] = scenario["assumptions"]
    result["limitations"] = list(
        dict.fromkeys(
            result["limitations"]
            + scenario["limitations"]
            + scenario["data_quality_limitations"]
        )
    )
    result.update(
        status=scenario["status"],
        reason=scenario["reason"],
        scenario_emissions_kg=scenario_emissions,
        potential_reduction_kg=float(reduction),
        reduction_percentage=(reduction / baseline * 100.0 if baseline > 0 else 0.0),
        shifted_grid_kwh=float(scenario["shifted_grid_kwh"]),
        eligible_grid_kwh=float(scenario["eligible_grid_kwh"]),
        high_carbon_threshold_kg_per_kwh=(
            scenario["high_carbon_threshold_kg_per_kwh"]
        ),
        lower_carbon_threshold_kg_per_kwh=(
            scenario["lower_carbon_threshold_kg_per_kwh"]
        ),
        weighted_source_carbon_intensity_kg_per_kwh=(
            scenario["weighted_source_carbon_intensity_kg_per_kwh"]
        ),
        weighted_destination_carbon_intensity_kg_per_kwh=(
            scenario["weighted_destination_carbon_intensity_kg_per_kwh"]
        ),
        avoided_intensity_difference_kg_per_kwh=(
            scenario["avoided_intensity_difference_kg_per_kwh"]
        ),
        energy_conserved=(
            baseline_energy is not None and scenario["energy_conserved"]
        ),
    )
    return result
