"""Deterministic simulated allocations of campus energy to demonstration buildings.

Building-level values are synthetic allocations, not independently measured or
signed building-meter readings. Solar exports are not included in consumption.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd


DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH = 0.7
RECONCILIATION_TOLERANCE = 1e-5
SIMULATED_ALLOCATION_LABEL = (
    "Simulated allocation; not independently measured or signed building meter data"
)


@dataclass(frozen=True)
class BuildingConfig:
    """Synthetic building configuration; profile values are relative kWh/m²."""

    name: str
    floor_area_m2: float
    hourly_profile: tuple[float, ...]


DEFAULT_BUILDINGS: tuple[BuildingConfig, ...] = (
    BuildingConfig(
        "Engineering Block",
        6800.0,
        (0.12,) * 6 + (0.4,) * 2 + (0.8,) * 2 + (1.15,) * 8 + (0.6,) * 4 + (0.2,) * 2,
    ),
    BuildingConfig(
        "Library",
        4200.0,
        (0.08,) * 6 + (0.25,) * 2 + (0.75,) * 3 + (0.95,) * 6 + (0.8,) * 4 + (0.55,) * 2 + (0.2,),
    ),
    BuildingConfig(
        "Computer Labs",
        2600.0,
        (0.06,) * 6 + (0.35,) * 2 + (1.1,) * 4 + (1.3,) * 4 + (1.0,) * 5 + (0.3,) * 3,
    ),
    BuildingConfig(
        "Hostel",
        10500.0,
        (0.85,) * 6 + (1.2,) * 3 + (0.55,) * 7 + (1.3,) * 6 + (0.95,) * 2,
    ),
    BuildingConfig(
        "Administration Block",
        3200.0,
        (0.05,) * 6 + (0.4,) * 2 + (1.0,) * 9 + (0.55,) + (0.15,) * 2 + (0.08,) * 4,
    ),
    BuildingConfig(
        "Canteen",
        1800.0,
        (0.05,) * 5 + (0.7,) * 3 + (1.25,) * 5 + (0.55,) * 3 + (0.35,) * 3 + (0.95,) * 3 + (0.12,) * 2,
    ),
)


REQUIRED_LEDGER_COLUMNS = (
    "timestamp",
    "solar_self",
    "grid_kwh",
    "diesel_kwh",
    "carbon_intensity",
    "consumption",
    "emissions_kg",
    "source_id",
    "quality",
)

BUILDING_ALLOCATION_COLUMNS = (
    "timestamp",
    "building",
    "floor_area_m2",
    "allocation_weight",
    "solar_self_kwh",
    "grid_kwh",
    "diesel_kwh",
    "total_energy_kwh",
    "renewable_share",
    "carbon_intensity",
    "emissions_kg",
    "energy_kwh_per_m2",
    "source_id",
    "quality",
    "allocation_type",
)

BUILDING_SUMMARY_COLUMNS = (
    "building",
    "floor_area_m2",
    "solar_self_kwh",
    "grid_kwh",
    "diesel_kwh",
    "total_energy_kwh",
    "renewable_share",
    "emissions_kg",
    "energy_kwh_per_m2",
    "allocation_type",
)


def _validate_buildings(
    buildings: Sequence[BuildingConfig],
) -> tuple[tuple[BuildingConfig, float, tuple[float, ...]], ...]:
    """Validate configurable building profiles and return normalized scalars."""
    if isinstance(buildings, (str, bytes)) or not buildings:
        raise ValueError("At least one building configuration is required.")

    validated: list[tuple[BuildingConfig, float, tuple[float, ...]]] = []
    seen_names: set[str] = set()
    for building in buildings:
        if not isinstance(building, BuildingConfig):
            raise TypeError("Every building must be a BuildingConfig.")
        if not isinstance(building.name, str) or not building.name.strip():
            raise ValueError("Building names must be non-empty strings.")
        normalized_name = building.name.strip().casefold()
        if normalized_name in seen_names:
            raise ValueError(f"Building names must be unique: {building.name!r}.")
        seen_names.add(normalized_name)

        try:
            area = float(building.floor_area_m2)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Floor area for {building.name!r} must be a positive finite number."
            ) from error
        if not math.isfinite(area) or area <= 0:
            raise ValueError(
                f"Floor area for {building.name!r} must be a positive finite number."
            )

        try:
            profile = tuple(float(value) for value in building.hourly_profile)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Hourly profile for {building.name!r} must contain 24 finite values."
            ) from error
        if (
            len(profile) != 24
            or any(not math.isfinite(value) or value < 0 for value in profile)
            or sum(profile) <= 0
        ):
            raise ValueError(
                f"Hourly profile for {building.name!r} must contain 24 finite, "
                "non-negative values with a positive total."
            )
        validated.append((building, area, profile))
    return tuple(validated)


def _validate_ledger(
    ledger: pd.DataFrame,
    tolerance: float,
) -> tuple[pd.Series, dict[str, pd.Series]]:
    """Validate required ledger readings and their campus-level formulas."""
    if not isinstance(ledger, pd.DataFrame):
        raise TypeError("Ledger input must be a pandas DataFrame.")
    try:
        tolerance = float(tolerance)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Reconciliation tolerance must be a finite non-negative number."
        ) from error
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Reconciliation tolerance must be a finite non-negative number.")

    missing_columns = sorted(set(REQUIRED_LEDGER_COLUMNS).difference(ledger.columns))
    if missing_columns:
        raise ValueError(f"Ledger is missing required columns: {missing_columns}")

    try:
        timestamps = pd.to_datetime(ledger["timestamp"], errors="coerce")
    except (TypeError, ValueError) as error:
        raise ValueError("Ledger timestamps must be valid and consistently formatted.") from error
    if timestamps.isna().any():
        raise ValueError("Ledger timestamps cannot be missing or invalid.")
    if timestamps.duplicated().any():
        raise ValueError("Ledger timestamps must be unique for hourly allocation.")

    numeric_columns = (
        "solar_self",
        "grid_kwh",
        "diesel_kwh",
        "carbon_intensity",
        "consumption",
        "emissions_kg",
    )
    numeric: dict[str, pd.Series] = {}
    for column in numeric_columns:
        values = pd.to_numeric(ledger[column], errors="coerce")
        finite_mask = np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))
        invalid_mask = values.isna().to_numpy() | ~finite_mask
        if invalid_mask.any():
            bad_rows = ledger.index[invalid_mask].tolist()
            raise ValueError(
                f"Ledger column {column!r} has missing or invalid values at rows "
                f"{bad_rows[:5]}."
            )
        if values.lt(0).any():
            raise ValueError(f"Ledger column {column!r} cannot contain negative values.")
        numeric[column] = values.astype(float)

    expected_consumption = (
        numeric["solar_self"] + numeric["grid_kwh"] + numeric["diesel_kwh"]
    )
    invalid_consumption = (
        expected_consumption - numeric["consumption"]
    ).abs().gt(tolerance)
    if invalid_consumption.any():
        raise ValueError(
            "Ledger consumption does not reconcile to solar_self + grid_kwh + "
            f"diesel_kwh at rows {ledger.index[invalid_consumption].tolist()[:5]}."
        )

    expected_emissions = (
        numeric["grid_kwh"] * numeric["carbon_intensity"]
        + numeric["diesel_kwh"] * DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH
    )
    invalid_emissions = (
        expected_emissions - numeric["emissions_kg"]
    ).abs().gt(tolerance)
    if invalid_emissions.any():
        raise ValueError(
            "Ledger emissions do not reconcile to grid and diesel emissions at "
            f"rows {ledger.index[invalid_emissions].tolist()[:5]}."
        )
    return timestamps, numeric


def calculate_hourly_allocation_weights(
    ledger: pd.DataFrame,
    buildings: Sequence[BuildingConfig] = DEFAULT_BUILDINGS,
    *,
    tolerance: float = RECONCILIATION_TOLERANCE,
) -> pd.DataFrame:
    """Calculate deterministic per-hour building weights that sum to one.

    Each building's score is its configured floor area multiplied by its
    configured relative hourly consumption profile.
    """
    configured_buildings = _validate_buildings(buildings)
    timestamps, _ = _validate_ledger(ledger, tolerance)
    names = [building.name for building, _, _ in configured_buildings]
    if ledger.empty:
        return pd.DataFrame(index=ledger.index, columns=names, dtype=float)

    hours = timestamps.dt.hour.to_numpy()
    scores = np.column_stack(
        [
            area * np.asarray(profile, dtype=float)[hours]
            for _, area, profile in configured_buildings
        ]
    )
    row_totals = scores.sum(axis=1)
    if not np.isfinite(scores).all() or (row_totals <= 0).any():
        raise ValueError(
            "Configured building profiles must produce a positive finite weight "
            "for every ledger hour."
        )
    weights = scores / row_totals[:, np.newaxis]
    return pd.DataFrame(weights, index=ledger.index, columns=names)


def allocate_building_energy(
    ledger: pd.DataFrame,
    buildings: Sequence[BuildingConfig] = DEFAULT_BUILDINGS,
    *,
    tolerance: float = RECONCILIATION_TOLERANCE,
) -> pd.DataFrame:
    """Allocate campus energy to buildings and verify hourly reconciliation.

    The result is a deterministic synthetic allocation. It preserves each
    parent row's timestamp, source_id, and quality; it does not represent
    separately metered or signed building readings.
    """
    configured_buildings = _validate_buildings(buildings)
    timestamps, numeric = _validate_ledger(ledger, tolerance)
    weights = calculate_hourly_allocation_weights(
        ledger, buildings, tolerance=tolerance
    )

    if ledger.empty:
        return pd.DataFrame(columns=BUILDING_ALLOCATION_COLUMNS)

    allocations: list[pd.DataFrame] = []
    for building, area, _ in configured_buildings:
        weight = weights[building.name].to_numpy(dtype=float)
        solar = numeric["solar_self"].to_numpy() * weight
        grid = numeric["grid_kwh"].to_numpy() * weight
        diesel = numeric["diesel_kwh"].to_numpy() * weight
        total_energy = solar + grid + diesel
        renewable_share = np.divide(
            solar,
            total_energy,
            out=np.zeros_like(total_energy),
            where=total_energy > 0,
        )
        emissions = (
            grid * numeric["carbon_intensity"].to_numpy()
            + diesel * DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH
        )

        allocations.append(
            pd.DataFrame(
                {
                    "timestamp": timestamps.to_numpy(),
                    "building": building.name,
                    "floor_area_m2": area,
                    "allocation_weight": weight,
                    "solar_self_kwh": solar,
                    "grid_kwh": grid,
                    "diesel_kwh": diesel,
                    "total_energy_kwh": total_energy,
                    "renewable_share": renewable_share,
                    "carbon_intensity": numeric["carbon_intensity"].to_numpy(),
                    "emissions_kg": emissions,
                    "energy_kwh_per_m2": total_energy / area,
                    "source_id": ledger["source_id"].to_numpy(),
                    "quality": ledger["quality"].to_numpy(),
                    "allocation_type": SIMULATED_ALLOCATION_LABEL,
                }
            )
        )

    result = pd.concat(allocations, ignore_index=True)
    hourly_totals = result.groupby("timestamp", sort=False).agg(
        total_energy_kwh=("total_energy_kwh", "sum"),
        emissions_kg=("emissions_kg", "sum"),
    )
    expected = pd.DataFrame(
        {
            "total_energy_kwh": numeric["consumption"].to_numpy(),
            "emissions_kg": numeric["emissions_kg"].to_numpy(),
        },
        index=pd.DatetimeIndex(timestamps),
    )
    expected.index.name = "timestamp"
    differences = (hourly_totals - expected).abs()
    if differences.gt(tolerance).any().any():
        raise ArithmeticError(
            "Building allocations failed hourly campus energy or emissions "
            "reconciliation."
        )
    return result.loc[:, BUILDING_ALLOCATION_COLUMNS]


def summarize_building_allocations(
    allocations: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate hourly allocations into per-building energy and carbon metrics."""
    if not isinstance(allocations, pd.DataFrame):
        raise TypeError("Building allocations must be a pandas DataFrame.")
    required_columns = {
        "building",
        "floor_area_m2",
        "solar_self_kwh",
        "grid_kwh",
        "diesel_kwh",
        "total_energy_kwh",
        "emissions_kg",
        "allocation_type",
    }
    missing_columns = sorted(required_columns.difference(allocations.columns))
    if missing_columns:
        raise ValueError(
            f"Building allocations are missing required columns: {missing_columns}"
        )
    if allocations.empty:
        return pd.DataFrame(columns=BUILDING_SUMMARY_COLUMNS)

    numeric_columns = (
        "floor_area_m2",
        "solar_self_kwh",
        "grid_kwh",
        "diesel_kwh",
        "total_energy_kwh",
        "emissions_kg",
    )
    numeric: dict[str, pd.Series] = {}
    for column in numeric_columns:
        values = pd.to_numeric(allocations[column], errors="coerce")
        finite_mask = np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))
        invalid_mask = values.isna().to_numpy() | ~finite_mask
        if invalid_mask.any() or values.lt(0).any():
            raise ValueError(
                f"Building allocation column {column!r} has missing, invalid, "
                "or negative values."
            )
        numeric[column] = values.astype(float)
    if numeric["floor_area_m2"].le(0).any():
        raise ValueError("Building floor areas must be positive.")

    work = allocations.loc[:, ["building", "allocation_type"]].copy()
    for column, values in numeric.items():
        work[column] = values
    grouped = work.groupby("building", sort=False, dropna=False)
    area_counts = grouped["floor_area_m2"].nunique(dropna=False)
    if area_counts.gt(1).any():
        raise ValueError("Each building must have one consistent floor area.")
    if grouped["building"].first().isna().any():
        raise ValueError("Building names cannot be missing.")

    summary = grouped.agg(
        floor_area_m2=("floor_area_m2", "first"),
        solar_self_kwh=("solar_self_kwh", "sum"),
        grid_kwh=("grid_kwh", "sum"),
        diesel_kwh=("diesel_kwh", "sum"),
        total_energy_kwh=("total_energy_kwh", "sum"),
        emissions_kg=("emissions_kg", "sum"),
        allocation_type=("allocation_type", "first"),
    ).reset_index()
    summary["renewable_share"] = np.divide(
        summary["solar_self_kwh"].to_numpy(),
        summary["total_energy_kwh"].to_numpy(),
        out=np.zeros(len(summary), dtype=float),
        where=summary["total_energy_kwh"].to_numpy() > 0,
    )
    summary["energy_kwh_per_m2"] = (
        summary["total_energy_kwh"] / summary["floor_area_m2"]
    )
    return summary.loc[:, BUILDING_SUMMARY_COLUMNS]
