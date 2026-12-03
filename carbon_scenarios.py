"""Shared deterministic hourly carbon-shifting scenario calculations."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from building_analytics import allocate_building_energy


_LEDGER_COLUMNS = {
    "timestamp",
    "grid_kwh",
    "carbon_intensity",
    "source_id",
    "quality",
}
_ALLOCATION_COLUMNS = {"timestamp", "building", "grid_kwh"}


def calculate_shift_carbon_reduction(
    shifted_grid_kwh: float,
    original_carbon_intensity: float,
    destination_carbon_intensity: float,
) -> float:
    """Calculate non-negative emissions change for one hourly load shift."""
    try:
        shifted, original, destination = (
            float(value)
            for value in (
                shifted_grid_kwh,
                original_carbon_intensity,
                destination_carbon_intensity,
            )
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Shift amounts and carbon intensities must be numeric.") from error
    if any(not math.isfinite(value) for value in (shifted, original, destination)):
        raise ValueError("Shift amounts and carbon intensities must be finite.")
    if shifted < 0 or original < 0 or destination < 0:
        raise ValueError("Shift amounts and carbon intensities must be non-negative.")
    return max(0.0, shifted * (original - destination))


def _result_template(
    building: str | None,
    flexible_load_percent: float,
    status: str,
    reason: str | None = None,
) -> dict[str, Any]:
    return {
        "building": building,
        "status": status,
        "reason": reason,
        "flexible_load_percent": flexible_load_percent,
        "high_carbon_threshold_kg_per_kwh": None,
        "lower_carbon_threshold_kg_per_kwh": None,
        "high_carbon_grid_kwh": 0.0,
        "eligible_grid_kwh": 0.0,
        "shifted_grid_kwh": 0.0,
        "potential_reduction_kg": 0.0,
        "weighted_source_carbon_intensity_kg_per_kwh": None,
        "weighted_destination_carbon_intensity_kg_per_kwh": None,
        "avoided_intensity_difference_kg_per_kwh": None,
        "source_hours": [],
        "high_carbon_source_hours": [],
        "destination_hours": [],
        "destination_candidate_hours": [],
        "source_destination_pairs": [],
        "source_ids": [],
        "destination_source_ids": [],
        "quality_flags": {"source": {}, "destination": {}},
        "data_quality_limitations": [],
        "energy_conserved": True,
        "assumptions": [
            "The flexible-load percentage is applied to eligible original source-hour "
            "grid consumption and does not reduce total electricity.",
            "Destination-hour capacity and operational feasibility are not validated.",
            "Building-level grid use is based on simulated allocations, not "
            "independently metered building readings.",
        ],
        "limitations": [
            "Carbon reductions are hypothetical, not measured or guaranteed.",
            "Independently calculated building schedules are not validated as a "
            "feasible combined campus schedule.",
            "Hourly carbon intensity may not represent marginal grid emissions.",
        ],
    }


def _numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    converted = pd.to_numeric(frame[column], errors="coerce")
    if (frame[column].notna() & converted.isna()).any():
        raise ValueError(f"{column} contains non-numeric values.")
    nonfinite = converted.notna() & ~converted.map(math.isfinite)
    if nonfinite.any():
        raise ValueError(f"{column} contains non-finite values.")
    if converted.lt(0).any():
        raise ValueError(f"{column} contains negative values.")
    return converted.astype(float)


def _quality_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = row.get("quality")
        label = "Unknown / missing" if pd.isna(value) else str(value)
        counts[label] = counts.get(label, 0) + 1
    return counts


def _hour_record(
    row: pd.Series,
    *,
    shifted_kwh: float = 0.0,
    received_kwh: float = 0.0,
) -> dict[str, Any]:
    return {
        "timestamp": row["timestamp"],
        "eligible_grid_kwh": float(row["grid_kwh"]),
        "shifted_grid_kwh": float(shifted_kwh),
        "received_grid_kwh": float(received_kwh),
        "carbon_intensity_kg_per_kwh": float(row["carbon_intensity"]),
        "source_id": row["source_id"],
        "quality": row["quality"],
    }


def _shift_amount(grid_kwh: float, flexible_load_percent: float) -> float:
    if flexible_load_percent == 100:
        return float(grid_kwh)
    return min(
        float(grid_kwh),
        float(grid_kwh) * flexible_load_percent / 100.0,
    )


def calculate_hourly_carbon_scenario(
    ledger: pd.DataFrame,
    building_allocations: pd.DataFrame | None = None,
    *,
    building: str | None = None,
    flexible_load_percent: float = 20.0,
    high_carbon_quantile: float = 0.75,
    lower_carbon_quantile: float = 0.25,
) -> dict[str, Any]:
    """Pair eligible source hours to observed lower-carbon destination hours.

    Thresholds are calculated from campus grid-use hours. For a building scope,
    source and destination electricity amounts come from its simulated allocation;
    parent timestamps, source IDs, quality, and carbon intensity remain traceable.
    """
    if not isinstance(ledger, pd.DataFrame):
        raise TypeError("ledger must be a pandas DataFrame.")
    if building is not None and (
        not isinstance(building, str) or not building.strip()
    ):
        raise ValueError("building must be None or a non-empty building name.")
    if isinstance(flexible_load_percent, bool) or not isinstance(
        flexible_load_percent, (int, float)
    ):
        raise TypeError("flexible_load_percent must be a number from 0 to 100.")
    flexible_load_percent = float(flexible_load_percent)
    if not math.isfinite(flexible_load_percent) or not (
        0 <= flexible_load_percent <= 100
    ):
        raise ValueError("flexible_load_percent must be finite and between 0 and 100.")
    for name, value in (
        ("high_carbon_quantile", high_carbon_quantile),
        ("lower_carbon_quantile", lower_carbon_quantile),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number between zero and one.")
        if not math.isfinite(float(value)) or not 0 < float(value) < 1:
            raise ValueError(f"{name} must be finite and strictly between zero and one.")
    high_carbon_quantile = float(high_carbon_quantile)
    lower_carbon_quantile = float(lower_carbon_quantile)

    result = _result_template(
        building,
        flexible_load_percent,
        "unavailable",
    )
    if ledger.empty:
        result.update(
            status="empty_period",
            reason="No campus records are available in the selected reporting period.",
        )
        return result

    missing_ledger = sorted(_LEDGER_COLUMNS.difference(ledger.columns))
    if missing_ledger:
        result["reason"] = f"Ledger is missing required columns: {missing_ledger}."
        return result

    parent = ledger.loc[
        :, ["timestamp", "grid_kwh", "carbon_intensity", "source_id", "quality"]
    ].copy()
    parent["timestamp"] = pd.to_datetime(parent["timestamp"], errors="coerce")
    if parent["timestamp"].isna().any():
        raise ValueError("Ledger timestamps must be valid and non-missing.")
    if parent["timestamp"].duplicated().any():
        raise ValueError("Ledger timestamps must be unique.")
    parent["grid_kwh"] = _numeric_series(parent, "grid_kwh")
    parent["carbon_intensity"] = _numeric_series(parent, "carbon_intensity")

    positive_grid_rows = parent["grid_kwh"].notna() & parent["grid_kwh"].gt(0)
    missing_intensity_count = int(
        (positive_grid_rows & parent["carbon_intensity"].isna()).sum()
    )
    if missing_intensity_count:
        result["data_quality_limitations"].append(
            f"{missing_intensity_count} positive-grid parent rows have missing "
            "carbon intensity and are excluded from source/destination comparisons; "
            "no intensity is imputed."
        )
    campus_grid_rows = parent.loc[
        positive_grid_rows
        & parent["carbon_intensity"].notna()
    ]
    if campus_grid_rows.empty:
        if not positive_grid_rows.any():
            result.update(
                status="no_eligible_source_hours",
                reason="No positive campus grid consumption is available to shift.",
            )
            return result
        result.update(
            status="unavailable_carbon_intensity",
            reason=(
                "No positive campus grid-use rows have usable carbon intensity; "
                "no scenario is inferred."
            ),
        )
        return result
    high_threshold = float(
        campus_grid_rows["carbon_intensity"].quantile(high_carbon_quantile)
    )
    lower_threshold = float(
        campus_grid_rows["carbon_intensity"].quantile(lower_carbon_quantile)
    )
    result["high_carbon_threshold_kg_per_kwh"] = high_threshold
    result["lower_carbon_threshold_kg_per_kwh"] = lower_threshold

    if building is None:
        scope_rows = parent.copy()
    else:
        if building_allocations is None:
            building_allocations = allocate_building_energy(ledger)
        if not isinstance(building_allocations, pd.DataFrame):
            raise TypeError("building_allocations must be a pandas DataFrame.")
        missing_allocations = sorted(
            _ALLOCATION_COLUMNS.difference(building_allocations.columns)
        )
        if missing_allocations:
            result["reason"] = (
                f"Building allocations are missing required columns: "
                f"{missing_allocations}."
            )
            return result
        allocations = building_allocations.loc[
            :, ["timestamp", "building", "grid_kwh"]
        ].copy()
        allocations["timestamp"] = pd.to_datetime(
            allocations["timestamp"], errors="coerce"
        )
        if allocations["timestamp"].isna().any():
            raise ValueError("Allocation timestamps must be valid and non-missing.")
        if allocations.duplicated(["timestamp", "building"]).any():
            raise ValueError("Allocation timestamps must be unique per building.")
        allocations["grid_kwh"] = _numeric_series(allocations, "grid_kwh")
        if building not in set(allocations["building"].dropna().astype(str)):
            raise ValueError(f"Unknown building selection: {building!r}.")
        selected = allocations.loc[allocations["building"].eq(building)]
        scope_rows = selected.merge(
            parent.loc[
                :, ["timestamp", "carbon_intensity", "source_id", "quality"]
            ],
            on="timestamp",
            how="left",
            validate="one_to_one",
        )

    valid_scope_rows = scope_rows.loc[
        scope_rows["grid_kwh"].notna()
        & scope_rows["grid_kwh"].gt(0)
        & scope_rows["carbon_intensity"].notna()
    ].copy()
    source_candidates = valid_scope_rows.loc[
        valid_scope_rows["carbon_intensity"].ge(high_threshold)
    ].sort_values(
        ["carbon_intensity", "timestamp"],
        ascending=[False, True],
        kind="mergesort",
    )
    destination_candidates = valid_scope_rows.loc[
        valid_scope_rows["carbon_intensity"].le(lower_threshold)
    ].sort_values(
        ["carbon_intensity", "timestamp"],
        ascending=[True, True],
        kind="mergesort",
    )
    result["high_carbon_grid_kwh"] = float(
        sum(float(value) for value in source_candidates["grid_kwh"])
    )
    result["high_carbon_source_hours"] = [
        _hour_record(row, shifted_kwh=0.0)
        for _, row in source_candidates.iterrows()
    ]
    result["destination_candidate_hours"] = [
        _hour_record(row) for _, row in destination_candidates.iterrows()
    ]
    if source_candidates.empty:
        result.update(
            status="no_eligible_source_hours",
            reason=(
                "No high-carbon source hours with positive grid consumption were "
                "identified at the selected threshold."
            ),
        )
        return result

    eligible_sources: list[tuple[pd.Series, pd.DataFrame]] = []
    for _, source in source_candidates.iterrows():
        lower_hours = destination_candidates.loc[
            destination_candidates["carbon_intensity"].lt(
                source["carbon_intensity"]
            )
        ]
        if not lower_hours.empty:
            eligible_sources.append((source, lower_hours))

    if not eligible_sources:
        result.update(
            status="no_lower_carbon_alternatives",
            reason=(
                "No observed destination hour was below an eligible high-carbon "
                "source hour in this reporting period."
            ),
        )
        return result

    result["eligible_grid_kwh"] = float(
        sum(float(source["grid_kwh"]) for source, _ in eligible_sources)
    )
    result["source_hours"] = [
        _hour_record(
            source,
            shifted_kwh=_shift_amount(
                source["grid_kwh"],
                flexible_load_percent,
            ),
        )
        for source, _ in eligible_sources
    ]
    result["source_ids"] = list(
        dict.fromkeys(row["source_id"] for row in result["source_hours"])
    )
    result["quality_flags"]["source"] = _quality_counts(result["source_hours"])

    if flexible_load_percent == 0:
        result.update(
            status="zero_flexible_load",
            reason="The flexible-load setting is 0%, so the scenario is unchanged.",
        )
        return result

    pairs: list[dict[str, Any]] = []
    destination_totals: dict[pd.Timestamp, tuple[pd.Series, float]] = {}
    pair_index = 0
    reduction = 0.0
    for source, lower_hours in eligible_sources:
        shifted_kwh = _shift_amount(
            source["grid_kwh"],
            flexible_load_percent,
        )
        if shifted_kwh <= 0:
            continue
        destination = lower_hours.iloc[pair_index % len(lower_hours)]
        pair_index += 1
        source_intensity = float(source["carbon_intensity"])
        destination_intensity = float(destination["carbon_intensity"])
        pair_reduction = calculate_shift_carbon_reduction(
            shifted_kwh,
            source_intensity,
            destination_intensity,
        )
        reduction += pair_reduction
        destination_timestamp = destination["timestamp"]
        existing = destination_totals.get(destination_timestamp)
        destination_totals[destination_timestamp] = (
            destination,
            shifted_kwh + (existing[1] if existing is not None else 0.0),
        )
        pairs.append(
            {
                "source_timestamp": source["timestamp"],
                "destination_timestamp": destination_timestamp,
                "shifted_grid_kwh": shifted_kwh,
                "source_carbon_intensity_kg_per_kwh": source_intensity,
                "destination_carbon_intensity_kg_per_kwh": destination_intensity,
                "potential_reduction_kg": pair_reduction,
                "source_id": source["source_id"],
                "destination_source_id": destination["source_id"],
                "source_quality": source["quality"],
                "destination_quality": destination["quality"],
            }
        )

    shifted_total = float(sum(pair["shifted_grid_kwh"] for pair in pairs))
    received_total = float(sum(value[1] for value in destination_totals.values()))
    result["destination_hours"] = [
        _hour_record(row, received_kwh=received)
        for row, received in destination_totals.values()
    ]
    result["source_destination_pairs"] = pairs
    result["destination_source_ids"] = list(
        dict.fromkeys(pair["destination_source_id"] for pair in pairs)
    )
    result["quality_flags"]["destination"] = _quality_counts(
        result["destination_hours"]
    )
    weighted_source_intensity = (
        sum(
            pair["shifted_grid_kwh"]
            * pair["source_carbon_intensity_kg_per_kwh"]
            for pair in pairs
        )
        / shifted_total
        if shifted_total > 0
        else None
    )
    weighted_destination_intensity = (
        sum(
            pair["shifted_grid_kwh"]
            * pair["destination_carbon_intensity_kg_per_kwh"]
            for pair in pairs
        )
        / shifted_total
        if shifted_total > 0
        else None
    )
    result.update(
        status="ready",
        reason=None,
        shifted_grid_kwh=shifted_total,
        potential_reduction_kg=float(reduction),
        weighted_source_carbon_intensity_kg_per_kwh=weighted_source_intensity,
        weighted_destination_carbon_intensity_kg_per_kwh=(
            weighted_destination_intensity
        ),
        avoided_intensity_difference_kg_per_kwh=(
            weighted_source_intensity - weighted_destination_intensity
            if weighted_source_intensity is not None
            and weighted_destination_intensity is not None
            else None
        ),
        energy_conserved=math.isclose(
            shifted_total,
            received_total,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ),
    )
    result["quality_flags"]["source"] = _quality_counts(
        [
            {"quality": pair["source_quality"]}
            for pair in pairs
        ]
    )
    return result
