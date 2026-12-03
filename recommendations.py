"""Explainable rule-based sustainability recommendations for the campus ledger."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from carbon_scenarios import calculate_hourly_carbon_scenario
from building_analytics import (
    DEFAULT_BUILDINGS,
    DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH,
    allocate_building_energy,
)


DEFAULT_FLEXIBLE_LOAD_PERCENT = 20.0
ALL_BUILDINGS = "All Buildings"
NIGHTTIME_HOURS = (22, 23, 0, 1, 2, 3, 4, 5)


@dataclass(frozen=True)
class RecommendationConfig:
    """Configurable thresholds used by the deterministic recommendation rules."""

    nighttime_hours: tuple[int, ...] = NIGHTTIME_HOURS
    nighttime_daytime_ratio: float = 0.60
    minimum_nighttime_average_kwh: float = 0.25
    high_carbon_quantile: float = 0.75
    energy_intensity_ratio: float = 1.25
    significant_quality_share: float = 0.10
    significant_quality_min_records: int = 3
    high_diesel_emissions_kg: float = 10.0
    daytime_start_hour: int = 8
    daytime_end_hour: int = 20
    solar_window_start_hour: int = 9
    solar_window_end_hour: int = 17
    evidence_record_limit: int = 8


DEFAULT_RECOMMENDATION_CONFIG = RecommendationConfig()

_ALLOCATION_COLUMNS = (
    "timestamp",
    "building",
    "floor_area_m2",
    "solar_self_kwh",
    "grid_kwh",
    "diesel_kwh",
    "total_energy_kwh",
    "emissions_kg",
    "energy_kwh_per_m2",
)
_NONNEGATIVE_COLUMNS = (
    "floor_area_m2",
    "solar_self_kwh",
    "grid_kwh",
    "diesel_kwh",
    "total_energy_kwh",
    "emissions_kg",
    "energy_kwh_per_m2",
    "carbon_intensity",
    "solar_generated",
    "solar_export",
)


def _validate_config(config: RecommendationConfig) -> None:
    if not isinstance(config, RecommendationConfig):
        raise TypeError("config must be a RecommendationConfig.")
    if not math.isfinite(config.nighttime_daytime_ratio) or not (
        0 < config.nighttime_daytime_ratio
    ):
        raise ValueError("nighttime_daytime_ratio must be finite and positive.")
    if not config.nighttime_hours or any(
        not isinstance(hour, int) or not 0 <= hour <= 23
        for hour in config.nighttime_hours
    ):
        raise ValueError("nighttime_hours must contain hours from 0 to 23.")
    if not math.isfinite(config.minimum_nighttime_average_kwh) or (
        config.minimum_nighttime_average_kwh < 0
    ):
        raise ValueError("minimum_nighttime_average_kwh must be finite and non-negative.")
    if not 0 < config.high_carbon_quantile < 1:
        raise ValueError("high_carbon_quantile must be between zero and one.")
    if not math.isfinite(config.energy_intensity_ratio) or config.energy_intensity_ratio <= 1:
        raise ValueError("energy_intensity_ratio must be finite and greater than one.")
    if not 0 <= config.significant_quality_share <= 1:
        raise ValueError("significant_quality_share must be between zero and one.")
    if config.significant_quality_min_records < 1:
        raise ValueError("significant_quality_min_records must be positive.")
    if not math.isfinite(config.high_diesel_emissions_kg) or (
        config.high_diesel_emissions_kg < 0
    ):
        raise ValueError("high_diesel_emissions_kg must be finite and non-negative.")
    for hour in (
        config.daytime_start_hour,
        config.daytime_end_hour,
        config.solar_window_start_hour,
        config.solar_window_end_hour,
    ):
        if not isinstance(hour, int) or not 0 <= hour <= 24:
            raise ValueError("Configured daytime hours must be between 0 and 24.")
    if config.daytime_start_hour >= config.daytime_end_hour:
        raise ValueError("daytime_start_hour must precede daytime_end_hour.")
    if config.solar_window_start_hour >= config.solar_window_end_hour:
        raise ValueError("solar window start must precede its end.")
    if config.evidence_record_limit < 1:
        raise ValueError("evidence_record_limit must be positive.")


def _numeric_values(values: pd.Series, column: str) -> pd.Series:
    converted = pd.to_numeric(values, errors="coerce")
    invalid_text = values.notna() & converted.isna()
    if invalid_text.any():
        raise ValueError(f"{column} contains non-numeric values.")
    nonfinite = converted.notna() & ~np.isfinite(converted.astype(float))
    if nonfinite.any():
        raise ValueError(f"{column} contains non-finite values.")
    if column in _NONNEGATIVE_COLUMNS and converted.dropna().lt(0).any():
        raise ValueError(f"{column} cannot contain negative values.")
    return converted.astype(float)


def _timestamp_values(frame: pd.DataFrame, column: str) -> pd.Series:
    timestamps = pd.to_datetime(frame[column], errors="coerce")
    if timestamps.isna().any():
        raise ValueError(f"{column} contains missing or invalid timestamps.")
    return timestamps


def _quality_summary(rows: pd.DataFrame) -> dict[str, int]:
    qualities = rows["parent_quality"].fillna("Unknown / missing").astype(str)
    return {
        flag: int(qualities.eq(flag).sum())
        for flag in ("measured", "interpolated", "estimated", "Unknown / missing")
    }


def _trace_records(
    rows: pd.DataFrame,
    limit: int,
    *,
    role: str | None = None,
) -> list[dict[str, str]]:
    if rows.empty:
        return []
    ordered = rows.sort_values("timestamp", kind="mergesort").head(limit)
    records: list[dict[str, str]] = []
    for row in ordered.itertuples(index=False):
        item = {
            "timestamp": pd.Timestamp(row.timestamp).strftime("%Y-%m-%d %H:%M"),
            "source_id": (
                str(row.parent_source_id)
                if pd.notna(row.parent_source_id) and str(row.parent_source_id).strip()
                else "Unknown / missing"
            ),
            "quality": (
                str(row.parent_quality)
                if pd.notna(row.parent_quality) and str(row.parent_quality).strip()
                else "Unknown / missing"
            ),
        }
        record_role = role
        if record_role is None and hasattr(row, "trace_role"):
            record_role = str(row.trace_role)
        if record_role:
            item["evidence_role"] = record_role
        records.append(item)
    return records


def _recommendation(
    *,
    rule_id: str,
    scope: str,
    title: str,
    condition: str,
    evidence: dict[str, Any],
    action: str,
    priority: str,
    priority_reason: str,
    assumptions: tuple[str, ...],
    limitations: tuple[str, ...],
    trace_rows: pd.DataFrame,
    quality_rows: pd.DataFrame,
    record_count: int,
    config: RecommendationConfig,
    potential_carbon_reduction_kg: float | None = None,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "scope": scope,
        "title": title,
        "detected_condition": condition,
        "supporting_evidence": evidence,
        "suggested_action": action,
        "priority": priority,
        "priority_reason": priority_reason,
        "assumptions": assumptions,
        "calculation_formula": evidence.get("calculation_formula", "Not applicable."),
        "parent_record_count": int(record_count),
        "parent_records": _trace_records(
            trace_rows,
            config.evidence_record_limit,
        ),
        "parent_quality_flags": _quality_summary(quality_rows),
        "limitations": limitations,
        "potential_carbon_reduction_kg": potential_carbon_reduction_kg,
    }


def _prepare_inputs(
    ledger: pd.DataFrame,
    building_allocations: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    if not isinstance(ledger, pd.DataFrame):
        raise TypeError("ledger must be a pandas DataFrame.")
    required_ledger = {"timestamp", "source_id", "quality"}
    missing_ledger = sorted(required_ledger.difference(ledger.columns))
    if missing_ledger:
        raise ValueError(f"Ledger is missing required columns: {missing_ledger}")
    if ledger.empty:
        return ledger.copy(), pd.DataFrame(), building_allocations
    parent = ledger.copy()
    parent["timestamp"] = _timestamp_values(parent, "timestamp")
    if parent["timestamp"].duplicated().any():
        raise ValueError("Ledger timestamps must be unique.")
    parent["parent_source_id"] = parent["source_id"]
    parent["parent_quality"] = parent["quality"]
    for column in ("carbon_intensity", "solar_generated", "solar_export", "grid_kwh"):
        if column in parent.columns:
            parent[f"parent_{column}"] = _numeric_values(parent[column], column)
        else:
            parent[f"parent_{column}"] = float("nan")
    parent_columns = [
        "timestamp",
        "parent_source_id",
        "parent_quality",
        "parent_carbon_intensity",
        "parent_solar_generated",
        "parent_solar_export",
        "parent_grid_kwh",
    ]
    parent = parent.loc[:, parent_columns]

    if building_allocations is None:
        building_allocations = allocate_building_energy(ledger)
    if not isinstance(building_allocations, pd.DataFrame):
        raise TypeError("building_allocations must be a pandas DataFrame.")
    missing_allocation = sorted(
        set(_ALLOCATION_COLUMNS).difference(building_allocations.columns)
    )
    if missing_allocation:
        raise ValueError(
            f"Building allocations are missing required columns: {missing_allocation}"
        )
    if building_allocations.empty:
        return parent, building_allocations.copy(), building_allocations.copy()

    allocations = building_allocations.copy()
    allocations["timestamp"] = _timestamp_values(allocations, "timestamp")
    if allocations.duplicated(["timestamp", "building"]).any():
        raise ValueError("Building allocation timestamps must be unique per building.")
    if allocations["building"].isna().any():
        raise ValueError("Building allocation names cannot be missing.")
    if allocations["building"].map(
        lambda value: not isinstance(value, str) or not value.strip()
    ).any():
        raise ValueError("Building allocation names must be non-empty strings.")
    for column in _ALLOCATION_COLUMNS:
        if column in allocations.columns and column not in ("timestamp", "building"):
            allocations[column] = _numeric_values(allocations[column], column)

    joined = allocations.merge(
        parent,
        on="timestamp",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if joined["_merge"].ne("both").any():
        raise ValueError("Building allocations contain timestamps absent from the ledger.")
    joined = joined.drop(columns="_merge")
    for allocation_column, parent_column in (
        ("source_id", "parent_source_id"),
        ("quality", "parent_quality"),
    ):
        if allocation_column in joined.columns:
            comparable = joined[allocation_column].notna() & joined[parent_column].notna()
            mismatched = comparable & joined[allocation_column].astype(str).ne(
                joined[parent_column].astype(str)
            )
            if mismatched.any():
                raise ValueError(
                    f"Building allocation {allocation_column} does not match the "
                    "parent ledger."
                )
    if "parent_source_id" not in joined.columns:
        joined["parent_source_id"] = None
    if "parent_quality" not in joined.columns:
        joined["parent_quality"] = None
    for column in (
        "parent_carbon_intensity",
        "parent_solar_generated",
        "parent_solar_export",
        "parent_grid_kwh",
    ):
        if column not in joined.columns:
            joined[column] = float("nan")
    return parent, joined, allocations


def _scenario_trace_frame(
    records: list[dict[str, Any]],
    role: str,
) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(
            columns=(
                "timestamp",
                "parent_source_id",
                "parent_quality",
                "trace_role",
            )
        )
    trace = pd.DataFrame(records).rename(
        columns={
            "source_id": "parent_source_id",
            "quality": "parent_quality",
        }
    )
    trace["trace_role"] = role
    return trace.loc[
        :, ["timestamp", "parent_source_id", "parent_quality", "trace_role"]
    ]


def generate_recommendations(
    ledger: pd.DataFrame,
    building_allocations: pd.DataFrame | None = None,
    *,
    building: str | None = None,
    flexible_load_percent: float = DEFAULT_FLEXIBLE_LOAD_PERCENT,
    config: RecommendationConfig = DEFAULT_RECOMMENDATION_CONFIG,
) -> list[dict[str, Any]]:
    """Generate deterministic rules from the supplied date-filtered ledger.

    Building rules use the supplied simulated allocations. Campus-wide solar
    export and parent data-quality checks use the original ledger rows. The
    quantified grid-shifting scenario is illustrative, capped at eligible
    allocated grid consumption, and is never represented as guaranteed savings.
    """
    _validate_config(config)
    if isinstance(flexible_load_percent, bool) or not isinstance(
        flexible_load_percent, (int, float)
    ):
        raise TypeError("flexible_load_percent must be a number from 0 to 100.")
    if not math.isfinite(float(flexible_load_percent)) or not (
        0 <= float(flexible_load_percent) <= 100
    ):
        raise ValueError("flexible_load_percent must be finite and between 0 and 100.")

    parent, rows, allocations = _prepare_inputs(ledger, building_allocations)
    if parent.empty or rows.empty:
        return []

    building_names = rows["building"].drop_duplicates().tolist()
    if building is not None and building != ALL_BUILDINGS:
        if not isinstance(building, str) or building not in building_names:
            raise ValueError(f"Unknown building selection: {building!r}.")
        selected_buildings = [building]
    else:
        selected_buildings = building_names

    rows["hour"] = rows["timestamp"].dt.hour
    recs: list[dict[str, Any]] = []
    percentage = float(flexible_load_percent)

    for building_name in selected_buildings:
        building_rows = rows.loc[rows["building"].eq(building_name)].copy()

        night_rows = building_rows.loc[
            building_rows["hour"].isin(config.nighttime_hours)
            & building_rows["total_energy_kwh"].notna()
        ]
        day_rows = building_rows.loc[
            building_rows["hour"].between(
                config.daytime_start_hour,
                config.daytime_end_hour - 1,
            )
            & building_rows["total_energy_kwh"].notna()
        ]
        if not night_rows.empty and not day_rows.empty:
            nighttime_average = float(night_rows["total_energy_kwh"].mean())
            daytime_average = float(day_rows["total_energy_kwh"].mean())
            ratio = (
                nighttime_average / daytime_average
                if daytime_average > 0
                else None
            )
            if (
                daytime_average > 0
                and nighttime_average >= config.minimum_nighttime_average_kwh
                and ratio is not None
                and ratio >= config.nighttime_daytime_ratio
            ):
                priority = "High" if ratio >= 1.0 else "Medium"
                trace_rows = pd.concat(
                    [
                        night_rows.nlargest(
                            max(1, config.evidence_record_limit // 2),
                            "total_energy_kwh",
                        ),
                        day_rows.nlargest(
                            max(1, config.evidence_record_limit // 2),
                            "total_energy_kwh",
                        ),
                    ]
                )
                recs.append(
                    _recommendation(
                        rule_id="A",
                        scope=building_name,
                        title="Investigate nighttime baseload",
                        condition=(
                            f"Nighttime average consumption is {ratio:.1%} of the "
                            "selected daytime average."
                        ),
                        evidence={
                            "nighttime_hours": ", ".join(
                                f"{hour:02d}:00" for hour in config.nighttime_hours
                            ),
                            "daytime_hours": (
                                f"{config.daytime_start_hour:02d}:00–"
                                f"{config.daytime_end_hour - 1:02d}:59"
                            ),
                            "nighttime_average_kwh_per_hour": nighttime_average,
                            "daytime_average_kwh_per_hour": daytime_average,
                            "night_to_day_ratio": ratio,
                            "trigger_ratio_threshold": config.nighttime_daytime_ratio,
                            "high_priority_ratio_threshold": 1.0,
                            "minimum_nighttime_average_kwh": (
                                config.minimum_nighttime_average_kwh
                            ),
                            "calculation_formula": (
                                "mean(nighttime allocated total_energy_kwh) / "
                                "mean(daytime allocated total_energy_kwh)"
                            ),
                        },
                        action=(
                            "Review overnight schedules and investigate equipment "
                            "that could be safely switched off or placed in a lower-"
                            "power mode. Confirm essential, safety and occupancy loads "
                            "before making changes."
                        ),
                        priority=priority,
                        priority_reason=(
                            f"Triggered at ratio ≥ {config.nighttime_daytime_ratio:.0%}; "
                            f"High priority begins at 100%, and this period's ratio "
                            f"is {ratio:.0%}. Night use is not assumed to be waste."
                        ),
                        assumptions=(
                            "The comparison uses hourly allocated total consumption.",
                            "Nighttime and daytime hour windows are configurable; "
                            "the defaults are 22:00–05:59 and 08:00–19:59.",
                        ),
                        limitations=(
                            "No occupancy, equipment schedule, or essential-load "
                            "metadata is available.",
                            "Building consumption is simulated, not independently metered.",
                        ),
                        trace_rows=trace_rows,
                        quality_rows=pd.concat([night_rows, day_rows]),
                        record_count=len(night_rows) + len(day_rows),
                        config=config,
                    )
                )

        scenario = calculate_hourly_carbon_scenario(
            ledger,
            allocations,
            building=building_name,
            flexible_load_percent=percentage,
            high_carbon_quantile=config.high_carbon_quantile,
        )
        high_grid = float(scenario["high_carbon_grid_kwh"])
        if high_grid > 0:
            high_hours = scenario["high_carbon_source_hours"]
            source_hours = scenario["source_hours"]
            destination_hours = scenario["destination_hours"]
            destination_candidates = scenario["destination_candidate_hours"]
            potential_reduction = float(scenario["potential_reduction_kg"])
            reduction_available = (
                scenario["status"] == "ready" and potential_reduction > 0
            )
            reduction_value = potential_reduction if reduction_available else None
            weighted_original_intensity = scenario[
                "weighted_source_carbon_intensity_kg_per_kwh"
            ]
            alternative_intensity = scenario[
                "weighted_destination_carbon_intensity_kg_per_kwh"
            ]
            high_threshold = scenario[
                "high_carbon_threshold_kg_per_kwh"
            ]
            low_threshold = scenario[
                "lower_carbon_threshold_kg_per_kwh"
            ]
            shiftable = float(scenario["shifted_grid_kwh"])
            difference = scenario["avoided_intensity_difference_kg_per_kwh"]

            if reduction_available:
                condition = (
                    f"{high_grid:,.2f} kWh of building grid use occurs at or above "
                    f"the period's {config.high_carbon_quantile:.0%} carbon-intensity "
                    f"threshold ({high_threshold:.3f} kg CO₂/kWh). "
                    f"{shiftable:,.2f} kWh is paired with observed lower-carbon hours."
                )
                priority = "High" if potential_reduction >= 1.0 else "Medium"
            else:
                condition = (
                    f"{high_grid:,.2f} kWh of building grid use occurs in the "
                    "upper-carbon-intensity band, but no positive paired-hour "
                    "reduction is available for this setting."
                )
                priority = "Medium"

            trace_limit = config.evidence_record_limit
            source_trace_limit = max(1, trace_limit // 2)
            source_trace_records = sorted(
                high_hours,
                key=lambda row: row["timestamp"],
            )[:source_trace_limit]
            destination_trace_records = sorted(
                destination_hours or destination_candidates,
                key=lambda row: row["timestamp"],
            )[: max(0, trace_limit - len(source_trace_records))]
            trace_rows = pd.concat(
                [
                    _scenario_trace_frame(
                        source_trace_records,
                        "High-carbon source period",
                    ),
                    _scenario_trace_frame(
                        destination_trace_records,
                        "Paired lower-carbon destination period",
                    ),
                ],
                ignore_index=True,
            )
            quality_source_records = source_hours or high_hours
            quality_destination_records = (
                destination_hours or destination_candidates
            )
            quality_rows = pd.DataFrame(
                [
                    {"parent_quality": row["quality"]}
                    for row in (
                        quality_source_records + quality_destination_records
                    )
                ]
            )
            source_timestamp_samples = [
                row["timestamp"].strftime("%Y-%m-%d %H:%M")
                for row in source_hours[:4]
            ]
            destination_timestamp_samples = [
                row["timestamp"].strftime("%Y-%m-%d %H:%M")
                for row in destination_hours[:4]
            ]
            source_id_samples = [
                row["source_id"] for row in source_hours[:4]
            ]
            destination_id_samples = [
                row["source_id"] for row in destination_hours[:4]
            ]
            recs.append(
                _recommendation(
                    rule_id="B",
                    scope=building_name,
                    title="Shift flexible loads away from high-carbon periods",
                    condition=condition,
                    evidence={
                        "high_carbon_grid_kwh": high_grid,
                        "eligible_grid_kwh": scenario["eligible_grid_kwh"],
                        "high_carbon_intensity_threshold_kg_per_kwh": high_threshold,
                        "high_carbon_quantile": config.high_carbon_quantile,
                        "lower_carbon_intensity_threshold_kg_per_kwh": low_threshold,
                        "lower_carbon_quantile": 0.25,
                        "high_priority_reduction_threshold_kg": 1.0,
                        "alternative_carbon_intensity_kg_per_kwh": (
                            alternative_intensity
                        ),
                        "flexible_load_percent": percentage,
                        "shiftable_grid_kwh": shiftable,
                        "weighted_original_carbon_intensity_kg_per_kwh": (
                            weighted_original_intensity
                        ),
                        "weighted_destination_carbon_intensity_kg_per_kwh": (
                            alternative_intensity
                        ),
                        "avoided_intensity_difference_kg_per_kwh": difference,
                        "source_hour_count": len(source_hours),
                        "destination_hour_count": len(destination_hours),
                        "source_destination_pair_count": len(
                            scenario["source_destination_pairs"]
                        ),
                        "source_timestamps": source_timestamp_samples,
                        "destination_timestamps": destination_timestamp_samples,
                        "source_ids": source_id_samples,
                        "destination_source_ids": destination_id_samples,
                        "source_quality_flags": scenario["quality_flags"]["source"],
                        "destination_quality_flags": (
                            scenario["quality_flags"]["destination"]
                        ),
                        "calculation_formula": (
                            "sum(pair_shifted_grid_kwh × max(source-hour carbon "
                            "intensity − paired destination-hour carbon intensity, 0))"
                        ),
                        "alternative_period_definition": (
                            "Each eligible source hour is deterministically paired "
                            "with an observed grid-use hour at or below the campus "
                            "lowest-quartile threshold and below the source intensity."
                        ),
                    },
                    action=(
                        "Where operations allow, schedule flexible loads in the "
                        "paired observed lower-carbon hours. Confirm service, occupancy, "
                        "and equipment constraints before rescheduling."
                    ),
                    priority=priority,
                    priority_reason=(
                        (
                            f"High priority requires a hypothetical reduction of at "
                            f"least 1.000 kg CO₂; this paired-hour scenario is "
                            f"{potential_reduction:,.3f} kg CO₂. "
                            if reduction_available
                            else "No positive paired-hour reduction is supported by "
                            "the observed reporting period. "
                        )
                        + (
                            f"Source periods meet the {config.high_carbon_quantile:.0%} "
                            "quantile, a relative comparison rather than a regulatory "
                            "classification."
                        )
                    ),
                    assumptions=(
                        "The illustrative percentage applies to each eligible source "
                        "hour's original grid allocation; total electricity is conserved.",
                        "Source and destination carbon intensities are the observed "
                        "hourly parent values for each deterministic pair.",
                        "Building-level grid use and emissions use simulated allocations.",
                    ),
                    limitations=(
                        "Potential reduction is hypothetical, not measured or guaranteed.",
                        "Destination-hour capacity, operational feasibility, load "
                        "flexibility, rebound, storage, and time-shift losses are not "
                        "validated.",
                        "Independently generated building schedules are not verified "
                        "as a feasible combined campus schedule.",
                        *scenario["data_quality_limitations"],
                    ),
                    trace_rows=trace_rows,
                    quality_rows=quality_rows,
                    record_count=(
                        len(source_hours)
                        + len(destination_hours or destination_candidates)
                    ),
                    config=config,
                    potential_carbon_reduction_kg=reduction_value,
                )
            )

        solar_rows = building_rows.loc[
            building_rows["hour"].between(
                config.solar_window_start_hour,
                config.solar_window_end_hour - 1,
            )
            & building_rows["solar_self_kwh"].notna()
            & building_rows["parent_solar_generated"].notna()
            & building_rows["parent_solar_generated"].gt(0)
        ]
        if not solar_rows.empty and solar_rows["solar_self_kwh"].sum() > 0:
            daytime_grid = float(
                solar_rows["grid_kwh"].dropna().sum()
            )
            solar_used = float(solar_rows["solar_self_kwh"].sum())
            daytime_consumption = float(
                solar_rows["total_energy_kwh"].dropna().sum()
            )
            daytime_renewable_share = (
                solar_used / daytime_consumption
                if daytime_consumption > 0
                else None
            )
            recs.append(
                _recommendation(
                    rule_id="C",
                    scope=building_name,
                    title="Evaluate flexible daytime scheduling",
                    condition=(
                        f"The campus generated "
                        f"{solar_rows['parent_solar_generated'].sum():,.2f} "
                        f"kWh of solar in the {config.solar_window_start_hour:02d}:00–"
                        f"{config.solar_window_end_hour - 1:02d}:59 window; this "
                        f"building received {solar_used:,.2f} kWh of allocated solar "
                        f"while using {daytime_grid:,.2f} kWh of grid electricity."
                        + (
                            f" Daytime renewable share is "
                            f"{daytime_renewable_share:.1%}."
                            if daytime_renewable_share is not None
                            else " Daytime renewable share is unavailable."
                        )
                    ),
                    evidence={
                        "daytime_campus_solar_generation_kwh": float(
                            solar_rows["parent_solar_generated"].sum()
                        ),
                        "daytime_allocated_solar_consumption_kwh": solar_used,
                        "daytime_allocated_grid_consumption_kwh": daytime_grid,
                        "daytime_renewable_share": daytime_renewable_share,
                        "solar_window": (
                            f"{config.solar_window_start_hour:02d}:00–"
                            f"{config.solar_window_end_hour - 1:02d}:59"
                        ),
                        "calculation_formula": (
                            "Sum parent solar_generated and allocated solar_self_kwh "
                            "and grid_kwh during the configured solar window."
                        ),
                    },
                    action=(
                        "Evaluate whether flexible processes can align with the "
                        "existing daytime solar profile. Use measured operating "
                        "constraints before changing schedules; no added solar capacity "
                        "is assumed."
                    ),
                    priority="Medium",
                    priority_reason=(
                        "Daytime campus solar and building solar allocation are both "
                        "positive in the reporting period."
                    ),
                    assumptions=(
                        "The solar window defaults to 09:00–16:59.",
                        "Building solar values are simulated allocations of campus "
                        "self-consumption.",
                    ),
                    limitations=(
                        "The ledger does not provide sub-hourly load flexibility, "
                        "occupancy, or equipment scheduling constraints.",
                        "No carbon or energy savings are calculated for this rule.",
                    ),
                    trace_rows=solar_rows.nlargest(
                        config.evidence_record_limit,
                        "solar_self_kwh",
                    ),
                    quality_rows=solar_rows,
                    record_count=len(solar_rows),
                    config=config,
                )
            )

        diesel_rows = building_rows.loc[
            building_rows["diesel_kwh"].notna()
            & building_rows["diesel_kwh"].gt(0)
        ]
        if not diesel_rows.empty:
            diesel_consumption = float(diesel_rows["diesel_kwh"].sum())
            diesel_emissions = (
                diesel_consumption * DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH
            )
            priority = (
                "High"
                if diesel_emissions >= config.high_diesel_emissions_kg
                else "Medium"
            )
            recs.append(
                _recommendation(
                    rule_id="E",
                    scope=building_name,
                    title="Review diesel backup-power dependency",
                    condition=(
                        f"{diesel_consumption:,.2f} kWh of diesel electricity was "
                        f"allocated to this building, corresponding to "
                        f"{diesel_emissions:,.2f} kg CO₂."
                    ),
                    evidence={
                        "allocated_diesel_kwh": diesel_consumption,
                        "diesel_emission_factor_kg_per_kwh": (
                            DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH
                        ),
                        "associated_diesel_emissions_kg": diesel_emissions,
                        "high_priority_emissions_threshold_kg": (
                            config.high_diesel_emissions_kg
                        ),
                        "calculation_formula": (
                            "allocated diesel_kwh × "
                            f"{DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH} kg CO₂/kWh"
                        ),
                    },
                    action=(
                        "Review generator operating logs, maintenance and backup-power "
                        "requirements; assess lower-emission backup options where "
                        "reliability and safety requirements permit."
                    ),
                    priority=priority,
                    priority_reason=(
                        f"Associated emissions are compared with the configurable "
                        f"{config.high_diesel_emissions_kg:,.2f} kg CO₂ priority "
                        "threshold."
                    ),
                    assumptions=(
                        "The project's existing diesel factor is "
                        f"{DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH} kg CO₂/kWh.",
                        "Allocated diesel follows the simulated building allocation."
                    ),
                    limitations=(
                        "The ledger cannot determine whether diesel use was avoidable "
                        "or required for backup reliability.",
                    ),
                    trace_rows=diesel_rows.nlargest(
                        config.evidence_record_limit,
                        "diesel_kwh",
                    ),
                    quality_rows=diesel_rows,
                    record_count=len(diesel_rows),
                    config=config,
                )
            )

    positive_export = parent.loc[parent["parent_solar_export"].gt(0)]
    if not positive_export.empty:
        export_total = float(positive_export["parent_solar_export"].sum())
        generation = parent.get(
            "parent_solar_generated",
            pd.Series(index=parent.index, dtype=float),
        )
        generation_total = (
            float(generation.sum())
            if generation.notna().all()
            else None
        )
        export_share = (
            export_total / generation_total
            if generation_total is not None and generation_total > 0
            else None
        )
        recs.append(
            _recommendation(
                rule_id="D",
                scope="Campus-wide",
                title="Assess direct use of exported solar",
                condition=(
                    f"The original campus ledger records {export_total:,.2f} kWh "
                    "of exported solar in this reporting period."
                ),
                evidence={
                    "solar_export_kwh": export_total,
                    "solar_generation_kwh": generation_total,
                    "export_share_of_generation": export_share,
                    "calculation_formula": (
                        "Sum positive original-ledger solar_export; export share = "
                        "total export / total solar_generated when available."
                    ),
                },
                action=(
                    "Review export timestamps against flexible campus demand and "
                    "evaluate direct-use or storage feasibility using separately "
                    "verified capacity, efficiency and cost data."
                ),
                priority="Medium",
                priority_reason="Positive solar export is directly recorded in the ledger.",
                assumptions=(
                    "Only original campus solar_export values are used.",
                    "Export is not counted as campus consumption or building allocation.",
                ),
                limitations=(
                    "No battery capacity, round-trip efficiency, costs, or dispatch "
                    "constraints are available; no savings are estimated.",
                ),
                trace_rows=positive_export.nlargest(
                    config.evidence_record_limit,
                    "parent_solar_export",
                ),
                quality_rows=positive_export,
                record_count=len(positive_export),
                config=config,
            )
        )

    complete_building_names = set(rows["building"].unique())
    expected_names = {building_config.name for building_config in DEFAULT_BUILDINGS}
    if expected_names.issubset(complete_building_names):
        intensities: dict[str, float] = {}
        valid_building_rows: dict[str, pd.DataFrame] = {}
        for name in expected_names:
            group = rows.loc[rows["building"].eq(name)]
            areas = group["floor_area_m2"].dropna().unique()
            energies = group["total_energy_kwh"]
            if (
                len(areas) == 1
                and float(areas[0]) > 0
                and not energies.empty
                and energies.notna().all()
            ):
                intensities[name] = float(energies.sum() / float(areas[0]))
                valid_building_rows[name] = group
        if len(intensities) == len(expected_names):
            median_intensity = float(pd.Series(intensities).median())
            if median_intensity > 0:
                for building_name in selected_buildings:
                    building_intensity = intensities.get(building_name)
                    if building_intensity is None:
                        continue
                    ratio = building_intensity / median_intensity
                    if ratio >= config.energy_intensity_ratio:
                        priority = "High" if ratio >= 1.5 else "Medium"
                        comparison_rows = valid_building_rows[building_name]
                        recs.append(
                            _recommendation(
                                rule_id="F",
                                scope=building_name,
                                title="Review simulated energy intensity",
                                condition=(
                                    f"Allocated period intensity is {building_intensity:,.3f} "
                                    f"kWh/m², {ratio:.2f}× the six-building median of "
                                    f"{median_intensity:,.3f} kWh/m²."
                                ),
                                evidence={
                                    "building_energy_kwh_per_m2": building_intensity,
                                    "six_building_median_kwh_per_m2": median_intensity,
                                    "building_to_median_ratio": ratio,
                                    "trigger_ratio_threshold": (
                                        config.energy_intensity_ratio
                                    ),
                                    "high_priority_ratio_threshold": 1.5,
                                    "comparison_building_count": len(intensities),
                                    "calculation_formula": (
                                        "sum(allocated total_energy_kwh) / simulated "
                                        "floor_area_m2; compare with median of six "
                                        "building intensities."
                                    ),
                                },
                                action=(
                                    "Use this signal to prioritize a walkthrough or "
                                    "energy audit; verify floor areas, allocation "
                                    "assumptions and actual building meter data first."
                                ),
                                priority=priority,
                                priority_reason=(
                                    f"Intensity ratio {ratio:.2f}× meets the "
                                    f"{config.energy_intensity_ratio:.2f}× trigger; "
                                    "High priority begins at 1.50×."
                                ),
                                assumptions=(
                                    "All six configured synthetic floor areas and "
                                    "allocations are used for this period comparison.",
                                ),
                                limitations=(
                                    "This is not a verified efficiency assessment. "
                                    "The building loads and floor areas are simulated.",
                                    "Differences in building function, occupancy and "
                                    "operating hours are not normalized.",
                                ),
                                trace_rows=comparison_rows.nlargest(
                                    config.evidence_record_limit,
                                    "energy_kwh_per_m2",
                                ),
                                quality_rows=comparison_rows,
                                record_count=len(comparison_rows),
                                config=config,
                            )
                        )

    quality_values = parent["parent_quality"].fillna("Unknown / missing").astype(str)
    flagged_mask = quality_values.isin(("interpolated", "estimated"))
    flagged_rows = parent.loc[flagged_mask].copy()
    flagged_count = int(flagged_mask.sum())
    flagged_share = flagged_count / len(parent) if len(parent) else 0.0
    if (
        flagged_count >= config.significant_quality_min_records
        and flagged_share >= config.significant_quality_share
    ):
        trace_order = flagged_rows.assign(
            _quality_rank=flagged_rows["parent_quality"].map(
                {"estimated": 0, "interpolated": 1}
            )
        ).sort_values(
            ["_quality_rank", "timestamp"],
            kind="mergesort",
        )
        recs.append(
            _recommendation(
                rule_id="G",
                scope="Campus-wide",
                title="Improve source metering and data completeness",
                condition=(
                    f"{flagged_count} of {len(parent)} parent records "
                    f"({flagged_share:.1%}) are interpolated or estimated."
                ),
                evidence={
                    "parent_record_count": len(parent),
                    "interpolated_or_estimated_record_count": flagged_count,
                    "interpolated_or_estimated_share": flagged_share,
                    "significant_quality_share_threshold": (
                        config.significant_quality_share
                    ),
                    "significant_quality_min_record_threshold": (
                        config.significant_quality_min_records
                    ),
                    "high_priority_estimated_share_threshold": 0.25,
                    "calculation_formula": (
                        "(interpolated parent records + estimated parent records) "
                        "/ all parent records in the reporting period"
                    ),
                },
                action=(
                    "Investigate the affected source intervals and improve meter "
                    "availability, communications and collection monitoring."
                ),
                priority=(
                    "High"
                    if quality_values.eq("estimated").sum() / len(parent) >= 0.25
                    else "Medium"
                ),
                priority_reason=(
                    f"Triggered at both ≥{config.significant_quality_min_records} "
                    f"records and ≥{config.significant_quality_share:.0%} of the "
                    "reporting period; High priority begins when estimated records "
                    "reach 25% of the period."
                ),
                assumptions=(
                    "The parent quality flag is the pipeline's worst source flag "
                    "for each campus hour.",
                ),
                limitations=(
                    "Quality flags describe source campus readings, not independent "
                    "building meters.",
                    "Interpolation and estimation do not establish the true missing "
                    "reading.",
                ),
                trace_rows=trace_order,
                quality_rows=flagged_rows,
                record_count=flagged_count,
                config=config,
            )
        )

    return recs
