"""Deterministic historical-baseline alerts for campus energy consumption."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from bisect import bisect_left
import math
from statistics import median
from typing import Any

import pandas as pd

from building_analytics import DEFAULT_BUILDINGS, allocate_building_energy
from recommendations import (
    DEFAULT_RECOMMENDATION_CONFIG,
    NIGHTTIME_HOURS,
)


ENTIRE_CAMPUS = "Entire Campus"
DEFAULT_ALERT_THRESHOLD_PERCENT = 20.0
HIGH_SEVERITY_THRESHOLD_PERCENT = 50.0
DEFAULT_MIN_HISTORY_SAMPLES = 3
DEFAULT_HISTORY_DAYS = 56

_BUILDING_NAMES = tuple(building.name for building in DEFAULT_BUILDINGS)


@dataclass(frozen=True)
class EnergyAlertConfig:
    """Thresholds for comparable-history energy anomaly detection."""

    threshold_percent: float = DEFAULT_ALERT_THRESHOLD_PERCENT
    high_severity_threshold_percent: float = HIGH_SEVERITY_THRESHOLD_PERCENT
    min_history_samples: int = DEFAULT_MIN_HISTORY_SAMPLES
    history_days: int = DEFAULT_HISTORY_DAYS


def _validate_config(config: EnergyAlertConfig) -> None:
    if not isinstance(config, EnergyAlertConfig):
        raise TypeError("config must be an EnergyAlertConfig.")
    if isinstance(config.threshold_percent, bool) or not isinstance(
        config.threshold_percent, (int, float)
    ):
        raise TypeError("threshold_percent must be a number from 10 to 50.")
    if not math.isfinite(float(config.threshold_percent)) or not (
        10 <= float(config.threshold_percent) <= 50
    ):
        raise ValueError("threshold_percent must be finite and between 10 and 50.")
    if isinstance(config.high_severity_threshold_percent, bool) or not isinstance(
        config.high_severity_threshold_percent, (int, float)
    ):
        raise TypeError("high_severity_threshold_percent must be numeric.")
    if (
        not math.isfinite(float(config.high_severity_threshold_percent))
        or float(config.high_severity_threshold_percent)
        < float(config.threshold_percent)
    ):
        raise ValueError(
            "high_severity_threshold_percent must be finite and at least "
            "threshold_percent."
        )
    if (
        isinstance(config.min_history_samples, bool)
        or not isinstance(config.min_history_samples, int)
        or config.min_history_samples < 1
    ):
        raise ValueError("min_history_samples must be a positive integer.")
    if (
        isinstance(config.history_days, bool)
        or not isinstance(config.history_days, int)
        or config.history_days < 1
    ):
        raise ValueError("history_days must be a positive integer.")


def _empty_result(
    *,
    scope: str,
    threshold_percent: float,
    status: str,
    reason: str | None = None,
    simulated: bool = False,
) -> dict[str, Any]:
    return {
        "scope": scope,
        "status": status,
        "reason": reason,
        "threshold_percent": float(threshold_percent),
        "medium_severity_threshold_percent": float(threshold_percent),
        "high_severity_threshold_percent": HIGH_SEVERITY_THRESHOLD_PERCENT,
        "min_history_samples": DEFAULT_MIN_HISTORY_SAMPLES,
        "history_days": DEFAULT_HISTORY_DAYS,
        "baseline_method": (
            "Median of prior observations from the same clock hour and "
            "weekday/weekend class, limited to the preceding 56 days."
        ),
        "simulated_building_allocations": simulated,
        "alerts": [],
        "evaluations": [],
        "selected_record_count": 0,
        "assessed_count": 0,
        "normal_count": 0,
        "insufficient_history_count": 0,
        "missing_reading_count": 0,
        "zero_baseline_count": 0,
        "limitations": [
            "The input ledger is synthetic demonstration data, not a real-time meter feed.",
            "Building consumption values are simulated allocations, not independent building meter readings.",
            "Occupancy, equipment schedules, weather, and essential-load context are not available.",
            "An alert identifies a statistical deviation; it does not establish a fault, waste, cause, or guaranteed savings.",
        ],
    }


def _as_numeric(series: pd.Series, column: str) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if (series.notna() & values.isna()).any():
        raise ValueError(f"{column} contains non-numeric values.")
    finite = values.notna() & values.map(math.isfinite)
    if (values.notna() & ~finite).any():
        raise ValueError(f"{column} contains non-finite values.")
    if values.lt(0).any():
        raise ValueError(f"{column} contains negative values.")
    return values.astype(float)


def _normalise_period(
    ledger: pd.DataFrame,
    reporting_period: pd.DataFrame | None,
) -> set[pd.Timestamp]:
    if reporting_period is None:
        return set(pd.to_datetime(ledger["timestamp"]).tolist())
    if not isinstance(reporting_period, pd.DataFrame):
        raise TypeError("reporting_period must be a pandas DataFrame or None.")
    if reporting_period.empty:
        return set()
    if "timestamp" not in reporting_period.columns:
        raise ValueError("reporting_period is missing the timestamp column.")
    timestamps = pd.to_datetime(reporting_period["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("reporting_period contains invalid timestamps.")
    return set(timestamps.tolist())


def _usable_advisor_action(
    row: Mapping[str, Any],
    scope: str,
    recommendations: Sequence[Mapping[str, Any]],
) -> tuple[str | None, str | None]:
    hour = pd.Timestamp(row["timestamp"]).hour
    diesel = row.get("diesel_kwh")
    grid = row.get("grid_kwh")
    intensity = row.get("carbon_intensity")
    solar_generated = row.get("solar_generated")

    candidates: list[str] = []
    if diesel is not None and diesel > 0:
        candidates.append("E")
    if hour in NIGHTTIME_HOURS:
        candidates.append("A")
    if grid is not None and grid > 0 and intensity is not None and intensity > 0:
        candidates.append("B")
    solar_start = DEFAULT_RECOMMENDATION_CONFIG.solar_window_start_hour
    solar_end = DEFAULT_RECOMMENDATION_CONFIG.solar_window_end_hour
    if (
        solar_generated is not None
        and solar_generated > 0
        and solar_start <= hour < solar_end
    ):
        candidates.append("C")

    for rule_id in candidates:
        for recommendation in recommendations:
            if recommendation.get("rule_id") != rule_id:
                continue
            recommendation_scope = recommendation.get("scope")
            if scope != ENTIRE_CAMPUS and recommendation_scope != scope:
                continue
            if rule_id == "B":
                evidence = recommendation.get("supporting_evidence", {})
                high_threshold = (
                    evidence.get("high_carbon_intensity_threshold_kg_per_kwh")
                    if isinstance(evidence, Mapping)
                    else None
                )
                try:
                    if high_threshold is None or float(intensity) < float(high_threshold):
                        continue
                except (TypeError, ValueError):
                    continue
            action = recommendation.get("suggested_action")
            if isinstance(action, str) and action.strip():
                return rule_id, action

    return (
        None,
        "Review the operating context, approved schedules, occupancy and meter record "
        "for this hour. Confirm essential and safety-related loads before changing "
        "equipment or schedules.",
    )


def detect_energy_alerts(
    ledger: pd.DataFrame,
    reporting_period: pd.DataFrame | None = None,
    *,
    building_allocations: pd.DataFrame | None = None,
    scope: str = ENTIRE_CAMPUS,
    threshold_percent: float = DEFAULT_ALERT_THRESHOLD_PERCENT,
    advisor_recommendations: Sequence[Mapping[str, Any]] = (),
    config: EnergyAlertConfig | None = None,
) -> dict[str, Any]:
    """Detect high hourly consumption against strictly prior comparable records.

    Expected use is the median of observations in the preceding ``history_days``
    with the same clock hour and weekday/weekend type. The current row and every
    future row are excluded before the median is calculated.
    """
    if not isinstance(ledger, pd.DataFrame):
        raise TypeError("ledger must be a pandas DataFrame.")
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("scope must be a non-empty selection.")
    if scope != ENTIRE_CAMPUS and scope not in _BUILDING_NAMES:
        raise ValueError(f"Unknown energy-alert scope: {scope!r}.")
    if config is not None and threshold_percent != DEFAULT_ALERT_THRESHOLD_PERCENT:
        raise ValueError("Pass threshold_percent or config, not both.")
    selected_config = config or EnergyAlertConfig(
        threshold_percent=float(threshold_percent)
    )
    _validate_config(selected_config)

    result = _empty_result(
        scope=scope,
        threshold_percent=float(selected_config.threshold_percent),
        status="ok",
        simulated=scope != ENTIRE_CAMPUS,
    )
    result["medium_severity_threshold_percent"] = float(
        selected_config.threshold_percent
    )
    result["high_severity_threshold_percent"] = float(
        selected_config.high_severity_threshold_percent
    )
    result["min_history_samples"] = selected_config.min_history_samples
    result["history_days"] = selected_config.history_days
    result["baseline_method"] = (
        "Median of the preceding "
        f"{selected_config.history_days} days of observations from the same clock "
        "hour and weekday/weekend class; current and future observations are excluded."
    )

    if ledger.empty:
        result.update(status="empty_period", reason="The source ledger contains no records.")
        return result
    if "timestamp" not in ledger.columns:
        raise ValueError("ledger is missing the timestamp column.")
    parent = ledger.copy()
    parent["timestamp"] = pd.to_datetime(parent["timestamp"], errors="coerce")
    if parent["timestamp"].isna().any():
        raise ValueError("ledger contains invalid timestamps.")
    if parent["timestamp"].duplicated().any():
        raise ValueError("ledger timestamps must be unique.")
    selected_timestamps = _normalise_period(parent, reporting_period)
    if not selected_timestamps:
        result.update(
            status="empty_period",
            reason="No records fall within the selected reporting period.",
        )
        return result

    if not isinstance(advisor_recommendations, Sequence) or isinstance(
        advisor_recommendations, (str, bytes)
    ):
        raise TypeError("advisor_recommendations must be a sequence of mappings.")
    if any(not isinstance(item, Mapping) for item in advisor_recommendations):
        raise TypeError("Each advisor recommendation must be a mapping.")

    if scope == ENTIRE_CAMPUS:
        if "consumption" not in parent.columns:
            result.update(
                status="unavailable",
                reason="The ledger has no campus consumption column.",
            )
            return result
        parent["alert_consumption_kwh"] = _as_numeric(
            parent["consumption"], "consumption"
        )
        for column in ("diesel_kwh", "grid_kwh", "carbon_intensity", "solar_generated"):
            if column in parent.columns:
                parent[column] = _as_numeric(parent[column], column)
    else:
        if building_allocations is None:
            try:
                building_allocations = allocate_building_energy(ledger)
            except (TypeError, ValueError, ArithmeticError) as error:
                result.update(
                    status="building_data_unavailable",
                    reason=f"Simulated building allocations are unavailable: {error}",
                )
                return result
        if not isinstance(building_allocations, pd.DataFrame):
            raise TypeError("building_allocations must be a pandas DataFrame.")
        required = {"timestamp", "building", "total_energy_kwh"}
        missing = sorted(required.difference(building_allocations.columns))
        if missing:
            result.update(
                status="building_data_unavailable",
                reason=f"Building allocations are missing required columns: {missing}.",
            )
            return result
        allocation_rows = building_allocations.loc[
            building_allocations["building"].eq(scope)
        ].copy()
        allocation_rows["timestamp"] = pd.to_datetime(
            allocation_rows["timestamp"], errors="coerce"
        )
        if allocation_rows["timestamp"].isna().any():
            raise ValueError("Building allocation timestamps must be valid.")
        if allocation_rows["timestamp"].duplicated().any():
            raise ValueError("Building allocations contain duplicate timestamps.")
        allocation_rows["alert_consumption_kwh"] = _as_numeric(
            allocation_rows["total_energy_kwh"], "total_energy_kwh"
        )
        keep = [
            column
            for column in (
                "timestamp",
                "alert_consumption_kwh",
                "source_id",
                "quality",
                "diesel_kwh",
                "grid_kwh",
                "carbon_intensity",
                "solar_generated",
            )
            if column in allocation_rows.columns
        ]
        parent_fields = [
            column
            for column in (
                "source_id",
                "quality",
                "diesel_kwh",
                "grid_kwh",
                "carbon_intensity",
                "solar_generated",
            )
            if column in parent.columns
        ]
        parent = allocation_rows.loc[:, keep].merge(
            parent.loc[:, ["timestamp", *parent_fields]],
            on="timestamp",
            how="left",
            suffixes=("", "_parent"),
            validate="one_to_one",
        )
        for column in parent_fields:
            parent_column = f"{column}_parent"
            if parent_column in parent.columns:
                if column not in parent.columns:
                    parent[column] = parent[parent_column]
                else:
                    parent[column] = parent[column].where(
                        parent[column].notna(), parent[parent_column]
                    )
                parent = parent.drop(columns=parent_column)
            if column in parent.columns and column not in ("source_id", "quality"):
                parent[column] = _as_numeric(parent[column], column)
        if "source_id" not in parent.columns:
            parent["source_id"] = pd.NA
        if "quality" not in parent.columns:
            parent["quality"] = pd.NA

    parent = parent.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    parent["hour"] = parent["timestamp"].dt.hour
    parent["day_type"] = parent["timestamp"].dt.weekday.map(
        lambda weekday: "weekend" if weekday >= 5 else "weekday"
    )
    parent["alert_consumption_kwh"] = _as_numeric(
        parent["alert_consumption_kwh"], "alert_consumption_kwh"
    )
    history = parent
    selected_rows = (
        parent.loc[parent["timestamp"].isin(selected_timestamps)].copy()
        if reporting_period is not None
        else parent.copy()
    )
    result["selected_record_count"] = len(selected_rows)
    if selected_rows.empty:
        result.update(
            status="empty_period",
            reason="No records fall within the selected reporting period and scope.",
        )
        return result

    # Pre-group valid historical values and timestamps for efficient strict-before
    # lookups. The binary-search end index always excludes the evaluated hour.
    history_groups: dict[
        tuple[str, int],
        tuple[list[pd.Timestamp], list[float]],
    ] = {}
    for (day_type, hour), group in parent.groupby(
        ["day_type", "hour"],
        sort=False,
    ):
        valid = group.loc[group["alert_consumption_kwh"].notna()]
        history_groups[(str(day_type), int(hour))] = (
            valid["timestamp"].tolist(),
            valid["alert_consumption_kwh"].astype(float).tolist(),
        )

    evaluations: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []
    normal_count = 0
    insufficient_count = 0
    missing_count = 0
    zero_baseline_count = 0

    for row in selected_rows.to_dict("records"):
        timestamp = pd.Timestamp(row["timestamp"])
        actual = row.get("alert_consumption_kwh")
        group_timestamps, group_values = history_groups.get(
            (str(row["day_type"]), timestamp.hour),
            ([], []),
        )
        history_end = bisect_left(group_timestamps, timestamp)
        history_start = bisect_left(
            group_timestamps,
            timestamp - timedelta(days=selected_config.history_days),
            0,
            history_end,
        )
        baseline_values = group_values[history_start:history_end]
        expected = (
            float(median(baseline_values))
            if len(baseline_values) >= selected_config.min_history_samples
            else None
        )
        sample_count = int(len(baseline_values))
        source_id = row.get("source_id")
        if pd.isna(source_id):
            source_id = "Unknown / missing"
        quality = row.get("quality")
        if pd.isna(quality) or not str(quality).strip():
            quality = "Unknown / missing"
        base_evaluation: dict[str, Any] = {
            "scope": scope,
            "timestamp": timestamp,
            "day_type": row["day_type"],
            "actual_consumption_kwh": (
                float(actual) if pd.notna(actual) else None
            ),
            "expected_consumption_kwh": expected,
            "alert_threshold_kwh": (
                expected * (1 + selected_config.threshold_percent / 100)
                if expected is not None
                else None
            ),
            "baseline_sample_count": sample_count,
            "source_id": str(source_id),
            "quality": str(quality),
            "status": "assessed",
        }
        if pd.isna(actual):
            missing_count += 1
            base_evaluation["status"] = "missing_reading"
            evaluations.append(base_evaluation)
            continue
        if expected is None:
            insufficient_count += 1
            base_evaluation["status"] = "insufficient_history"
            evaluations.append(base_evaluation)
            continue
        if expected <= 0:
            zero_baseline_count += 1
            base_evaluation["status"] = "zero_baseline"
            evaluations.append(base_evaluation)
            continue

        deviation = (float(actual) - expected) / expected * 100
        excess = float(actual) - expected
        base_evaluation["percentage_deviation"] = deviation
        base_evaluation["excess_consumption_kwh"] = max(0.0, excess)
        if deviation < selected_config.threshold_percent:
            normal_count += 1
            base_evaluation["status"] = "normal"
            evaluations.append(base_evaluation)
            continue

        severity = (
            "High"
            if deviation >= selected_config.high_severity_threshold_percent
            else "Medium"
        )
        rule_id, recommendation = _usable_advisor_action(
            row,
            scope,
            advisor_recommendations,
        )
        reason = (
            f"Recorded use was {float(actual):,.2f} kWh, "
            f"{deviation:.1f}% above the {expected:,.2f} kWh median of "
            f"{sample_count} prior comparable observations."
        )
        alert = {
            **base_evaluation,
            "status": "alert",
            "excess_consumption_kwh": max(0.0, excess),
            "percentage_deviation": deviation,
            "severity": severity,
            "reason": reason,
            "actionable_recommendation": recommendation,
            "advisor_rule_id": rule_id,
            "baseline_sample_timestamps": [
                value.strftime("%Y-%m-%d %H:%M")
                for value in group_timestamps[history_start:history_end]
            ],
            "limitations": [
                "The expected value is a historical median, not a target or engineering estimate.",
                "A statistical deviation does not identify an appliance, fault, waste, or cause.",
                "Building-level consumption is a simulated allocation, not an independently measured meter reading."
                if scope != ENTIRE_CAMPUS
                else "Campus totals do not identify which building or equipment caused the deviation.",
                "Campus and building alerts may describe the same parent ledger hour and must not be added across scopes.",
                "No guaranteed energy, financial, or emissions savings are inferred.",
            ],
        }
        alerts.append(alert)
        evaluations.append(base_evaluation)

    alerts.sort(
        key=lambda alert: (
            -float(alert["percentage_deviation"]),
            pd.Timestamp(alert["timestamp"]),
            str(alert["scope"]),
        )
    )
    result.update(
        status="ok",
        alerts=alerts,
        evaluations=evaluations,
        assessed_count=normal_count + len(alerts),
        normal_count=normal_count,
        insufficient_history_count=insufficient_count,
        missing_reading_count=missing_count,
        zero_baseline_count=zero_baseline_count,
    )
    if not alerts and insufficient_count and not normal_count:
        result["reason"] = "Historical comparisons are insufficient to classify this period."
    elif not alerts and not normal_count:
        result["reason"] = "No usable comparisons were available for the selected period."
    return result
