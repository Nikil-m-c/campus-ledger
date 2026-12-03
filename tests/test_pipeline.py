"""Tests for validation and emission calculations."""

from __future__ import annotations

import pandas as pd
import pytest

from pipeline import (
    calculate_hourly_values,
    fill_missing_hours,
    validate_solar_balance,
)


def test_emissions_and_solar_calculation() -> None:
    """Grid, diesel, and solar values follow the required formulas."""
    timestamps = pd.date_range("2026-01-01", periods=1, freq="h")
    solar = pd.DataFrame({"timestamp": timestamps, "solar_generated": [30.0], "quality": ["measured"], "source_id": ["solar.csv:row_1"]})
    grid = pd.DataFrame({"timestamp": timestamps, "grid_kwh": [100.0], "quality": ["measured"], "source_id": ["grid.csv:row_1"]})
    diesel = pd.DataFrame({"timestamp": timestamps, "diesel_kwh": [10.0], "quality": ["measured"], "source_id": ["diesel.csv:row_1"]})
    carbon = pd.DataFrame({"timestamp": timestamps, "carbon_intensity": [0.5]})
    result = calculate_hourly_values(solar, grid, diesel, carbon)
    assert result.loc[0, "solar_self"] == 30.0
    assert result.loc[0, "solar_export"] == 0.0
    assert result.loc[0, "emissions_kg"] == pytest.approx(57.0)


def test_solar_must_balance() -> None:
    """An unbalanced solar row raises an error."""
    frame = pd.DataFrame({"timestamp": ["2026-01-01"], "solar_generated": [30.0], "solar_self": [20.0], "solar_export": [5.0]})
    with pytest.raises(ValueError, match="Solar balance failed"):
        validate_solar_balance(frame)


def test_short_gap_is_interpolated() -> None:
    """A missing run of two hours is interpolated."""
    timestamps = pd.date_range("2026-01-01", periods=5, freq="h")
    frame = pd.DataFrame({
        "timestamp": timestamps,
        "value": [10.0, 10.0, None, None, 30.0],
        "source_id": ["test.csv:row_1"] * 5,
    })
    result = fill_missing_hours(frame, "value", "test.csv")
    assert result.loc[2, "quality"] == "interpolated"
    assert result.loc[3, "quality"] == "interpolated"
    assert result.loc[2, "value"] == pytest.approx(16.666666, abs=0.001)


def test_long_gap_is_estimated() -> None:
    """A missing run longer than three hours uses a hourly average."""
    timestamps = pd.date_range("2026-01-01", periods=72, freq="h")
    values = [float(timestamp.hour + 1) for timestamp in timestamps]
    missing_positions = range(50, 54)
    for position in missing_positions:
        values[position] = None

    frame = pd.DataFrame({
        "timestamp": timestamps,
        "value": values,
        "source_id": [f"test.csv:row_{index + 1}" for index in range(len(timestamps))],
    })
    result = fill_missing_hours(frame, "value", "test.csv")

    filled = result.iloc[list(missing_positions)]
    assert filled["quality"].tolist() == ["estimated"] * 4
    assert filled["value"].tolist() == pytest.approx([3.0, 4.0, 5.0, 6.0])


def test_real_reading_is_measured() -> None:
    """An existing reading keeps the measured quality flag."""
    timestamps = pd.date_range("2026-01-01", periods=3, freq="h")
    frame = pd.DataFrame({
        "timestamp": timestamps,
        "value": [10.0, 20.0, 30.0],
        "source_id": ["test.csv:row_1", "test.csv:row_2", "test.csv:row_3"],
    })
    result = fill_missing_hours(frame, "value", "test.csv")
    assert set(result["quality"]) == {"measured"}
