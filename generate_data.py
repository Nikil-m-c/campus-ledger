"""Generate raw 30-day campus energy CSV files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
START = "2026-01-01"
RAW_FILES = ("solar.csv", "grid.csv", "diesel.csv")


def _timestamps(start: str, periods: int, frequency: str) -> pd.DatetimeIndex:
    """Create a range of timestamps for one raw data source."""
    return pd.date_range(start=start, periods=periods, freq=frequency)


def _delete_rows(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    deletion_rate: float = 0.05,
) -> pd.DataFrame:
    """Delete about 5% of rows, including several short runs of missing rows."""
    result = frame.copy()
    delete_count = int(round(len(result) * deletion_rate))

    deleted: set[int] = set()
    while len(deleted) < delete_count:
        index = int(rng.integers(0, len(result)))
        run_length = int(rng.integers(4, 7))
        for offset in range(run_length):
            candidate = index + offset
            if candidate < len(result) and len(deleted) < delete_count:
                deleted.add(candidate)

        if len(deleted) < delete_count:
            remaining = [
                position
                for position in range(len(result))
                if position not in deleted
            ]
            if remaining:
                sample_count = min(delete_count - len(deleted), 3)
                deleted.update(rng.choice(remaining, size=sample_count, replace=False).tolist())

    return result.drop(index=sorted(deleted)).reset_index(drop=True)


def generate_solar(start: str = START, seed: int = SEED) -> pd.DataFrame:
    """Generate 30 days of 15-minute solar readings."""
    rng = np.random.default_rng(seed)
    timestamps = _timestamps(start, 30 * 24 * 4, "15min")
    hours = timestamps.hour + timestamps.minute / 60.0
    noon_curve = np.exp(-0.5 * ((hours - 12.0) / 4.2) ** 2)
    solar = 15.0 * noon_curve + rng.normal(0.0, 0.35, len(timestamps))
    solar = np.maximum(solar, 0.0)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "solar_generated_kwh": solar.round(3),
        }
    )


def generate_grid(start: str = START, seed: int = SEED) -> pd.DataFrame:
    """Generate 30 days of 30-minute grid readings."""
    rng = np.random.default_rng(seed + 1)
    timestamps = _timestamps(start, 30 * 24 * 2, "30min")
    hours = timestamps.hour + timestamps.minute / 60.0
    evening_peak = 55.0 + 35.0 * np.exp(-0.5 * ((hours - 19.0) / 3.5) ** 2)
    noon_low = 18.0 * np.exp(-0.5 * ((hours - 12.0) / 2.8) ** 2)
    grid = evening_peak - noon_low + rng.normal(0.0, 4.0, len(timestamps))
    grid = np.maximum(grid, 5.0)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "grid_kwh": grid.round(3),
        }
    )


def generate_diesel(start: str = START, seed: int = SEED) -> pd.DataFrame:
    """Generate 30 days of hourly diesel readings with 2-3 outage periods."""
    rng = np.random.default_rng(seed + 2)
    timestamps = _timestamps(start, 30 * 24, "h")
    diesel = np.zeros(len(timestamps))

    outage_starts = rng.choice(
        np.arange(24, len(timestamps) - 24),
        size=3,
        replace=False,
    )
    for outage_start in outage_starts:
        duration = int(rng.integers(2, 5))
        diesel[outage_start : outage_start + duration] = rng.uniform(
            8.0, 15.0, duration
        )

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "diesel_kwh": diesel.round(3),
        }
    )


def generate_carbon_intensity(start: str = START, seed: int = SEED) -> pd.DataFrame:
    """Generate hourly carbon intensity, lower around noon and higher in evening."""
    rng = np.random.default_rng(seed + 3)
    timestamps = _timestamps(start, 30 * 24, "h")
    hours = timestamps.hour + timestamps.minute / 60.0
    evening = 0.90 - 0.28 * np.exp(-0.5 * ((hours - 12.0) / 3.0) ** 2)
    evening = evening + 0.07 * np.exp(-0.5 * ((hours - 20.0) / 3.0) ** 2)
    intensity = evening + rng.normal(0.0, 0.018, len(timestamps))
    intensity = np.clip(intensity, 0.5, 0.9)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "carbon_intensity": intensity.round(3),
        }
    )


def save_raw_data(
    data_dir: str | Path = "data",
    start: str = START,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """Generate, sparsify, and save the four raw CSV files."""
    directory = Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)

    frames = {
        "solar.csv": generate_solar(start=start, seed=seed),
        "grid.csv": generate_grid(start=start, seed=seed),
        "diesel.csv": generate_diesel(start=start, seed=seed),
    }
    rng = np.random.default_rng(seed + 10)

    saved: dict[str, pd.DataFrame] = {}
    for filename, frame in frames.items():
        raw = _delete_rows(frame, rng)
        raw.to_csv(directory / filename, index=False)
        saved[filename] = raw

    carbon = generate_carbon_intensity(start=start, seed=seed)
    carbon.to_csv(directory / "carbon_intensity.csv", index=False)
    saved["carbon_intensity.csv"] = carbon
    return saved


def generate_campus_data(
    start: str = START,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """Generate all raw campus data DataFrames without applying quality flags."""
    return save_raw_data(start=start, seed=seed)


if __name__ == "__main__":
    generated = save_raw_data()
    counts = ", ".join(f"{name}={len(frame)}" for name, frame in generated.items())
    print(f"Saved raw CSV files in data/ ({counts})")
