"""Validate, resample, and calculate the hourly campus carbon ledger."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import pandas as pd

from ledger import (
    build_ledger,
    load_signing_key,
    sign_ledger_head,
    verify_chain,
)


QUALITY_FLAGS = {"measured", "interpolated", "estimated"}


def load_raw_csv(path: str | Path, value_column: str) -> pd.DataFrame:
    """Load one raw CSV and return timestamp plus its reading column."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {data_path}")

    frame = pd.read_csv(data_path)
    required = {"timestamp", value_column}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns in {data_path.name}: {missing}")

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    values = pd.to_numeric(frame[value_column], errors="coerce")
    if values.isna().any():
        raise ValueError(f"{value_column} contains missing or invalid values")
    if (values < 0).any():
        raise ValueError(f"{value_column} cannot contain negative values")
    frame[value_column] = values

    frame["raw_row"] = frame.index + 1
    return frame


def resample_hourly(
    raw: pd.DataFrame,
    value_column: str,
    source_filename: str,
    expected_per_hour: int = 1,
) -> pd.DataFrame:
    """Sum a raw source to hourly values and mark incomplete hours missing."""
    frame = raw.set_index("timestamp").sort_index()
    hourly_values = frame[value_column].resample("h").sum(min_count=1)

    result = hourly_values.rename(value_column).to_frame()
    result["source_id"] = ""
    for timestamp in result.index:
        exact = frame.loc[
            (frame.index >= timestamp) & (frame.index < timestamp + pd.Timedelta(hours=1))
        ]
        interval_minutes = 60 // expected_per_hour
        expected_timestamps = pd.date_range(
            start=timestamp,
            periods=expected_per_hour,
            freq=f"{interval_minutes}min",
        )
        if exact.index.equals(expected_timestamps):
            row_numbers = exact["raw_row"].tolist()
            result.at[timestamp, "source_id"] = (
                f"{source_filename}:row_" + ",".join(str(number) for number in row_numbers)
            )
        else:
            result.at[timestamp, value_column] = float("nan")
    return result.reset_index()


def gap_length(series: pd.Series, timestamp: pd.Timestamp) -> int:
    """Return the number of consecutive missing hours containing timestamp."""
    missing = series.isna()
    position = series.index.get_loc(timestamp)
    start = position
    end = position
    while start > 0 and bool(missing.iloc[start - 1]):
        start -= 1
    while end + 1 < len(series) and bool(missing.iloc[end + 1]):
        end += 1
    return end - start + 1


def fill_missing_hours(
    frame: pd.DataFrame,
    value_column: str,
    source_filename: str,
) -> pd.DataFrame:
    """Fill missing hourly values and assign quality based on actual treatment."""
    result = frame.copy().sort_values("timestamp").reset_index(drop=True)
    result["timestamp"] = pd.to_datetime(result["timestamp"])
    result = result.set_index("timestamp")

    result["quality"] = "measured"
    hour_average = result[value_column].groupby(result.index.hour).mean()
    short_values = result[value_column].copy()
    original_missing = result[value_column].isna()

    position = 0
    while position < len(result):
        if not bool(original_missing.iloc[position]):
            position += 1
            continue

        gap_start = position
        while position + 1 < len(result) and bool(original_missing.iloc[position + 1]):
            position += 1
        gap_end = position
        gap_length_value = gap_end - gap_start + 1

        for index in range(gap_start, gap_end + 1):
            timestamp = result.index[index]
            if gap_length_value <= 3:
                neighbors = [i for i in range(len(result)) if not bool(original_missing.iloc[i])]
                if neighbors:
                    before = max((i for i in neighbors if i < gap_start), default=None)
                    after = min((i for i in neighbors if i > gap_end), default=None)
                    if before is not None and after is not None:
                        start_value = float(result[value_column].iloc[before])
                        end_value = float(result[value_column].iloc[after])
                        fraction = (index - before) / (after - before)
                        short_values.iloc[index] = start_value + fraction * (end_value - start_value)
                    elif before is not None:
                        short_values.iloc[index] = result[value_column].iloc[before]
                    elif after is not None:
                        short_values.iloc[index] = result[value_column].iloc[after]
                result.at[timestamp, "quality"] = "interpolated"
            else:
                average = hour_average.get(timestamp.hour)
                if pd.isna(average):
                    raise ValueError(
                        f"Cannot estimate {value_column} at {timestamp}: no real hourly average"
                    )
                short_values.iloc[index] = average
                result.at[timestamp, "quality"] = "estimated"
        position += 1

    result[value_column] = short_values

    for timestamp in result.index:
        if result.at[timestamp, "quality"] != "measured":
            result.at[timestamp, "source_id"] = (
                f"{source_filename}:{result.at[timestamp, 'quality']}"
            )

    return result.reset_index()


def validate_solar_balance(
    frame: pd.DataFrame,
    tolerance: float = 1e-6,
) -> pd.DataFrame:
    """Return a copy marked with invalid solar balances and raise on mismatch."""
    required = {"solar_generated", "solar_self", "solar_export"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing solar balance columns: {missing}")

    result = frame.copy()
    difference = (
        result["solar_generated"] - result["solar_self"] - result["solar_export"]
    ).abs()
    invalid = difference > tolerance
    result["solar_balance_valid"] = ~invalid
    if invalid.any():
        bad_timestamps = result.loc[invalid, "timestamp"].tolist()
        raise ValueError(f"Solar balance failed at: {bad_timestamps}")
    return result


def calculate_hourly_values(
    solar: pd.DataFrame,
    grid: pd.DataFrame,
    diesel: pd.DataFrame,
    carbon: pd.DataFrame,
) -> pd.DataFrame:
    """Merge three sources and carbon intensity, then calculate ledger values."""
    solar = solar.rename(
        columns={
            "source_id": "solar_source_id",
            "quality": "solar_quality",
        }
    )
    grid = grid.rename(
        columns={
            "source_id": "grid_source_id",
            "quality": "grid_quality",
        }
    )
    diesel = diesel.rename(
        columns={
            "source_id": "diesel_source_id",
            "quality": "diesel_quality",
        }
    )

    merged = (
        solar.merge(grid, on="timestamp", how="outer", validate="one_to_one")
        .merge(diesel, on="timestamp", how="outer", validate="one_to_one")
        .merge(carbon, on="timestamp", how="left", validate="many_to_one")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    for column in ("solar_generated", "grid_kwh", "diesel_kwh"):
        if column not in merged.columns:
            raise ValueError(f"Missing required merged column: {column}")
    if "carbon_intensity" not in merged.columns:
        raise ValueError("Missing required merged column: carbon_intensity")
    if merged["carbon_intensity"].isna().any():
        raise ValueError("Missing carbon intensity for an hourly ledger row")

    merged["campus_demand_share"] = (
        merged["grid_kwh"] + merged["diesel_kwh"]
    )
    merged["solar_self"] = (
        merged[["solar_generated", "campus_demand_share"]].min(axis=1)
    )
    merged["solar_export"] = merged["solar_generated"] - merged["solar_self"]
    merged["consumption"] = (
        merged["solar_self"] + merged["grid_kwh"] + merged["diesel_kwh"]
    )
    merged["renewable_share"] = (
        merged["solar_self"] / merged["consumption"]
    ).fillna(0.0)
    merged["emissions_kg"] = (
        merged["grid_kwh"] * merged["carbon_intensity"]
        + merged["diesel_kwh"] * 0.7
    )
    merged["source_id"] = (
        merged["solar_source_id"].fillna("")
        + "|"
        + merged["grid_source_id"].fillna("")
        + "|"
        + merged["diesel_source_id"].fillna("")
    )
    quality_rank = {"measured": 0, "interpolated": 1, "estimated": 2}
    merged["quality"] = merged[
        ["solar_quality", "grid_quality", "diesel_quality"]
    ].fillna("measured").apply(
        lambda row: max(row.tolist(), key=lambda value: quality_rank.get(value, 0)),
        axis=1,
    )
    return validate_solar_balance(merged)


def process_data(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load raw CSVs, fill gaps, and build the hourly ledger."""
    directory = Path(data_dir)

    solar_raw = load_raw_csv(directory / "solar.csv", "solar_generated_kwh")
    grid_raw = load_raw_csv(directory / "grid.csv", "grid_kwh")
    diesel_raw = load_raw_csv(directory / "diesel.csv", "diesel_kwh")
    carbon = load_raw_csv(directory / "carbon_intensity.csv", "carbon_intensity")

    full_hours = pd.date_range(
        start=pd.Timestamp("2026-01-01"),
        periods=30 * 24,
        freq="h",
    )

    solar = resample_hourly(solar_raw, "solar_generated_kwh", "solar.csv", 4)
    grid = resample_hourly(grid_raw, "grid_kwh", "grid.csv", 2)
    diesel = resample_hourly(diesel_raw, "diesel_kwh", "diesel.csv", 1)
    solar = solar.rename(columns={"solar_generated_kwh": "solar_generated"})

    solar = solar.set_index("timestamp").reindex(full_hours).rename_axis("timestamp").reset_index()
    grid = grid.set_index("timestamp").reindex(full_hours).rename_axis("timestamp").reset_index()
    diesel = diesel.set_index("timestamp").reindex(full_hours).rename_axis("timestamp").reset_index()

    solar = fill_missing_hours(solar, "solar_generated", "solar.csv")
    grid = fill_missing_hours(grid, "grid_kwh", "grid.csv")
    diesel = fill_missing_hours(diesel, "diesel_kwh", "diesel.csv")

    carbon = carbon.set_index("timestamp").reindex(full_hours).rename_axis("timestamp").reset_index()
    carbon = carbon[["timestamp", "carbon_intensity", "raw_row"]]
    carbon["source_id"] = carbon["raw_row"].apply(
        lambda row_number: (
            f"carbon_intensity.csv:row_{int(row_number)}"
            if pd.notna(row_number)
            else ""
        )
    )
    carbon = fill_missing_hours(
        carbon[["timestamp", "carbon_intensity", "source_id"]],
        "carbon_intensity",
        "carbon_intensity.csv",
    )
    carbon = carbon[["timestamp", "carbon_intensity"]]
    return calculate_hourly_values(solar, grid, diesel, carbon)


def load_and_process(path: str | Path = "data") -> pd.DataFrame:
    """Backward-compatible wrapper for processing the raw data directory."""
    return process_data(path)


def write_signature_atomically(
    path: Path,
    signature_data: dict[str, str],
) -> None:
    """Write signature JSON through a temporary file in the same directory."""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(signature_data, temporary_file, indent=2, sort_keys=True)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def main() -> None:
    """Process data, save the ledger, and sign its verified head."""
    project_dir = Path(__file__).resolve().parent
    data_dir = project_dir / "data"
    output_path = data_dir / "campus_energy.csv"
    ledger_path = data_dir / "ledger.csv"
    signature_path = data_dir / "ledger_head.sig"

    result = process_data(data_dir).round(6)
    ledger = build_ledger(result)
    verification = verify_chain(ledger)
    if not verification["valid"]:
        raise RuntimeError(
            "Refusing to sign an invalid ledger: "
            f"first_broken_index={verification['first_broken_index']}, "
            f"reason={verification['reason']}"
        )

    signing_key = load_signing_key()
    signature_data = sign_ledger_head(ledger, signing_key)

    result.to_csv(output_path, index=False)
    ledger.to_csv(ledger_path, index=False)
    write_signature_atomically(signature_path, signature_data)

    quality_counts = (
        result["quality"]
        .value_counts()
        .reindex(["measured", "interpolated", "estimated"], fill_value=0)
    )
    print(f"Saved {len(result)} rows to {output_path}")
    print(
        "Quality counts: "
        + ", ".join(f"{quality}={count}" for quality, count in quality_counts.items())
    )
    print(
        "Ledger verification: "
        f"valid={verification['valid']}, "
        f"first_broken_index={verification['first_broken_index']}, "
        f"reason={verification['reason']!r}"
    )
    print(f"Ledger head signature saved to {signature_path}")


if __name__ == "__main__":
    main()
