"""Tests for ledger creation, validation, and tamper detection."""

from __future__ import annotations

import pandas as pd
import pytest

from ledger import (
    GENESIS_HASH,
    append_hash_chain,
    build_ledger,
    calculate_hash,
    load_signing_key,
    sign_ledger_head,
    verify_chain,
    verify_ledger_signature,
    verify_hash_chain,
)

TEST_SIGNING_KEY = bytes.fromhex(
    "0123456789abcdef0123456789abcdef"
    "0123456789abcdef0123456789abcdef"
)


def make_ledger_data(rows: int = 12) -> pd.DataFrame:
    """Create realistic hourly campus records for ledger tests."""
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="h")
    solar_generated = [float(index % 5) for index in range(rows)]
    solar_self = [min(value, 20.0) for value in solar_generated]
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "source_id": [f"solar.csv:row_{index + 1}" for index in range(rows)],
            "grid_kwh": [80.0 + index for index in range(rows)],
            "diesel_kwh": [0.0 if index % 4 else 2.5 for index in range(rows)],
            "solar_generated": solar_generated,
            "solar_self": solar_self,
            "solar_export": [
                generated - self_use
                for generated, self_use in zip(solar_generated, solar_self)
            ],
            "carbon_intensity": [0.55 + (index % 4) * 0.05 for index in range(rows)],
            "emissions_kg": [45.0 + index for index in range(rows)],
            "quality": ["measured"] * rows,
        }
    )


def test_clean_ledger_is_valid() -> None:
    """A complete chain has no broken index."""
    ledger = build_ledger(make_ledger_data())

    assert ledger.loc[0, "prev_hash"] == GENESIS_HASH
    assert verify_chain(ledger) == {
        "valid": True,
        "first_broken_index": None,
        "reason": "",
    }
    assert verify_hash_chain(ledger)


def test_modified_value_reports_hash_mismatch() -> None:
    """Changing row data without updating its hash is detected at that row."""
    ledger = build_ledger(make_ledger_data())
    ledger.loc[10, "grid_kwh"] += 1.0

    result = verify_chain(ledger)
    assert result["first_broken_index"] == 10
    assert result["reason"] == "hash mismatch"


def test_rehashed_value_breaks_following_link() -> None:
    """Rehashing an edited row leaves the next row's link broken."""
    ledger = build_ledger(make_ledger_data())
    ledger.loc[10, "grid_kwh"] += 1.0
    row = ledger.iloc[10].to_dict()
    ledger.loc[10, "hash"] = calculate_hash(row, ledger.loc[10, "prev_hash"])

    result = verify_chain(ledger)
    assert result["first_broken_index"] == 11
    assert result["reason"] == "broken link"


def test_deleting_middle_row_reports_next_row_index() -> None:
    """Deleting a middle row breaks the following stored previous-hash link."""
    ledger = build_ledger(make_ledger_data())
    deleted_index = 5
    shortened = ledger.drop(index=deleted_index).reset_index(drop=True)

    result = verify_chain(shortened)
    assert result["first_broken_index"] == deleted_index
    assert result["reason"] == "broken link"


@pytest.mark.parametrize("source_id", [None, "", "   "])
def test_missing_or_blank_source_id_is_rejected(source_id: object) -> None:
    """Missing, empty, and whitespace-only source identifiers are invalid."""
    frame = make_ledger_data(rows=1)
    frame.loc[0, "source_id"] = source_id

    with pytest.raises(ValueError, match="source_id"):
        append_hash_chain(frame)


def test_building_same_input_twice_is_deterministic() -> None:
    """Identical input data produces identical hashes and stable ordering."""
    frame = make_ledger_data()
    shuffled = frame.iloc[::-1].reset_index(drop=True)

    first = build_ledger(shuffled)
    second = build_ledger(shuffled)

    assert first["timestamp"].is_monotonic_increasing
    assert first["hash"].tolist() == second["hash"].tolist()
    assert first["hash"].is_unique


def test_csv_round_trip_preserves_hash_chain(tmp_path) -> None:
    """CSV serialization preserves verification and deterministic hashes."""
    in_memory = build_ledger(make_ledger_data())
    csv_path = tmp_path / "ledger.csv"
    in_memory.to_csv(csv_path, index=False)
    reloaded = pd.read_csv(
        csv_path,
        parse_dates=["timestamp"],
        float_precision="round_trip",
    )

    verification = verify_chain(reloaded)
    assert verification["valid"] is True
    assert verification["first_broken_index"] is None

    rebuilt = build_ledger(reloaded)
    assert rebuilt["hash"].tolist() == in_memory["hash"].tolist()


def test_valid_ledger_signature_verifies() -> None:
    """A valid ledger head signature verifies with the signing key."""
    ledger = build_ledger(make_ledger_data())
    signature = sign_ledger_head(ledger, TEST_SIGNING_KEY)

    assert signature["algorithm"] == "HMAC-SHA256"
    assert verify_ledger_signature(ledger, signature, TEST_SIGNING_KEY)


def test_empty_ledger_cannot_be_signed() -> None:
    """Signing an empty ledger raises a clear error."""
    empty_ledger = pd.DataFrame(columns=["hash"])

    with pytest.raises(ValueError, match="empty ledger"):
        sign_ledger_head(empty_ledger, TEST_SIGNING_KEY)


def test_missing_signing_key_is_rejected() -> None:
    """An absent LEDGER_KEY value is rejected."""
    with pytest.raises(ValueError, match="LEDGER_KEY is required"):
        load_signing_key({})


@pytest.mark.parametrize(
    "key_text",
    [
        "",
        "   ",
        "g" * 64,
        "ab" * 31,
        "ab" * 33,
    ],
)
def test_blank_malformed_or_wrong_sized_signing_key_is_rejected(
    key_text: str,
) -> None:
    """Blank, malformed, and incorrectly sized signing keys are rejected."""
    with pytest.raises(ValueError, match="LEDGER_KEY"):
        load_signing_key({"LEDGER_KEY": key_text})


def test_changed_ledger_head_does_not_verify_original_signature() -> None:
    """A changed final hash does not match the originally signed head."""
    ledger = build_ledger(make_ledger_data())
    signature = sign_ledger_head(ledger, TEST_SIGNING_KEY)
    changed_head = ledger.copy()
    changed_head.loc[changed_head.index[-1], "hash"] = "f" * 64

    assert not verify_ledger_signature(
        changed_head,
        signature,
        TEST_SIGNING_KEY,
    )


def test_rebuilt_chain_after_tampering_does_not_verify_original_signature() -> None:
    """Rebuilding a valid chain after tampering still changes its signed head."""
    original_data = make_ledger_data()
    original_ledger = build_ledger(original_data)
    original_signature = sign_ledger_head(original_ledger, TEST_SIGNING_KEY)

    tampered_data = original_data.copy()
    tampered_data.loc[4, "grid_kwh"] += 1.0
    rebuilt_ledger = build_ledger(tampered_data)

    assert verify_chain(rebuilt_ledger)["valid"] is True
    assert not verify_ledger_signature(
        rebuilt_ledger,
        original_signature,
        TEST_SIGNING_KEY,
    )


def test_different_key_cannot_verify_signature() -> None:
    """An HMAC generated with one key fails verification with another."""
    ledger = build_ledger(make_ledger_data())
    signature = sign_ledger_head(ledger, TEST_SIGNING_KEY)
    different_key = bytes.fromhex("fedcba9876543210" * 4)

    assert not verify_ledger_signature(ledger, signature, different_key)
