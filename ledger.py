"""Immutable-style SHA-256 hash chain helpers for ledger entries."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from collections.abc import Mapping

import numpy as np
import pandas as pd


GENESIS_HASH = "0" * 64
SIGNATURE_ALGORITHM = "HMAC-SHA256"


def canonical_record(record: dict[str, object]) -> str:
    """Convert a record to a stable JSON string for hashing."""
    payload = {
        key: _canonical_value(key, value)
        for key, value in record.items()
        if key not in {"prev_hash", "hash"}
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _canonical_value(key: str, value: object) -> object:
    """Normalize scalar values so CSV round trips preserve their hash input."""
    if isinstance(value, np.generic):
        value = value.item()

    if value is None or (isinstance(value, str) and value == ""):
        return None
    if bool(pd.isna(value)):
        return None
    if key == "timestamp":
        return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def calculate_hash(record: dict[str, object], prev_hash: str = GENESIS_HASH) -> str:
    """Calculate SHA-256(prev_hash + canonical record)."""
    encoded = f"{prev_hash}{canonical_record(record)}".encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def append_hash_chain(
    frame: pd.DataFrame,
    genesis_hash: str = GENESIS_HASH,
) -> pd.DataFrame:
    """Append prev_hash and hash columns to each ledger row."""
    if frame is None:
        raise ValueError("Ledger DataFrame cannot be None")
    if "source_id" not in frame.columns:
        raise ValueError("Ledger records must include source_id")
    invalid_source_ids = frame["source_id"].map(
        lambda value: not isinstance(value, str) or not value.strip()
    )
    if invalid_source_ids.any():
        raise ValueError("Every ledger record must have a non-empty source_id")
    if frame.empty:
        return frame.assign(prev_hash=pd.Series(dtype="object"), hash=pd.Series(dtype="object"))

    result = frame.copy()
    prev_hash = genesis_hash
    previous_hashes: list[str] = []
    hashes: list[str] = []

    for _, row in result.iterrows():
        record = row.to_dict()
        record_hash = calculate_hash(record, prev_hash)
        previous_hashes.append(prev_hash)
        hashes.append(record_hash)
        prev_hash = record_hash

    result["prev_hash"] = previous_hashes
    result["hash"] = hashes
    return result


def create_hash_chain(frame: pd.DataFrame) -> pd.DataFrame:
    """Create a hash chain; convenience name for append_hash_chain."""
    return append_hash_chain(frame)


def build_ledger(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort records by timestamp and append a SHA-256 hash chain."""
    if "timestamp" not in frame.columns:
        raise ValueError("Ledger records must include timestamp")

    ordered = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return append_hash_chain(ordered)


def verify_chain(
    frame: pd.DataFrame,
    genesis_hash: str = GENESIS_HASH,
) -> dict[str, object]:
    """Verify links and record hashes, returning the first failure if found."""
    if "prev_hash" not in frame.columns or "hash" not in frame.columns:
        return {
            "valid": False,
            "first_broken_index": 0 if not frame.empty else None,
            "reason": "broken link" if "prev_hash" not in frame.columns else "hash mismatch",
        }

    previous_hash = genesis_hash
    for index, (_, row) in enumerate(frame.iterrows()):
        record = row.to_dict()
        if record.get("prev_hash") != previous_hash:
            return {
                "valid": False,
                "first_broken_index": index,
                "reason": "broken link",
            }

        expected_hash = calculate_hash(record, previous_hash)
        if record.get("hash") != expected_hash:
            return {
                "valid": False,
                "first_broken_index": index,
                "reason": "hash mismatch",
            }
        previous_hash = str(record["hash"])

    return {
        "valid": True,
        "first_broken_index": None,
        "reason": "",
    }


def verify_hash_chain(
    frame: pd.DataFrame,
    genesis_hash: str = GENESIS_HASH,
) -> bool:
    """Return whether every prev_hash link and record hash is valid."""
    return bool(verify_chain(frame, genesis_hash)["valid"])


def load_signing_key(env: Mapping[str, str] | None = None) -> bytes:
    """Load a 32-byte hexadecimal signing key from LEDGER_KEY."""
    variables = os.environ if env is None else env
    key_text = variables.get("LEDGER_KEY")

    if key_text is None:
        raise ValueError("LEDGER_KEY is required to sign the ledger.")
    if not key_text.strip():
        raise ValueError("LEDGER_KEY cannot be blank.")
    if re.fullmatch(r"[0-9a-fA-F]{64}", key_text) is None:
        raise ValueError("LEDGER_KEY must contain exactly 64 hexadecimal characters.")

    return bytes.fromhex(key_text)


def _validate_signing_key(key: bytes) -> None:
    """Reject keys that are not exactly 32 bytes."""
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("The signing key must be exactly 32 bytes.")


def _get_ledger_head(ledger: pd.DataFrame) -> str:
    """Return and validate the final hash in a non-empty ledger."""
    if ledger.empty:
        raise ValueError("Cannot sign or verify an empty ledger.")
    if "hash" not in ledger.columns:
        raise ValueError("The ledger is missing its hash column.")

    head_hash = ledger.iloc[-1]["hash"]
    if not isinstance(head_hash, str) or re.fullmatch(r"[0-9a-f]{64}", head_hash) is None:
        raise ValueError("The final ledger hash must be a 64-character SHA-256 value.")
    return head_hash


def sign_ledger_head(ledger: pd.DataFrame, key: bytes) -> dict[str, str]:
    """Create an HMAC-SHA256 signature for a valid ledger's final hash."""
    _validate_signing_key(key)
    head_hash = _get_ledger_head(ledger)
    if not verify_chain(ledger)["valid"]:
        raise ValueError("Cannot sign a ledger with an invalid hash chain.")

    signature = hmac.new(key, head_hash.encode("ascii"), hashlib.sha256).hexdigest()
    return {
        "algorithm": SIGNATURE_ALGORITHM,
        "head_hash": head_hash,
        "signature": signature,
    }


def verify_ledger_signature(
    ledger: pd.DataFrame,
    signature_data: Mapping[str, str],
    key: bytes,
) -> bool:
    """Verify the saved head and HMAC signature against a valid ledger."""
    _validate_signing_key(key)
    head_hash = _get_ledger_head(ledger)
    if not verify_chain(ledger)["valid"]:
        return False
    if signature_data.get("algorithm") != SIGNATURE_ALGORITHM:
        return False

    stored_head = signature_data.get("head_hash")
    stored_signature = signature_data.get("signature")
    if not isinstance(stored_head, str) or not isinstance(stored_signature, str):
        return False
    if re.fullmatch(r"[0-9a-f]{64}", stored_head) is None:
        return False
    if re.fullmatch(r"[0-9a-f]{64}", stored_signature) is None:
        return False
    if not hmac.compare_digest(stored_head, head_hash):
        return False

    expected_signature = hmac.new(
        key,
        head_hash.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(stored_signature, expected_signature)