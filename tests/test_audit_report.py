"""Tests for the downloadable, in-memory PDF audit report."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from audit_report import generate_audit_pdf, summarize_integrity
from ledger import build_ledger, sign_ledger_head


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
TEST_KEY = bytes.fromhex("0123456789abcdef" * 4)


def make_ledger(rows: int = 72) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="h")
    values = []
    for index, timestamp in enumerate(timestamps):
        solar = 4.0 if 9 <= timestamp.hour < 16 else 0.0
        grid = 18.0 if timestamp.hour >= 18 or timestamp.hour < 6 else 10.0
        diesel = 1.5 if timestamp.hour == 22 else 0.0
        intensity = 0.72 if grid >= 18 else 0.34
        values.append(
            {
                "timestamp": timestamp,
                "source_id": f"readings.csv:row_{index + 1}",
                "quality": "measured" if index % 8 else "interpolated",
                "solar_generated": solar,
                "solar_self": solar,
                "solar_export": 0.0,
                "grid_kwh": grid,
                "diesel_kwh": diesel,
                "carbon_intensity": intensity,
                "consumption": solar + grid + diesel,
                "emissions_kg": grid * intensity + diesel * 0.7,
            }
        )
    return pd.DataFrame(values)


def test_pdf_is_generated_in_memory_and_integrity_status_is_explicit() -> None:
    ledger = build_ledger(make_ledger())
    signature = sign_ledger_head(ledger, TEST_KEY)

    pdf = generate_audit_pdf(
        ledger,
        ledger.iloc[:24].copy(),
        flexible_load_percent=20,
        signature_data=signature,
        signing_key=TEST_KEY,
    )

    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 5_000
    assert summarize_integrity(ledger, signature, TEST_KEY)["chain_status"] == "PASS"
    assert summarize_integrity(ledger, signature, TEST_KEY)["hmac_status"] == "PASS"
    assert summarize_integrity(ledger, signature, None)["hmac_status"] == "UNAVAILABLE"
    assert summarize_integrity(ledger, {}, TEST_KEY)["hmac_status"] == "FAIL"
    tampered = ledger.copy()
    tampered.loc[0, "grid_kwh"] += 1
    assert summarize_integrity(tampered, signature, TEST_KEY)["chain_status"] == "FAIL"
    assert summarize_integrity(tampered, signature, TEST_KEY)["hmac_status"] == "FAIL"


def test_pdf_handles_empty_period_and_rejects_invalid_flexibility() -> None:
    ledger = build_ledger(make_ledger(24))
    pdf = generate_audit_pdf(
        ledger,
        ledger.iloc[0:0],
        flexible_load_percent=0,
    )
    assert pdf.startswith(b"%PDF-")
    incomplete_period = ledger.iloc[:24].copy()
    incomplete_period["carbon_intensity"] = float("nan")
    incomplete_pdf = generate_audit_pdf(ledger, incomplete_period)
    assert incomplete_pdf.startswith(b"%PDF-")
    with pytest.raises(ValueError, match="between 0 and 50"):
        generate_audit_pdf(
            ledger,
            ledger,
            flexible_load_percent=51,
        )


def test_audit_report_navigation_date_scenario_and_download(monkeypatch) -> None:
    monkeypatch.delenv("LEDGER_KEY", raising=False)
    app = AppTest.from_file(str(APP_PATH)).run()

    assert not app.exception
    assert app.radio(key="active_page").value == "Home"
    app.button(key="home_get_started").click().run()
    assert not app.exception
    assert "Download Audit Report" in app.radio(key="active_page").options
    assert any(button.key == "overview_nav_audit_report" for button in app.button)
    app.button(key="overview_nav_audit_report").click().run()

    assert not app.exception
    assert app.radio(key="active_page").value == "Download Audit Report"
    assert app.slider(key="audit_report_flexible_load_percent_widget").value == 20
    assert app.slider(key="audit_report_alert_threshold_widget").value == 20
    initial_energy = next(
        metric.value
        for metric in app.metric
        if metric.label == "Electricity consumption"
    )
    app.date_input[0].set_value((date(2026, 1, 1), date(2026, 1, 2))).run()
    app.slider(key="audit_report_flexible_load_percent_widget").set_value(35).run()
    app.slider(key="audit_report_alert_threshold_widget").set_value(25).run()
    assert not app.exception
    assert app.date_input[0].value == (date(2026, 1, 1), date(2026, 1, 2))
    assert next(
        metric.value
        for metric in app.metric
        if metric.label == "Electricity consumption"
    ) != initial_energy

    app.button(key="audit_report_generate_button").click().run()
    assert not app.exception
    assert any(
        button.key == "audit_report_download_button"
        for button in app.get("download_button")
    )
