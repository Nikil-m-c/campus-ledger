"""Tests for backward-looking campus energy alerts and dashboard integration."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from audit_report import (
    build_energy_alert_report_section,
    generate_audit_pdf,
)
from building_analytics import DEFAULT_BUILDINGS
from energy_alerts import (
    DEFAULT_ALERT_THRESHOLD_PERCENT,
    ENTIRE_CAMPUS,
    EnergyAlertConfig,
    detect_energy_alerts,
)
from ledger import build_ledger
from reportlab.platypus import Paragraph


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
TARGET = pd.Timestamp("2026-01-31 10:00")


def make_history(
    *,
    end: str = "2026-02-10 23:00",
    target_consumption: float = 100.0,
) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01 00:00", end, freq="h")
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "source_id": [f"meter.csv:row_{index + 1}" for index in range(len(timestamps))],
            "quality": ["measured"] * len(timestamps),
            "consumption": [100.0] * len(timestamps),
            "solar_generated": [0.0] * len(timestamps),
            "solar_self": [0.0] * len(timestamps),
            "solar_export": [0.0] * len(timestamps),
            "grid_kwh": [100.0] * len(timestamps),
            "diesel_kwh": [0.0] * len(timestamps),
            "carbon_intensity": [0.5] * len(timestamps),
            "emissions_kg": [50.0] * len(timestamps),
        }
    )
    target_index = frame.index[frame["timestamp"].eq(TARGET)]
    if len(target_index):
        frame.loc[target_index[0], "consumption"] = target_consumption
        frame.loc[target_index[0], "grid_kwh"] = target_consumption
        frame.loc[target_index[0], "emissions_kg"] = target_consumption * 0.5
    return frame


def selected_target(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["timestamp"].eq(TARGET)].copy()


def test_excess_deviation_has_traceable_medium_alert() -> None:
    ledger = make_history(target_consumption=130.0)
    result = detect_energy_alerts(ledger, selected_target(ledger))

    assert result["threshold_percent"] == DEFAULT_ALERT_THRESHOLD_PERCENT
    assert result["baseline_method"].startswith("Median of the preceding")
    assert len(result["alerts"]) == 1
    alert = result["alerts"][0]
    assert alert["scope"] == ENTIRE_CAMPUS
    assert alert["timestamp"] == TARGET
    assert alert["actual_consumption_kwh"] == pytest.approx(130)
    assert alert["expected_consumption_kwh"] == pytest.approx(100)
    assert alert["excess_consumption_kwh"] == pytest.approx(30)
    assert alert["percentage_deviation"] == pytest.approx(30)
    assert alert["severity"] == "Medium"
    assert alert["baseline_sample_count"] == 8
    assert alert["source_id"] == "meter.csv:row_{}".format(
        ledger.index[ledger["timestamp"].eq(TARGET)][0] + 1
    )
    assert alert["quality"] == "measured"
    assert "prior comparable observations" in alert["reason"]
    assert alert["actionable_recommendation"]


@pytest.mark.parametrize(
    ("consumption", "threshold", "expected_severity"),
    [(120.0, 20.0, "Medium"), (150.0, 20.0, "High"), (125.0, 25.0, "Medium")],
)
def test_threshold_boundaries_and_severity(
    consumption: float,
    threshold: float,
    expected_severity: str,
) -> None:
    ledger = make_history(target_consumption=consumption)
    result = detect_energy_alerts(
        ledger,
        selected_target(ledger),
        threshold_percent=threshold,
    )
    assert len(result["alerts"]) == 1
    assert result["alerts"][0]["severity"] == expected_severity
    assert result["alerts"][0]["percentage_deviation"] == pytest.approx(
        consumption - 100
    )


def test_normal_reading_does_not_trigger_and_insufficient_history_is_separate() -> None:
    ledger = make_history(target_consumption=119.0)
    normal = detect_energy_alerts(ledger, selected_target(ledger))
    assert normal["alerts"] == []
    assert normal["normal_count"] == 1

    first_record = ledger.iloc[[0]].copy()
    insufficient = detect_energy_alerts(ledger, first_record)
    assert insufficient["alerts"] == []
    assert insufficient["insufficient_history_count"] == 1
    assert insufficient["evaluations"][0]["status"] == "insufficient_history"


def test_missing_readings_and_zero_baselines_are_not_reported_as_alerts() -> None:
    missing_ledger = make_history()
    missing_ledger.loc[missing_ledger["timestamp"].eq(TARGET), "consumption"] = float("nan")
    missing = detect_energy_alerts(missing_ledger, selected_target(missing_ledger))
    assert missing["alerts"] == []
    assert missing["missing_reading_count"] == 1

    zero_ledger = make_history(target_consumption=10.0)
    same_hour_weekend = (
        zero_ledger["timestamp"].lt(TARGET)
        & zero_ledger["timestamp"].dt.hour.eq(TARGET.hour)
        & zero_ledger["timestamp"].dt.weekday.ge(5)
    )
    zero_ledger.loc[same_hour_weekend, "consumption"] = 0.0
    zero = detect_energy_alerts(zero_ledger, selected_target(zero_ledger))
    assert zero["alerts"] == []
    assert zero["zero_baseline_count"] == 1
    assert zero["evaluations"][0]["status"] == "zero_baseline"


def test_future_observations_cannot_change_earlier_baselines() -> None:
    ledger = make_history(target_consumption=130.0)
    future_timestamp = pd.Timestamp("2026-02-07 10:00")
    ledger.loc[ledger["timestamp"].eq(future_timestamp), "consumption"] = 1_000_000.0
    full_result = detect_energy_alerts(ledger, selected_target(ledger))
    truncated_result = detect_energy_alerts(
        ledger.loc[ledger["timestamp"].le(TARGET)],
        selected_target(ledger),
    )
    assert full_result["alerts"][0]["expected_consumption_kwh"] == pytest.approx(100)
    assert (
        full_result["alerts"][0]["expected_consumption_kwh"]
        == truncated_result["alerts"][0]["expected_consumption_kwh"]
    )
    assert full_result["alerts"][0]["baseline_sample_count"] == 8


def test_selected_period_uses_earlier_records_and_outputs_only_selected_alerts() -> None:
    ledger = make_history(target_consumption=130.0)
    another_target = TARGET + pd.Timedelta(days=1)
    ledger.loc[ledger["timestamp"].eq(another_target), "consumption"] = 180.0
    period = ledger.loc[ledger["timestamp"].eq(TARGET)].copy()
    result = detect_energy_alerts(ledger, period)

    assert result["selected_record_count"] == 1
    assert len(result["evaluations"]) == 1
    assert result["alerts"][0]["timestamp"] == TARGET
    assert result["alerts"][0]["baseline_sample_count"] == 8


@pytest.mark.parametrize(
    "building",
    [item.name for item in DEFAULT_BUILDINGS],
)
def test_building_alerts_are_labeled_simulated_and_reuse_advisor_actions(
    building: str,
) -> None:
    ledger = make_history(target_consumption=130.0)
    allocations = pd.DataFrame(
        {
            "timestamp": ledger["timestamp"],
            "building": building,
            "total_energy_kwh": 100.0,
            "source_id": ledger["source_id"],
            "quality": ledger["quality"],
        }
    )
    allocations.loc[allocations["timestamp"].eq(TARGET), "total_energy_kwh"] = 130.0
    result = detect_energy_alerts(
        ledger,
        selected_target(ledger),
        scope=building,
        building_allocations=allocations,
        advisor_recommendations=[
            {
                "rule_id": "B",
                "scope": building,
                "suggested_action": "Existing Advisor Rule B action.",
                "supporting_evidence": {
                    "high_carbon_intensity_threshold_kg_per_kwh": 0.4,
                },
            }
        ],
    )
    alert = result["alerts"][0]
    assert result["simulated_building_allocations"] is True
    assert alert["scope"] == building
    assert alert["advisor_rule_id"] == "B"
    assert alert["actionable_recommendation"] == "Existing Advisor Rule B action."
    assert alert["source_id"] == allocations.loc[
        allocations["timestamp"].eq(TARGET), "source_id"
    ].iloc[0]
    assert alert["quality"] == "measured"


def test_alert_results_are_deterministic_and_invalid_inputs_are_rejected() -> None:
    ledger = make_history(target_consumption=150.0).sample(frac=1, random_state=4)
    first = detect_energy_alerts(ledger, selected_target(ledger))
    second = detect_energy_alerts(ledger, selected_target(ledger))
    assert first == second

    with pytest.raises(ValueError, match="between 10 and 50"):
        detect_energy_alerts(ledger, threshold_percent=9)
    with pytest.raises(ValueError, match="Unknown energy-alert scope"):
        detect_energy_alerts(ledger, scope="Unknown Building")
    with pytest.raises(ValueError, match="unique"):
        detect_energy_alerts(pd.concat([ledger, ledger.iloc[[0]]]))


def test_pdf_contains_energy_alert_section_and_reports_threshold() -> None:
    ledger = build_ledger(make_history(target_consumption=150.0))
    alert_result = detect_energy_alerts(
        ledger,
        selected_target(ledger),
        threshold_percent=25,
    )
    section = build_energy_alert_report_section(alert_result, 25)
    pdf = generate_audit_pdf(
        ledger,
        selected_target(ledger),
        alert_threshold_percent=25,
    )
    assert pdf.startswith(b"%PDF-")
    section_text = " ".join(
        item.getPlainText()
        for item in section
        if isinstance(item, Paragraph)
    )
    assert "Energy Alerts and Recommended Actions" in section_text
    assert "25%" in section_text
    assert "Most significant deviations" in section_text


def test_energy_alert_navigation_and_controls(monkeypatch) -> None:
    monkeypatch.delenv("LEDGER_KEY", raising=False)
    app = AppTest.from_file(str(APP_PATH)).run()

    assert not app.exception
    assert app.radio(key="active_page").value == "Home"
    app.button(key="home_get_started").click().run()
    assert not app.exception
    assert "Smart Energy Alerts" in app.radio(key="active_page").options
    assert any(button.key == "overview_nav_energy_alerts" for button in app.button)
    app.button(key="overview_nav_energy_alerts").click().run()

    assert not app.exception
    assert app.radio(key="active_page").value == "Smart Energy Alerts"
    assert app.selectbox(key="energy_alert_scope_widget").value == ENTIRE_CAMPUS
    assert app.slider(key="energy_alert_threshold_widget").value == 20
    app.date_input[0].set_value((date(2026, 1, 20), date(2026, 1, 30))).run()
    app.selectbox(key="energy_alert_scope_widget").select("Hostel").run()
    app.selectbox(key="energy_alert_severity_widget").select("High").run()
    app.slider(key="energy_alert_threshold_widget").set_value(30).run()
    assert not app.exception
    assert app.date_input[0].value == (date(2026, 1, 20), date(2026, 1, 30))
    assert app.selectbox(key="energy_alert_scope_widget").value == "Hostel"
    assert app.selectbox(key="energy_alert_severity_widget").value == "High"
    assert app.slider(key="energy_alert_threshold_widget").value == 30
