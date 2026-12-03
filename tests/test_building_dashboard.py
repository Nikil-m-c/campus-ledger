"""Streamlit AppTest coverage for navigation and building intelligence."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
BUILDING_NAMES = (
    "Engineering Block",
    "Library",
    "Computer Labs",
    "Hostel",
    "Administration Block",
    "Canteen",
)


def run_dashboard(monkeypatch) -> AppTest:
    """Run the dashboard with no signing key in the test process environment."""
    monkeypatch.delenv("LEDGER_KEY", raising=False)
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["active_page"] = "Campus Overview"
    return app.run()


def open_building_intelligence(app: AppTest) -> AppTest:
    """Use the overview shortcut to open the building page."""
    app.button(key="overview_nav_building").click().run()
    return app


def test_home_is_default_and_get_started_opens_overview(monkeypatch) -> None:
    """New sessions land on an analytics-free Home, with a working CTA."""
    monkeypatch.delenv("LEDGER_KEY", raising=False)
    app = AppTest.from_file(str(APP_PATH)).run()

    assert not app.exception
    assert app.radio(key="active_page").value == "Home"
    assert app.radio(key="active_page").options[0] == "Home"
    assert len(app.radio(key="active_page").options) == 11
    assert app.metric == []
    assert app.get("plotly_chart") == []
    assert any(button.key == "home_get_started" for button in app.button)
    home_text = "\n".join(str(element.value) for element in app.markdown)
    for required_text in (
        "Campus-Ledger &rsaquo; Home",
        "Welcome to Campus-Ledger",
        "A smarter campus. A greener future.",
        "Team Aether",
        "SUSTAIN-IQ 2026",
        "CE 05",
        "synthetic demonstration data",
        "Understand your campus electricity consumption",
        "Maintain transparent and trustworthy energy records",
        "Identify opportunities for a more sustainable campus",
        "Energy Management",
        "Building Intelligence",
        "Smart Sustainability",
        "Transparent Auditing",
        "Visvesvaraya Technological University, CPGS Mysuru",
    ):
        assert required_text.casefold() in home_text.casefold()
    assert "sha-256" not in home_text.casefold()
    assert "cryptographic hash" not in home_text.casefold()

    app.button(key="home_get_started").click().run()
    assert not app.exception
    assert app.radio(key="active_page").value == "Campus Overview"
    assert any(metric.label == "Solar generated · kWh" for metric in app.metric)
    assert any(
        chart.key == "overview_building_emissions"
        for chart in app.get("plotly_chart")
    )
    overview_text = "\n".join(str(element.value) for element in app.markdown)
    assert "Campus-Ledger &rsaquo; Campus Overview" in overview_text


def test_campus_overview_is_default_and_building_navigation_returns(
    monkeypatch,
) -> None:
    """The landing page is compact and offers quick navigation in both directions."""
    app = run_dashboard(monkeypatch)

    assert not app.exception
    hero_text = "\n".join(str(element.value) for element in app.markdown)
    assert "Campus Carbon Ledger" in hero_text
    assert "Measure. Verify. Reduce." in hero_text
    assert "Intelligent Campus Energy &amp; Carbon Auditing Platform" in hero_text
    assert "SUSTAIN-IQ | CE 05" in hero_text
    assert app.radio(key="active_page").value == "Campus Overview"
    assert any(metric.label == "Solar generated · kWh" for metric in app.metric)
    assert any(
        chart.key == "overview_building_emissions"
        for chart in app.get("plotly_chart")
    )
    assert "Campus energy overview" in {element.value for element in app.subheader}
    assert "Smart Campus Building Intelligence" not in {
        element.value for element in app.subheader
    }
    assert all(
        option in app.radio(key="active_page").options
        for option in (
            "Home",
            "Campus Overview",
            "Smart Campus Building Intelligence",
            "Smart Sustainability Insights",
            "Smart Sustainability Advisor",
            "Carbon Reduction Simulator",
            "Smart Energy Alerts",
            "Download Audit Report",
            "Data Quality and Transparency",
            "Explainable Audit Trail",
            "Cryptographic Integrity",
        )
    )
    assert any(button.key == "overview_nav_building" for button in app.button)
    assert any(button.key == "overview_nav_energy_alerts" for button in app.button)

    open_building_intelligence(app)
    assert not app.exception
    assert app.radio(key="active_page").value == "Smart Campus Building Intelligence"
    assert "Smart Campus Building Intelligence" in {
        element.value for element in app.subheader
    }
    assert [tab.proto.label for tab in app.tabs] == [
        "Campus Map",
        "Building Details",
        "Energy Comparison",
        "Reconciliation",
    ]
    displayed_text = "\n".join(str(element.value) for element in app.markdown)
    assert all(name in displayed_text for name in BUILDING_NAMES)
    assert displayed_text.count("building-photo-placeholder") >= 1
    assert "PASS · Campus and building energy totals reconcile." in {
        element.value for element in app.success
    }
    assert "PASS · Campus and building emissions reconcile." in {
        element.value for element in app.success
    }

    app.button(key="return_to_campus_overview").click().run()
    assert not app.exception
    assert app.radio(key="active_page").value == "Campus Overview"
    assert "Smart Campus Building Intelligence" not in {
        element.value for element in app.subheader
    }


def test_date_range_updates_building_reconciliation_metrics(monkeypatch) -> None:
    """Selecting a shorter reporting period changes campus and building totals."""
    app = open_building_intelligence(run_dashboard(monkeypatch))
    assert not app.exception

    def metric_value(label: str) -> str:
        return next(metric.value for metric in app.metric if metric.label == label)

    all_dates_total = metric_value("Campus total energy")
    all_dates_allocated = metric_value("Allocated building total energy")

    app.date_input[0].set_value((date(2026, 1, 1), date(2026, 1, 1))).run()

    assert not app.exception
    filtered_total = metric_value("Campus total energy")
    filtered_allocated = metric_value("Allocated building total energy")
    assert filtered_total != all_dates_total
    assert filtered_allocated != all_dates_allocated
    assert filtered_total == filtered_allocated


def test_reporting_period_persists_when_navigating_between_pages(monkeypatch) -> None:
    """Sidebar date values remain selected after leaving and returning to a page."""
    app = run_dashboard(monkeypatch)
    selected_period = (date(2026, 1, 2), date(2026, 1, 4))
    app.date_input[0].set_value(selected_period).run()
    assert not app.exception

    app.radio(key="active_page").set_value("Smart Campus Building Intelligence").run()
    assert not app.exception
    assert app.date_input[0].value == selected_period
    assert app.metric

    app.button(key="return_to_campus_overview").click().run()
    assert not app.exception
    assert app.date_input[0].value == selected_period


def test_sustainability_advisor_navigation_controls_and_date_filter(monkeypatch) -> None:
    """Advisor selection, reporting period, and flexible-load setting persist."""
    app = run_dashboard(monkeypatch)
    app.button(key="overview_nav_advisor").click().run()

    assert not app.exception
    assert app.radio(key="active_page").value == "Smart Sustainability Advisor"
    assert "Smart Sustainability Advisor" in {
        element.value for element in app.subheader
    }
    assert app.selectbox(key="advisor_building_widget").value == "All Buildings"
    assert app.slider(key="advisor_flexible_load_percent_widget").value == 20
    assert any(
        "Solar-export rule D is not triggered" in str(element.value)
        for element in app.caption
    )

    all_period_scenario = next(
        metric.value
        for metric in app.metric
        if metric.label == "Illustrative potential reduction · not guaranteed"
    )
    app.slider(key="advisor_flexible_load_percent_widget").set_value(40).run()
    assert not app.exception
    assert app.slider(key="advisor_flexible_load_percent_widget").value == 40
    higher_flexibility_scenario = next(
        metric.value
        for metric in app.metric
        if metric.label == "Illustrative potential reduction · not guaranteed"
    )
    assert higher_flexibility_scenario != all_period_scenario

    app.selectbox(key="advisor_building_widget").select("Library").run()
    assert not app.exception
    assert app.selectbox(key="advisor_building_widget").value == "Library"
    library_scenario = next(
        metric.value
        for metric in app.metric
        if metric.label == "Illustrative potential reduction · not guaranteed"
    )
    assert library_scenario != all_period_scenario

    selected_period = (date(2026, 1, 1), date(2026, 1, 1))
    app.date_input[0].set_value(selected_period).run()
    assert not app.exception
    filtered_scenario = next(
        metric.value
        for metric in app.metric
        if metric.label == "Illustrative potential reduction · not guaranteed"
    )
    assert filtered_scenario != library_scenario

    app.button(key="return_to_campus_overview").click().run()
    assert not app.exception
    app.button(key="overview_nav_advisor").click().run()
    assert not app.exception
    assert app.date_input[0].value == selected_period
    assert app.selectbox(key="advisor_building_widget").value == "Library"
    assert app.slider(key="advisor_flexible_load_percent_widget").value == 40


def test_carbon_simulator_navigation_controls_filtering_and_reset(monkeypatch) -> None:
    """Simulator results and controls follow scope, date, and navigation changes."""
    app = run_dashboard(monkeypatch)
    assert app.radio(key="active_page").value == "Campus Overview"
    assert any(button.key == "overview_nav_simulator" for button in app.button)

    app.button(key="overview_nav_simulator").click().run()
    assert not app.exception
    assert app.radio(key="active_page").value == "Carbon Reduction Simulator"
    assert app.selectbox(key="simulator_scope_widget").value == "Entire Campus"
    assert app.slider(key="simulator_flexible_load_percent_widget").value == 20
    assert any(
        chart.key == "simulator_emissions_comparison"
        for chart in app.get("plotly_chart")
    )

    def reduction_value() -> str:
        return next(
            metric.value
            for metric in app.metric
            if metric.label == "Potential carbon reduction"
        )

    campus_reduction = reduction_value()
    app.slider(key="simulator_flexible_load_percent_widget").set_value(40).run()
    assert not app.exception
    assert reduction_value() != campus_reduction

    app.selectbox(key="simulator_scope_widget").select("Library").run()
    assert not app.exception
    library_reduction = reduction_value()
    assert app.selectbox(key="simulator_scope_widget").value == "Library"
    assert library_reduction != campus_reduction

    selected_period = (date(2026, 1, 1), date(2026, 1, 1))
    app.date_input[0].set_value(selected_period).run()
    assert not app.exception
    filtered_reduction = reduction_value()
    assert filtered_reduction != library_reduction

    app.button(key="return_to_campus_overview").click().run()
    app.button(key="overview_nav_simulator").click().run()
    assert not app.exception
    assert app.date_input[0].value == selected_period
    assert app.selectbox(key="simulator_scope_widget").value == "Library"
    assert app.slider(key="simulator_flexible_load_percent_widget").value == 40

    app.button(key="simulator_reset_button").click().run()
    assert not app.exception
    assert app.selectbox(key="simulator_scope_widget").value == "Entire Campus"
    assert app.slider(key="simulator_flexible_load_percent_widget").value == 20


def test_building_date_hour_map_metric_and_detail_selectors_work(
    monkeypatch,
) -> None:
    """Date, hour, map metric, and building detail controls accept selections."""
    app = open_building_intelligence(run_dashboard(monkeypatch))
    assert not app.exception

    app.selectbox(key="building_analysis_date_widget").select(
        date(2026, 1, 1)
    ).run()
    assert not app.exception
    app.selectbox(key="building_analysis_hour_widget").select(11).run()
    assert not app.exception
    assert app.selectbox(key="building_analysis_hour_widget").value == 11

    metric_selector = app.selectbox(key="building_map_metric_widget")
    selected_metric = metric_selector.options[1]
    metric_selector.select(selected_metric).run()
    assert not app.exception
    assert app.selectbox(key="building_map_metric_widget").value == selected_metric
    map_chart = next(
        chart
        for chart in app.get("plotly_chart")
        if chart.key == "smart_campus_map"
    )
    map_spec = json.loads(map_chart.proto.spec)
    assert selected_metric in map_spec["layout"]["title"]["text"]
    building_traces = [
        trace
        for trace in map_spec["data"]
        if trace.get("meta", {}).get("kind") == "building"
    ]
    assert {trace["name"] for trace in building_traces} == set(BUILDING_NAMES)
    assert all(trace["type"] == "mesh3d" for trace in building_traces)
    assert all(trace["coloraxis"] == "coloraxis" for trace in building_traces)
    assert all(
        trace["customdata"][0][0] == trace["name"]
        and trace["customdata"][0][1].startswith("2026-01-01 11:")
        for trace in building_traces
    )
    hover_template = building_traces[0]["hovertemplate"]
    assert all(
        label in hover_template
        for label in (
            "Illustrative simulated allocation",
            "Electricity consumption",
            "Solar energy allocation",
            "Grid electricity allocation",
            "Diesel energy allocation",
            "Renewable energy share",
            "Carbon emissions",
            "Parent data quality",
        )
    )
    layout = map_spec["layout"]
    scene = layout["scene"]
    assert layout["height"] == 700
    assert layout["autosize"] is True
    assert scene["dragmode"] == "orbit"
    assert scene["uirevision"] == "smart-campus-camera-0"
    assert scene["camera"]["eye"] == {"x": 1.12, "y": -1.3, "z": 0.9}
    assert layout["hoverlabel"]["font"]["size"] == 17
    assert layout["coloraxis"]["colorbar"]["tickfont"]["size"] == 16
    assert layout["coloraxis"]["colorbar"]["title"]["font"]["size"] == 17
    building_labels = next(
        trace for trace in map_spec["data"] if trace.get("name") == "Building names"
    )
    assert building_labels["textfont"]["size"] == 19
    assert map_spec["layout"]["coloraxis"]["showscale"]
    assert any(
        button.key == "building_map_reset_camera" for button in app.button
    )

    app.selectbox(key="building_detail_widget").select("Library").run()
    assert not app.exception
    assert app.selectbox(key="building_detail_widget").value == "Library"
    building_chart = next(
        chart
        for chart in app.get("plotly_chart")
        if chart.key == "selected_building_hourly_energy"
    )
    building_spec = json.loads(building_chart.proto.spec)
    assert "Library" in building_spec["layout"]["title"]["text"]

    app.button(key="return_to_campus_overview").click().run()
    assert not app.exception
    app.button(key="overview_nav_building").click().run()
    assert not app.exception
    assert app.selectbox(key="building_analysis_date_widget").value == date(
        2026, 1, 1
    )
    assert app.selectbox(key="building_analysis_hour_widget").value == 11
    assert app.selectbox(key="building_map_metric_widget").value == selected_metric
    assert app.selectbox(key="building_detail_widget").value == "Library"
    app.button(key="building_map_reset_camera").click().run()
    assert not app.exception
    map_chart = next(
        chart
        for chart in app.get("plotly_chart")
        if chart.key == "smart_campus_map"
    )
    map_spec = json.loads(map_chart.proto.spec)
    assert map_spec["layout"]["scene"]["uirevision"] == "smart-campus-camera-1"
    assert map_spec["layout"]["scene"]["camera"]["eye"] == {
        "x": 1.12,
        "y": -1.3,
        "z": 0.9,
    }


def test_audit_and_cryptographic_pages_remain_navigable(monkeypatch) -> None:
    """Audit and security tools are available only on their selected pages."""
    app = run_dashboard(monkeypatch)

    app.radio(key="active_page").set_value("Smart Sustainability Insights").run()
    assert not app.exception
    assert "Smart Sustainability Insights" in {
        element.value for element in app.subheader
    }
    assert "Campus energy overview" not in {element.value for element in app.subheader}

    app.radio(key="active_page").set_value("Data Quality and Transparency").run()
    assert not app.exception
    assert "Data Quality & Transparency Report" in {
        element.value for element in app.subheader
    }

    app.radio(key="active_page").set_value("Explainable Audit Trail").run()
    assert not app.exception
    assert "Explain This Hour — Audit Trail" in {
        element.value for element in app.subheader
    }
    assert any(widget.label == "Select hour" for widget in app.selectbox)

    app.radio(key="active_page").set_value("Cryptographic Integrity").run()
    assert not app.exception
    assert "Ledger integrity" in {element.value for element in app.subheader}
    assert "Cryptographic Integrity Demonstration" in {
        element.value for element in app.subheader
    }
    assert any(
        "Original saved ledger · HMAC signature" in str(element.value)
        for element in app.markdown
    )
    verification_messages = [
        str(element.value)
        for collection in (app.success, app.error, app.warning)
        for element in collection
    ]
    assert any(
        message.startswith(("PASS ·", "FAIL ·", "UNAVAILABLE ·"))
        for message in verification_messages
    )
    assert any(button.label == "Verify Ledger" for button in app.button)
    assert any(button.label == "Tamper Demo" for button in app.button)
    assert any(button.label == "Run Tamper & Rebuild Demo" for button in app.button)
    assert not any("Tampering detected at row" in str(item.value) for item in app.success)

    verify_button = next(button for button in app.button if button.label == "Verify Ledger")
    verify_button.click().run()
    assert not app.exception
    assert any("Ledger verification passed" in item.value for item in app.success)

    app.button(key="return_to_campus_overview").click().run()
    assert not app.exception
    app.button(key="overview_nav_integrity").click().run()
    assert not app.exception
    assert any("Ledger verification passed" in item.value for item in app.success)

    tamper_button = next(button for button in app.button if button.label == "Tamper Demo")
    tamper_button.click().run()
    assert not app.exception
    assert any("Tampering detected at row" in item.value for item in app.success)
    app.button(key="return_to_campus_overview").click().run()
    app.button(key="overview_nav_integrity").click().run()
    assert not app.exception
    assert any("Tampering detected at row" in item.value for item in app.success)
