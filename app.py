"""Streamlit dashboard for the Campus Carbon Ledger."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
import json
import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from audit_report import generate_audit_pdf
from building_analytics import (
    DEFAULT_BUILDINGS,
    RECONCILIATION_TOLERANCE,
    allocate_building_energy,
    summarize_building_allocations,
)
from energy_alerts import (
    DEFAULT_ALERT_THRESHOLD_PERCENT,
    ENTIRE_CAMPUS as ALERT_ENTIRE_CAMPUS,
    detect_energy_alerts,
)
from ledger import (
    build_ledger,
    load_signing_key,
    verify_chain,
    verify_ledger_signature,
)
from recommendations import (
    ALL_BUILDINGS,
    DEFAULT_FLEXIBLE_LOAD_PERCENT,
    generate_recommendations,
)
from simulator import (
    DEFAULT_FLEXIBLE_LOAD_PERCENT as DEFAULT_SIMULATOR_FLEXIBLE_LOAD_PERCENT,
    ENTIRE_CAMPUS,
    simulate_carbon_reduction,
)


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
LEDGER_PATH = DATA_DIR / "ledger.csv"
SIGNATURE_PATH = DATA_DIR / "ledger_head.sig"
BUILDING_IMAGES_DIR = PROJECT_DIR / "assets" / "buildings"
DEMO_STATE_KEY = "tamper_rebuild_demo_result"
VERIFY_STATE_KEY = "ledger_verification_result"
TAMPER_STATE_KEY = "tamper_demo_result"
ENERGY_COLUMNS = ("solar_generated", "grid_kwh", "diesel_kwh")
QUALITY_FLAGS = ("measured", "interpolated", "estimated")
DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH = 0.7
AUDIT_TOLERANCE = 1e-5
PRIMARY_GREEN = "#103D30"
ACCENT_GREEN = "#21865B"
LIGHT_BACKGROUND = "#F0F5F2"
CHARCOAL = "#172B24"
ENERGY_COLORS = {
    "solar_generated": ACCENT_GREEN,
    "grid_kwh": "#354b43",
    "diesel_kwh": "#C58A24",
}
QUALITY_COLORS = {
    "measured": ACCENT_GREEN,
    "interpolated": "#D99A2B",
    "estimated": "#B87412",
    "Unknown / missing": "#65776f",
}
BUILDING_ENERGY_COLORS = {
    "solar_self_kwh": ACCENT_GREEN,
    "grid_kwh": "#354b43",
    "diesel_kwh": "#C58A24",
}
BUILDING_MAP_METRICS = {
    "Electricity consumption (kWh)": ("total_energy_kwh", "Greens", "kWh"),
    "Carbon emissions (kg CO₂)": ("emissions_kg", "YlOrRd", "kg CO₂"),
    "Renewable energy share (%)": ("renewable_share", "YlGn", "%"),
}
BUILDING_MAP_POSITIONS = {
    "Engineering Block": (0, 1),
    "Library": (1, 1),
    "Computer Labs": (2, 1),
    "Hostel": (0, 0),
    "Administration Block": (1, 0),
    "Canteen": (2, 0),
}
NAVIGATION_OPTIONS = (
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


def load_ledger(path: Path) -> pd.DataFrame:
    """Load the saved ledger and parse its timestamp column."""
    frame = pd.read_csv(
        path,
        parse_dates=["timestamp"],
        float_precision="round_trip",
    )
    if "timestamp" not in frame.columns:
        raise ValueError("The ledger file is missing its required timestamp column.")

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    if frame["timestamp"].isna().any():
        raise ValueError("The ledger contains missing timestamps.")
    return frame


def apply_dashboard_style() -> None:
    """Apply the dashboard's forest-green, charcoal, and white visual theme."""
    st.markdown(
        """
        <style>
        .stApp {
            background: #F0F5F2;
            color: #172B24;
            font-family: "Segoe UI", Arial, sans-serif;
            font-size: 18px !important;
            line-height: 1.5;
        }
        [data-testid="stAppViewContainer"] {
            background: #F0F5F2;
        }
        .block-container {
            max-width: none;
            padding-left: clamp(1.25rem, 2.5vw, 2.75rem);
            padding-right: clamp(1.25rem, 2.5vw, 2.75rem);
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3, h4, h5, h6 {
            color: #103D30;
            letter-spacing: -0.025em;
        }
        [data-testid="stMain"] h1 {
            font-size: clamp(2rem, 2.6vw, 2.25rem) !important;
            line-height: 1.15;
            font-weight: 750;
        }
        [data-testid="stMain"] h2 {
            font-size: clamp(26px, 1.55vw, 30px) !important;
            line-height: 1.2;
            font-weight: 700;
        }
        [data-testid="stMain"] h3 {
            color: #103D30;
            font-size: clamp(2rem, 2.35vw, 2.25rem) !important;
            font-weight: 750;
            line-height: 1.2;
        }
        [data-testid="stMain"] h4 {
            font-size: clamp(26px, 1.45vw, 28px) !important;
            font-weight: 700;
            line-height: 1.25;
        }
        [data-testid="stVerticalBlockBorderWrapper"] h4 {
            font-size: clamp(22px, 1.25vw, 24px) !important;
        }
        [data-testid="stLayoutWrapper"] h4 {
            font-size: clamp(22px, 1.25vw, 24px) !important;
        }
        [data-testid="stMain"] h5,
        [data-testid="stMain"] h6 {
            font-size: clamp(1.25rem, 1.5vw, 1.4rem) !important;
            font-weight: 700;
            line-height: 1.3;
        }
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stMain"] [data-testid="stAlertContent"] p {
            color: #253B32;
            font-size: clamp(18px, 1.25vw, 20px) !important;
            font-weight: 500;
            line-height: 1.5;
        }
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] ul,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] ol,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] li {
            color: #253B32;
            font-size: clamp(18px, 1.25vw, 20px) !important;
            font-weight: 500;
            line-height: 1.5;
        }
        [data-testid="stMain"] [data-testid="stCaptionContainer"],
        [data-testid="stMain"] [data-testid="stCaptionContainer"] p {
            color: #40594D;
            font-size: clamp(0.94rem, 1.05vw, 1rem) !important;
            font-weight: 500 !important;
            line-height: 1.45;
        }
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] {
            color: #29483A;
            font-size: 1.1rem !important;
            font-weight: 650;
            line-height: 1.35;
        }
        [data-testid="stSelectbox"] [role="combobox"],
        [data-testid="stDateInput"] input,
        [data-testid="stTextInput"] input {
            font-size: 1.1rem !important;
        }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #DCE7E0;
            border-left: 4px solid #21865B;
            border-radius: 11px;
            min-height: 8.5rem;
            padding: 1.2rem 1.25rem;
            box-shadow: 0 2px 8px rgba(16, 61, 48, 0.05);
            height: 100%;
        }
        [data-testid="stMetricLabel"] {
            color: #40594D !important;
            font-size: clamp(1.125rem, 1.2vw, 1.25rem) !important;
            font-weight: 650 !important;
            line-height: 1.3;
        }
        [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] {
            font-size: inherit !important;
            min-width: 0;
            overflow: visible !important;
            text-overflow: clip !important;
            white-space: normal !important;
        }
        [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] p {
            font-size: inherit !important;
            line-height: inherit !important;
            overflow-wrap: anywhere !important;
            white-space: normal !important;
        }
        [data-testid="stMetricValue"] {
            color: #103D30 !important;
            font-weight: 750 !important;
            font-size: clamp(2.25rem, 2.2vw, 2.625rem) !important;
            line-height: 1.12;
            white-space: normal !important;
            overflow-wrap: anywhere;
        }
        [data-testid="stMetricValue"] [data-testid="stMarkdownContainer"],
        [data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p {
            color: inherit !important;
            font-size: inherit !important;
            font-weight: inherit !important;
            line-height: inherit !important;
            overflow-wrap: anywhere !important;
            white-space: normal !important;
        }
        [data-testid="stMetricValue"] > div {
            white-space: normal !important;
            overflow: visible;
            text-overflow: clip;
        }
        div.stButton > button {
            border-radius: 9px;
            font-size: 1.125rem !important;
            font-weight: 700 !important;
            line-height: 1.3;
            min-height: 3.15rem;
            padding: 0.65rem 1rem;
            border-color: #C8D9CF;
        }
        div.stButton > button[kind="primary"] {
            background: #103D30;
            border-color: #103D30;
        }
        div.stButton > button[kind="primary"] p {
            color: #ffffff !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background: #21865B;
            border-color: #21865B;
        }
        div[data-testid="stDataFrame"] {
            background: #ffffff;
            border: 1px solid #DCE7E0;
            border-radius: 10px;
        }
        .ledger-hero {
            align-items: center;
            background: #103D30;
            border: 1px solid #21865B;
            border-radius: 14px;
            color: #ffffff;
            display: flex;
            justify-content: space-between;
            gap: 1.5rem;
            margin: 0.15rem 0 1.15rem;
            padding: 1rem 1.45rem;
            box-shadow: 0 4px 14px rgba(16, 61, 48, 0.12);
        }
        .ledger-eyebrow {
            color: #BFE7D2;
            font-size: 0.95rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .ledger-title {
            color: #ffffff;
            font-size: clamp(2.75rem, 3.3vw, 3rem);
            font-weight: 750;
            letter-spacing: -0.035em;
            line-height: 1.1;
            margin: 0.3rem 0;
        }
        .ledger-tagline {
            color: #CBE8D7;
            font-size: 1.15rem;
            font-weight: 650;
        }
        .ledger-breadcrumb {
            color: #E5F1E9;
            font-size: 1.125rem;
            font-weight: 700;
            line-height: 1.4;
            text-align: right;
        }
        .ledger-subtitle {
            color: #E5F1E9;
            font-size: 1.125rem;
            font-weight: 600;
            line-height: 1.45;
            text-align: right;
        }
        .ledger-demo-badge {
            background: #DCEBDD;
            border: 1px solid #BFE7D2;
            border-radius: 999px;
            color: #103D30;
            display: inline-block;
            font-size: 0.94rem;
            font-weight: 750;
            letter-spacing: 0.055em;
            margin-top: 0.55rem;
            padding: 0.38rem 0.72rem;
        }
        .home-welcome {
            align-items: center;
            background: #103D30;
            border: 1px solid #21865B;
            border-radius: 16px;
            box-shadow: 0 4px 14px rgba(16, 61, 48, 0.12);
            color: #ffffff;
            display: grid;
            gap: 2rem;
            grid-template-columns: minmax(0, 1.7fr) minmax(220px, 0.7fr);
            margin: 0.15rem 0 1rem;
            padding: clamp(1.5rem, 3vw, 2.5rem);
        }
        .home-welcome-title {
            color: #ffffff;
            font-size: clamp(2.4rem, 3.5vw, 3.1rem);
            font-weight: 750;
            letter-spacing: -0.035em;
            line-height: 1.1;
            margin: 0.45rem 0;
        }
        .home-welcome-tagline {
            color: #CBE8D7;
            font-size: clamp(1.35rem, 1.8vw, 1.6rem);
            font-weight: 700;
            line-height: 1.3;
            margin: 0.6rem 0;
        }
        .home-welcome-description {
            color: #F1F7F3;
            font-size: clamp(1.05rem, 1.2vw, 1.2rem);
            font-weight: 500;
            line-height: 1.55;
            margin: 0.7rem 0 0;
            max-width: 62rem;
        }
        .home-welcome-meta {
            border-left: 1px solid rgba(203, 232, 215, 0.45);
            padding-left: 1.5rem;
        }
        .home-breadcrumb {
            color: #E5F1E9;
            font-size: 1.05rem;
            font-weight: 700;
            line-height: 1.4;
        }
        .home-disclosure {
            background: #DCEBDD;
            border: 1px solid #BFE7D2;
            border-radius: 10px;
            color: #103D30;
            display: inline-block;
            font-size: 0.9rem;
            font-weight: 750;
            letter-spacing: 0.04em;
            line-height: 1.4;
            margin-top: 0.8rem;
            padding: 0.55rem 0.7rem;
        }
        .home-section {
            margin-top: 1.35rem;
        }
        .home-section-title {
            color: #103D30;
            font-size: clamp(1.55rem, 1.9vw, 1.8rem);
            font-weight: 750;
            letter-spacing: -0.02em;
            line-height: 1.25;
            margin: 0 0 0.8rem;
        }
        .home-card-grid {
            display: grid;
            gap: 1rem;
        }
        .home-principles-grid {
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }
        .home-capabilities-grid {
            grid-template-columns: repeat(4, minmax(0, 1fr));
        }
        .home-card {
            background: #ffffff;
            border: 1px solid #DCE7E0;
            border-left: 4px solid #21865B;
            border-radius: 12px;
            box-shadow: 0 2px 8px rgba(16, 61, 48, 0.05);
            min-height: 8.5rem;
            padding: 1.05rem 1.15rem;
        }
        .home-card-title {
            color: #103D30;
            font-size: clamp(1.375rem, 1.5vw, 1.5rem);
            font-weight: 750;
            line-height: 1.25;
            margin: 0 0 0.45rem;
        }
        .home-card p {
            color: #40594D;
            font-size: clamp(1rem, 1.05vw, 1.1rem);
            font-weight: 500;
            line-height: 1.5;
            margin: 0;
        }
        .home-footer {
            align-items: center;
            background: #ffffff;
            border: 1px solid #DCE7E0;
            border-radius: 12px;
            color: #40594D;
            display: flex;
            flex-wrap: wrap;
            font-size: 1rem;
            gap: 0.6rem 1.5rem;
            justify-content: space-between;
            margin-top: 1.5rem;
            padding: 1rem 1.2rem;
        }
        .home-footer strong {
            color: #103D30;
        }
        [data-testid="stSidebar"] {
            background: #E7EFEA;
            border-right: 1px solid #D4E1D9;
        }
        .sidebar-brand {
            border-bottom: 1px solid #D4E1D9;
            margin: 0 0 0.75rem;
            padding: 0.15rem 0 0.9rem;
        }
        .sidebar-brand-title {
            color: #103D30;
            font-size: 1.65rem;
            font-weight: 750;
            letter-spacing: -0.025em;
        }
        .sidebar-brand-tagline {
            color: #4B6257;
            font-size: 1.08rem;
            font-weight: 650;
            margin-top: 0.12rem;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #103D30;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            align-items: flex-start;
            border-radius: 8px;
            color: #29483A;
            display: flex;
            font-size: clamp(1.125rem, 1.25vw, 1.2rem) !important;
            font-weight: 600;
            line-height: 1.4;
            margin: 0.22rem 0;
            min-height: 3rem;
            padding: 0.62rem 0.72rem;
            transition: background-color 120ms ease, color 120ms ease;
            width: 100%;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: #21865B;
            color: #ffffff !important;
            font-weight: 750 !important;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked):hover {
            background: #176B48;
            color: #ffffff;
        }
        [data-testid="stSidebar"] [role="radiogroup"] input[type="radio"] {
            height: 1px;
            margin: 0;
            opacity: 0;
            overflow: hidden;
            position: absolute;
            width: 1px;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {
            outline: 3px solid #103D30;
            outline-offset: 2px;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label > div {
            width: 100%;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label p {
            color: inherit !important;
            font-size: clamp(18px, 1.25vw, 19px) !important;
            font-weight: inherit !important;
            line-height: inherit;
            margin: 0;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child {
            display: none;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: #DCE9E1;
            color: #103D30;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: #DCE7E0 !important;
            border-radius: 12px !important;
            box-shadow: 0 2px 8px rgba(16, 61, 48, 0.04);
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid #D4E1D9;
        }
        .stTabs [data-baseweb="tab"] {
            color: #40594D;
            font-size: 1.1rem !important;
            font-weight: 650;
            padding: 0.7rem 0.95rem;
        }
        .stTabs [aria-selected="true"] {
            color: #103D30 !important;
        }
        [data-testid="stDataFrame"],
        [data-testid="stTable"],
        [data-testid="stDataFrame"] table,
        [data-testid="stTable"] table {
            color: #253B32;
            font-size: 17px !important;
            line-height: 1.4;
        }
        [data-testid="stTable"] th,
        [data-testid="stTable"] td {
            font-size: 17px !important;
            line-height: 1.4;
            padding: 0.55rem 0.7rem;
        }
        [data-testid="stTable"] th {
            font-weight: 700;
        }
        [data-testid="stDataFrame"] {
            --gdg-font-size: 17px;
            --gdg-font-family: "Segoe UI", Arial, sans-serif;
        }
        [data-testid="stDataFrame"] iframe {
            font-size: 17px !important;
        }
        [data-testid="stMain"] .js-plotly-plot .gtitle {
            font-weight: 700 !important;
        }
        @media (max-width: 700px) {
            .block-container {
                padding-left: 0.9rem;
                padding-right: 0.9rem;
                padding-top: 1rem;
            }
            .ledger-hero {
                align-items: flex-start;
                flex-direction: column;
                gap: 0.4rem;
            }
            .ledger-breadcrumb,
            .ledger-subtitle {
                text-align: left;
            }
            .ledger-title {
                font-size: clamp(2rem, 8vw, 2.5rem);
            }
            .home-welcome {
                align-items: flex-start;
                gap: 1.1rem;
                grid-template-columns: minmax(0, 1fr);
            }
            .home-welcome-meta {
                border-left: 0;
                border-top: 1px solid rgba(203, 232, 215, 0.45);
                padding-left: 0;
                padding-top: 0.9rem;
            }
            .home-welcome-title {
                font-size: clamp(2rem, 8vw, 2.6rem);
            }
            .home-principles-grid,
            .home-capabilities-grid {
                grid-template-columns: minmax(0, 1fr);
            }
            .home-footer {
                align-items: flex-start;
                flex-direction: column;
                gap: 0.35rem;
            }
            [data-testid="stMain"] h1 {
                font-size: 1.8rem !important;
            }
            [data-testid="stMain"] h2 {
                font-size: 1.55rem !important;
            }
            [data-testid="stMain"] h3 {
                font-size: 1.75rem !important;
            }
            [data-testid="stMain"] h4 {
                font-size: 1.3rem !important;
            }
            [data-testid="stVerticalBlockBorderWrapper"] h4 {
                font-size: 1.15rem !important;
            }
            [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
            [data-testid="stMain"] [data-testid="stAlertContent"] p {
                font-size: 1rem !important;
            }
            [data-testid="stMain"] [data-testid="stCaptionContainer"],
            [data-testid="stMain"] [data-testid="stCaptionContainer"] p {
                font-size: 0.9rem !important;
            }
            [data-testid="stMetricValue"] {
                font-size: clamp(1.75rem, 6vw, 2.1rem) !important;
            }
            [data-testid="stMetricLabel"] {
                font-size: 1rem !important;
            }
            [data-testid="stMetric"] {
                min-height: 7.25rem;
                padding: 0.9rem;
            }
            div.stButton > button {
                font-size: 1rem !important;
                min-height: 2.8rem;
            }
        }
        .building-photo-placeholder {
            align-items: center;
            background: #E7EFEA;
            border: 1px solid #DCE7E0;
            border-radius: 10px;
            color: #365848;
            display: flex;
            font-size: 1.125rem;
            gap: 0.75rem;
            height: 110px;
            justify-content: center;
            margin-bottom: 0.75rem;
        }
        .building-photo-placeholder span:first-child {
            font-size: 2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_verification(result: dict[str, object]) -> None:
    """Display a chain verification result clearly."""
    if result["valid"]:
        st.success("PASS · Ledger verification passed: the hash chain is valid.")
        return

    st.error(
        "FAIL · Ledger verification failed. "
        f"First broken index: {result['first_broken_index']}; "
        f"reason: {result['reason']}."
    )


def load_signature_data(path: Path) -> dict[str, str]:
    """Load and validate the saved JSON signature record."""
    with path.open("r", encoding="utf-8") as signature_file:
        signature_data = json.load(signature_file)

    if not isinstance(signature_data, dict):
        raise ValueError("The signature file must contain a JSON object.")
    if not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in signature_data.items()
    ):
        raise ValueError("The signature JSON must contain string fields.")
    return signature_data


def make_tampered_copy(frame: pd.DataFrame) -> tuple[pd.DataFrame, int, str] | None:
    """Change one numeric ledger value in a copy without updating its hash."""
    if frame.empty:
        return None

    preferred_columns = (
        "grid_kwh",
        "solar_generated",
        "diesel_kwh",
        "emissions_kg",
        "solar_self",
        "renewable_share",
    )
    for column in preferred_columns:
        if column not in frame.columns:
            continue
        if not pd.api.types.is_numeric_dtype(frame[column]):
            continue

        original_value = frame.iloc[0][column]
        if pd.isna(original_value):
            continue

        tampered = frame.copy()
        row_index = tampered.index[0]
        tampered.at[row_index, column] = float(original_value) + 1.0
        return tampered, 0, column

    return None


def run_tamper_rebuild_demo() -> dict[str, object]:
    """Demonstrate tampering and rebuilding without writing any files."""
    fresh_ledger = load_ledger(LEDGER_PATH)
    original_verification = verify_chain(fresh_ledger)

    signature_data: dict[str, str] | None = None
    signature_errors: list[str] = []
    try:
        signature_data = load_signature_data(SIGNATURE_PATH)
    except (OSError, ValueError) as error:
        signature_errors.append(str(error))

    signing_key: bytes | None = None
    try:
        signing_key = load_signing_key()
    except ValueError as error:
        signature_errors.append(str(error))

    tamper_result = make_tampered_copy(fresh_ledger)
    if tamper_result is None:
        return {
            "error": "No numeric record value is available for the tamper demo.",
            "signature_error": "; ".join(signature_errors),
        }

    tampered_ledger, changed_index, changed_column = tamper_result
    tampered_verification = verify_chain(tampered_ledger)
    rebuilt_ledger = build_ledger(tampered_ledger)
    rebuilt_verification = verify_chain(rebuilt_ledger)

    original_signature_valid: bool | None = None
    tampered_signature_valid: bool | None = None
    rebuilt_signature_valid: bool | None = None
    if signature_data is not None and signing_key is not None:
        original_signature_valid = verify_ledger_signature(
            fresh_ledger,
            signature_data,
            signing_key,
        )
        tampered_signature_valid = verify_ledger_signature(
            tampered_ledger,
            signature_data,
            signing_key,
        )
        rebuilt_signature_valid = verify_ledger_signature(
            rebuilt_ledger,
            signature_data,
            signing_key,
        )

    return {
        "changed_index": changed_index,
        "changed_column": changed_column,
        "original_verification": original_verification,
        "original_signature_valid": original_signature_valid,
        "tampered_verification": tampered_verification,
        "tampered_signature_valid": tampered_signature_valid,
        "rebuilt_verification": rebuilt_verification,
        "rebuilt_signature_valid": rebuilt_signature_valid,
        "signature_error": "; ".join(signature_errors),
    }


def handle_run_tamper_rebuild_demo() -> None:
    """Run the demo once for a button click and retain its result."""
    try:
        result = run_tamper_rebuild_demo()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        result = {"error": f"Could not run the tamper-and-rebuild demo: {error}"}
    st.session_state[DEMO_STATE_KEY] = result


def reset_tamper_rebuild_demo() -> None:
    """Clear the stored tamper-and-rebuild demonstration result."""
    st.session_state.pop(DEMO_STATE_KEY, None)


def show_tamper_rebuild_result(result: dict[str, object]) -> None:
    """Display each stage of the tamper-and-rebuild demonstration."""
    if "error" in result:
        st.error(str(result["error"]))
        return

    def verification_status(name: str) -> str:
        """Return PASS or FAIL for a chain verification result."""
        verification = result[name]
        if isinstance(verification, dict) and verification.get("valid") is True:
            return "PASS"
        return "FAIL"

    def signature_status(name: str) -> str:
        """Return PASS, FAIL, or Unavailable for an HMAC result."""
        signature_valid = result[name]
        if signature_valid is True:
            return "PASS"
        if signature_valid is False:
            return "FAIL"
        return "Unavailable"

    stages = pd.DataFrame(
        [
            {
                "Stage": "Original ledger",
                "SHA-256": verification_status("original_verification"),
                "Original HMAC": signature_status("original_signature_valid"),
            },
            {
                "Stage": "Tampered ledger",
                "SHA-256": verification_status("tampered_verification"),
                "Original HMAC": signature_status("tampered_signature_valid"),
            },
            {
                "Stage": "Rebuilt ledger",
                "SHA-256": verification_status("rebuilt_verification"),
                "Original HMAC": signature_status("rebuilt_signature_valid"),
            },
        ]
    )
    st.dataframe(stages, hide_index=True, width="stretch")

    st.caption(
        f"Changed `{result['changed_column']}` in row {result['changed_index']} "
        "in memory only. Saved files were not changed."
    )

    original_signature_valid = result["original_signature_valid"]
    if original_signature_valid is None:
        st.warning(
            "HMAC comparison could not be completed: "
            f"{result['signature_error'] or 'signature or key unavailable'}"
        )


def style_chart(figure: go.Figure) -> go.Figure:
    """Apply consistent typography, grid lines, and spacing to a Plotly chart."""
    figure.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        font={"family": "Arial, sans-serif", "color": CHARCOAL, "size": 16},
        title={"font": {"size": 23, "color": PRIMARY_GREEN}, "x": 0.02, "xanchor": "left"},
        legend={
            "title": None,
            "orientation": "h",
            "y": 1.1,
            "x": 0,
            "font": {"size": 16},
        },
        hoverlabel={
            "bgcolor": PRIMARY_GREEN,
            "bordercolor": ACCENT_GREEN,
            "font": {"color": "#FFFFFF", "size": 15},
        },
        margin={"l": 20, "r": 24, "t": 78, "b": 22},
        height=440,
    )
    figure.update_xaxes(
        showgrid=False,
        linecolor="#DCE7E0",
        tickfont={"size": 16},
        title_font={"size": 16},
    )
    figure.update_yaxes(
        gridcolor="#E8EEE9",
        zerolinecolor="#DCE7E0",
        tickfont={"size": 16},
        title_font={"size": 16},
    )
    return figure


def filter_by_date(ledger: pd.DataFrame) -> pd.DataFrame:
    """Show a date-range selector and return records within the chosen dates."""
    first_date = ledger["timestamp"].min().date()
    last_date = ledger["timestamp"].max().date()
    if "reporting_period" not in st.session_state:
        st.session_state["reporting_period"] = (first_date, last_date)
    chosen_dates = st.sidebar.date_input(
        "Reporting period",
        min_value=first_date,
        max_value=last_date,
        key="reporting_period",
        help=(
            "Filters the hourly charts, metric cards, Smart Sustainability Insights, "
            "Smart Sustainability Advisor, Smart Campus Building Intelligence, "
            "quality counts, and record selector."
        ),
    )

    if isinstance(chosen_dates, (tuple, list)):
        if len(chosen_dates) == 2:
            start_date, end_date = chosen_dates
        elif len(chosen_dates) == 1:
            start_date = end_date = chosen_dates[0]
        else:
            return ledger.iloc[0:0]
    else:
        start_date = end_date = chosen_dates

    if not isinstance(start_date, date) or not isinstance(end_date, date):
        return ledger.iloc[0:0]

    within_range = ledger["timestamp"].dt.date.between(start_date, end_date)
    return ledger.loc[within_range]


def navigate_to_page(page: str) -> None:
    """Persist the page selected by a compact dashboard navigation button."""
    if page in NAVIGATION_OPTIONS:
        st.session_state["active_page"] = page


def show_home_page() -> None:
    """Render the welcoming, analytics-free platform introduction."""
    st.markdown(
        """
        <section class="home-welcome">
            <div>
                <div class="ledger-eyebrow">Team Aether · SUSTAIN-IQ 2026 · CE 05</div>
                <div class="home-welcome-title">Welcome to Campus-Ledger</div>
                <div class="home-welcome-tagline">
                    A smarter campus. A greener future.
                </div>
                <p class="home-welcome-description">
                    An intelligent platform that helps educational institutions
                    understand energy consumption, improve sustainability and
                    maintain trustworthy carbon records.
                </p>
            </div>
            <div class="home-welcome-meta">
                <div class="home-breadcrumb">Campus-Ledger &rsaquo; Home</div>
                <div class="home-disclosure">
                    SYNTHETIC DEMONSTRATION DATA · NOT LIVE MONITORING
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.button(
        "Get Started",
        type="primary",
        key="home_get_started",
        on_click=navigate_to_page,
        args=("Campus Overview",),
    )
    st.markdown(
        """
        <section class="home-section">
            <div class="home-section-title" role="heading" aria-level="2">
                Core principles
            </div>
            <div class="home-card-grid home-principles-grid">
                <article class="home-card">
                    <div class="home-card-title" role="heading" aria-level="3">Measure</div>
                    <p>Understand your campus electricity consumption and environmental impact.</p>
                </article>
                <article class="home-card">
                    <div class="home-card-title" role="heading" aria-level="3">Verify</div>
                    <p>Maintain transparent and trustworthy energy records.</p>
                </article>
                <article class="home-card">
                    <div class="home-card-title" role="heading" aria-level="3">Reduce</div>
                    <p>Identify opportunities for a more sustainable campus.</p>
                </article>
            </div>
        </section>
        <section class="home-section">
            <div class="home-section-title" role="heading" aria-level="2">
                Platform capabilities
            </div>
            <div class="home-card-grid home-capabilities-grid">
                <article class="home-card">
                    <div class="home-card-title" role="heading" aria-level="3">Energy Management</div>
                    <p>Understand energy patterns and make informed campus decisions.</p>
                </article>
                <article class="home-card">
                    <div class="home-card-title" role="heading" aria-level="3">Building Intelligence</div>
                    <p>Explore how energy use is shared across campus buildings.</p>
                </article>
                <article class="home-card">
                    <div class="home-card-title" role="heading" aria-level="3">Smart Sustainability</div>
                    <p>Find practical ways to improve campus sustainability.</p>
                </article>
                <article class="home-card">
                    <div class="home-card-title" role="heading" aria-level="3">Transparent Auditing</div>
                    <p>Review clear records and understand how they can be verified.</p>
                </article>
            </div>
        </section>
        <footer class="home-footer">
            <strong>Developed by Team Aether</strong>
            <span>Visvesvaraya Technological University, CPGS Mysuru</span>
            <span>Measure. Verify. Reduce.</span>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def persist_selectbox_value(widget_key: str, state_key: str) -> None:
    """Copy a transient widget value to durable session state."""
    st.session_state[state_key] = st.session_state[widget_key]


def persistent_selectbox(
    label: str,
    options: list[object],
    *,
    widget_key: str,
    state_key: str,
    default: object,
    format_func: Callable[..., str] | None = None,
) -> object | None:
    """Render a selectbox whose value survives navigation to another page."""
    if not options:
        return None
    selected_value = st.session_state.get(state_key, default)
    if selected_value not in options:
        selected_value = default if default in options else options[0]
        st.session_state[state_key] = selected_value
    st.session_state[widget_key] = selected_value
    optional_arguments = (
        {"format_func": format_func} if format_func is not None else {}
    )
    return st.selectbox(
        label,
        options=options,
        key=widget_key,
        on_change=persist_selectbox_value,
        args=(widget_key, state_key),
        **optional_arguments,
    )


def show_return_to_overview_button() -> None:
    """Render a consistent one-click route back to the landing page."""
    st.button(
        "← Campus Overview",
        key="return_to_campus_overview",
        on_click=navigate_to_page,
        args=("Campus Overview",),
    )


def numeric_insight_column(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return finite numeric values, coercing absent or invalid values to missing."""
    if column not in frame.columns:
        return pd.Series(float("nan"), index=frame.index, dtype="float64")

    values = pd.to_numeric(frame[column], errors="coerce")
    finite_values = values.map(
        lambda value: pd.notna(value) and math.isfinite(float(value))
    )
    return values.where(finite_values)


def calculate_sustainability_insights(frame: pd.DataFrame) -> dict[str, object]:
    """Calculate dashboard insight values from the selected ledger records."""
    solar_generated = numeric_insight_column(frame, "solar_generated")
    solar_export = numeric_insight_column(frame, "solar_export")
    renewable_share = numeric_insight_column(frame, "renewable_share")
    grid_kwh = numeric_insight_column(frame, "grid_kwh")
    diesel_kwh = numeric_insight_column(frame, "diesel_kwh")
    carbon_intensity = numeric_insight_column(frame, "carbon_intensity")
    emissions_kg = numeric_insight_column(frame, "emissions_kg")

    analysis = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(frame["timestamp"], errors="coerce"),
            "solar_generated": solar_generated,
            "solar_export": solar_export,
            "renewable_share": renewable_share,
            "grid_kwh": grid_kwh,
            "carbon_intensity": carbon_intensity,
            "emissions_kg": emissions_kg,
            "diesel_kwh": diesel_kwh,
        },
        index=frame.index,
    )
    analysis["grid_emissions_kg"] = (
        analysis["grid_kwh"] * analysis["carbon_intensity"]
    )

    def total(series: pd.Series) -> float | None:
        """Return a finite total or None when no usable readings exist."""
        if series.notna().sum() == 0:
            return None
        value = float(series.sum(min_count=1))
        return value if math.isfinite(value) else None

    def ranked_rows(
        column: str,
        *,
        ascending: bool,
        eligible: pd.Series | None = None,
        limit: int = 3,
    ) -> pd.DataFrame:
        """Return the highest or lowest usable observations for one measure."""
        displayed_columns = ["timestamp", column]
        if column == "grid_emissions_kg":
            displayed_columns.extend(["grid_kwh", "carbon_intensity"])
        rows = analysis.loc[:, displayed_columns].dropna(subset=["timestamp", column])
        if eligible is not None:
            rows = rows.loc[eligible.reindex(rows.index, fill_value=False)]
        return rows.sort_values(
            [column, "timestamp"],
            ascending=[ascending, True],
            kind="mergesort",
        ).head(limit)

    solar_total = total(solar_generated)
    export_total = total(solar_export)
    export_share = (
        export_total / solar_total
        if export_total is not None and solar_total is not None and solar_total > 0
        else None
    )
    diesel_total = total(diesel_kwh)
    diesel_emissions = (
        diesel_total * DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH
        if diesel_total is not None
        else None
    )

    grid_periods = analysis["grid_kwh"].gt(0) & analysis["carbon_intensity"].notna()
    high_intensity = ranked_rows(
        "carbon_intensity", ascending=False, eligible=grid_periods, limit=1
    )
    low_intensity = ranked_rows(
        "carbon_intensity", ascending=True, eligible=grid_periods, limit=1
    )
    intensity_gap = None
    if not high_intensity.empty and not low_intensity.empty:
        intensity_gap = float(
            high_intensity.iloc[0]["carbon_intensity"]
            - low_intensity.iloc[0]["carbon_intensity"]
        )

    profile = analysis.loc[:, ["timestamp", "solar_generated", "renewable_share"]].dropna(
        subset=["timestamp"]
    )
    if not profile.empty:
        profile = profile.assign(hour=profile["timestamp"].dt.hour)
        profile = (
            profile.groupby("hour", as_index=False)
            .agg(
                solar_generated=("solar_generated", "mean"),
                renewable_share=("renewable_share", "mean"),
            )
        )

    quality_counts: dict[str, int] = {}
    if "quality" in frame.columns:
        quality_counts = {
            quality: int(frame["quality"].eq(quality).fillna(False).sum())
            for quality in QUALITY_FLAGS
        }

    missing_counts = {
        column: int(values.isna().sum())
        for column, values in (
            ("solar_generated", solar_generated),
            ("solar_export", solar_export),
            ("renewable_share", renewable_share),
            ("grid_kwh", grid_kwh),
            ("carbon_intensity", carbon_intensity),
            ("emissions_kg", emissions_kg),
            ("diesel_kwh", diesel_kwh),
        )
    }

    return {
        "analysis": analysis,
        "solar_total": solar_total,
        "export_total": export_total,
        "export_share": export_share,
        "solar_peaks": ranked_rows("solar_generated", ascending=False),
        "renewable_peaks": ranked_rows("renewable_share", ascending=False),
        "grid_emission_peaks": ranked_rows(
            "grid_emissions_kg",
            ascending=False,
            eligible=grid_periods,
        ),
        "high_intensity": high_intensity,
        "low_intensity": low_intensity,
        "intensity_gap": intensity_gap,
        "highest_emission_hours": ranked_rows("emissions_kg", ascending=False, limit=8),
        "diesel_hours": int(diesel_kwh.gt(0).sum()),
        "diesel_total": diesel_total,
        "diesel_emissions": diesel_emissions,
        "profile": profile,
        "quality_counts": quality_counts,
        "missing_counts": missing_counts,
    }


def format_insight_number(value: object, decimals: int = 2) -> str:
    """Format a finite insight value or mark it unavailable."""
    if value is None or pd.isna(value):
        return "Unavailable"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "Unavailable"
    return f"{number:,.{decimals}f}" if math.isfinite(number) else "Unavailable"


def show_insight_records(
    heading: str,
    records: pd.DataFrame,
    value_column: str,
    unit: str,
    *,
    percent: bool = False,
) -> None:
    """Render a compact list of the highest-ranked hourly observations."""
    st.markdown(f"**{heading}**")
    if records.empty:
        st.caption("No usable values in the selected date range.")
        return

    for _, record in records.iterrows():
        value = float(record[value_column])
        formatted_value = f"{value:.1%}" if percent else f"{value:,.2f} {unit}"
        st.markdown(
            f"- {record['timestamp']:%b %d, %H:%M} — {formatted_value}"
        )


def show_smart_sustainability_insights(frame: pd.DataFrame) -> None:
    """Render indicative, date-filtered sustainability insights and caveats."""
    st.subheader("Smart Sustainability Insights")
    st.caption(
        "Indicative insights based on synthetic data. Results update with the "
        "selected reporting period and are not forecasts or verified operating advice."
    )
    if frame.empty:
        st.info("No records are available to calculate insights for this date range.")
        return

    insights = calculate_sustainability_insights(frame)
    export_share = insights["export_share"]
    cards = st.columns(4)
    cards[0].metric(
        "Solar exported",
        f"{format_insight_number(insights['export_total'])} kWh",
        delta=(
            f"{export_share:.1%} of generation"
            if export_share is not None
            else "Share unavailable"
        ),
        delta_color="off",
    )
    cards[1].metric("Diesel-use hours", f"{insights['diesel_hours']:,}")
    cards[2].metric(
        "Diesel consumption",
        f"{format_insight_number(insights['diesel_total'])} kWh",
    )
    cards[3].metric(
        "Diesel emissions",
        f"{format_insight_number(insights['diesel_emissions'])} kg CO₂",
    )

    peak_columns = st.columns(2)
    with peak_columns[0]:
        show_insight_records(
            "Peak solar generation",
            insights["solar_peaks"],
            "solar_generated",
            "kWh",
        )
    with peak_columns[1]:
        show_insight_records(
            "Highest renewable-share hours",
            insights["renewable_peaks"],
            "renewable_share",
            "%",
            percent=True,
        )

    grid_columns = st.columns(2)
    with grid_columns[0]:
        st.markdown("**Highest grid-emission periods**")
        grid_emission_peaks = insights["grid_emission_peaks"]
        if grid_emission_peaks.empty:
            st.caption("No usable grid consumption and carbon-intensity pairs.")
        else:
            for _, record in grid_emission_peaks.iterrows():
                st.markdown(
                    f"- {record['timestamp']:%b %d, %H:%M} — "
                    f"{record['grid_kwh']:,.2f} kWh × "
                    f"{record['carbon_intensity']:.3f} kg CO₂/kWh = "
                    f"{record['grid_emissions_kg']:,.2f} kg CO₂"
                )
    with grid_columns[1]:
        st.markdown("**Lower-carbon grid alternative**")
        low_intensity = insights["low_intensity"]
        high_intensity = insights["high_intensity"]
        if low_intensity.empty:
            st.caption("No non-zero grid-consumption hours have usable carbon intensity.")
        else:
            low = low_intensity.iloc[0]
            st.markdown(
                f"- {low['timestamp']:%b %d, %H:%M} — "
                f"{low['carbon_intensity']:.3f} kg CO₂/kWh"
            )
            if not high_intensity.empty:
                high = high_intensity.iloc[0]
                st.caption(
                    "Highest observed grid intensity: "
                    f"{high['timestamp']:%b %d, %H:%M} at "
                    f"{high['carbon_intensity']:.3f} kg CO₂/kWh."
                )

    chart_columns = st.columns(2)
    profile = insights["profile"]
    with chart_columns[0]:
        if profile.empty:
            st.info("No usable hourly solar or renewable-share profile is available.")
        else:
            profile_chart = go.Figure()
            profile_chart.add_trace(
                go.Bar(
                    x=profile["hour"],
                    y=profile["solar_generated"],
                    name="Average solar generation",
                    marker_color=ENERGY_COLORS["solar_generated"],
                    opacity=0.75,
                    hovertemplate="Hour %{x}:00<br>Solar: %{y:.2f} kWh<extra></extra>",
                )
            )
            profile_chart.add_trace(
                go.Scatter(
                    x=profile["hour"],
                    y=profile["renewable_share"],
                    name="Average renewable share",
                    yaxis="y2",
                    mode="lines+markers",
                    line={"color": "#d2a84a", "width": 2},
                    hovertemplate="Hour %{x}:00<br>Renewable share: %{y:.1%}<extra></extra>",
                )
            )
            profile_chart.update_layout(
                title="Average solar generation and renewable share by hour",
                xaxis={"title": "Hour of day", "dtick": 2},
                yaxis={"title": "Solar generation (kWh)"},
                yaxis2={
                    "title": "Renewable share",
                    "overlaying": "y",
                    "side": "right",
                    "tickformat": ".0%",
                    "rangemode": "tozero",
                },
                barmode="overlay",
                height=360,
            )
            st.plotly_chart(style_chart(profile_chart), width="stretch")

    highest_emission_hours = insights["highest_emission_hours"]
    with chart_columns[1]:
        if highest_emission_hours.empty:
            st.info("No usable hourly emissions values are available to chart.")
        else:
            emissions_chart = px.bar(
                highest_emission_hours.sort_values("timestamp"),
                x="timestamp",
                y="emissions_kg",
                labels={"timestamp": "Hour", "emissions_kg": "Emissions (kg CO₂)"},
                title="Highest-emission hours in this period",
                color_discrete_sequence=["#2e7652"],
            )
            emissions_chart.update_xaxes(tickformat="%b %d<br>%H:%M")
            st.plotly_chart(style_chart(emissions_chart), width="stretch")

    st.markdown("**Indicative recommendations**")
    export_total = insights["export_total"]
    if export_total is not None and export_total > 0:
        export_share_note = (
            f" ({export_share:.1%} of generation)"
            if export_share is not None
            else " (percentage unavailable because total generation is zero or missing)"
        )
        st.markdown(
            f"- **Storage assessment:** {export_total:,.2f} kWh of solar was exported "
            f"{export_share_note}. Review the export "
            "profile as a possible storage opportunity; battery capacity, efficiency, "
            "and savings are not available from this ledger."
        )
    elif export_total is not None:
        st.markdown(
            "- **Storage assessment:** No exported solar is recorded in this period, "
            "so this ledger shows no measured surplus to size storage against. "
            "Storage suitability cannot be inferred without battery and interval "
            "operating data."
        )
    else:
        st.markdown(
            "- **Storage assessment:** Export readings are unavailable, so a "
            "solar-surplus opportunity cannot be quantified from this period."
        )

    high_intensity = insights["high_intensity"]
    low_intensity = insights["low_intensity"]
    intensity_gap = insights["intensity_gap"]
    if not high_intensity.empty and not low_intensity.empty and intensity_gap is not None:
        high = high_intensity.iloc[0]
        low = low_intensity.iloc[0]
        hypothetical_per_kwh = max(0.0, intensity_gap)
        st.markdown(
            "- **Flexible-load scheduling:** Consider whether non-critical loads can "
            f"move from the higher-intensity hour ({high['timestamp']:%b %d, %H:%M}; "
            f"{high['carbon_intensity']:.3f} kg CO₂/kWh) toward the observed lower "
            f"intensity hour ({low['timestamp']:%b %d, %H:%M}; "
            f"{low['carbon_intensity']:.3f} kg CO₂/kWh). *Illustration only:* "
            f"shifting exactly 1 kWh of grid demand between these hours, with no "
            f"losses or other changes, gives a difference of "
            f"{hypothetical_per_kwh:.3f} kg CO₂ "
            f"(1 kWh × {high['carbon_intensity']:.3f} − "
            f"1 kWh × {low['carbon_intensity']:.3f}); this is not a measured "
            "reduction or forecast."
        )
    else:
        st.markdown(
            "- **Flexible-load scheduling:** No comparable high- and low-carbon "
            "grid hours are available to calculate an illustrative shift."
        )

    profile = insights["profile"]
    if not profile.empty and profile["solar_generated"].notna().any():
        solar_peak_hour = profile.loc[profile["solar_generated"].idxmax()]
        st.markdown(
            f"- **Solar/load alignment:** Average solar generation peaks at "
            f"{int(solar_peak_hour['hour']):02d}:00 "
            f"({solar_peak_hour['solar_generated']:.2f} kWh per observed hour). "
            "Where operationally flexible, review whether loads can align with this "
            "period; the ledger does not identify flexible loads or site constraints."
        )

    diesel_total = insights["diesel_total"]
    diesel_emissions = insights["diesel_emissions"]
    if diesel_total is not None and diesel_emissions is not None:
        st.markdown(
            f"- **Diesel review:** Diesel was used in {insights['diesel_hours']:,} "
            f"hours ({diesel_total:,.2f} kWh; {diesel_emissions:,.2f} kg CO₂ using "
            "the pipeline's 0.7 kg CO₂/kWh factor). Review those periods against "
            "backup and reliability requirements before considering operational "
            "changes; no avoided emissions are assumed."
        )

    missing_counts = insights["missing_counts"]
    missing_summary = ", ".join(
        f"{column}: {count}"
        for column, count in missing_counts.items()
        if count > 0
    )
    quality_counts = insights["quality_counts"]
    if quality_counts:
        quality_summary = ", ".join(
            f"{quality}: {count:,}"
            for quality, count in quality_counts.items()
        )
    else:
        quality_summary = "quality flags unavailable"
    st.info(
        "Data quality limitations: synthetic data only; quality counts in this period "
        f"({quality_summary}). Interpolated/estimated rows are reconstructed. "
        "The final quality flag covers solar, grid, and diesel, not carbon intensity. "
        "No battery state/capacity, flexible-load labels, tariffs, or real-time grid "
        "signal is present. "
        + (
            f"Missing or invalid insight values: {missing_summary}."
            if missing_summary
            else "No missing or invalid values were found in the insight fields."
        )
    )


def persist_advisor_slider_value(widget_key: str, state_key: str) -> None:
    """Keep the flexible-load scenario setting when navigating away."""
    st.session_state[state_key] = st.session_state[widget_key]


def format_advisor_evidence(key: str, value: object) -> str:
    """Format evidence values with units implied by their descriptive field names."""
    if isinstance(value, dict):
        return ", ".join(f"{name}: {detail}" for name, detail in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value) if value else "Unavailable"
    if value is None or pd.isna(value):
        return "Unavailable"
    if isinstance(value, (int, float)):
        if "share" in key or "quantile" in key or key.endswith("_percent"):
            return f"{float(value):.1%}"
        if "ratio" in key:
            return f"{float(value):.2f}×"
        if isinstance(value, int):
            formatted = f"{value:,}"
        else:
            formatted = f"{float(value):,.4f}"
        if key.endswith("_kwh_per_hour"):
            return f"{formatted} kWh/hour"
        if key.endswith("_kg_per_kwh"):
            return f"{formatted} kg CO₂/kWh"
        if key.endswith("_per_m2"):
            return f"{formatted} kWh/m²"
        if key.endswith("_kwh"):
            return f"{formatted} kWh"
        if "_kg" in key:
            return f"{formatted} kg CO₂"
        if "record_count" in key or key.endswith("_records"):
            return f"{formatted} records"
        if key.endswith("_count"):
            return f"{formatted} buildings"
        return formatted
    return str(value)


def show_recommendation_card(recommendation: dict[str, object]) -> None:
    """Render one compact, traceable advisor recommendation."""
    icons = {
        "A": "🌙",
        "B": "⚡",
        "C": "☀️",
        "D": "🔋",
        "E": "⛽",
        "F": "📊",
        "G": "🧭",
    }
    rule_id = str(recommendation["rule_id"])
    with st.container(border=True):
        heading_columns = st.columns((5, 1))
        heading_columns[0].markdown(
            f"#### {icons.get(rule_id, '💡')} {recommendation['title']}"
        )
        heading_columns[1].markdown(f"**{recommendation['priority']} priority**")
        st.caption(f"Rule {rule_id} · {recommendation['scope']}")
        st.write(str(recommendation["detected_condition"]))

        reduction = recommendation.get("potential_carbon_reduction_kg")
        if reduction is not None:
            st.metric(
                "Illustrative potential reduction · not guaranteed",
                f"{float(reduction):,.3f} kg CO₂",
            )
        st.markdown(f"**Suggested action:** {recommendation['suggested_action']}")

        with st.expander("Why am I seeing this?", expanded=False):
            st.markdown("**Supporting numerical evidence**")
            evidence = recommendation["supporting_evidence"]
            if isinstance(evidence, dict):
                evidence_rows = [
                    {
                        "Measure": key.replace("_", " ").capitalize(),
                        "Value": format_advisor_evidence(key, value),
                    }
                    for key, value in evidence.items()
                    if key != "calculation_formula"
                ]
                if evidence_rows:
                    st.dataframe(
                        pd.DataFrame(evidence_rows),
                        hide_index=True,
                        width="stretch",
                    )

            st.markdown("**Calculation**")
            st.code(str(recommendation["calculation_formula"]))
            st.markdown("**Priority rationale**")
            st.write(str(recommendation["priority_reason"]))

            assumptions = recommendation["assumptions"]
            st.markdown("**Assumptions**")
            for assumption in assumptions:
                st.markdown(f"- {assumption}")

            quality_flags = recommendation["parent_quality_flags"]
            st.markdown("**Parent data-quality flags**")
            if isinstance(quality_flags, dict):
                st.write(
                    ", ".join(
                        f"{flag}: {count}"
                        for flag, count in quality_flags.items()
                    )
                )
            st.caption(
                "Quality flags describe the underlying campus parent readings, not "
                "independently measured building data."
            )

            parent_records = recommendation["parent_records"]
            record_count = int(recommendation["parent_record_count"])
            st.markdown("**Parent timestamps and source IDs**")
            if parent_records:
                st.caption(
                    f"Showing {len(parent_records)} representative trace rows from "
                    f"{record_count:,} evidence rows used by this rule."
                )
                st.dataframe(
                    pd.DataFrame(parent_records),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.info("No parent records were available for trace display.")

            st.markdown("**Limitations**")
            for limitation in recommendation["limitations"]:
                st.markdown(f"- {limitation}")


def show_sustainability_advisor(frame: pd.DataFrame) -> None:
    """Render date-filtered building-specific, explainable recommendations."""
    show_return_to_overview_button()
    st.subheader("Smart Sustainability Advisor")
    st.info(
        "Building recommendations use simulated allocations derived from campus "
        "records; they are not actual building meter readings."
    )
    st.caption(
        "Rule-based indicative insights from the selected reporting period. "
        "Rule B uses the same deterministic hourly source/destination pairing as "
        "the Carbon Reduction Simulator. These scenarios are not measured or "
        "guaranteed, and recommendations are not additive savings claims."
    )
    if frame.empty:
        st.warning("No campus records are available in the selected reporting period.")
        return

    controls = st.columns((1.2, 1))
    building_options = [
        ALL_BUILDINGS,
        *(building.name for building in DEFAULT_BUILDINGS),
    ]
    with controls[0]:
        selected_building = persistent_selectbox(
            "Building",
            building_options,
            widget_key="advisor_building_widget",
            state_key="advisor_building_state",
            default=ALL_BUILDINGS,
        )
    slider_widget_key = "advisor_flexible_load_percent_widget"
    slider_state_key = "advisor_flexible_load_percent_state"
    if slider_widget_key not in st.session_state:
        st.session_state[slider_widget_key] = st.session_state.get(
            slider_state_key,
            int(DEFAULT_FLEXIBLE_LOAD_PERCENT),
        )
    with controls[1]:
        flexible_load_percent = st.slider(
            "Illustrative flexible grid load (%)",
            min_value=0,
            max_value=100,
            step=5,
            key=slider_widget_key,
            on_change=persist_advisor_slider_value,
            args=(slider_widget_key, slider_state_key),
            help=(
                "Caps the illustrative shift at this share of each eligible "
                "original high-carbon grid allocation. A value of 20% is the "
                "default assumption, not a measured flexible-load share."
            ),
        )

    if "carbon_intensity" not in frame.columns:
        st.warning(
            "High-carbon shifting (Rule B) cannot be evaluated because parent "
            "carbon intensity is unavailable."
        )
    else:
        usable_intensity = pd.to_numeric(
            frame["carbon_intensity"],
            errors="coerce",
        )
        if usable_intensity.isna().any():
            st.warning(
                f"Carbon intensity is unavailable or invalid for "
                f"{int(usable_intensity.isna().sum())} of {len(frame)} parent rows. "
                "The full-period building allocation may therefore be unavailable; "
                "no missing intensity is imputed by the advisor."
            )

    try:
        allocations = allocate_building_energy(frame)
        recommendations = generate_recommendations(
            frame,
            allocations,
            building=selected_building,
            flexible_load_percent=flexible_load_percent,
        )
    except (TypeError, ValueError, ArithmeticError) as error:
        st.error(f"Advisor results are unavailable for this period: {error}")
        return

    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    recommendations.sort(
        key=lambda recommendation: (
            recommendation["potential_carbon_reduction_kg"] is None,
            -float(recommendation["potential_carbon_reduction_kg"] or 0.0),
            priority_order.get(str(recommendation["priority"]), 3),
            str(recommendation["rule_id"]),
            str(recommendation["scope"]),
        )
    )

    if "solar_export" in frame.columns:
        solar_export = pd.to_numeric(frame["solar_export"], errors="coerce")
        if not solar_export.notna().any():
            st.caption(
                "Solar-export rule D is unavailable: parent export readings are "
                "missing or invalid."
            )
        elif solar_export.fillna(0).sum() <= 0:
            st.caption(
                "Solar-export rule D is not triggered: the selected period records "
                "no positive solar export."
            )
    else:
        st.caption("Solar-export rule D is unavailable: the ledger has no export column.")

    if not recommendations:
        st.info(
            "No recommendation thresholds were met with usable data in this "
            "reporting period and selection."
        )
        return

    st.markdown("#### Top actionable recommendations")
    for recommendation in recommendations[:3]:
        show_recommendation_card(recommendation)

    remaining = recommendations[3:]
    if remaining:
        with st.expander(
            f"View remaining recommendations ({len(remaining)})",
            expanded=False,
        ):
            for recommendation in remaining:
                show_recommendation_card(recommendation)


def persist_simulator_slider_value(widget_key: str, state_key: str) -> None:
    """Keep the simulator flexibility setting when navigating away."""
    st.session_state[state_key] = st.session_state[widget_key]


def reset_simulator_controls() -> None:
    """Restore the simulator's default scope and flexibility setting."""
    st.session_state["simulator_scope_state"] = ENTIRE_CAMPUS
    st.session_state["simulator_scope_widget"] = ENTIRE_CAMPUS
    st.session_state["simulator_flexible_load_percent_state"] = (
        DEFAULT_SIMULATOR_FLEXIBLE_LOAD_PERCENT
    )
    st.session_state["simulator_flexible_load_percent_widget"] = (
        DEFAULT_SIMULATOR_FLEXIBLE_LOAD_PERCENT
    )


def show_carbon_reduction_simulator(frame: pd.DataFrame) -> None:
    """Render a date-filtered, traceable hypothetical load-shifting scenario."""
    show_return_to_overview_button()
    st.subheader("Carbon Reduction Simulator")
    st.markdown("#### Explore today. Reduce tomorrow.")
    st.caption(
        "Hypothetical load shifting from observed high-carbon hours to observed "
        "lower-carbon hours. This is not a measured or guaranteed outcome."
    )
    st.info(
        "Building-level scenarios use simulated campus allocations, not independent "
        "building meter readings. Destination-hour capacity and operational "
        "feasibility are not validated."
    )

    controls = st.columns((1.15, 1.35, 0.8))
    with controls[0]:
        selected_scope = persistent_selectbox(
            "Scenario scope",
            [
                ENTIRE_CAMPUS,
                *(building.name for building in DEFAULT_BUILDINGS),
            ],
            widget_key="simulator_scope_widget",
            state_key="simulator_scope_state",
            default=ENTIRE_CAMPUS,
        )
    slider_widget_key = "simulator_flexible_load_percent_widget"
    slider_state_key = "simulator_flexible_load_percent_state"
    if slider_widget_key not in st.session_state:
        st.session_state[slider_widget_key] = st.session_state.get(
            slider_state_key,
            int(DEFAULT_SIMULATOR_FLEXIBLE_LOAD_PERCENT),
        )
    with controls[1]:
        flexible_load_percent = st.slider(
            "Flexible grid load (%)",
            min_value=0,
            max_value=50,
            step=5,
            key=slider_widget_key,
            on_change=persist_simulator_slider_value,
            args=(slider_widget_key, slider_state_key),
            help=(
                "Illustrative fraction of eligible original high-carbon grid "
                "consumption to shift. The default 20% is an assumption, not a "
                "measured flexible-load share."
            ),
        )
    with controls[2]:
        st.button(
            "Reset Scenario",
            key="simulator_reset_button",
            on_click=reset_simulator_controls,
            width="stretch",
        )

    if frame.empty:
        st.warning("No records fall within the selected reporting period.")
        return
    if selected_scope is None:
        st.error("Select a valid simulator scope.")
        return

    try:
        allocations = allocate_building_energy(frame)
        result = simulate_carbon_reduction(
            frame,
            allocations,
            building=selected_scope,
            flexible_load_percent=flexible_load_percent,
        )
    except (TypeError, ValueError, ArithmeticError) as error:
        st.error(f"Simulator results are unavailable for this period: {error}")
        return

    def metric_value(value: object, unit: str) -> str:
        if value is None or pd.isna(value):
            return "Unavailable"
        return f"{float(value):,.2f} {unit}"

    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Baseline emissions",
        metric_value(result["baseline_emissions_kg"], "kg CO₂"),
    )
    metric_columns[1].metric(
        "Scenario emissions",
        metric_value(result["scenario_emissions_kg"], "kg CO₂"),
    )
    metric_columns[2].metric(
        "Potential carbon reduction",
        metric_value(result["potential_reduction_kg"], "kg CO₂"),
    )
    metric_columns[3].metric(
        "Reduction percentage",
        metric_value(result["reduction_percentage"], "%"),
    )

    if result["status"] == "empty_period":
        st.info(result["reason"])
        return
    if result["reason"]:
        st.caption(result["reason"])
    if result["baseline_emissions_kg"] is not None:
        comparison = pd.DataFrame(
            {
                "Scenario": ["Baseline", "Hypothetical"],
                "Emissions (kg CO₂)": [
                    result["baseline_emissions_kg"],
                    result["scenario_emissions_kg"],
                ],
            }
        )
        figure = px.bar(
            comparison,
            x="Scenario",
            y="Emissions (kg CO₂)",
            color="Scenario",
            color_discrete_map={
                "Baseline": PRIMARY_GREEN,
                "Hypothetical": ACCENT_GREEN,
            },
            text_auto=".2f",
        )
        figure.update_layout(
            title="Baseline vs. hypothetical emissions",
            title_font={"size": 23, "color": PRIMARY_GREEN},
            showlegend=False,
            margin=dict(l=20, r=20, t=72, b=20),
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(color=CHARCOAL, family="Arial, sans-serif", size=16),
            yaxis_title="Emissions (kg CO₂)",
            yaxis_title_font={"size": 16},
            yaxis_tickfont={"size": 16},
            xaxis_title=None,
            xaxis_tickfont={"size": 16},
            height=440,
        )
        figure.update_traces(
            textposition="outside",
            hovertemplate="%{x}<br>%{y:,.3f} kg CO₂<extra></extra>",
        )
        st.plotly_chart(
            figure,
            width="stretch",
            key="simulator_emissions_comparison",
        )
    else:
        st.info("An emissions comparison chart is unavailable for this period.")

    st.markdown("#### Scenario calculation")
    st.markdown(
        "`shifted_grid_kwh = eligible_grid_kwh × flexible_load_fraction`  \n"
        "`potential_reduction_kg = Σ(shifted_kwh × "
        "(source_hour_intensity − destination_hour_intensity))`  \n"
        "`scenario_emissions_kg = baseline_emissions_kg − "
        "potential_reduction_kg`"
    )
    st.caption(
        f"Eligible high-carbon grid use: {result['eligible_grid_kwh']:,.2f} kWh · "
        f"Shifted electricity: {result['shifted_grid_kwh']:,.2f} kWh. "
        "The same kWh is moved between hours, so total electricity is preserved."
    )
    if result["high_carbon_threshold_kg_per_kwh"] is not None:
        st.caption(
            "Existing Advisor Rule B thresholds: source hours at or above "
            f"{result['high_carbon_threshold_kg_per_kwh']:.4f} kg CO₂/kWh; "
            "observed destination candidates at or below "
            f"{result['lower_carbon_threshold_kg_per_kwh']:.4f} kg CO₂/kWh."
        )

    with st.expander("Scenario details, traceability & limitations"):
        pairs = result["source_destination_pairs"]
        if pairs:
            st.markdown("**Observed source-to-destination hour pairs**")
            st.caption(
                f"Showing up to 20 of {len(pairs):,} hypothetical shifts. "
                "Repeated destination hours do not imply spare capacity."
            )
            st.dataframe(
                pd.DataFrame(pairs).head(20),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No source-to-destination shifts were calculated.")
        st.markdown("**Parent data-quality flags**")
        st.json(result["quality_flags"])
        st.markdown("**Assumptions**")
        for assumption in result["assumptions"]:
            st.markdown(f"- {assumption}")
        st.markdown("**Limitations**")
        for limitation in result["limitations"]:
            st.markdown(f"- {limitation}")


def advisor_actions_for_alerts(
    history: pd.DataFrame,
    reporting_period: pd.DataFrame,
    allocations: pd.DataFrame | None,
) -> list[dict[str, object]]:
    """Reuse existing Advisor recommendations as contextual alert actions."""
    if allocations is None or reporting_period.empty:
        return []
    selected_timestamps = set(reporting_period["timestamp"])
    period_allocations = allocations.loc[
        allocations["timestamp"].isin(selected_timestamps)
    ]
    return generate_recommendations(
        reporting_period,
        period_allocations,
        building=ALL_BUILDINGS,
        flexible_load_percent=DEFAULT_FLEXIBLE_LOAD_PERCENT,
    )


def show_overview_energy_alerts(
    history: pd.DataFrame,
    reporting_period: pd.DataFrame,
) -> None:
    """Show a compact date-filtered alert summary and quick-access link."""
    st.markdown("#### Smart Energy Alerts")
    try:
        result = detect_energy_alerts(
            history,
            reporting_period,
            threshold_percent=DEFAULT_ALERT_THRESHOLD_PERCENT,
        )
    except (TypeError, ValueError, ArithmeticError) as error:
        st.warning(f"Energy alert summary is unavailable: {error}")
        result = {
            "alerts": [],
            "insufficient_history_count": 0,
            "status": "unavailable",
        }

    with st.container(border=True):
        columns = st.columns((1, 1, 1.7, 1.1))
        alerts = result.get("alerts", [])
        high_count = sum(alert.get("severity") == "High" for alert in alerts)
        columns[0].metric("Detected alerts", f"{len(alerts):,}")
        columns[1].metric("High severity", f"{high_count:,}")
        columns[2].caption(
            f"{result.get('insufficient_history_count', 0):,} selected hours lack "
            "enough comparable history. Historical demonstration data only; "
            "not real-time monitoring."
        )
        columns[3].button(
            "Open Smart Energy Alerts",
            key="overview_nav_energy_alerts",
            on_click=navigate_to_page,
            args=("Smart Energy Alerts",),
            width="stretch",
        )
        if alerts:
            def alert_priority(alert: dict[str, object]) -> tuple[int, float]:
                """Rank high-severity alerts first, then the largest deviation."""
                try:
                    deviation = float(alert["percentage_deviation"])
                except (KeyError, TypeError, ValueError):
                    deviation = float("-inf")
                if not math.isfinite(deviation):
                    deviation = float("-inf")
                return (int(alert.get("severity") == "High"), deviation)

            top_alert = max(alerts, key=alert_priority)
            st.caption(
                f"Most significant: {top_alert['scope']} at "
                f"{pd.Timestamp(top_alert['timestamp']).strftime('%Y-%m-%d %H:%M')} · "
                f"{top_alert['percentage_deviation']:.1f}% above historical baseline."
            )
            st.warning(
                f"**Priority action · {top_alert['severity']}**  \n"
                f"{top_alert['actionable_recommendation']}",
                icon="⚠️",
            )


def show_smart_energy_alerts(
    history: pd.DataFrame,
    reporting_period: pd.DataFrame,
) -> None:
    """Render historical hourly alerts, evidence, and safe corrective actions."""
    show_return_to_overview_button()
    st.subheader("Smart Energy Alerts")
    st.caption(
        "Historical demonstration alerts compare each hour with earlier comparable "
        "observations. The ledger is synthetic; this is not real-time monitoring."
    )
    st.info(
        "Building alert values are simulated allocations, not independent building "
        "meter readings. Campus and building views may flag the same parent hour "
        "and must not be added together. Alerts indicate statistical deviations, "
        "not proven faults or wasted energy."
    )

    options = [
        ALERT_ENTIRE_CAMPUS,
        *(building.name for building in DEFAULT_BUILDINGS),
    ]
    controls = st.columns((1.1, 0.9, 1.2))
    with controls[0]:
        selected_scope = persistent_selectbox(
            "Campus or building",
            options,
            widget_key="energy_alert_scope_widget",
            state_key="energy_alert_scope_state",
            default=ALERT_ENTIRE_CAMPUS,
        )
    with controls[1]:
        selected_severity = persistent_selectbox(
            "Severity filter",
            ["All", "High", "Medium"],
            widget_key="energy_alert_severity_widget",
            state_key="energy_alert_severity_state",
            default="All",
        )
    threshold_widget_key = "energy_alert_threshold_widget"
    threshold_state_key = "energy_alert_threshold_state"
    if threshold_widget_key not in st.session_state:
        st.session_state[threshold_widget_key] = st.session_state.get(
            threshold_state_key,
            int(DEFAULT_ALERT_THRESHOLD_PERCENT),
        )
    with controls[2]:
        threshold_percent = st.slider(
            "Excess consumption threshold (%)",
            min_value=10,
            max_value=50,
            step=5,
            key=threshold_widget_key,
            on_change=persist_simulator_slider_value,
            args=(threshold_widget_key, threshold_state_key),
            help=(
                "Default 20%. Medium severity begins at the selected threshold; "
                "High severity begins at 50% above expected use."
            ),
        )

    allocations: pd.DataFrame | None = None
    advisor_recommendations: list[dict[str, object]] = []
    advisor_error: str | None = None
    if not reporting_period.empty:
        try:
            allocations = allocate_building_energy(history)
        except (TypeError, ValueError, ArithmeticError) as error:
            advisor_error = str(error)
        if allocations is not None:
            try:
                advisor_recommendations = advisor_actions_for_alerts(
                    history,
                    reporting_period,
                    allocations,
                )
            except (TypeError, ValueError, ArithmeticError) as error:
                advisor_error = str(error)

    try:
        result = detect_energy_alerts(
            history,
            reporting_period,
            building_allocations=allocations,
            scope=selected_scope,
            threshold_percent=threshold_percent,
            advisor_recommendations=advisor_recommendations,
        )
    except (TypeError, ValueError, ArithmeticError) as error:
        st.error(f"Energy alerts could not be calculated: {error}")
        return
    if advisor_error:
        st.warning(
            "Some Advisor-specific action links are unavailable for this period; "
            "conservative review actions remain available. "
            f"Detail: {advisor_error}"
        )

    if result["status"] in ("building_data_unavailable", "unavailable"):
        st.warning(str(result.get("reason", "Alert data is unavailable.")))
        return

    alerts = result["alerts"]
    high_count = sum(alert["severity"] == "High" for alert in alerts)
    max_deviation = max(
        (float(alert["percentage_deviation"]) for alert in alerts),
        default=None,
    )
    metric_columns = st.columns(3)
    metric_columns[0].metric("Total detected alerts", f"{len(alerts):,}")
    metric_columns[1].metric("High-severity alerts", f"{high_count:,}")
    metric_columns[2].metric(
        "Largest deviation",
        f"{max_deviation:.1f}%" if max_deviation is not None else "None",
    )
    st.caption(
        f"Medium: at least {threshold_percent}% and below 50% above expected. "
        "High: at least 50% above expected. Expected use is the median of at least "
        "three prior same-hour, same weekday/weekend observations within 56 days. "
        "Deviation = (actual - expected) / expected x 100%; future observations are excluded."
    )
    st.caption(
        f"Assessed hours: {result['assessed_count']:,} · "
        f"Insufficient history: {result['insufficient_history_count']:,} · "
        f"Missing readings: {result['missing_reading_count']:,} · "
        f"Zero baselines: {result['zero_baseline_count']:,}."
    )

    evaluations = pd.DataFrame(result["evaluations"])
    if not evaluations.empty:
        evaluations["timestamp"] = pd.to_datetime(evaluations["timestamp"])
        visible_alerts = [
            alert
            for alert in alerts
            if selected_severity == "All" or alert["severity"] == selected_severity
        ]
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=evaluations["timestamp"],
                y=evaluations["actual_consumption_kwh"],
                mode="lines",
                name="Actual consumption",
                line={"color": PRIMARY_GREEN, "width": 2},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=evaluations["timestamp"],
                y=evaluations["expected_consumption_kwh"],
                mode="lines",
                name="Expected historical median",
                line={"color": ACCENT_GREEN, "dash": "dash"},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=evaluations["timestamp"],
                y=evaluations["alert_threshold_kwh"],
                mode="lines",
                name=f"Alert threshold (+{threshold_percent}%)",
                line={"color": "#C58A24", "dash": "dot"},
            )
        )
        if visible_alerts:
            visible_timestamps = {pd.Timestamp(alert["timestamp"]) for alert in visible_alerts}
            markers = evaluations.loc[evaluations["timestamp"].isin(visible_timestamps)]
            figure.add_trace(
                go.Scatter(
                    x=markers["timestamp"],
                    y=markers["actual_consumption_kwh"],
                    mode="markers",
                    name="Detected alerts",
                    marker={"color": "#B43C32", "size": 9, "symbol": "diamond"},
                    customdata=markers[["source_id", "quality"]].to_numpy(),
                    hovertemplate=(
                        "%{x}<br>%{y:,.2f} kWh<br>Source: %{customdata[0]}"
                        "<br>Quality: %{customdata[1]}<extra></extra>"
                    ),
                )
            )
        figure.update_layout(
            title=f"Actual vs. expected hourly consumption · {selected_scope}",
            xaxis_title="Timestamp",
            yaxis_title="Electricity consumption (kWh)",
            hovermode="x unified",
            height=360,
            margin={"l": 12, "r": 16, "t": 52, "b": 12},
            plot_bgcolor="white",
            paper_bgcolor="white",
            font={"family": "Arial, sans-serif", "color": CHARCOAL},
            legend={"orientation": "h", "y": 1.12},
        )
        st.plotly_chart(
            style_chart(figure),
            width="stretch",
            key="energy_alert_hourly_comparison",
        )
    else:
        st.info("No hourly evaluations are available in the selected reporting period.")

    visible_alerts = [
        alert
        for alert in alerts
        if selected_severity == "All" or alert["severity"] == selected_severity
    ]
    if not alerts:
        if result["insufficient_history_count"]:
            st.warning(
                f"No alerts were confirmed. {result['insufficient_history_count']:,} "
                "hours lacked the minimum comparable history and are not classified "
                "as normal consumption."
            )
        elif result["missing_reading_count"] or result["zero_baseline_count"]:
            st.info(
                "No alerts were confirmed. Some readings were missing or had a zero "
                "historical baseline, so a percentage deviation could not be assessed."
            )
        elif result["normal_count"]:
            st.success(
                f"No alerts detected: all {result['normal_count']:,} assessable "
                "hours were below the configured threshold."
            )
        else:
            st.info("No readings could be assessed for this reporting period.")
        return
    if not visible_alerts:
        st.info(
            f"No alerts match the {selected_severity.lower()} severity filter. "
            f"{len(alerts):,} alerts were detected before filtering."
        )
        return

    significance = pd.DataFrame(
        [
            {
                "Timestamp": pd.Timestamp(alert["timestamp"]).strftime("%Y-%m-%d %H:%M"),
                "Severity": alert["severity"],
                "Actual kWh": alert["actual_consumption_kwh"],
                "Expected kWh": alert["expected_consumption_kwh"],
                "Excess kWh": alert["excess_consumption_kwh"],
                "Deviation": f"{alert['percentage_deviation']:.1f}%",
            }
            for alert in visible_alerts[:3]
        ]
    )
    st.markdown("#### Most significant consumption deviations")
    st.dataframe(significance, hide_index=True, width="stretch")
    st.markdown("#### Actionable alerts")

    def show_alert_card(alert: dict[str, object]) -> None:
        severity_icon = "🔴" if alert["severity"] == "High" else "🟠"
        with st.container(border=True):
            st.markdown(
                f"#### {severity_icon} {alert['severity']} · {alert['scope']} · "
                f"{pd.Timestamp(alert['timestamp']).strftime('%Y-%m-%d %H:%M')}"
            )
            st.caption(str(alert["reason"]))
            values = st.columns(4)
            values[0].metric("Actual", f"{alert['actual_consumption_kwh']:,.2f} kWh")
            values[1].metric("Expected", f"{alert['expected_consumption_kwh']:,.2f} kWh")
            values[2].metric("Excess", f"{alert['excess_consumption_kwh']:,.2f} kWh")
            values[3].metric("Deviation", f"{alert['percentage_deviation']:.1f}%")
            st.markdown(
                f"**Recommended action:** {alert['actionable_recommendation']}"
            )
            if alert.get("advisor_rule_id"):
                st.caption(
                    f"Action aligned with existing Sustainability Advisor Rule "
                    f"{alert['advisor_rule_id']}."
                )
            st.caption(
                f"Source ID: {alert['source_id']} · Quality: {alert['quality']} · "
                f"Baseline samples: {alert['baseline_sample_count']}"
            )
            with st.expander("Baseline details and limitations"):
                st.caption(
                    "Baseline timestamps: "
                    + (
                        ", ".join(alert["baseline_sample_timestamps"])
                        if alert["baseline_sample_timestamps"]
                        else "Not available"
                    )
                )
                for limitation in alert["limitations"]:
                    st.markdown(f"- {limitation}")

    for alert in visible_alerts[:3]:
        show_alert_card(alert)
    if len(visible_alerts) > 3:
        with st.expander(f"View remaining alerts ({len(visible_alerts) - 3})"):
            for alert in visible_alerts[3:]:
                show_alert_card(alert)


def show_download_audit_report(full_ledger: pd.DataFrame, frame: pd.DataFrame) -> None:
    """Render the date-filtered PDF report preview and in-memory download flow."""
    show_return_to_overview_button()
    st.subheader("Download Audit Report")
    st.caption(
        "Generate an in-memory PDF for the selected reporting period and a "
        "hypothetical campus load-shifting scenario."
    )
    st.info(
        "This report analyzes synthetic demonstration data. Building metrics are "
        "simulated allocations, not independent meter readings. The PDF is not "
        "digitally signed or independently certified."
    )

    selected_period = st.session_state.get("reporting_period")
    if isinstance(selected_period, (tuple, list)) and len(selected_period) == 2:
        period_label = f"{selected_period[0]} to {selected_period[1]}"
        period_start = str(selected_period[0])
        period_end = str(selected_period[1])
    elif isinstance(selected_period, (tuple, list)) and len(selected_period) == 1:
        period_label = f"{selected_period[0]} to {selected_period[0]}"
        period_start = period_end = str(selected_period[0])
    elif isinstance(selected_period, date):
        period_label = f"{selected_period} to {selected_period}"
        period_start = period_end = str(selected_period)
    else:
        period_label = "Unavailable"
        period_start = period_end = "unavailable"

    st.markdown(f"**Selected reporting period:** {period_label}")
    flex_widget_key = "audit_report_flexible_load_percent_widget"
    flex_state_key = "audit_report_flexible_load_percent_state"
    if flex_widget_key not in st.session_state:
        st.session_state[flex_widget_key] = st.session_state.get(flex_state_key, 20)
    flexible_load_percent = st.slider(
        "Scenario flexible-load percentage",
        min_value=0,
        max_value=50,
        step=5,
        key=flex_widget_key,
        on_change=persist_simulator_slider_value,
        args=(flex_widget_key, flex_state_key),
        help=(
            "Illustrative share of eligible high-carbon grid consumption. This is "
            "an assumption, not a measured flexible-load share."
        ),
    )
    alert_threshold_widget_key = "audit_report_alert_threshold_widget"
    alert_threshold_state_key = "audit_report_alert_threshold_state"
    if alert_threshold_widget_key not in st.session_state:
        st.session_state[alert_threshold_widget_key] = st.session_state.get(
            alert_threshold_state_key,
            int(DEFAULT_ALERT_THRESHOLD_PERCENT),
        )
    alert_threshold_percent = st.slider(
        "Energy alert threshold (%)",
        min_value=10,
        max_value=50,
        step=5,
        key=alert_threshold_widget_key,
        on_change=persist_simulator_slider_value,
        args=(alert_threshold_widget_key, alert_threshold_state_key),
        help=(
            "The PDF includes campus-wide historical alerts at this deviation "
            "threshold. High severity begins at 50%."
        ),
    )

    def complete_total(column: str) -> float | None:
        if frame.empty or column not in frame.columns:
            return None
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not values.map(math.isfinite).all():
            return None
        return float(values.sum())

    total_energy = complete_total("consumption")
    total_emissions = complete_total("emissions_kg")
    solar_self = complete_total("solar_self")
    renewable_share = (
        solar_self / total_energy * 100
        if solar_self is not None and total_energy is not None and total_energy > 0
        else None
    )
    preview_columns = st.columns(4)
    preview_columns[0].metric("Hourly records", f"{len(frame):,}")
    preview_columns[1].metric(
        "Electricity consumption",
        f"{total_energy:,.2f} kWh" if total_energy is not None else "Unavailable",
    )
    preview_columns[2].metric(
        "Operational emissions",
        f"{total_emissions:,.2f} kg CO2"
        if total_emissions is not None
        else "Unavailable",
    )
    preview_columns[3].metric(
        "Renewable share",
        f"{renewable_share:.2f}%" if renewable_share is not None else "Unavailable",
    )
    st.caption(
        "The report verifies the complete saved ledger chain separately from this "
        "date-filtered analysis. HMAC status is UNAVAILABLE if its key or signature "
        "is unavailable."
    )

    scenario_key = (
        period_start,
        period_end,
        int(flexible_load_percent),
        int(alert_threshold_percent),
    )
    if st.button(
        "Generate PDF Report",
        key="audit_report_generate_button",
        type="primary",
        width="stretch",
    ):
        signature_data = None
        if SIGNATURE_PATH.exists():
            try:
                signature_data = load_signature_data(SIGNATURE_PATH)
            except (OSError, ValueError):
                signature_data = {}
        try:
            signing_key = load_signing_key()
        except ValueError:
            signing_key = None
        try:
            pdf_bytes = generate_audit_pdf(
                full_ledger,
                frame,
                flexible_load_percent=flexible_load_percent,
                alert_threshold_percent=alert_threshold_percent,
                signature_data=signature_data,
                signing_key=signing_key,
            )
        except (TypeError, ValueError, ArithmeticError, OSError) as error:
            st.error(f"Could not generate the audit report: {error}")
        else:
            st.session_state["audit_report_generated"] = {
                "key": scenario_key,
                "pdf": pdf_bytes,
                "filename": (
                    f"Campus_Ledger_Audit_{period_start}_to_{period_end}.pdf"
                ),
            }

    generated_report = st.session_state.get("audit_report_generated")
    if isinstance(generated_report, dict) and generated_report.get("key") == scenario_key:
        st.download_button(
            "Download PDF Report",
            data=generated_report["pdf"],
            file_name=generated_report["filename"],
            mime="application/pdf",
            key="audit_report_download_button",
            type="primary",
            width="stretch",
        )
    else:
        st.caption("Generate the report to enable the download for these selected controls.")


def building_photo_path(building_name: str) -> Path | None:
    """Find an optional local building image using the documented slug convention."""
    slug = building_name.strip().lower().replace(" ", "_")
    for extension in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = BUILDING_IMAGES_DIR / f"{slug}{extension}"
        if candidate.is_file():
            return candidate
    return None


def show_building_photo(building_name: str) -> None:
    """Show a local building photo or a styled placeholder when none is available."""
    image_path = building_photo_path(building_name)
    if image_path is not None:
        st.image(str(image_path), width="stretch")
        return
    st.markdown(
        '<div class="building-photo-placeholder">'
        "<span>🏢</span><span>Local photo<br>not provided</span></div>",
        unsafe_allow_html=True,
    )


def show_building_cards(summary: pd.DataFrame) -> None:
    """Render six compact period-summary cards."""
    st.markdown("#### Building period summaries")
    summary_by_name = summary.set_index("building")
    building_names = [building.name for building in DEFAULT_BUILDINGS]
    for start in range(0, len(building_names), 3):
        card_columns = st.columns(3)
        for column, building_name in zip(card_columns, building_names[start : start + 3]):
            record = summary_by_name.loc[building_name]
            with column:
                with st.container(border=True):
                    st.markdown(f"**{building_name}**")
                    st.caption(
                        f"Synthetic area {record['floor_area_m2']:,.0f} m² · "
                        f"{record['total_energy_kwh']:,.0f} kWh total"
                    )
                    card_metrics = st.columns(2)
                    card_metrics[0].metric(
                        "Period emissions", f"{record['emissions_kg']:,.0f} kg CO₂"
                    )
                    card_metrics[1].metric(
                        "Renewable share", f"{record['renewable_share']:.1%}"
                    )


def show_building_intelligence_map(
    selected_hour_data: pd.DataFrame,
    metric_label: str,
) -> None:
    """Render an illustrative, interactive 3D campus for one selected hour."""
    st.markdown("#### Illustrative campus map")
    st.caption(
        "Conceptual 3D layout only; building sizes and locations are illustrative, "
        "not actual campus measurements. Building energy values are simulated "
        "allocations from the selected campus hour."
    )
    if st.button(
        "Reset camera view",
        key="building_map_reset_camera",
        help="Restore the default campus camera angle and zoom.",
    ):
        st.session_state["building_map_camera_revision"] = (
            st.session_state.get("building_map_camera_revision", 0) + 1
        )
    camera_revision = st.session_state.get("building_map_camera_revision", 0)
    metric_column, color_scale, unit = BUILDING_MAP_METRICS[metric_label]
    map_data = selected_hour_data.set_index("building").reindex(
        [building.name for building in DEFAULT_BUILDINGS]
    )
    if map_data[metric_column].isna().any():
        st.warning("One or more building values are unavailable for this selected hour.")
        return

    values = map_data[metric_column].astype(float).tolist()
    maximum = max(values, default=0.0)
    color_maximum = 1.0 if metric_column == "renewable_share" else max(maximum, 1.0)
    tick_format = ".0%" if metric_column == "renewable_share" else ",.2f"
    architecture = {
        "Engineering Block": (10.0, 7.0, 3, 2.5, "parapet"),
        "Library": (11.0, 8.0, 2, 2.6, "canopy"),
        "Computer Labs": (9.5, 7.5, 3, 2.4, "lab_roof"),
        "Hostel": (8.5, 9.0, 5, 2.3, "penthouse"),
        "Administration Block": (9.0, 7.0, 2, 2.5, "portico"),
        "Canteen": (9.0, 6.5, 1, 3.0, "gable"),
    }

    def append_box(
        vertices: list[tuple[float, float, float]],
        faces: list[tuple[int, int, int]],
        center_x: float,
        center_y: float,
        bottom: float,
        width: float,
        depth: float,
        height: float,
    ) -> list[tuple[float, float, float]]:
        """Append a closed rectangular building part to a Mesh3d."""
        left, right = center_x - width / 2, center_x + width / 2
        front, back = center_y - depth / 2, center_y + depth / 2
        top = bottom + height
        points = [
            (left, front, bottom),
            (right, front, bottom),
            (right, back, bottom),
            (left, back, bottom),
            (left, front, top),
            (right, front, top),
            (right, back, top),
            (left, back, top),
        ]
        offset = len(vertices)
        vertices.extend(points)
        faces.extend(
            (offset + i, offset + j, offset + k)
            for i, j, k in (
                (0, 2, 1), (0, 3, 2),
                (4, 5, 6), (4, 6, 7),
                (0, 1, 5), (0, 5, 4),
                (1, 2, 6), (1, 6, 5),
                (2, 3, 7), (2, 7, 6),
                (3, 0, 4), (3, 4, 7),
            )
        )
        return points

    def add_box_outline(points: list[tuple[float, float, float]]) -> None:
        edges = (
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        )
        for start, end in edges:
            outline_x.extend((points[start][0], points[end][0], None))
            outline_y.extend((points[start][1], points[end][1], None))
            outline_z.extend((points[start][2], points[end][2], None))

    def add_hover_data(building_name: str, row: pd.Series) -> list[object]:
        return [
            building_name,
            pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M"),
            float(row["total_energy_kwh"]),
            float(row["solar_self_kwh"]),
            float(row["grid_kwh"]),
            float(row["diesel_kwh"]),
            float(row["renewable_share"]),
            float(row["emissions_kg"]),
            str(row["quality"]) if pd.notna(row["quality"]) else "Unknown / missing",
        ]

    hover_template = (
        "<b>%{customdata[0]}</b><br>"
        "Illustrative simulated allocation · not independently metered<br>"
        "Selected hour: %{customdata[1]}<br>"
        "Electricity consumption: %{customdata[2]:,.2f} kWh<br>"
        "Solar energy allocation: %{customdata[3]:,.2f} kWh<br>"
        "Grid electricity allocation: %{customdata[4]:,.2f} kWh<br>"
        "Diesel energy allocation: %{customdata[5]:,.2f} kWh<br>"
        "Renewable energy share: %{customdata[6]:.1%}<br>"
        "Carbon emissions: %{customdata[7]:,.2f} kg CO₂<br>"
        "Parent data quality: %{customdata[8]}<extra></extra>"
    )

    figure = go.Figure()
    outline_x: list[float | None] = []
    outline_y: list[float | None] = []
    outline_z: list[float | None] = []
    window_x: list[float] = []
    window_y: list[float] = []
    window_z: list[float] = []
    window_customdata: list[list[object]] = []
    door_x: list[float] = []
    door_y: list[float] = []
    door_z: list[float] = []
    door_customdata: list[list[object]] = []
    label_x: list[float] = []
    label_y: list[float] = []
    label_z: list[float] = []
    label_text: list[str] = []

    figure.add_trace(
        go.Mesh3d(
            name="Campus grounds",
            x=[-12, 52, 52, -12],
            y=[-10, -10, 30, 30],
            z=[0, 0, 0, 0],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#E5EEE7",
            flatshading=True,
            hoverinfo="skip",
            showlegend=False,
        )
    )

    landscape_x: list[float] = []
    landscape_y: list[float] = []
    landscape_z: list[float] = []
    landscape_i: list[int] = []
    landscape_j: list[int] = []
    landscape_k: list[int] = []
    landscape_patches = (
        (-9, -6, -4, 3),
        (46, 49, -4, 3),
        (-9, -6, 17, 24),
        (46, 49, 17, 24),
    )
    for left, right, front, back in landscape_patches:
        offset = len(landscape_x)
        landscape_x.extend((left, right, right, left))
        landscape_y.extend((front, front, back, back))
        landscape_z.extend((0.08, 0.08, 0.08, 0.08))
        landscape_i.extend((offset, offset))
        landscape_j.extend((offset + 1, offset + 2))
        landscape_k.extend((offset + 2, offset + 3))
    figure.add_trace(
        go.Mesh3d(
            name="Landscaped areas",
            x=landscape_x,
            y=landscape_y,
            z=landscape_z,
            i=landscape_i,
            j=landscape_j,
            k=landscape_k,
            color="#BFD8C1",
            flatshading=True,
            hoverinfo="skip",
            showlegend=False,
        )
    )

    road_x: list[float | None] = []
    road_y: list[float | None] = []
    road_z: list[float | None] = []
    road_segments = (
        ((-10, 10, 0.16), (50, 10, 0.16)),
        ((10, -9, 0.16), (10, 29, 0.16)),
        ((30, -9, 0.16), (30, 29, 0.16)),
        ((-10, -8, 0.16), (50, -8, 0.16)),
        ((-10, 28, 0.16), (50, 28, 0.16)),
    )
    for start, end in road_segments:
        road_x.extend((start[0], end[0], None))
        road_y.extend((start[1], end[1], None))
        road_z.extend((start[2], end[2], None))
    figure.add_trace(
        go.Scatter3d(
            name="Campus pathways",
            x=road_x,
            y=road_y,
            z=road_z,
            mode="lines",
            line={"color": "#C9BFA9", "width": 9},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    for building_name, row in map_data.iterrows():
        grid_column, grid_row = BUILDING_MAP_POSITIONS[building_name]
        center_x, center_y = grid_column * 20.0, grid_row * 20.0
        width, depth, floor_count, floor_height, roof_style = architecture[
            building_name
        ]
        base_z = 0.28
        building_top = base_z + floor_count * floor_height
        hover_data = add_hover_data(building_name, row)
        vertices: list[tuple[float, float, float]] = []
        faces: list[tuple[int, int, int]] = []

        body_points = append_box(
            vertices, faces, center_x, center_y, base_z, width, depth,
            floor_count * floor_height,
        )
        add_box_outline(body_points)

        for floor_index in range(1, floor_count):
            floor_z = base_z + floor_index * floor_height
            left, right = center_x - width / 2, center_x + width / 2
            front, back = center_y - depth / 2 - 0.035, center_y + depth / 2
            for start, end in (
                ((left, front, floor_z), (right, front, floor_z)),
                ((left, back, floor_z), (right, back, floor_z)),
                ((left, front, floor_z), (left, back, floor_z)),
                ((right, front, floor_z), (right, back, floor_z)),
            ):
                outline_x.extend((start[0], end[0], None))
                outline_y.extend((start[1], end[1], None))
                outline_z.extend((start[2], end[2], None))

        if roof_style == "gable":
            left, right = center_x - width / 2, center_x + width / 2
            front, back = center_y - depth / 2, center_y + depth / 2
            ridge_z = building_top + 1.8
            roof_points = [
                (left, front, building_top),
                (right, front, building_top),
                (left, back, building_top),
                (right, back, building_top),
                (left, center_y, ridge_z),
                (right, center_y, ridge_z),
            ]
            offset = len(vertices)
            vertices.extend(roof_points)
            faces.extend(
                (offset + i, offset + j, offset + k)
                for i, j, k in (
                    (0, 1, 5), (0, 5, 4),
                    (2, 4, 5), (2, 5, 3),
                    (0, 4, 2), (1, 3, 5),
                )
            )
            for start, end in (
                (0, 1), (1, 5), (5, 3), (3, 2), (2, 4),
                (4, 0), (4, 5), (0, 2), (1, 3),
            ):
                outline_x.extend((roof_points[start][0], roof_points[end][0], None))
                outline_y.extend((roof_points[start][1], roof_points[end][1], None))
                outline_z.extend((roof_points[start][2], roof_points[end][2], None))
            building_top = ridge_z
        else:
            overhang = 1.6 if roof_style == "canopy" else 0.7
            roof_points = append_box(
                vertices,
                faces,
                center_x,
                center_y,
                building_top,
                width + overhang,
                depth + overhang,
                0.42,
            )
            add_box_outline(roof_points)
            building_top += 0.42
            if roof_style == "penthouse":
                equipment = append_box(
                    vertices,
                    faces,
                    center_x,
                    center_y,
                    building_top,
                    width * 0.42,
                    depth * 0.38,
                    1.15,
                )
                add_box_outline(equipment)
                building_top += 1.15
            elif roof_style == "lab_roof":
                for panel_offset in (-width * 0.2, width * 0.2):
                    panel_points = append_box(
                        vertices,
                        faces,
                        center_x + panel_offset,
                        center_y,
                        building_top,
                        width * 0.22,
                        depth * 0.5,
                        0.18,
                    )
                    add_box_outline(panel_points)
            elif roof_style == "portico":
                portico = append_box(
                    vertices,
                    faces,
                    center_x,
                    center_y - depth / 2 - 0.5,
                    base_z + 1.8,
                    width * 0.46,
                    0.9,
                    0.3,
                )
                add_box_outline(portico)

        intensity = float(row[metric_column])
        figure.add_trace(
            go.Mesh3d(
                name=building_name,
                meta={"kind": "building"},
                x=[point[0] for point in vertices],
                y=[point[1] for point in vertices],
                z=[point[2] for point in vertices],
                i=[face[0] for face in faces],
                j=[face[1] for face in faces],
                k=[face[2] for face in faces],
                intensity=[intensity] * len(vertices),
                intensitymode="vertex",
                coloraxis="coloraxis",
                showscale=False,
                flatshading=True,
                lighting={
                    "ambient": 0.62,
                    "diffuse": 0.78,
                    "specular": 0.18,
                    "roughness": 0.78,
                },
                customdata=[hover_data] * len(vertices),
                hovertemplate=hover_template,
                showlegend=False,
            )
        )

        front_y = center_y - depth / 2 - 0.06
        window_columns = max(3, round(width / 2.5))
        for floor_index in range(floor_count):
            window_height = base_z + floor_index * floor_height + floor_height * 0.56
            for column_index in range(window_columns):
                window_x.append(
                    center_x - width / 2
                    + width * (column_index + 1) / (window_columns + 1)
                )
                window_y.append(front_y)
                window_z.append(window_height)
                window_customdata.append(hover_data)
        door_x.append(center_x)
        door_y.append(front_y - 0.025)
        door_z.append(base_z + 0.75)
        door_customdata.append(hover_data)

        label_x.append(center_x)
        label_y.append(center_y)
        label_z.append(building_top + 1.05)
        label_text.append(building_name)

    figure.add_trace(
        go.Scatter3d(
            name="Building outlines",
            x=outline_x,
            y=outline_y,
            z=outline_z,
            mode="lines",
            line={"color": "#21483A", "width": 3},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter3d(
            name="Facade windows",
            x=window_x,
            y=window_y,
            z=window_z,
            mode="markers",
            marker={
                "symbol": "square",
                "size": 6,
                "color": "#D9E9E3",
                "line": {"color": "#365B4A", "width": 1},
            },
            customdata=window_customdata,
            hovertemplate=hover_template,
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter3d(
            name="Building entrances",
            x=door_x,
            y=door_y,
            z=door_z,
            mode="markers",
            marker={
                "symbol": "square",
                "size": 9,
                "color": "#60472F",
                "line": {"color": "#FFFFFF", "width": 1},
            },
            customdata=door_customdata,
            hovertemplate=hover_template,
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter3d(
            name="Building names",
            x=label_x,
            y=label_y,
            z=label_z,
            mode="text",
            text=label_text,
            textposition="top center",
            textfont={"size": 19, "color": PRIMARY_GREEN},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    tree_x = [-8, -8, 48, 48, 10, 30, 10, 30]
    tree_y = [-6, 26, -6, 26, -6, -6, 26, 26]
    trunk_x: list[float | None] = []
    trunk_y: list[float | None] = []
    trunk_z: list[float | None] = []
    for x_value, y_value in zip(tree_x, tree_y):
        trunk_x.extend((x_value, x_value, None))
        trunk_y.extend((y_value, y_value, None))
        trunk_z.extend((0.12, 1.65, None))
    figure.add_trace(
        go.Scatter3d(
            name="Tree trunks",
            x=trunk_x,
            y=trunk_y,
            z=trunk_z,
            mode="lines",
            line={"color": "#765A3A", "width": 4},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter3d(
            name="Campus greenery",
            x=tree_x,
            y=tree_y,
            z=[2.15] * len(tree_x),
            mode="markers",
            marker={
                "symbol": "circle",
                "size": 13,
                "color": "#438A56",
                "line": {"color": "#2E6941", "width": 1},
            },
            hoverinfo="skip",
            showlegend=False,
        )
    )

    figure.update_layout(
        title=(
            f"{metric_label} by building · "
            f"{pd.Timestamp(map_data['timestamp'].iloc[0]):%b %d, %H:%M}"
        ),
        title_font={"size": 23, "color": PRIMARY_GREEN},
        coloraxis={
            "colorscale": color_scale,
            "cmin": 0,
            "cmax": color_maximum,
            "showscale": True,
            "colorbar": {
                "title": {
                    "text": metric_label,
                    "font": {"size": 17, "color": PRIMARY_GREEN},
                },
                "tickformat": tick_format,
                "tickfont": {"size": 16, "color": CHARCOAL},
                "thickness": 20,
            },
        },
        scene={
            "xaxis": {"visible": False, "range": [-12, 52]},
            "yaxis": {"visible": False, "range": [-10, 30]},
            "zaxis": {"visible": False, "range": [0, 18]},
            "aspectmode": "data",
            "bgcolor": LIGHT_BACKGROUND,
            "dragmode": "orbit",
            "uirevision": f"smart-campus-camera-{camera_revision}",
            "camera": {
                "eye": {"x": 1.12, "y": -1.3, "z": 0.9},
                "center": {"x": 0, "y": 0, "z": -0.08},
                "up": {"x": 0, "y": 0, "z": 1},
            },
        },
        showlegend=False,
        autosize=True,
        height=700,
        margin={"l": 8, "r": 12, "t": 54, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=LIGHT_BACKGROUND,
        font={"family": "Arial, sans-serif", "color": CHARCOAL, "size": 16},
        hoverlabel={
            "bgcolor": PRIMARY_GREEN,
            "bordercolor": ACCENT_GREEN,
            "font": {"color": "#FFFFFF", "size": 17},
        },
        uirevision="smart-campus-map",
    )
    st.plotly_chart(
        figure,
        width="stretch",
        key="smart_campus_map",
        config={
            "scrollZoom": True,
            "displaylogo": False,
            "modeBarButtonsToRemove": [
                "resetCameraDefault",
                "resetCameraLastSave",
            ],
        },
    )
    st.caption(
        "Drag to orbit, scroll to zoom, use the chart toolbar to pan, and select "
        "Reset camera view to restore the default angle and zoom. For reliable "
        "building selection, use the Building Details "
        "tab's Building detail selector."
    )


def show_smart_campus_building_intelligence(frame: pd.DataFrame) -> None:
    """Render date-filtered simulated building analytics and visualizations."""
    show_return_to_overview_button()
    st.subheader("Smart Campus Building Intelligence")
    st.info(
        "Building-level values are simulated allocations derived from campus-level "
        "energy records. They are not independently metered or individually "
        "cryptographically signed."
    )
    st.caption(
        "Parent data-quality flags describe the underlying campus readings, not "
        "independently measured building data. Building floor areas and load profiles "
        "are configurable synthetic assumptions."
    )
    if frame.empty:
        st.warning("No campus records are available in the selected date range.")
        return

    try:
        allocations = allocate_building_energy(frame)
        summary = summarize_building_allocations(allocations)
    except (TypeError, ValueError, ArithmeticError) as error:
        st.error(f"Building analytics are unavailable for this period: {error}")
        return

    if summary.empty:
        st.warning("No building allocations are available for this date range.")
        return

    map_tab, details_tab, comparison_tab, reconciliation_tab = st.tabs(
        ["Campus Map", "Building Details", "Energy Comparison", "Reconciliation"]
    )

    with map_tab:
        timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
        available_dates = sorted(timestamps.dt.date.dropna().unique().tolist())
        if not available_dates:
            st.warning("No valid timestamps are available for building analysis.")
            return

        control_columns = st.columns(3)
        with control_columns[0]:
            selected_date = persistent_selectbox(
                "Analysis date",
                available_dates,
                widget_key="building_analysis_date_widget",
                state_key="building_analysis_date_state",
                default=available_dates[-1],
                format_func=lambda value: value.strftime("%Y-%m-%d"),
            )
        date_rows = frame.loc[timestamps.dt.date.eq(selected_date)]
        available_hours = sorted(
            pd.to_datetime(date_rows["timestamp"], errors="coerce")
            .dt.hour.dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        if not available_hours:
            st.warning("No hourly records are available on the selected date.")
            return
        preferred_hour = 12 if 12 in available_hours else available_hours[0]
        with control_columns[1]:
            selected_hour = persistent_selectbox(
                "Analysis hour",
                available_hours,
                widget_key="building_analysis_hour_widget",
                state_key="building_analysis_hour_state",
                default=preferred_hour,
                format_func=lambda value: f"{int(value):02d}:00",
            )
        with control_columns[2]:
            selected_map_metric = persistent_selectbox(
                "Campus map colour",
                list(BUILDING_MAP_METRICS),
                widget_key="building_map_metric_widget",
                state_key="building_map_metric_state",
                default=next(iter(BUILDING_MAP_METRICS)),
            )

        hourly_rows = date_rows.loc[
            pd.to_datetime(date_rows["timestamp"], errors="coerce")
            .dt.hour.eq(selected_hour)
        ]
        if hourly_rows.empty or selected_map_metric is None:
            st.warning("No campus row matches the selected date and hour.")
        else:
            selected_timestamp = pd.Timestamp(hourly_rows.iloc[0]["timestamp"])
            selected_hour_data = allocations.loc[
                pd.to_datetime(allocations["timestamp"], errors="coerce").eq(
                    selected_timestamp
                )
            ]
            if selected_hour_data.empty:
                st.warning("No building allocations match the selected date and hour.")
            else:
                show_building_intelligence_map(
                    selected_hour_data,
                    str(selected_map_metric),
                )

    with details_tab:
        show_building_cards(summary)
        st.caption(
            "Summary tiles are period totals. Select one building below for its "
            "detailed values and hourly chart."
        )
        selected_building = persistent_selectbox(
            "Building detail",
            [building.name for building in DEFAULT_BUILDINGS],
            widget_key="building_detail_widget",
            state_key="building_detail_state",
            default=DEFAULT_BUILDINGS[0].name,
        )
        if selected_building is None:
            st.info("No building is available to inspect.")
        else:
            selected_summary = summary.loc[
                summary["building"].eq(selected_building)
            ].iloc[0]
            intro_columns = st.columns((1, 2))
            with intro_columns[0]:
                show_building_photo(str(selected_building))
            with intro_columns[1]:
                st.markdown(f"#### {selected_building}")
                st.caption(
                    f"Synthetic floor area · "
                    f"{selected_summary['floor_area_m2']:,.0f} m²"
                )
                primary_metrics = st.columns(3)
                primary_metrics[0].metric(
                    "Total consumption",
                    f"{selected_summary['total_energy_kwh']:,.2f} kWh",
                )
                primary_metrics[1].metric(
                    "Renewable share",
                    f"{selected_summary['renewable_share']:.1%}",
                )
                primary_metrics[2].metric(
                    "Energy per square metre",
                    f"{selected_summary['energy_kwh_per_m2']:.3f} kWh/m²",
                )
            selected_metrics = st.columns(4)
            selected_metrics[0].metric(
                "Allocated solar",
                f"{selected_summary['solar_self_kwh']:,.2f} kWh",
            )
            selected_metrics[1].metric(
                "Grid electricity",
                f"{selected_summary['grid_kwh']:,.2f} kWh",
            )
            selected_metrics[2].metric(
                "Diesel electricity",
                f"{selected_summary['diesel_kwh']:,.2f} kWh",
            )
            selected_metrics[3].metric(
                "Carbon emissions",
                f"{selected_summary['emissions_kg']:,.2f} kg CO₂",
            )

            building_rows = allocations.loc[
                allocations["building"].eq(selected_building)
            ].sort_values("timestamp")
            building_energy_chart = px.bar(
                building_rows,
                x="timestamp",
                y=["solar_self_kwh", "grid_kwh", "diesel_kwh"],
                barmode="stack",
                color_discrete_map=BUILDING_ENERGY_COLORS,
                labels={
                    "value": "Electricity (kWh)",
                    "variable": "Energy source",
                    "solar_self_kwh": "Allocated solar",
                    "grid_kwh": "Grid electricity",
                    "diesel_kwh": "Diesel electricity",
                },
                title=f"{selected_building} · hourly electricity",
                hover_data=[
                    column
                    for column in ("quality", "source_id")
                    if column in building_rows.columns
                ],
            )
            building_energy_chart.update_layout(bargap=0.08)
            building_energy_chart.update_xaxes(tickformat="%b %d<br>%H:%M")
            st.plotly_chart(
                style_chart(building_energy_chart),
                width="stretch",
                key="selected_building_hourly_energy",
            )

    with comparison_tab:
        heatmap_data = allocations.assign(
            hour=pd.to_datetime(allocations["timestamp"]).dt.hour
        ).pivot_table(
            index="building",
            columns="hour",
            values="total_energy_kwh",
            aggfunc="mean",
        )
        heatmap_data = heatmap_data.reindex(
            index=[building.name for building in DEFAULT_BUILDINGS],
            columns=list(range(24)),
        )
        heatmap = go.Figure(
            go.Heatmap(
                x=list(range(24)),
                y=heatmap_data.index.tolist(),
                z=heatmap_data.to_numpy(),
                colorscale="Greens",
                colorbar={"title": "Average kWh"},
                hovertemplate=(
                    "%{y}<br>Hour %{x}:00<br>Average consumption: "
                    "%{z:.2f} kWh<extra></extra>"
                ),
                connectgaps=False,
            )
        )
        heatmap.update_layout(
            title="Average building electricity by hour of day",
            xaxis={"title": "Hour of day", "dtick": 2},
            yaxis={"title": None, "autorange": "reversed"},
        )
        st.plotly_chart(style_chart(heatmap), width="stretch")
        st.caption(
            "Heatmap values are the average allocated hourly electricity for each "
            "hour-of-day in the selected reporting period."
        )

        comparison_columns = st.columns(2)
        with comparison_columns[0]:
            if summary["emissions_kg"].gt(0).any():
                emissions_treemap = px.treemap(
                    summary,
                    path=["building"],
                    values="emissions_kg",
                    color="emissions_kg",
                    color_continuous_scale="YlOrRd",
                    hover_data={"floor_area_m2": ":,.0f"},
                    title="Building emissions · selected period",
                )
                st.plotly_chart(style_chart(emissions_treemap), width="stretch")
            else:
                st.info("No positive emissions are available for the treemap.")

        with comparison_columns[1]:
            intensity_chart = px.bar(
                summary.sort_values("energy_kwh_per_m2"),
                x="energy_kwh_per_m2",
                y="building",
                orientation="h",
                labels={
                    "energy_kwh_per_m2": "Energy consumption (kWh/m²)",
                    "building": "Building",
                },
                title="Allocated energy per square metre",
                color_discrete_sequence=["#2e7652"],
            )
            median_intensity = float(summary["energy_kwh_per_m2"].median())
            intensity_chart.add_vline(
                x=median_intensity,
                line_dash="dash",
                line_color="#354b43",
                annotation_text=f"Median {median_intensity:.3f}",
                annotation_position="top",
            )
            st.plotly_chart(style_chart(intensity_chart), width="stretch")
        st.caption(
            "Floor areas and energy allocations are simulated; this comparison is "
            "not a verified efficiency assessment."
        )

    with reconciliation_tab:
        st.markdown("#### Campus-to-building reconciliation")
        campus_energy = float(pd.to_numeric(frame["consumption"]).sum())
        campus_emissions = float(pd.to_numeric(frame["emissions_kg"]).sum())
        allocated_energy = float(allocations["total_energy_kwh"].sum())
        allocated_emissions = float(allocations["emissions_kg"].sum())
        energy_difference = abs(campus_energy - allocated_energy)
        emissions_difference = abs(campus_emissions - allocated_emissions)
        energy_pass = energy_difference <= RECONCILIATION_TOLERANCE
        emissions_pass = emissions_difference <= RECONCILIATION_TOLERANCE

        reconciliation_columns = st.columns(2)
        with reconciliation_columns[0]:
            energy_metrics = st.columns(2)
            energy_metrics[0].metric(
                "Campus total energy", f"{campus_energy:,.2f} kWh"
            )
            energy_metrics[1].metric(
                "Allocated building total energy",
                f"{allocated_energy:,.2f} kWh",
            )
            st.caption(
                f"Absolute difference: {energy_difference:.8f} kWh · "
                f"tolerance: {RECONCILIATION_TOLERANCE:g} kWh"
            )
            if energy_pass:
                st.success("PASS · Campus and building energy totals reconcile.")
            else:
                st.error("FAIL · Campus and building energy totals do not reconcile.")

        with reconciliation_columns[1]:
            emissions_metrics = st.columns(2)
            emissions_metrics[0].metric(
                "Campus total emissions", f"{campus_emissions:,.2f} kg CO₂"
            )
            emissions_metrics[1].metric(
                "Allocated building emissions",
                f"{allocated_emissions:,.2f} kg CO₂",
            )
            st.caption(
                f"Absolute difference: {emissions_difference:.8f} kg CO₂ · "
                f"tolerance: {RECONCILIATION_TOLERANCE:g} kg CO₂"
            )
            if emissions_pass:
                st.success("PASS · Campus and building emissions reconcile.")
            else:
                st.error("FAIL · Campus and building emissions do not reconcile.")


def show_quality_indicators(frame: pd.DataFrame) -> None:
    """Report quality counts and explain how pipeline flags are assigned."""
    st.subheader("Data Quality & Transparency Report")
    total_records = len(frame)
    has_quality_column = "quality" in frame.columns
    if has_quality_column:
        quality_values = frame["quality"]
    else:
        quality_values = pd.Series(pd.NA, index=frame.index, dtype="object")

    known_mask = quality_values.isin(QUALITY_FLAGS)
    quality_counts = {
        quality: int(quality_values.eq(quality).fillna(False).sum())
        for quality in QUALITY_FLAGS
    }
    unknown_count = int((~known_mask).sum())

    st.caption(
        f"Showing {total_records:,} hourly records in the selected reporting period."
    )
    metric_columns = st.columns(3)
    for column, quality in zip(metric_columns, QUALITY_FLAGS):
        count = quality_counts[quality]
        percentage = count / total_records * 100 if total_records else 0.0
        column.metric(
            quality.title(),
            f"{count:,}",
            delta=f"{percentage:.1f}% of records",
            delta_color="off",
        )

    if not has_quality_column and total_records:
        st.warning(
            "The quality column is missing. All records remain unclassified; "
            "none are counted as measured, interpolated, or estimated."
        )
    elif unknown_count:
        st.warning(
            f"{unknown_count:,} records have a missing or unrecognized quality value. "
            "They remain unclassified and are shown separately in the chart."
        )
        unknown_values = quality_values.loc[~known_mask]
        unknown_labels = unknown_values.map(
            lambda value: "missing" if pd.isna(value) else str(value)
        ).value_counts()
        st.caption(
            "Unrecognized values: "
            + ", ".join(
                f"{label} ({count:,})" for label, count in unknown_labels.items()
            )
        )

    if total_records:
        chart_labels = list(QUALITY_FLAGS)
        chart_counts = [quality_counts[quality] for quality in QUALITY_FLAGS]
        chart_labels.append("Unknown / missing")
        chart_counts.append(unknown_count)
        chart_data = pd.DataFrame(
            {"quality": chart_labels, "records": chart_counts}
        )
        chart_data = chart_data.loc[chart_data["records"] > 0]
        quality_chart = px.pie(
            chart_data,
            names="quality",
            values="records",
            hole=0.62,
            color="quality",
            color_discrete_map=QUALITY_COLORS,
            category_orders={"quality": chart_data["quality"].tolist()},
            title="Record quality distribution",
        )
        quality_chart.update_traces(
            textposition="outside",
            textinfo="label+percent",
            hovertemplate=(
                "<b>%{label}</b><br>Records: %{value:,}"
                "<br>Share: %{percent}<extra></extra>"
            ),
            marker={"line": {"color": "#ffffff", "width": 2}},
        )
        st.plotly_chart(style_chart(quality_chart), width="stretch")
    else:
        st.info("No records fall within the selected date range to chart.")

    st.markdown("**How to interpret these flags**")
    explanation_columns = st.columns(3)
    with explanation_columns[0]:
        st.markdown(
            "**Measured**  \n"
            "The hour had all expected raw readings: four 15-minute solar readings, "
            "two 30-minute grid readings, and one hourly diesel reading. This means "
            "the generated input was present, not that it came from a live campus meter."
        )
    with explanation_columns[1]:
        st.markdown(
            "**Interpolated**  \n"
            "A missing run of up to three hours was filled by linear interpolation "
            "between available values."
        )
    with explanation_columns[2]:
        st.markdown(
            "**Estimated**  \n"
            "A missing run longer than three hours was filled using the average "
            "for that hour of day."
        )

    st.info(
        "Transparency note: this project uses a synthetic input dataset. "
        "Interpolated and estimated records contain reconstructed values, not direct "
        "readings. Each final hourly quality flag is the worst flag among the solar, "
        "grid, and diesel sources. Carbon intensity is gap-filled by the pipeline "
        "using the same rules, but is not included in that final quality aggregation."
    )


def format_record_value(value: object) -> str:
    """Convert one ledger value to readable text for the inspection table."""
    if pd.isna(value):
        return "—"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value)


def get_record_number(record: pd.Series, column: str) -> float | None:
    """Return a finite numeric value from a record, or None when unavailable."""
    if column not in record.index:
        return None
    try:
        value = float(record[column])
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def format_audit_number(value: float | None, decimals: int = 6) -> str:
    """Format an audit number without disguising an unavailable value."""
    if value is None:
        return "unavailable"
    return f"{value:,.{decimals}f}"


def validate_audit_calculation(
    label: str,
    calculated: float | None,
    stored: float | None,
) -> None:
    """Compare a calculated value with the stored ledger value."""
    if calculated is None or stored is None:
        st.warning(
            f"{label} could not be validated because a required value is missing "
            "or non-numeric."
        )
    elif math.isclose(calculated, stored, rel_tol=1e-6, abs_tol=AUDIT_TOLERANCE):
        st.success(
            f"{label} matches the stored value within a tolerance of "
            f"{AUDIT_TOLERANCE:g}."
        )
    else:
        st.warning(
            f"{label} discrepancy: calculated {calculated:.8f}, stored "
            f"{stored:.8f} (absolute difference {abs(calculated - stored):.8f})."
        )


def show_hour_audit(record: pd.Series) -> None:
    """Explain and validate calculations for the selected ledger record."""
    timestamp = record.get("timestamp")
    st.markdown(
        "**Selected record identity**  \n"
        f"Timestamp: `{format_record_value(timestamp)}`  \n"
        f"Source ID: `{format_record_value(record.get('source_id'))}`  \n"
        f"Quality: `{format_record_value(record.get('quality'))}`  \n"
        f"Previous hash: `{format_record_value(record.get('prev_hash'))}`  \n"
        f"Current hash: `{format_record_value(record.get('hash'))}`"
    )

    solar_generated = get_record_number(record, "solar_generated")
    solar_self = get_record_number(record, "solar_self")
    solar_export = get_record_number(record, "solar_export")
    grid_kwh = get_record_number(record, "grid_kwh")
    diesel_kwh = get_record_number(record, "diesel_kwh")
    consumption = get_record_number(record, "consumption")
    carbon_intensity = get_record_number(record, "carbon_intensity")
    renewable_share = get_record_number(record, "renewable_share")
    emissions_kg = get_record_number(record, "emissions_kg")

    st.markdown("**Hourly energy values**")
    energy_metrics = (
        ("Solar generated", solar_generated),
        ("Solar self-consumed", solar_self),
        ("Solar exported", solar_export),
        ("Grid electricity", grid_kwh),
        ("Diesel electricity", diesel_kwh),
        ("Campus consumption", consumption),
    )
    for start in (0, 3):
        metric_columns = st.columns(3)
        for column, (label, value) in zip(
            metric_columns,
            energy_metrics[start : start + 3],
        ):
            display_value = (
                f"{format_audit_number(value)} kWh"
                if value is not None
                else "Unavailable"
            )
            column.metric(label, display_value)

    if solar_self is not None and grid_kwh is not None and diesel_kwh is not None:
        calculated_consumption = solar_self + grid_kwh + diesel_kwh
        st.markdown(
            "**Campus consumption**  \n"
            f"`solar_self + grid_kwh + diesel_kwh = "
            f"{format_audit_number(solar_self)} + "
            f"{format_audit_number(grid_kwh)} + "
            f"{format_audit_number(diesel_kwh)} = "
            f"{calculated_consumption:.6f} kWh`"
        )
    else:
        calculated_consumption = None
        st.warning(
            "Campus consumption cannot be recalculated because solar self-consumption, "
            "grid electricity, or diesel electricity is missing."
        )
    validate_audit_calculation(
        "Campus consumption",
        calculated_consumption,
        consumption,
    )

    if solar_self is not None and consumption is not None and consumption > 0:
        calculated_share = solar_self / consumption
        st.markdown(
            "**Renewable share**  \n"
            f"`solar_self / consumption = {format_audit_number(solar_self)} / "
            f"{format_audit_number(consumption)} = {calculated_share * 100:.4f}%`"
        )
    elif solar_self == 0 and consumption == 0:
        calculated_share = 0.0
        st.markdown(
            "**Renewable share**  \n"
            "`solar_self / consumption = 0 / 0`; the pipeline stores 0% when "
            "consumption is zero."
        )
    else:
        calculated_share = None
        st.warning(
            "Renewable share cannot be calculated safely because consumption is "
            "missing or zero while solar self-consumption is non-zero."
        )
    validate_audit_calculation(
        "Renewable share",
        calculated_share,
        renewable_share,
    )

    st.markdown("**Carbon emissions and operational contributions**")
    if grid_kwh is not None and carbon_intensity is not None and diesel_kwh is not None:
        grid_emissions = grid_kwh * carbon_intensity
        diesel_emissions = diesel_kwh * DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH
        calculated_emissions = grid_emissions + diesel_emissions
        st.markdown(
            "`emissions_kg = grid_kwh × carbon_intensity + diesel_kwh × "
            f"{DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH:.1f}`  \n"
            f"`= {format_audit_number(grid_kwh)} × "
            f"{format_audit_number(carbon_intensity)} + "
            f"{format_audit_number(diesel_kwh)} × "
            f"{DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH:.1f} "
            f"= {calculated_emissions:.6f} kg CO₂`"
        )
        contribution_columns = st.columns(3)
        contribution_columns[0].metric(
            "Grid emissions",
            f"{grid_emissions:.6f} kg CO₂",
        )
        contribution_columns[1].metric(
            "Diesel emissions",
            f"{diesel_emissions:.6f} kg CO₂",
        )
        contribution_columns[2].metric("Solar operational emissions", "0.000000 kg CO₂")
    else:
        calculated_emissions = None
        st.warning(
            "Emissions and source contributions cannot be calculated because grid "
            "electricity, carbon intensity, or diesel electricity is missing."
        )
    validate_audit_calculation(
        "Total emissions",
        calculated_emissions,
        emissions_kg,
    )
    st.caption(
        "Solar operational emissions are treated as zero by the pipeline. Exported "
        "solar is excluded from campus renewable consumption to prevent double counting."
    )

    st.markdown("**Solar energy balance**")
    if solar_generated is not None and solar_self is not None and solar_export is not None:
        calculated_solar = solar_self + solar_export
        st.markdown(
            f"`solar_generated = solar_self + solar_export`  \n"
            f"`{format_audit_number(solar_generated)} = "
            f"{format_audit_number(solar_self)} + "
            f"{format_audit_number(solar_export)} kWh`"
        )
    else:
        calculated_solar = None
        st.warning(
            "Solar balance cannot be checked because generation, self-consumption, "
            "or export is missing."
        )
    validate_audit_calculation(
        "Solar energy balance",
        calculated_solar,
        solar_generated,
    )

    st.markdown("**Quality and traceability**")
    source_quality = {
        label: format_record_value(record.get(column))
        for label, column in (
            ("Solar", "solar_quality"),
            ("Grid", "grid_quality"),
            ("Diesel", "diesel_quality"),
        )
        if column in record.index
    }
    if source_quality:
        st.caption(
            "Source flags recorded for this hour: "
            + ", ".join(
                f"{source}: {quality}" for source, quality in source_quality.items()
            )
            + ". The final quality is the worst of these source flags."
        )
    quality = record.get("quality")
    if quality == "measured":
        st.write(
            "Measured means the required raw readings for the contributing energy "
            "sources were present. These readings are simulated by this project, not "
            "live campus meter measurements."
        )
    elif quality == "interpolated":
        st.write(
            "Interpolated means at least one source value was reconstructed for a "
            "missing run of up to three hours. The pipeline uses linear interpolation "
            "when values bracket the gap; at a series edge it carries the nearest "
            "available value."
        )
    elif quality == "estimated":
        st.write(
            "Estimated means at least one source value was reconstructed from the "
            "average for that hour of day after a missing run longer than three hours."
        )
    else:
        st.warning(
            "This record has a missing or unrecognized quality flag; no quality "
            "classification is inferred."
        )
    st.caption(
        "Traceability limitation: source_id identifies generated raw CSV rows or a "
        "gap-filling status only. The ledger contains no independent meter identifier, "
        "device identity, operator record, or external provenance."
    )


def show_hourly_record(frame: pd.DataFrame) -> None:
    """Let the user choose an hour and view its explainable audit trail."""
    st.subheader("Explain This Hour — Audit Trail")
    if frame.empty:
        st.info("No records fall within the selected date range.")
        return

    row_indices = frame.index.tolist()

    def format_hour(index: int) -> str:
        """Format a row index as a timestamp for the hour selector."""
        return frame.loc[index, "timestamp"].strftime("%Y-%m-%d %H:%M")

    selected_index = persistent_selectbox(
        "Select hour",
        row_indices,
        widget_key="audit_hour_widget",
        state_key="audit_hour_selection",
        default=row_indices[0],
        format_func=format_hour,
    )
    if selected_index is None:
        st.info("No ledger row is available for inspection.")
        return
    display_columns = [
        column
        for column in (
            "timestamp",
            *ENERGY_COLUMNS,
            "carbon_intensity",
            "solar_self",
            "solar_export",
            "consumption",
            "renewable_share",
            "emissions_kg",
            "source_id",
            "quality",
            "prev_hash",
            "hash",
        )
        if column in frame.columns
    ]
    selected_record = frame.loc[selected_index, display_columns]
    record = pd.DataFrame(
        {
            "Field": display_columns,
            "Selected hour": [
                format_record_value(value) for value in selected_record.tolist()
            ],
        }
    )
    st.dataframe(record, width="stretch")
    show_hour_audit(frame.loc[selected_index])


def show_overview_navigation() -> None:
    """Render compact links to the implemented feature pages."""
    st.markdown("#### Explore dashboard")
    destinations = (
        (
            "Building Intelligence",
            "Explore simulated building loads, carbon and reconciliation.",
            "Smart Campus Building Intelligence",
            "building",
        ),
        (
            "Sustainability Insights",
            "Review trends and indicative sustainability opportunities.",
            "Smart Sustainability Insights",
            "sustainability",
        ),
        (
            "Sustainability Advisor",
            "Explore explainable, building-specific opportunities.",
            "Smart Sustainability Advisor",
            "advisor",
        ),
        (
            "Carbon Simulator",
            "Compare a hypothetical shift to observed lower-carbon hours.",
            "Carbon Reduction Simulator",
            "simulator",
        ),
        (
            "Download Audit Report",
            "Generate a traceable PDF for this reporting period.",
            "Download Audit Report",
            "audit_report",
        ),
        (
            "Data Quality",
            "See data completeness, quality flags and limitations.",
            "Data Quality and Transparency",
            "quality",
        ),
        (
            "Audit Trail",
            "Trace hourly records to their source and quality details.",
            "Explainable Audit Trail",
            "audit",
        ),
        (
            "Cryptographic Integrity",
            "Verify hashes, signatures and on-demand tamper demos.",
            "Cryptographic Integrity",
            "integrity",
        ),
    )
    for start in range(0, len(destinations), 3):
        columns = st.columns(3)
        for column, (label, description, destination, key_suffix) in zip(
            columns, destinations[start : start + 3]
        ):
            with column.container(border=True):
                st.markdown(f"#### {label}")
                st.caption(description)
                st.button(
                    "Open section",
                    key=f"overview_nav_{key_suffix}",
                    on_click=navigate_to_page,
                    args=(destination,),
                    width="stretch",
                )


def show_overview_building_emissions(frame: pd.DataFrame) -> None:
    """Render a compact comparison from date-filtered simulated allocations."""
    with st.expander("Building emissions comparison · simulated", expanded=False):
        st.caption(
            "Indicative allocation from campus-level records; not independently "
            "metered building emissions."
        )
        if frame.empty:
            st.info("No campus records are available in the selected reporting period.")
            return
        try:
            allocations = allocate_building_energy(frame)
            summary = summarize_building_allocations(allocations)
        except (TypeError, ValueError, ArithmeticError) as error:
            st.warning(f"Building comparison is unavailable for this period: {error}")
            return
        if summary.empty or "emissions_kg" not in summary.columns:
            st.info("No building emissions are available for this reporting period.")
            return

        comparison = summary.sort_values("emissions_kg", ascending=True)
        figure = px.bar(
            comparison,
            x="emissions_kg",
            y="building",
            orientation="h",
            color_discrete_sequence=[ACCENT_GREEN],
            labels={
                "emissions_kg": "Allocated emissions (kg CO₂)",
                "building": "Building",
            },
            title="Allocated emissions by building",
        )
        figure.update_layout(height=260, showlegend=False)
        st.plotly_chart(
            style_chart(figure),
            width="stretch",
            key="overview_building_emissions",
        )


def show_campus_overview(
    frame: pd.DataFrame,
    historical_ledger: pd.DataFrame | None = None,
) -> None:
    """Render campus-wide metrics and charts on the landing page."""
    st.subheader("Campus energy overview")

    def complete_total(column_name: str) -> float | None:
        """Return a display total only when the selected column is complete."""
        if frame.empty or column_name not in frame.columns:
            return None
        values = pd.to_numeric(frame[column_name], errors="coerce")
        if values.isna().any() or not values.map(math.isfinite).all():
            return None
        return float(values.sum())

    total_consumption = complete_total("consumption")
    total_emissions = complete_total("emissions_kg")
    solar_self = complete_total("solar_self")
    renewable_share = (
        solar_self / total_consumption * 100
        if solar_self is not None
        and total_consumption is not None
        and total_consumption > 0
        else None
    )

    reduction_value: float | None = None
    reduction_reason: str | None = None
    if not frame.empty:
        try:
            scenario = simulate_carbon_reduction(
                frame,
                building=ENTIRE_CAMPUS,
                flexible_load_percent=DEFAULT_SIMULATOR_FLEXIBLE_LOAD_PERCENT,
            )
        except (TypeError, ValueError, ArithmeticError) as error:
            reduction_reason = f"Hypothetical reduction is unavailable: {error}"
        else:
            potential_reduction = scenario.get("potential_reduction_kg")
            baseline_emissions = scenario.get("baseline_emissions_kg")
            scenario_status = scenario.get("status")
            if (
                scenario_status != "unavailable_carbon_intensity"
                and baseline_emissions is not None
                and potential_reduction is not None
                and math.isfinite(float(potential_reduction))
            ):
                reduction_value = float(potential_reduction)
            elif scenario.get("reason"):
                reduction_reason = str(scenario["reason"])

    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Total electricity consumption · kWh",
        f"{total_consumption:,.2f}" if total_consumption is not None else "Unavailable",
    )
    metric_columns[1].metric(
        "Renewable energy share",
        f"{renewable_share:.2f}%" if renewable_share is not None else "Unavailable",
    )
    metric_columns[2].metric(
        "Total emissions · kg CO₂",
        f"{total_emissions:,.2f}" if total_emissions is not None else "Unavailable",
    )
    flexible_percent_label = (
        f"{DEFAULT_SIMULATOR_FLEXIBLE_LOAD_PERCENT:g}% load shift"
    )
    metric_columns[3].metric(
        f"Hypothetical carbon reduction · {flexible_percent_label}",
        f"{reduction_value:,.2f} kg CO₂" if reduction_value is not None else "Unavailable",
    )
    st.caption(
        "Date-filtered campus totals · reduction is a hypothetical scenario using "
        "the Simulator's validated hourly calculation; destination capacity and "
        "operational feasibility are not verified."
    )
    if reduction_reason:
        st.caption(reduction_reason)

    source_columns = st.columns(3)
    metric_specs = (
        ("Solar generated", "solar_generated", "kWh"),
        ("Grid electricity", "grid_kwh", "kWh"),
        ("Diesel use", "diesel_kwh", "kWh"),
    )
    for column, (label, field, unit) in zip(source_columns, metric_specs):
        source_total = complete_total(field)
        column.metric(
            f"{label} · {unit}",
            f"{source_total:,.2f}" if source_total is not None else "Unavailable",
        )

    if not frame.empty and "quality" in frame.columns:
        quality = frame["quality"].fillna("Unknown / missing").astype(str)
        estimated_count = int(quality.eq("estimated").sum())
        interpolated_count = int(quality.eq("interpolated").sum())
        unknown_count = int((~quality.isin(QUALITY_FLAGS)).sum())
        if estimated_count or interpolated_count or unknown_count:
            quality_details = []
            if estimated_count:
                quality_details.append(
                    f"estimated {estimated_count:,} ({estimated_count / len(frame):.1%})"
                )
            if interpolated_count:
                quality_details.append(
                    f"interpolated {interpolated_count:,} "
                    f"({interpolated_count / len(frame):.1%})"
                )
            if unknown_count:
                quality_details.append(f"unknown/missing {unknown_count:,}")
            st.warning(
                "Data quality · "
                + " · ".join(quality_details)
                + ". Reconstructed or unclassified records are not direct measured values.",
                icon="⚠️",
            )

    show_overview_energy_alerts(
        historical_ledger if historical_ledger is not None else frame,
        frame,
    )
    show_overview_navigation()
    show_overview_building_emissions(frame)

    st.subheader("Hourly energy")
    available_energy = [
        column
        for column in ENERGY_COLUMNS
        if column in frame.columns
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if available_energy and not frame.empty:
        if len(available_energy) != len(ENERGY_COLUMNS):
            st.warning("Some energy columns are missing; showing the available series.")
        energy_chart = px.bar(
            frame,
            x="timestamp",
            y=available_energy,
            barmode="stack",
            color_discrete_map=ENERGY_COLORS,
            hover_data=[
                column for column in ("source_id", "quality") if column in frame.columns
            ],
            labels={
                "value": "Energy (kWh)",
                "variable": "Energy source",
                "solar_generated": "Solar",
                "grid_kwh": "Grid",
                "diesel_kwh": "Diesel",
            },
            title="Hourly energy by source",
        )
        energy_chart.update_layout(bargap=0.08, height=440, hovermode="x unified")
        energy_chart.update_xaxes(
            dtick=86_400_000,
            tickformat="%b %d",
            tickangle=-30,
        )
        st.plotly_chart(style_chart(energy_chart), width="stretch")
    elif not frame.empty:
        st.info("No numeric energy columns are available to chart.")

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.subheader("Renewable share")
        if (
            not frame.empty
            and "renewable_share" in frame.columns
            and pd.api.types.is_numeric_dtype(frame["renewable_share"])
        ):
            renewable_chart = px.line(
                frame,
                x="timestamp",
                y="renewable_share",
                labels={"renewable_share": "Renewable share"},
                title="Renewable share over time",
            )
            renewable_chart.update_yaxes(tickformat=".0%")
            st.plotly_chart(style_chart(renewable_chart), width="stretch")
        else:
            st.info("The selected records do not include a numeric renewable_share.")

    with chart_columns[1]:
        st.subheader("Carbon emissions")
        if (
            not frame.empty
            and "emissions_kg" in frame.columns
            and pd.api.types.is_numeric_dtype(frame["emissions_kg"])
        ):
            emissions_chart = px.line(
                frame,
                x="timestamp",
                y="emissions_kg",
                labels={"emissions_kg": "Emissions (kg CO2)"},
                title="Hourly emissions",
            )
            st.plotly_chart(style_chart(emissions_chart), width="stretch")
        else:
            st.info("The selected records do not include numeric emissions_kg values.")


def show_cryptographic_integrity(ledger: pd.DataFrame) -> None:
    """Render SHA-256 verification, HMAC status, and on-demand tamper demos."""
    st.subheader("Ledger integrity")
    st.caption("Verification checks the complete ledger, regardless of the selected date range.")
    verify_column, demo_column = st.columns(2)
    with verify_column:
        if st.button("Verify Ledger", type="primary"):
            st.session_state[VERIFY_STATE_KEY] = verify_chain(ledger)
        verification_result = st.session_state.get(VERIFY_STATE_KEY)
        if isinstance(verification_result, dict):
            show_verification(verification_result)

    with demo_column:
        if st.button("Tamper Demo"):
            tampered_result = make_tampered_copy(ledger)
            if tampered_result is None:
                st.session_state[TAMPER_STATE_KEY] = {
                    "warning": "No numeric ledger value is available for the tamper demo."
                }
            else:
                tampered, changed_index, changed_column = tampered_result
                st.session_state[TAMPER_STATE_KEY] = {
                    "changed_index": changed_index,
                    "changed_column": changed_column,
                    "verification": verify_chain(tampered),
                }
        tamper_result = st.session_state.get(TAMPER_STATE_KEY)
        if isinstance(tamper_result, dict):
            if "warning" in tamper_result:
                st.warning(str(tamper_result["warning"]))
            else:
                result = tamper_result["verification"]
                if isinstance(result, dict) and result.get("valid") is True:
                    st.error("The tamper demo did not detect the changed record.")
                elif isinstance(result, dict):
                    st.success(
                        f"Tampering detected at row {result['first_broken_index']}: "
                        f"{result['reason']}."
                    )
                    st.caption(
                        f"Changed `{tamper_result['changed_column']}` in row "
                        f"{tamper_result['changed_index']} in memory only. "
                        "The saved ledger file was not changed."
                    )

    st.subheader("Cryptographic Integrity Demonstration")
    st.write(
        "Compare the saved ledger's SHA-256 chain with its HMAC-SHA256 signature, "
        "then see what happens when records are changed and the chain is rebuilt."
    )

    chain_status_column, signature_status_column = st.columns(2)
    original_chain_status = verify_chain(ledger)
    with chain_status_column:
        st.markdown("**Original saved ledger · SHA-256 chain**")
        if original_chain_status["valid"]:
            st.success("PASS · All record hashes and links verify.")
        else:
            st.error(
                "FAIL · First broken index "
                f"{original_chain_status['first_broken_index']} "
                f"({original_chain_status['reason']})."
            )

    with signature_status_column:
        st.markdown("**Original saved ledger · HMAC signature**")
        if not SIGNATURE_PATH.exists():
            st.warning("UNAVAILABLE · Signature file is missing.")
        else:
            try:
                original_signature = load_signature_data(SIGNATURE_PATH)
                signing_key = load_signing_key()
                signature_is_valid = verify_ledger_signature(
                    ledger,
                    original_signature,
                    signing_key,
                )
            except (OSError, ValueError) as error:
                st.warning(f"UNAVAILABLE · Signature verification: {error}")
            else:
                if signature_is_valid:
                    st.success("PASS · Saved HMAC signature matches this ledger.")
                else:
                    st.error("FAIL · Saved HMAC signature does not match this ledger.")

    st.info(
        "A rebuilt hash chain can be internally valid, but rebuilding changes its "
        "head hash and does not recreate the original HMAC signature. The original "
        "signing key is required to create a valid signature for a new ledger."
    )

    run_demo_column, reset_demo_column = st.columns(2)
    with run_demo_column:
        st.button(
            "Run Tamper & Rebuild Demo",
            type="primary",
            on_click=handle_run_tamper_rebuild_demo,
        )

    with reset_demo_column:
        st.button("Reset Demo", on_click=reset_tamper_rebuild_demo)

    demo_result = st.session_state.get(DEMO_STATE_KEY)
    if isinstance(demo_result, dict):
        show_tamper_rebuild_result(demo_result)


def main() -> None:
    """Render one navigation-selected dashboard section at a time."""
    st.set_page_config(page_title="Campus-Ledger", layout="wide")
    apply_dashboard_style()
    if st.session_state.get("active_page") not in NAVIGATION_OPTIONS:
        st.session_state["active_page"] = "Home"
    selected_page = st.session_state["active_page"]
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Campus-Ledger</div>
            <div class="sidebar-brand-tagline">Measure. Verify. Reduce.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if selected_page != "Home":
        st.markdown(
            f"""
            <div class="ledger-hero">
                <div>
                    <div class="ledger-eyebrow">Team Aether · SUSTAIN-IQ 2026 · CE 05</div>
                    <div class="ledger-title">Campus-Ledger</div>
                    <div class="ledger-tagline">Measure. Verify. Reduce.</div>
                </div>
                <div>
                    <div class="ledger-breadcrumb">
                        Campus-Ledger &rsaquo; {selected_page}
                    </div>
                    <div class="ledger-subtitle">
                        Campus Carbon Ledger<br>
                        SUSTAIN-IQ | CE 05 · Intelligent Campus Energy &amp; Carbon Auditing Platform
                    </div>
                    <div class="ledger-demo-badge">
                        SYNTHETIC DEMONSTRATION DATA · NOT LIVE MONITORING
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not LEDGER_PATH.exists():
        st.error(
            f"Ledger file not found: `{LEDGER_PATH}`. Generate the raw readings "
            "and processed ledger by running these commands from the project folder:"
        )
        st.code("python generate_data.py\npython pipeline.py", language="powershell")
        return

    try:
        ledger = load_ledger(LEDGER_PATH)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not load the ledger: {error}")
        return

    if ledger.empty:
        st.warning("The ledger file contains no hourly records.")
        return

    st.sidebar.radio(
        "Navigation",
        options=NAVIGATION_OPTIONS,
        key="active_page",
    )
    st.sidebar.divider()
    filtered_ledger = filter_by_date(ledger)
    if filtered_ledger.empty:
        st.warning("No hourly records are available for the selected date range.")

    if selected_page == "Home":
        show_home_page()
    elif selected_page == "Campus Overview":
        show_campus_overview(filtered_ledger, ledger)
    elif selected_page == "Smart Campus Building Intelligence":
        show_smart_campus_building_intelligence(filtered_ledger)
    elif selected_page == "Smart Sustainability Insights":
        show_return_to_overview_button()
        show_smart_sustainability_insights(filtered_ledger)
    elif selected_page == "Smart Sustainability Advisor":
        show_sustainability_advisor(filtered_ledger)
    elif selected_page == "Carbon Reduction Simulator":
        show_carbon_reduction_simulator(filtered_ledger)
    elif selected_page == "Smart Energy Alerts":
        show_smart_energy_alerts(ledger, filtered_ledger)
    elif selected_page == "Download Audit Report":
        show_download_audit_report(ledger, filtered_ledger)
    elif selected_page == "Data Quality and Transparency":
        show_return_to_overview_button()
        show_quality_indicators(filtered_ledger)
    elif selected_page == "Explainable Audit Trail":
        show_return_to_overview_button()
        show_hourly_record(filtered_ledger)
    elif selected_page == "Cryptographic Integrity":
        show_return_to_overview_button()
        show_cryptographic_integrity(ledger)


if __name__ == "__main__":
    main()
