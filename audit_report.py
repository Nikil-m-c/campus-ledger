"""In-memory PDF energy and carbon audit reports for Campus Carbon Ledger."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from io import BytesIO
import math
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from building_analytics import (
    DEFAULT_BUILDINGS,
    allocate_building_energy,
    summarize_building_allocations,
)
from energy_alerts import (
    DEFAULT_ALERT_THRESHOLD_PERCENT,
    DEFAULT_HISTORY_DAYS,
    DEFAULT_MIN_HISTORY_SAMPLES,
    ENTIRE_CAMPUS as ALERT_ENTIRE_CAMPUS,
    detect_energy_alerts,
)
from ledger import verify_chain, verify_ledger_signature
from recommendations import ALL_BUILDINGS, generate_recommendations
from simulator import ENTIRE_CAMPUS, simulate_carbon_reduction


PRIMARY_GREEN = colors.HexColor("#103D30")
ACCENT_GREEN = colors.HexColor("#21865B")
PALE_GREEN = colors.HexColor("#EAF2ED")
CHARCOAL = colors.HexColor("#172B24")
MUTED = colors.HexColor("#52675D")
GOLD = colors.HexColor("#C58A24")
GRID = colors.HexColor("#DCE7E0")
WHITE = colors.white
DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH = 0.7


def _number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _total(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame.columns or frame.empty:
        return None
    values = pd.to_numeric(frame[column], errors="coerce")
    finite = values.map(lambda value: pd.notna(value) and math.isfinite(value))
    if values.empty or not finite.all():
        return None
    return float(values.sum())


def _fmt(value: object, decimals: int = 2, suffix: str = "") -> str:
    number = _number(value)
    return "Unavailable" if number is None else f"{number:,.{decimals}f}{suffix}"


def _date_range(frame: pd.DataFrame) -> tuple[str, str]:
    if frame.empty or "timestamp" not in frame.columns:
        return "Unavailable", "Unavailable"
    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce").dropna()
    if timestamps.empty:
        return "Unavailable", "Unavailable"
    return timestamps.min().strftime("%Y-%m-%d"), timestamps.max().strftime("%Y-%m-%d")


def _quality_summary(frame: pd.DataFrame) -> dict[str, int]:
    if "quality" not in frame.columns:
        return {"measured": 0, "interpolated": 0, "estimated": 0, "unknown": len(frame)}
    quality = frame["quality"].astype("string").str.strip().str.lower()
    result = {
        flag: int(quality.eq(flag).fillna(False).sum())
        for flag in ("measured", "interpolated", "estimated")
    }
    result["unknown"] = int((~quality.isin(("measured", "interpolated", "estimated"))).sum())
    return result


def summarize_integrity(
    ledger: pd.DataFrame,
    signature_data: Mapping[str, str] | None,
    signing_key: bytes | None,
) -> dict[str, object]:
    chain = verify_chain(ledger)
    if ledger.empty:
        chain_status = "UNAVAILABLE"
        verified_records = 0
    elif chain["valid"]:
        chain_status = "PASS"
        verified_records = len(ledger)
    else:
        chain_status = "FAIL"
        broken_index = chain.get("first_broken_index")
        verified_records = (
            int(broken_index)
            if isinstance(broken_index, int) and broken_index >= 0
            else 0
        )

    head_hash = None
    if not ledger.empty and "hash" in ledger.columns:
        candidate = ledger.iloc[-1]["hash"]
        if isinstance(candidate, str):
            head_hash = candidate

    if signature_data is None or signing_key is None or ledger.empty:
        hmac_status = "UNAVAILABLE"
    else:
        try:
            hmac_status = (
                "PASS"
                if verify_ledger_signature(ledger, signature_data, signing_key)
                else "FAIL"
            )
        except (TypeError, ValueError):
            hmac_status = "FAIL"

    return {
        "chain_status": chain_status,
        "chain_reason": str(chain.get("reason", "")),
        "verified_records": verified_records,
        "total_records": len(ledger),
        "head_hash": head_hash,
        "hmac_status": hmac_status,
    }


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=25,
            leading=30,
            textColor=WHITE,
            alignment=TA_CENTER,
            spaceAfter=5,
        ),
        "tagline": ParagraphStyle(
            "ReportTagline",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#D7EBDD"),
            alignment=TA_CENTER,
        ),
        "h1": ParagraphStyle(
            "ReportSection",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=PRIMARY_GREEN,
            spaceBefore=8,
            spaceAfter=8,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "ReportSubsection",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=ACCENT_GREEN,
            spaceBefore=7,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "ReportBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=CHARCOAL,
            spaceAfter=5,
        ),
        "small": ParagraphStyle(
            "ReportSmall",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.1,
            leading=9.2,
            textColor=CHARCOAL,
        ),
        "small_muted": ParagraphStyle(
            "ReportMuted",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            textColor=MUTED,
            spaceAfter=4,
        ),
        "cell": ParagraphStyle(
            "ReportCell",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.3,
            leading=9,
            textColor=CHARCOAL,
        ),
        "cell_white": ParagraphStyle(
            "ReportCellWhite",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9,
            textColor=WHITE,
        ),
    }


def _paragraph(text: object, style: ParagraphStyle) -> Paragraph:
    safe_text = (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )
    return Paragraph(safe_text, style)


def _table(
    rows: list[list[object]],
    widths: list[float],
    styles: dict[str, ParagraphStyle],
    *,
    header: bool = True,
) -> Table:
    converted: list[list[object]] = []
    for row_index, row in enumerate(rows):
        cell_style = styles["cell_white"] if header and row_index == 0 else styles["cell"]
        converted.append(
            [
                cell if isinstance(cell, (Paragraph, Table)) else _paragraph(cell, cell_style)
                for cell in row
            ]
        )
    table = Table(converted, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_GREEN),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE_GREEN]),
            ]
        )
    else:
        commands.append(("ROWBACKGROUNDS", (0, 0), (-1, -1), [WHITE, PALE_GREEN]))
    table.setStyle(TableStyle(commands))
    return table


def _add_page_chrome(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    page_width, _ = doc.pagesize
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.5)
    canvas.line(16 * mm, 14 * mm, page_width - 16 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(MUTED)
    canvas.drawString(16 * mm, 9.5 * mm, "Campus Carbon Ledger | Synthetic demonstration analysis")
    canvas.drawRightString(page_width - 16 * mm, 9.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _make_daily_trends(frame: pd.DataFrame) -> pd.DataFrame:
    needed = {"timestamp", "consumption", "emissions_kg"}
    if not needed.issubset(frame.columns) or frame.empty:
        return pd.DataFrame()
    work = frame.loc[:, ["timestamp", "consumption", "emissions_kg"]].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work["consumption"] = pd.to_numeric(work["consumption"], errors="coerce")
    work["emissions_kg"] = pd.to_numeric(work["emissions_kg"], errors="coerce")
    work = work.dropna(subset=["timestamp"])
    if work.empty:
        return pd.DataFrame()
    work["date"] = work["timestamp"].dt.strftime("%Y-%m-%d")
    return (
        work.groupby("date", as_index=False)
        .agg(
            energy_kwh=(
                "consumption",
                lambda values: values.sum()
                if values.notna().all()
                else float("nan"),
            ),
            emissions_kg=(
                "emissions_kg",
                lambda values: values.sum()
                if values.notna().all()
                else float("nan"),
            ),
        )
        .sort_values("date")
    )


def _make_period_table(
    frame: pd.DataFrame,
    *,
    metric: str,
    title: str,
    direction: bool,
    styles: dict[str, ParagraphStyle],
) -> list[object]:
    if frame.empty or metric not in frame.columns or "timestamp" not in frame.columns:
        return [_paragraph(f"{title}: unavailable for this reporting period.", styles["body"])]
    columns = ["timestamp", metric]
    if metric == "grid_carbon_kg":
        columns.extend(column for column in ("grid_kwh", "carbon_intensity") if column in frame.columns)
    ranked = frame.copy()
    ranked["timestamp"] = pd.to_datetime(ranked["timestamp"], errors="coerce")
    ranked[metric] = pd.to_numeric(ranked[metric], errors="coerce")
    ranked = ranked.dropna(subset=["timestamp", metric]).sort_values(metric, ascending=not direction).head(5)
    rows = [["Timestamp", title] + (["Grid kWh", "Intensity kg/kWh"] if metric == "grid_carbon_kg" else [])]
    for _, row in ranked.iterrows():
        values = [row["timestamp"].strftime("%Y-%m-%d %H:%M"), _fmt(row[metric])]
        if metric == "grid_carbon_kg":
            values.extend(
                [
                    _fmt(row.get("grid_kwh"), 3),
                    _fmt(row.get("carbon_intensity"), 4),
                ]
            )
        rows.append(values)
    return [_table(rows, [45 * mm, 35 * mm] + ([28 * mm, 35 * mm] if metric == "grid_carbon_kg" else []), styles)]


def build_energy_alert_report_section(
    result: Mapping[str, Any],
    threshold_percent: float,
) -> list[object]:
    """Build the reusable alert-summary flowables inserted into the audit PDF."""
    styles = _styles()
    alerts = list(result.get("alerts", []))
    high_count = sum(alert.get("severity") == "High" for alert in alerts)
    flowables: list[object] = [
        _paragraph("7. Energy Alerts and Recommended Actions", styles["h1"]),
        _paragraph(
            f"Campus-wide historical demonstration alerts using a {threshold_percent:.0f}% "
            f"deviation threshold. Expected consumption is the median of at least "
            f"{result.get('min_history_samples', DEFAULT_MIN_HISTORY_SAMPLES)} "
            "observations from the same clock hour and weekday/weekend class in the "
            f"preceding {result.get('history_days', DEFAULT_HISTORY_DAYS)} days. "
            "Only alerts within the selected reporting period are shown; "
            "earlier available ledger rows may contribute to baselines. This is not real-time "
            "monitoring, and building values elsewhere in this report remain simulated allocations.",
            styles["body"],
        ),
        _table(
            [
                ["Alert summary", "Result"],
                ["Detected alerts", str(len(alerts))],
                ["High severity (at least 50% above baseline)", str(high_count)],
                ["Hours assessed", str(result.get("assessed_count", 0))],
                ["Insufficient history", str(result.get("insufficient_history_count", 0))],
                [
                    "Missing readings / zero baselines",
                    f"{result.get('missing_reading_count', 0)} / "
                    f"{result.get('zero_baseline_count', 0)}",
                ],
            ],
            [90 * mm, 88 * mm],
            styles,
        ),
    ]
    if not alerts:
        message = "No campus consumption alert met the configured threshold."
        if result.get("insufficient_history_count", 0):
            message += (
                " Some hours lacked the minimum comparable history and were not "
                "classified as normal."
            )
        flowables.append(_paragraph(message, styles["small_muted"]))
        return flowables

    flowables.append(
        _paragraph("Most significant deviations (top five)", styles["h2"])
    )
    rows = [[
        "Timestamp",
        "Severity",
        "Actual kWh",
        "Expected kWh",
        "Excess kWh",
        "Deviation",
        "Baseline n",
        "Source / quality",
        "Recommended action",
    ]]
    for alert in alerts[:5]:
        rows.append(
            [
                str(alert.get("timestamp", "")),
                str(alert.get("severity", "")),
                _fmt(alert.get("actual_consumption_kwh")),
                _fmt(alert.get("expected_consumption_kwh")),
                _fmt(alert.get("excess_consumption_kwh")),
                _fmt(alert.get("percentage_deviation"), 1, "%"),
                str(alert.get("baseline_sample_count", 0)),
                f"{alert.get('source_id', 'Unknown')} / {alert.get('quality', 'Unknown')}",
                str(alert.get("actionable_recommendation", "")),
            ]
        )
    flowables.append(
        _table(
            rows,
            [
                28 * mm,
                17 * mm,
                20 * mm,
                22 * mm,
                20 * mm,
                18 * mm,
                14 * mm,
                30 * mm,
                65 * mm,
            ],
            styles,
        )
    )
    flowables.append(
        _paragraph(
            "These alerts indicate unusual consumption relative to a historical baseline; "
            "they do not diagnose equipment or prove avoidable use. Actions are review "
            "recommendations aligned with existing Advisor rules where applicable. No energy, "
            "financial, or carbon savings are claimed.",
            styles["small_muted"],
        )
    )
    return flowables


def _make_report_story(
    *,
    full_ledger: pd.DataFrame,
    reporting_ledger: pd.DataFrame,
    flexible_load_percent: float,
    signature_data: Mapping[str, str] | None,
    signing_key: bytes | None,
    alert_threshold_percent: float,
    generated_at: datetime,
    styles: dict[str, ParagraphStyle],
) -> list[object]:
    story: list[object] = []
    start_date, end_date = _date_range(reporting_ledger)
    total_records = len(reporting_ledger)
    quality = _quality_summary(reporting_ledger)
    energy = _total(reporting_ledger, "consumption")
    emissions = _total(reporting_ledger, "emissions_kg")
    solar_generated = _total(reporting_ledger, "solar_generated")
    solar_self = _total(reporting_ledger, "solar_self")
    solar_export = _total(reporting_ledger, "solar_export")
    grid = _total(reporting_ledger, "grid_kwh")
    diesel = _total(reporting_ledger, "diesel_kwh")
    renewable_share = (
        solar_self / energy * 100
        if solar_self is not None and energy is not None and energy > 0
        else 0.0 if solar_self == 0 and energy == 0 else None
    )
    diesel_emissions = (
        diesel * DIESEL_EMISSION_FACTOR_KG_CO2_PER_KWH
        if diesel is not None
        else None
    )

    banner = Table(
        [
            [_paragraph("CAMPUS CARBON LEDGER", styles["title"])],
            [_paragraph("Measure. Verify. Reduce.", styles["tagline"])],
        ],
        colWidths=[178 * mm],
        rowHeights=[20 * mm, 11 * mm],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PRIMARY_GREEN),
                ("BOX", (0, 0), (-1, -1), 0, PRIMARY_GREEN),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend(
        [
            Spacer(1, 4 * mm),
            banner,
            Spacer(1, 5 * mm),
            _paragraph("ENERGY & CARBON AUDIT REPORT", styles["h1"]),
            _paragraph(
                f"Team Aether | Visvesvaraya Technological University, CPGS Mysuru\n"
                f"Generated: {generated_at.strftime('%Y-%m-%d %H:%M')} | "
                f"Reporting period: {start_date} to {end_date}",
                styles["body"],
            ),
            _paragraph(
                "Dataset disclosure: This report analyzes a synthetic demonstration dataset. "
                "It is not a live meter audit, independent certification, or proof of campus operations.",
                styles["body"],
            ),
            _paragraph("1. Executive Summary", styles["h1"]),
        ]
    )
    story.append(
        _table(
            [
                ["Measure", "Selected period result"],
                ["Electricity consumption", f"{_fmt(energy)} kWh"],
                ["Operational emissions", f"{_fmt(emissions)} kg CO2"],
                ["Renewable energy share", f"{_fmt(renewable_share)}%"],
                ["Solar generated / self-consumed / exported", f"{_fmt(solar_generated)} / {_fmt(solar_self)} / {_fmt(solar_export)} kWh"],
                ["Hourly records", f"{total_records:,}"],
            ],
            [75 * mm, 103 * mm],
            styles,
        )
    )

    story.extend(
        [
            _paragraph("2. Energy and Emissions Analysis", styles["h1"]),
            _table(
                [
                    ["Energy source", "Selected period total"],
                    ["Solar self-consumption", f"{_fmt(solar_self)} kWh"],
                    ["Grid electricity", f"{_fmt(grid)} kWh"],
                    ["Diesel electricity", f"{_fmt(diesel)} kWh"],
                    ["Diesel-associated emissions (0.7 kg CO2/kWh)", f"{_fmt(diesel_emissions)} kg CO2"],
                ],
                [105 * mm, 73 * mm],
                styles,
            ),
            Spacer(1, 3 * mm),
            _paragraph("Daily energy and emissions trend", styles["h2"]),
        ]
    )
    daily = _make_daily_trends(reporting_ledger)
    if daily.empty:
        story.append(_paragraph("Daily trend data is unavailable.", styles["body"]))
    else:
        daily_rows = [["Date", "Energy kWh", "Emissions kg CO2"]]
        daily_rows.extend(
            [
                [row.date, _fmt(row.energy_kwh), _fmt(row.emissions_kg)]
                for row in daily.itertuples(index=False)
            ]
        )
        story.append(_table(daily_rows, [58 * mm, 60 * mm, 60 * mm], styles))
    ranked_frame = reporting_ledger.copy()
    if {"grid_kwh", "carbon_intensity"}.issubset(ranked_frame.columns):
        ranked_frame["grid_carbon_kg"] = (
            pd.to_numeric(ranked_frame["grid_kwh"], errors="coerce")
            * pd.to_numeric(ranked_frame["carbon_intensity"], errors="coerce")
        )
    story.extend(
        [
            _paragraph("Peak electricity consumption hours", styles["h2"]),
            *_make_period_table(
                reporting_ledger,
                metric="consumption",
                title="Consumption kWh",
                direction=True,
                styles=styles,
            ),
            _paragraph("Highest grid-carbon periods", styles["h2"]),
            *_make_period_table(
                ranked_frame,
                metric="grid_carbon_kg",
                title="Grid emissions kg CO2",
                direction=True,
                styles=styles,
            ),
            _paragraph(
                f"Diesel usage: {int((pd.to_numeric(reporting_ledger['diesel_kwh'], errors='coerce').fillna(0) > 0).sum()) if 'diesel_kwh' in reporting_ledger.columns else 0} hours with positive recorded use; "
                f"{_fmt(diesel)} kWh and {_fmt(diesel_emissions)} kg CO2 using the existing 0.7 kg CO2/kWh factor. "
                "This does not establish that backup generation was avoidable.",
                styles["body"],
            ),
        ]
    )

    story.append(_paragraph("3. Building-Level Intelligence", styles["h1"]))
    building_summary = pd.DataFrame()
    allocations: pd.DataFrame | None = None
    if not reporting_ledger.empty:
        try:
            allocations = allocate_building_energy(reporting_ledger)
            building_summary = summarize_building_allocations(allocations)
        except (TypeError, ValueError, ArithmeticError):
            allocations = None
            building_summary = pd.DataFrame()
    if building_summary.empty:
        story.append(_paragraph("Building allocations are unavailable for this period.", styles["body"]))
    else:
        story.append(
            _paragraph(
                "Simulated allocations: Building values are modeled allocations from campus-level "
                "records, not independently measured or signed building meter readings.",
                styles["body"],
            )
        )
        building_rows = [["Building", "Energy kWh", "Emissions kg CO2", "Renewable %", "kWh/m2"]]
        for building in DEFAULT_BUILDINGS:
            row = building_summary.loc[building_summary["building"].eq(building.name)]
            if row.empty:
                building_rows.append([building.name, "Unavailable", "Unavailable", "Unavailable", "Unavailable"])
                continue
            values = row.iloc[0]
            building_rows.append(
                [
                    building.name,
                    _fmt(values.get("total_energy_kwh")),
                    _fmt(values.get("emissions_kg")),
                    _fmt(values.get("renewable_share"), 2, "%"),
                    _fmt(values.get("energy_kwh_per_m2"), 4),
                ]
            )
        story.append(_table(building_rows, [52 * mm, 31 * mm, 36 * mm, 27 * mm, 32 * mm], styles))
        building_energy = _total(building_summary, "total_energy_kwh")
        building_emissions = _total(building_summary, "emissions_kg")
        story.append(
            _paragraph(
                f"Reconciliation to campus totals: allocated building energy "
                f"{_fmt(building_energy)} kWh vs campus {_fmt(energy)} kWh "
                f"(difference {_fmt(abs((building_energy or 0) - (energy or 0)), 6)} kWh); "
                f"allocated emissions {_fmt(building_emissions)} kg CO2 vs campus "
                f"{_fmt(emissions)} kg CO2 (difference "
                f"{_fmt(abs((building_emissions or 0) - (emissions or 0)), 6)} kg). "
                "The allocation engine enforces hourly reconciliation within its configured tolerance.",
                styles["small_muted"],
            )
        )

    story.append(_paragraph("4. Data Quality and Transparency", styles["h1"]))
    quality_rows = [["Parent record class", "Records", "Share"]]
    for key in ("measured", "interpolated", "estimated", "unknown"):
        count = quality[key]
        percent = count / total_records * 100 if total_records else 0.0
        label = "Unknown / missing or unrecognized" if key == "unknown" else key.title()
        quality_rows.append([label, f"{count:,}", f"{percent:.1f}%"])
    story.append(_table(quality_rows, [75 * mm, 45 * mm, 58 * mm], styles))
    story.append(
        _paragraph(
            "Measured means expected source readings were present in the synthetic inputs. "
            "Interpolated values were reconstructed across short missing runs; estimated values "
            "were filled using the time-of-day average for longer missing runs. These flags do "
            "not establish live metering. Unknown or absent quality values remain unclassified. "
            "Reconstructed records can affect totals, hourly peaks, and scenario inputs.",
            styles["body"],
        )
    )

    integrity = summarize_integrity(full_ledger, signature_data, signing_key)
    story.extend(
        [
            _paragraph("5. Cryptographic Integrity", styles["h1"]),
            _paragraph(
                "Integrity status below is computed against the complete original ledger, "
                "not only the selected reporting-period rows.",
                styles["body"],
            ),
            _table(
                [
                    ["Verification item", "Result"],
                    ["SHA-256 chain", f"{integrity['chain_status']}" + (f" - {integrity['chain_reason']}" if integrity["chain_reason"] else "")],
                    ["Verified record count", f"{integrity['verified_records']:,} of {integrity['total_records']:,}"],
                    ["HMAC authentication", str(integrity["hmac_status"])],
                    ["Ledger head hash", str(integrity["head_hash"] or "Unavailable")],
                ],
                [65 * mm, 113 * mm],
                styles,
            ),
            _paragraph(
                "The ledger chain is tamper-evident, not tamper-proof. HMAC verifies authenticity "
                "only when the stored signature and signing key are available; the key is never "
                "included in this report. This PDF is not digitally signed or independently certified.",
                styles["body"],
            ),
            _paragraph("6. Sustainability Recommendations", styles["h1"]),
        ]
    )
    advisor_recommendations: list[dict[str, Any]] = []
    if allocations is None or reporting_ledger.empty:
        story.append(_paragraph("Recommendations are unavailable because the selected period lacks usable allocation data.", styles["body"]))
    else:
        try:
            advisor_recommendations = generate_recommendations(
                reporting_ledger,
                allocations,
                building=ALL_BUILDINGS,
                flexible_load_percent=flexible_load_percent,
            )
        except (TypeError, ValueError, ArithmeticError):
            advisor_recommendations = []
        priority_order = {"High": 0, "Medium": 1, "Low": 2}
        advisor_recommendations.sort(
            key=lambda recommendation: (
                recommendation.get("potential_carbon_reduction_kg") is None,
                -float(recommendation.get("potential_carbon_reduction_kg") or 0.0),
                priority_order.get(str(recommendation.get("priority")), 3),
                str(recommendation.get("rule_id", "")),
            )
        )
        if not advisor_recommendations:
            story.append(_paragraph("No recommendation thresholds were met with usable data in this period.", styles["body"]))
        for recommendation in advisor_recommendations[:6]:
            evidence = recommendation.get("supporting_evidence", {})
            evidence_text = "; ".join(
                f"{key.replace('_', ' ')}: {value}"
                for key, value in list(evidence.items())[:5]
                if key != "calculation_formula"
            ) if isinstance(evidence, dict) else "Evidence unavailable"
            assumptions = recommendation.get("assumptions", [])
            limitations = recommendation.get("limitations", [])
            parent_records = recommendation.get("parent_records", [])
            trace_lines = [
                f"{record.get('timestamp', '')} | {record.get('source_id', '')} | "
                f"{record.get('quality', '')}"
                for record in parent_records[:3]
                if isinstance(record, dict)
            ] if isinstance(parent_records, list) else []
            quality_flags = recommendation.get("parent_quality_flags", {})
            formula = recommendation.get("calculation_formula", "")
            priority_reason = recommendation.get("priority_reason", "")
            story.append(
                KeepTogether(
                    [
                        _paragraph(
                            f"{recommendation.get('rule_id', '')} | {recommendation.get('scope', 'Campus-wide')} | "
                            f"{recommendation.get('title', 'Recommendation')} "
                            f"[{recommendation.get('priority', 'Unranked')} priority]",
                            styles["h2"],
                        ),
                        _paragraph(
                            f"Condition: {recommendation.get('detected_condition', 'Unavailable')}\n"
                            f"Evidence: {evidence_text}\n"
                            f"Suggested action: {recommendation.get('suggested_action', 'Review the measured operating context.')}\n"
                            f"Priority rationale: {priority_reason or 'Rule-based indicative priority.'}\n"
                            f"Calculation: {formula or 'No quantified formula for this recommendation.'}\n"
                            f"Assumptions: {'; '.join(map(str, assumptions)) or 'None stated.'}\n"
                            f"Parent quality flags: {quality_flags or 'Unavailable'}\n"
                            f"Representative parent timestamp | source ID | quality: "
                            f"{'; '.join(trace_lines) or 'Unavailable'}\n"
                            f"Limitations: {'; '.join(map(str, limitations)) or 'Indicative synthetic-data insight.'}",
                            styles["small"],
                        ),
                    ]
                )
            )

    alert_result = detect_energy_alerts(
        full_ledger,
        reporting_ledger,
        scope=ALERT_ENTIRE_CAMPUS,
        threshold_percent=alert_threshold_percent,
        advisor_recommendations=advisor_recommendations,
    )
    story.extend(
        build_energy_alert_report_section(
            alert_result,
            alert_threshold_percent,
        )
    )

    story.append(_paragraph("8. Carbon Reduction Scenario", styles["h1"]))
    if reporting_ledger.empty:
        scenario: dict[str, Any] = {
            "status": "empty_period",
            "baseline_emissions_kg": 0.0,
            "scenario_emissions_kg": 0.0,
            "shifted_grid_kwh": 0.0,
            "potential_reduction_kg": 0.0,
            "reduction_percentage": 0.0,
        }
    else:
        try:
            scenario = simulate_carbon_reduction(
                reporting_ledger,
                allocations,
                building=ENTIRE_CAMPUS,
                flexible_load_percent=flexible_load_percent,
            )
        except (TypeError, ValueError, ArithmeticError):
            scenario = {
                "status": "unavailable",
                "baseline_emissions_kg": None,
                "scenario_emissions_kg": None,
                "shifted_grid_kwh": None,
                "potential_reduction_kg": None,
                "reduction_percentage": None,
            }
    story.append(
        _table(
            [
                ["Scenario measure", "Hypothetical result"],
                ["Scope and flexible-load assumption", f"Entire Campus | {flexible_load_percent:.0f}%"],
                ["Baseline emissions", f"{_fmt(scenario.get('baseline_emissions_kg'))} kg CO2"],
                ["Scenario emissions", f"{_fmt(scenario.get('scenario_emissions_kg'))} kg CO2"],
                ["Shifted electricity", f"{_fmt(scenario.get('shifted_grid_kwh'))} kWh"],
                ["Potential carbon reduction", f"{_fmt(scenario.get('potential_reduction_kg'))} kg CO2"],
                ["Reduction percentage", f"{_fmt(scenario.get('reduction_percentage'))}%"],
            ],
            [75 * mm, 103 * mm],
            styles,
        )
    )
    story.append(
        _paragraph(
            "Hypothetical methodology: shifted electricity is capped at eligible high-carbon "
            "grid consumption and paired deterministically with observed lower-carbon hours. "
            "Potential reduction = sum(shifted kWh x (source-hour intensity - destination-hour "
            "intensity)); scenario emissions = baseline emissions - potential reduction. "
            "Total electricity is preserved. No additional solar, storage, or avoided diesel is assumed. "
            "Operational feasibility and spare destination-hour capacity are unverified. Campus and "
            "building scenarios are alternatives and must not be added together.",
            styles["body"],
        )
    )
    story.append(
        _paragraph(
            f"Scenario status: {scenario.get('status', 'unavailable')} | "
            f"Parent quality flags: {scenario.get('quality_flags', 'Unavailable')}\n"
            f"Assumptions: {'; '.join(map(str, scenario.get('assumptions', []))) or 'No scenario assumptions returned.'}\n"
            f"Limitations: {'; '.join(map(str, scenario.get('limitations', []))) or 'No scenario limitations returned.'}",
            styles["small_muted"],
        )
    )
    pairs = scenario.get("source_destination_pairs", [])
    if pairs:
        pair_rows = [["Source hour", "Destination hour", "Shifted kWh", "Source ID", "Destination source ID", "Quality"]]
        for pair in pairs[:20]:
            pair_rows.append(
                [
                    str(pair.get("source_timestamp", "")),
                    str(pair.get("destination_timestamp", "")),
                    _fmt(pair.get("shifted_grid_kwh"), 3),
                    str(pair.get("source_id", "")),
                    str(pair.get("destination_source_id", "")),
                    f"{pair.get('source_quality', '')} / {pair.get('destination_quality', '')}",
                ]
            )
        story.append(_paragraph("Representative hourly pair trace (maximum 20 rows)", styles["h2"]))
        story.append(_table(pair_rows, [34 * mm, 34 * mm, 20 * mm, 29 * mm, 34 * mm, 27 * mm], styles))

    story.extend(
        [
            _paragraph("9. Methodology and Limitations", styles["h1"]),
            _paragraph(
                "Campus accounting: consumption = solar self-consumption + grid electricity + "
                "diesel electricity; exported solar is excluded. Renewable share = total solar "
                "self-consumption / total campus consumption. Operational emissions use the ledger's "
                "stored hourly emissions; diesel contribution is reported using the existing "
                "0.7 kg CO2/kWh factor.\n"
                "Hourly scenarios: source and destination hours are selected and paired by the "
                "shared deterministic carbon_scenarios engine using observed hourly intensities. "
                "Missing carbon intensity is not fabricated. Scenario reductions are hypothetical, "
                "not measured or guaranteed.\n"
                "Building analysis: energy and emissions are allocated deterministically using "
                "synthetic building profiles and normalized hourly weights. They are not independent "
                "building meter readings; campus and building scenarios are not additive.\n"
                "Data limitations: the source dataset is synthetic; reconstructed and unknown "
                "records can influence analysis. There may be no independent meter validation, "
                "operational constraints, spare-capacity verification, or marginal grid intensity.\n"
                "Cryptography: the SHA-256 chain is tamper-evident, not tamper-proof; HMAC "
                "requires the original signing key and authenticates the ledger head. This generated "
                "PDF has no digital signature and is not an independent certification.",
                styles["body"],
            ),
        ]
    )
    return story


def generate_audit_pdf(
    full_ledger: pd.DataFrame,
    reporting_ledger: pd.DataFrame,
    *,
    flexible_load_percent: float = 20.0,
    alert_threshold_percent: float = DEFAULT_ALERT_THRESHOLD_PERCENT,
    signature_data: Mapping[str, str] | None = None,
    signing_key: bytes | None = None,
    generated_at: datetime | None = None,
) -> bytes:
    """Create a complete audit report as PDF bytes without writing files."""
    for label, frame in (("full_ledger", full_ledger), ("reporting_ledger", reporting_ledger)):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{label} must be a pandas DataFrame.")
    if isinstance(flexible_load_percent, bool) or not isinstance(flexible_load_percent, (int, float)):
        raise TypeError("flexible_load_percent must be a number from 0 to 50.")
    flexible_load_percent = float(flexible_load_percent)
    if not math.isfinite(flexible_load_percent) or not 0 <= flexible_load_percent <= 50:
        raise ValueError("flexible_load_percent must be finite and between 0 and 50.")
    if isinstance(alert_threshold_percent, bool) or not isinstance(
        alert_threshold_percent, (int, float)
    ):
        raise TypeError("alert_threshold_percent must be a number from 10 to 50.")
    alert_threshold_percent = float(alert_threshold_percent)
    if not math.isfinite(alert_threshold_percent) or not (
        10 <= alert_threshold_percent <= 50
    ):
        raise ValueError("alert_threshold_percent must be finite and between 10 and 50.")
    if signing_key is not None and not isinstance(signing_key, bytes):
        raise TypeError("signing_key must be bytes or None.")

    styles = _styles()
    output = BytesIO()
    doc = BaseDocTemplate(
        output,
        pagesize=landscape(A4),
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=20 * mm,
        title="Campus Carbon Ledger Energy and Carbon Audit",
        author="Team Aether",
        subject="Synthetic demonstration energy and carbon audit report",
    )
    frame = Frame(
        doc.leftMargin,
        doc.bottomMargin,
        doc.width,
        doc.height,
        id="main",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc.addPageTemplates(
        [PageTemplate(id="audit", frames=[frame], onPage=_add_page_chrome)]
    )
    doc.build(
        _make_report_story(
            full_ledger=full_ledger,
            reporting_ledger=reporting_ledger,
            flexible_load_percent=flexible_load_percent,
            signature_data=signature_data,
            signing_key=signing_key,
            alert_threshold_percent=alert_threshold_percent,
            generated_at=generated_at or datetime.now(),
            styles=styles,
        )
    )
    return output.getvalue()
