# Campus Carbon Ledger — Two-Minute Demo Guide

**Team Aether · SUSTAIN-IQ 2026 · CE 05**
**Measure. Verify. Reduce.**

This is a live-demo script using the existing synthetic dataset. Keep the global reporting period on **2026-01-01 through 2026-01-30** for the full-period examples below. Exact figures elsewhere in the dashboard recalculate when the reporting period or scope changes.

## Before the demo

From PowerShell in the project directory:

```powershell
venv\Scripts\python.exe -m streamlit run app.py
```

Use the existing saved files in `data/`. Do not run `generate_data.py` or `pipeline.py` during the demo: those commands regenerate or overwrite the supplied CSVs, ledger, and ledger signature. The app can show saved ledger-chain status without reading or displaying a signing key. HMAC verification is shown as unavailable if the key is not configured.

## Two-minute sequence

| Time | Demo action | Talking point |
|---|---|---|
| 0:00–0:15 | On **Campus Overview**, show the global date filter and summary KPIs. | All views use the same selected reporting period. The data is synthetic demonstration data, not live monitoring. |
| 0:15–0:30 | Open **Smart Campus Building Intelligence** and select a building. | Six deterministic building profiles allocate the campus totals; building readings are simulated, and hourly totals reconcile to the campus ledger. |
| 0:30–0:45 | Open **Smart Sustainability Advisor**. | Recommendations show supporting ledger evidence and use the shared hourly carbon-scenario method where relevant. |
| 0:45–1:00 | Open **Smart Energy Alerts**; show the threshold and an alert. | Full-period default data contains one campus alert at 2026-01-20 00:00: 136.63 kWh actual versus 110.80 kWh expected, 25.83 kWh excess and about 23.3% above baseline (13 historical samples; medium severity at the 20% default threshold). This is a historical deviation, not a diagnosis or guaranteed saving. |
| 1:00–1:15 | Open **Carbon Reduction Simulator**; select the campus and set flexible load to 20%. | The chart compares baseline and hypothetical scenario emissions. Shifted energy is paired from observed higher-carbon to lower-carbon hours; operational capacity and destination headroom are not verified. |
| 1:15–1:35 | Open **Ledger Integrity**, verify the ledger, then run **Run Tamper & Rebuild Demo**. | The saved SHA-256 chain should verify. The demo changes a copy in memory, detects the changed chain, and rebuilds that copy; saved files remain unchanged. HMAC status is only available when the runtime key is configured. |
| 1:35–1:55 | Open **Download Audit Report**, generate and download the PDF. | The report uses the chosen reporting period and scenario controls, and includes simulated building allocations, data quality, integrity status, alerts, and scenario assumptions. It is not digitally signed or independently certified. |
| 1:55–2:00 | Close with the limitations. | The platform demonstrates traceable analysis and hypothetical opportunities; it does not claim measured or guaranteed savings. |

## Expected dashboard behavior

- The default supplied reporting period covers 30 days, from January 1 through January 30, 2026.
- Changing the global date range updates date-filtered dashboard analyses, including alerts and scenario results.
- Building-level metrics are labelled as simulated allocations and reconcile to the selected campus totals within the allocation tolerance.
- Solar exports are separate from campus consumption.
- Energy alerts compare each hour only with earlier comparable observations. The default threshold is 20%; high severity begins at 50%.
- A zero-flexibility scenario has no shifted electricity or potential reduction and leaves baseline emissions unchanged.
- The saved ledger's SHA-256 chain verifies in the supplied dataset. HMAC can be `UNAVAILABLE` when the signing key is not configured; do not treat that status as a chain failure or expose a key during the presentation.

## Energy alert demonstration

1. Open **Smart Energy Alerts** from the sidebar or the Campus Overview quick link.
2. Keep the full reporting period, select **Entire Campus**, and set the threshold to **20%**.
3. Show the alert timestamp, actual and expected kWh, excess, percentage deviation, severity, parent source ID, quality flag, baseline sample count, and proposed action.
4. Explain that the detector uses prior same-hour and comparable day-type observations; it cannot identify an appliance or cause.
5. Change the scope or threshold to demonstrate the controls. If the selected scope has no alerts, distinguish normal consumption from insufficient historical baseline data using the page's message.

## Carbon reduction scenario demonstration

1. Open **Carbon Reduction Simulator** and choose **Entire Campus** or one building.
2. Set flexible load to 20%, then optionally compare 0% and another allowed value.
3. Point out the baseline emissions, scenario emissions, potential reduction, reduction percentage, and shifted kWh.
4. Open the supporting details to show source/destination times, source IDs, quality flags, assumptions, and limitations.
5. State explicitly: this is a hypothetical time shift using observed hourly carbon intensities. It does not claim spare grid capacity, a feasible operating schedule, extra solar/storage, or avoided diesel.

## Tamper and rebuild demonstration

1. From **Ledger Integrity**, use **Verify Ledger** to show the full saved chain status (verification is independent of the selected dashboard date range).
2. Click **Run Tamper & Rebuild Demo**.
3. Explain the three displayed stages: original ledger, modified in-memory copy, and rebuilt in-memory copy.
4. Confirm the caption says saved files were not changed. The rebuilt chain can be internally valid while the original HMAC no longer authenticates it.
5. If signing-key configuration is unavailable, the demo reports HMAC as unavailable; do not attempt to retrieve or display the key.

## PDF report demonstration

1. Open **Download Audit Report**.
2. Confirm the reporting period and flexible-load setting in the preview.
3. Click **Generate PDF Report**, then download the generated file.
4. Briefly show the executive summary, building allocations, data quality, integrity status, recommendations, alert summary, scenario, and limitations.
5. Clarify that the PDF is not digitally signed or independently certified.

## Troubleshooting

- **Streamlit command not found:** run `venv\Scripts\python.exe -m streamlit run app.py` from the project directory.
- **Missing package:** install the pinned dependencies with `venv\Scripts\python.exe -m pip install -r requirements.txt`, then check with `venv\Scripts\python.exe -m pip check`.
- **Missing or malformed data:** confirm the supplied files are present under `data/`; do not regenerate them during the demo.
- **No alerts shown:** check the selected reporting period and scope; a scope may have normal usage, or may not have enough earlier comparable observations for a baseline.
- **HMAC says unavailable:** this means the signing key is unavailable to the runtime. The SHA-256 chain check is separate. Do not put key material in the presentation, source code, or a committed file.
- **PDF generation fails:** check that ReportLab is installed from `requirements.txt`, then restart the app and try again.
- **Tamper demo appears after navigation:** use **Reset Demo** to clear its displayed in-memory result.
