# Campus Carbon Ledger

**Measure. Verify. Reduce.**

Campus Carbon Ledger is a synthetic-data demonstration of a campus energy and carbon auditing platform. It combines traceable hourly energy records, explainable carbon calculations, simulated building allocations, historical energy alerts, and hypothetical load-shifting scenarios in a Streamlit dashboard.

## Project and team

- **Team:** Aether
- **Hackathon:** SUSTAIN-IQ 2026
- **Problem statement:** CE 05 — Clean Energy and Sustainable Engineering
- **College:** Visvesvaraya Technological University, CPGS Mysuru

## Proposed solution

The application turns campus energy inputs into a date-filtered view of electricity use, renewable contribution, operational emissions, data quality, and record integrity. Administrators can explore synthetic building allocations, investigate historical consumption alerts, and evaluate a hypothetical shift of grid load from higher- to lower-carbon hours.

All records are for demonstration. Building values are simulated allocations, not independently measured or signed building-meter readings. Alerts are historical analysis, not real-time monitoring. Scenario reductions are hypothetical and are not measured, guaranteed, or validated against operational capacity.

## Key features

- Hourly campus energy and emissions dashboard with a global reporting-period filter.
- Solar generation, self-consumption, exports, grid electricity, diesel use, and renewable-share insights.
- Explainable audit trail, data-quality reporting, and SHA-256 ledger-chain verification.
- HMAC-SHA256 verification of the ledger head when the signing key is available to the application.
- Deterministic allocations across six demonstration buildings, with campus reconciliation.
- Sustainability Advisor recommendations and the shared hourly carbon-scenario methodology.
- Carbon Reduction Simulator for campus or individual-building what-if analysis.
- Smart Energy Alerts based on historical consumption comparisons.
- In-memory PDF energy and carbon audit report with integrity status, recommendations, alerts, and scenario details.

## Technology stack

- Python 3.11 (tested)
- Streamlit for the dashboard
- pandas and NumPy for hourly data processing and analysis
- Plotly for interactive visualizations
- ReportLab for in-memory PDF generation
- pytest for automated tests

`requirements.txt` contains exact package pins for the tested environment. Install it inside a project virtual environment and use `pip check` to check dependency consistency.

## System architecture

```text
data/*.csv
    │
    ├── Raw synthetic energy and carbon inputs
    │       └── pipeline.py: hourly alignment, gap handling, energy and emissions fields
    │
    └── Saved campus_energy.csv + ledger.csv + ledger_head.sig
            ├── ledger.py: hash-chain and HMAC verification
            └── app.py: global date filter, navigation, dashboard pages
                    ├── building_analytics.py: deterministic simulated allocations
                    ├── carbon_scenarios.py: shared hourly load-shift calculations
                    ├── recommendations.py: explainable sustainability recommendations
                    ├── simulator.py: hypothetical scenario results
                    ├── energy_alerts.py: historical anomaly detection
                    └── audit_report.py: PDF report generation
```

### Project structure

```text
campus-ledger/
├── app.py
├── audit_report.py
├── building_analytics.py
├── carbon_scenarios.py
├── energy_alerts.py
├── generate_data.py
├── ledger.py
├── pipeline.py
├── recommendations.py
├── simulator.py
├── requirements.txt
├── README.md
├── DEMO_GUIDE.md
├── tests/
└── data/
    ├── campus_energy.csv
    ├── carbon_intensity.csv
    ├── diesel.csv
    ├── grid.csv
    ├── ledger.csv
    ├── ledger_head.sig
    └── solar.csv
```

The files under `data/` are the saved synthetic demonstration inputs and outputs used by the dashboard. Keep them intact for the supplied demo.

## Windows installation

Open PowerShell in the project directory:

```powershell
py -3.11 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -m pip check
```

The project also works with the virtual environment already present in a local checkout. Dependencies are not installed globally by these commands.

## Run the dashboard

```powershell
venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. The dashboard reads the existing files under `data/`.

**Do not run `generate_data.py` or `pipeline.py` as part of routine installation or the demo.** They regenerate or overwrite saved synthetic CSVs, the ledger, and the ledger-head signature. The pipeline also requires its signing key to create a signature. No key is included in the repository documentation or needed to browse the saved demonstration data.

## Run the tests

```powershell
venv\Scripts\python.exe -m py_compile app.py audit_report.py building_analytics.py carbon_scenarios.py energy_alerts.py ledger.py pipeline.py recommendations.py simulator.py
venv\Scripts\python.exe -m pytest -q
```

The current checkout passes all 91 tests.

## Demo walkthrough

1. Start on **Campus Overview** and set the reporting period.
2. Open **Smart Campus Building Intelligence** to compare the six simulated building allocations and campus reconciliation.
3. Visit **Smart Energy Alerts** to inspect historical alerts, severity, thresholds, and recommended actions.
4. Open **Smart Sustainability Advisor** for evidence-backed observations and recommendations.
5. Use **Carbon Reduction Simulator** to compare a baseline with a hypothetical flexible-load scenario.
6. Open **Ledger Integrity** to verify the complete saved hash chain and run the in-memory tamper demonstration.
7. Generate and download a PDF from **Download Audit Report**.

See [DEMO_GUIDE.md](./DEMO_GUIDE.md) for a timed two-minute script and troubleshooting.

## Carbon and energy methodology

For each hourly record, the pipeline calculates solar self-consumption as the lesser of solar generation and grid-plus-diesel demand:

```text
solar_self = min(solar_generated, grid_kwh + diesel_kwh)
solar_export = solar_generated - solar_self
consumption = solar_self + grid_kwh + diesel_kwh
renewable_share = solar_self / consumption
emissions_kg = grid_kwh × carbon_intensity + diesel_kwh × 0.7
```

Solar exports are reported separately and are not counted as campus consumption. Renewable share is zero when consumption is zero. Carbon intensity is taken from the hourly input data; diesel uses the existing project factor of 0.7 kg CO₂/kWh.

The Advisor Rule B and Carbon Reduction Simulator share the deterministic hourly source-to-destination pairing in `carbon_scenarios.py`. For a selected flexible-load fraction, the eligible grid load is paired from observed higher-carbon hours to observed lower-carbon hours. Potential reduction is calculated from the paired energy and the source/destination hourly carbon-intensity difference. The scenario preserves total electricity consumption and does not assume extra solar, battery capacity, avoidable diesel, or available destination-hour capacity. It is not a guaranteed or operationally validated reduction.

## Building allocations

`building_analytics.py` distributes existing campus solar self-consumption, grid electricity, and diesel electricity among six configurable demonstration buildings using deterministic hourly profiles and normalized allocation weights. The hourly building totals are reconciled to campus totals within the module's tolerance. These are **simulated allocations**, not independently measured or signed building readings. Exported solar is excluded from allocated campus consumption.

## Cryptographic integrity

The ledger links canonicalized records with SHA-256 hashes and previous-record hashes. HMAC-SHA256 can authenticate the ledger head when a valid signing key is available through the runtime configuration. The application does not display the signing key.

The saved SHA-256 chain can be checked without the signing key; HMAC status may be unavailable if the key is not configured. A valid chain is tamper-evident, not tamper-proof. Rebuilding a chain after changing records does not recreate the original HMAC. The PDF report is not digitally signed or independently certified.

## Energy alerts

Energy alerts compare an evaluated hour with prior historical observations for the same hour of day and comparable weekday/weekend type. The baseline uses only observations before the evaluated timestamp, with up to 56 days of history and at least three comparable samples. The default alert threshold is a 20% deviation; the configured high-severity band begins at 50%, while threshold-crossing alerts below that band are medium severity. Alerts are limited to the selected reporting period, although earlier records may contribute to their historical baseline.

The demonstration dataset is synthetic and finite, so an hour may have insufficient comparable history. Alerts identify unusual consumption, not the cause; recommendations do not assume particular appliances or guaranteed savings.

## Data quality and limitations

- The demonstration data is synthetic and covers a finite reporting period; it is not live campus telemetry.
- Missing input hours are filled by the existing pipeline: short gaps are interpolated, while longer gaps use the existing time-of-day estimation approach. Quality flags identify measured, interpolated, or estimated values.
- Derived building values inherit the parent ledger's source and quality traceability but are still simulated allocations.
- Carbon intensities, floor areas, and building profiles are demonstration inputs and may not represent actual campus conditions.
- Scenario destination capacity, grid constraints, occupant needs, and operational feasibility are not validated.
- Historical consumption alerts do not establish a fault, appliance cause, or guaranteed corrective-action impact.
- SHA-256/HMAC verification provides tamper evidence under the configured key assumptions, not independent certification or tamper-proof storage.
- The generated PDF is unsigned; it is a report of the selected data and settings, not a certified audit.

## Future scope

- Connect validated, permissioned building-meter data with provenance and consent controls.
- Add operator-reviewed schedule and capacity constraints before presenting a load-shift scenario as operationally feasible.
- Extend anomaly baselines as longer, representative historical datasets become available.
- Add deployment hardening, monitoring, access controls, and documented key-management procedures.
- Evaluate recommendations against measured outcomes before making savings claims.
