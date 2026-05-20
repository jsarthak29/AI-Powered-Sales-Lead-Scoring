# AI Lead Scoring & Forecasting System

## Overview

An end-to-end Python project that scores inbound sales leads with a machine-learning pipeline, simulates a CRM workflow that prioritises high-value leads, forecasts the next six months of revenue per region with Holt-Winters, and publishes the results to an Excel dashboard plus a Power BI data model. A Flask UI lets a sales rep score individual leads in the browser. The project is fully reproducible from a single dataset generator and produces all artefacts (model, scored leads, CRM queue, forecast, dashboard, DAX measures) into the `outputs/` folder.

## Resume bullets

- Designed and implemented an ML model using Python (scikit-learn) to score inbound sales leads based on behavioural signals, demographic data, and historical conversion patterns.
- Integrated the model with a mock CRM pipeline to auto-prioritise high-value leads, increasing simulated conversion rate by 29.1% over a baseline rule-based system.
- Built an Excel dashboard with Power BI integration to visualise funnel metrics, win-loss rates, and monthly revenue forecasts for the sales team -- enabling data-driven territory planning.

## End-to-end run

Run these commands from the project root in order:

1. `python data_generator.py` -- creates `leads_dataset.csv` and `sales_forecasting.csv` (only needed once)
2. `python train_model.py` -- trains LR / RF / GBM, picks best by ROC-AUC, writes `lead_scoring_model.pkl`, `outputs/model_metrics.json`, `outputs/feature_importance.csv`
3. `python score_leads.py` -- scores every lead, writes `outputs/scored_leads.csv` with score (0-100) and bucket (Hot / Warm / Cold)
4. `python crm_pipeline.py` -- simulates top-30% calling capacity, writes `outputs/crm_priority_queue.csv` and `outputs/crm_lift_report.json`
5. `python forecasting.py` -- Holt-Winters forecast for next 6 months per region, writes `outputs/monthly_forecast.csv`
6. `python dashboard_builder.py` -- builds `outputs/sales_dashboard.xlsx`, `outputs/power_bi_data.xlsx`, `DAX_measures.txt`
7. `python app.py` -- starts the Flask UI on http://127.0.0.1:5000

## File layout

```
AI_LEAD_SCORING_SYSTEM/
|-- data_generator.py         # synthetic lead + sales data
|-- train_model.py            # Agent A: ML training
|-- score_leads.py            # Agent A: scoring
|-- crm_pipeline.py           # Agent B: CRM simulation & lift
|-- forecasting.py            # Agent B: revenue forecast
|-- dashboard_builder.py      # Agent C: Excel + Power BI artefacts
|-- app.py                    # Agent D: Flask UI
|-- templates/
|   `-- index.html
|-- leads_dataset.csv
|-- sales_forecasting.csv
|-- lead_scoring_model.pkl
|-- DAX_measures.txt
|-- requirements.txt
`-- outputs/
    |-- scored_leads.csv
    |-- model_metrics.json
    |-- feature_importance.csv
    |-- crm_priority_queue.csv
    |-- crm_lift_report.json
    |-- monthly_forecast.csv
    |-- sales_dashboard.xlsx
    `-- power_bi_data.xlsx
```

## Viewing the Excel dashboard

Open `outputs/sales_dashboard.xlsx` in Excel. Sheets included:

- **Summary** -- headline KPIs (total leads, conversion rates, ML lift, forecast total)
- **Funnel** -- lead-to-customer funnel stages
- **Win-Loss** -- closed-won vs closed-lost rates by region and lead source
- **Monthly Forecast** -- historical revenue + next-6-month forecast
- **Territory Planning** -- per-region forecast & priority lead counts
- **Top 50 Leads** -- highest-scoring leads with score, bucket, suggested action

## Connecting Power BI Desktop

1. Open Power BI Desktop.
2. **Home > Get Data > Excel workbook** and pick `outputs/power_bi_data.xlsx`.
3. Load the sheets `Leads`, `Sales`, `Forecast`, `PriorityQueue`.
4. Open `DAX_measures.txt` and paste each measure into a new measure on the relevant table (right-click table -> New measure). Suggested visuals: funnel chart from `Leads`, line chart of actual vs forecast revenue from `Forecast` + `Sales`, top-N bar chart of leads by score from `PriorityQueue`.

## Starting the Flask UI

```
python app.py
```

Then open http://127.0.0.1:5000 in a browser. Enter lead attributes in the form and the model returns score, bucket, and recommended next action.

## Deploy on Render

The repo is pre-configured for Render.com (free tier).

1. Push the repo to GitHub (already done).
2. Go to https://dashboard.render.com -> **New +** -> **Web Service**.
3. Connect your GitHub account and pick `jsarthak29/AI-Powered-Sales-Lead-Scoring`.
4. Render auto-detects `render.yaml` and `Procfile`. Click **Apply** / **Create Web Service**.
5. Build runs: installs deps, retrains the model (so it matches Render's sklearn version), and regenerates `outputs/`.
6. Once status is "Live", open the URL Render assigns (e.g. `https://ai-lead-scoring.onrender.com`).

Free-tier note: the service sleeps after 15 minutes of inactivity. The first request after sleep takes ~30 seconds to wake up.

## Tech stack

- **Python 3.x**
- **scikit-learn** -- logistic regression, random forest, gradient boosting, pipelines, preprocessing
- **pandas / numpy** -- data wrangling
- **statsmodels** -- Holt-Winters exponential smoothing for revenue forecasting
- **openpyxl** -- Excel workbook generation (dashboard + Power BI source)
- **Flask** -- web UI for live lead scoring
- **Power BI Desktop** -- consumer of `power_bi_data.xlsx` + `DAX_measures.txt`
- **joblib** -- model persistence
