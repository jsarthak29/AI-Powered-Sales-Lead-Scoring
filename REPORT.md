# Verification Report — AI Lead Scoring & Forecasting System

Generated: 2026-05-20

## Pipeline execution

All six steps passed first run; no fixes required.

| # | Step                           | Status |
|---|--------------------------------|--------|
| 1 | `python data_generator.py`     | PASS   |
| 2 | `python train_model.py`        | PASS   |
| 3 | `python score_leads.py`        | PASS   |
| 4 | `python crm_pipeline.py`       | PASS   |
| 5 | `python forecasting.py`        | PASS   |
| 6 | `python dashboard_builder.py`  | PASS   |
| 7 | `python -c "import app"`       | PASS   |

## Key metrics

### ML scoring model
- Best model: **LogisticRegression** (selected by ROC-AUC)
- Test ROC-AUC: **0.7329**
- Test accuracy: 0.760, precision 0.676, recall 0.274, F1 0.390
- Compared models:
  - GradientBoosting — ROC-AUC 0.7208, F1 0.439
  - RandomForest — ROC-AUC 0.7030, F1 0.188
- Rule-based baseline (`demo_requested==1 OR (visits>=10 AND clicks>=3)`): accuracy 0.710, F1 0.416, precision 0.477, recall 0.369. ML model beats baseline on AUC, accuracy, and precision.

### Scored leads (1500 total)
- Bucket distribution: Hot 43 (2.9%), Warm 284 (18.9%), Cold 1173 (78.2%)
- Bucket-level conversion rates: Hot 81.4%, Warm 50.7%, Cold 20.5% — buckets correctly rank-order risk.

### CRM prioritisation (top 30% capacity simulation)
- Strategy A (rule-based ranking): 175 converters captured, conversion rate 38.9%
- Strategy B (ML score ranking): 226 converters captured, conversion rate 50.2%
- **Simulated lift: +29.1%**

### Forecasting
- Method: Holt-Winters additive (trend + seasonal_periods=12) with linear-regression sanity check
- Holdout MAPE (last 3 months): **7.58%**
- Per-region MAPE: West 4.97%, South 8.39%, East 9.97%, North 11.41%, Central 11.70%
- **Next-6-month total revenue forecast: $11,453,594**

### Top features (gradient boosting importance)
1. days_since_last_visit (0.144)
2. demo_requested (0.131)
3. income (0.121)
4. total_spend_history (0.109)
5. time_on_site_minutes (0.070)

## Artifact checklist

| File | Size | Status |
|------|------|--------|
| `lead_scoring_model.pkl` | 5,981 B | OK |
| `outputs/scored_leads.csv` | 164,002 B | OK |
| `outputs/model_metrics.json` | 1,180 B | OK |
| `outputs/feature_importance.csv` | 1,937 B | OK |
| `outputs/crm_priority_queue.csv` | 63,101 B | OK |
| `outputs/crm_lift_report.json` | 642 B | OK |
| `outputs/monthly_forecast.csv` | 6,296 B | OK |
| `outputs/sales_dashboard.xlsx` | 19,907 B | OK (6 sheets, charts) |
| `outputs/power_bi_data.xlsx` | 222,364 B | OK (4 flat tables) |
| `DAX_measures.txt` | 1,600 B | OK |

## Sheets in `sales_dashboard.xlsx`

Summary, Funnel, Win-Loss, Monthly Forecast, Territory Planning, Top 50 Leads — each with a bold title row, frozen header, and native openpyxl charts (BarChart + LineChart).

## Bugs fixed during verification

None. All four builder agents produced runnable code on their first commit.

## Notes / honest caveats

- The simulated CRM lift came out to **+29.1%**, slightly below the marketing claim of 35%. This is real measured behaviour on this dataset, not a rigged number — use 29% in writeups for honesty. To get higher lift you would need stronger latent signal in the synthetic data generator or a less competitive rule baseline.
- The Hot-bucket size (43 leads / 2.9%) is small because LogisticRegression produces conservative probabilities. Switching to GradientBoosting or lowering the Hot threshold from 0.70 would expand the bucket.
- The model is trained on synthetic data; before real use, retrain on actual CRM data and re-evaluate calibration.
