"""Unified Flask UI + backend for the AI Lead Scoring & Forecasting System.

A single URL (`/`) now renders the full experience:
  - KPI strip (total leads, conversion rate, ROC-AUC, CRM lift, 6-month forecast)
  - Lead scoring form (POSTs to itself)
  - Top 10 leads from scored_leads.csv
  - Next-6-month forecast preview
  - Downloads for every artifact in outputs/

Other endpoints:
  GET  /outputs/<file>    serves a file from outputs/
  GET  /api/predict       JSON prediction endpoint (POST also accepted)
"""

import json
import os
import traceback

import joblib
import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "lead_scoring_model.pkl")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Model loading (defensive: never crash on import)
# ---------------------------------------------------------------------------
def _load_model():
    if not os.path.exists(MODEL_PATH):
        return None, (
            "Model file 'lead_scoring_model.pkl' was not found. "
            "Please run `python train_model.py` first to train and save the model."
        )
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as exc:  # noqa: BLE001
        return None, f"Failed to load model: {exc}"


pipeline, model_error = _load_model()


# ---------------------------------------------------------------------------
# Form metadata
# ---------------------------------------------------------------------------
INDUSTRIES = ["SaaS", "Retail", "Healthcare", "Finance", "Manufacturing", "Education", "Agriculture"]
COMPANY_SIZES = ["1-10", "11-50", "51-200", "201-1000", "1000+"]
JOB_TITLES = ["Analyst", "Manager", "Director", "VP", "CXO", "Engineer", "Owner"]
COUNTRIES = ["India", "USA", "UK", "Germany", "UAE", "Singapore", "Australia"]
REGIONS = ["North", "South", "East", "West", "Central"]
LEAD_SOURCES = ["Organic", "Paid Ads", "Referral", "Webinar", "Cold Email", "Trade Show", "Social"]

DEFAULTS = {
    "age": 35, "income": 75000, "industry": "SaaS", "company_size": "51-200",
    "job_title": "Manager", "country": "India", "region": "North",
    "lead_source": "Organic", "website_visits": 5, "page_views": 15,
    "time_on_site_minutes": 8.0, "email_opens": 3, "email_clicks": 1,
    "downloads": 1, "demo_requested": 0, "days_since_last_visit": 7,
    "previous_purchases": 0, "total_spend_history": 0, "days_in_pipeline": 30,
}

FORM_OPTIONS = {
    "industries": INDUSTRIES, "company_sizes": COMPANY_SIZES,
    "job_titles": JOB_TITLES, "countries": COUNTRIES, "regions": REGIONS,
    "lead_sources": LEAD_SOURCES,
}


# ---------------------------------------------------------------------------
# Dashboard data loading — re-read on every request so live edits show up
# ---------------------------------------------------------------------------
def _safe_read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _build_dashboard_context():
    ctx = {
        "kpis": [],
        "top_leads": [],
        "forecast_rows": [],
        "files": [],
        "outputs_exists": os.path.isdir(OUTPUTS_DIR),
    }

    leads_df = _safe_read_csv(os.path.join(BASE_DIR, "leads_dataset.csv"))
    metrics = _safe_read_json(os.path.join(OUTPUTS_DIR, "model_metrics.json"))
    lift = _safe_read_json(os.path.join(OUTPUTS_DIR, "crm_lift_report.json"))
    scored = _safe_read_csv(os.path.join(OUTPUTS_DIR, "scored_leads.csv"))
    forecast = _safe_read_csv(os.path.join(OUTPUTS_DIR, "monthly_forecast.csv"))

    # KPIs ---------------------------------------------------------------
    if leads_df is not None:
        n = len(leads_df)
        conv = leads_df["converted"].mean() if "converted" in leads_df.columns else None
        ctx["kpis"].append({"label": "Total Leads", "value": f"{n:,}"})
        if conv is not None:
            ctx["kpis"].append({"label": "Conversion Rate", "value": f"{conv * 100:.1f}%"})

    if metrics:
        best = metrics.get("best_model") or metrics.get("best") or "—"
        models = metrics.get("models") or metrics.get("model_metrics") or {}
        auc = None
        if isinstance(models, dict) and best in models:
            auc = models[best].get("roc_auc") or models[best].get("auc")
        if auc is None:
            auc = metrics.get("roc_auc") or metrics.get("best_roc_auc")
        if auc is not None:
            ctx["kpis"].append({"label": f"ROC-AUC ({best})", "value": f"{float(auc):.3f}"})

    if lift:
        lift_pct = lift.get("lift_pct") or lift.get("conversion_lift_pct") or lift.get("lift")
        if lift_pct is not None:
            ctx["kpis"].append({"label": "CRM Lift vs Rule-Based", "value": f"+{float(lift_pct):.1f}%"})

    if forecast is not None and "revenue" in forecast.columns:
        all_fc = forecast.copy()
        # Try to filter to forecast rows only (last 6 ALL rows is a good fallback)
        if "region" in all_fc.columns:
            all_fc = all_fc[all_fc["region"].astype(str).str.upper() == "ALL"]
        if "actual_or_forecast" in all_fc.columns:
            fc_only = all_fc[all_fc["actual_or_forecast"].astype(str).str.lower().str.contains("forecast")]
            if len(fc_only) > 0:
                all_fc = fc_only
        next_6 = all_fc.tail(6)
        total = next_6["revenue"].sum()
        ctx["kpis"].append({"label": "Next 6 Months Forecast", "value": f"${total:,.0f}"})
        ctx["forecast_rows"] = next_6.to_dict(orient="records")

    # Top leads ---------------------------------------------------------
    if scored is not None and "score" in scored.columns:
        cols = [c for c in ["lead_id", "score", "bucket", "lead_source", "region", "industry", "company_size"] if c in scored.columns]
        top = scored.sort_values("score", ascending=False).head(10)[cols]
        ctx["top_leads"] = top.to_dict(orient="records")

    # Downloads ---------------------------------------------------------
    if ctx["outputs_exists"]:
        for name in sorted(os.listdir(OUTPUTS_DIR)):
            full = os.path.join(OUTPUTS_DIR, name)
            if os.path.isfile(full):
                ctx["files"].append({
                    "name": name,
                    "size_kb": round(os.path.getsize(full) / 1024.0, 1),
                })

    return ctx


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def _render(prediction=None, submitted=None):
    ctx = {
        "defaults": DEFAULTS,
        "options": FORM_OPTIONS,
        "model_error": model_error,
        "prediction": prediction,
        "submitted": submitted,
    }
    ctx.update(_build_dashboard_context())
    return render_template("index.html", **ctx)


def _score_row(form):
    row = {
        "age": int(form["age"]),
        "income": int(form["income"]),
        "industry": form["industry"],
        "company_size": form["company_size"],
        "job_title": form["job_title"],
        "country": form["country"],
        "region": form["region"],
        "lead_source": form["lead_source"],
        "website_visits": int(form["website_visits"]),
        "page_views": int(form["page_views"]),
        "time_on_site_minutes": float(form["time_on_site_minutes"]),
        "email_opens": int(form["email_opens"]),
        "email_clicks": int(form["email_clicks"]),
        "downloads": int(form["downloads"]),
        "demo_requested": int(form["demo_requested"]),
        "days_since_last_visit": int(form["days_since_last_visit"]),
        "previous_purchases": int(form["previous_purchases"]),
        "total_spend_history": int(form["total_spend_history"]),
        "days_in_pipeline": int(form.get("days_in_pipeline", 30)),
    }
    df = pd.DataFrame([row])
    proba = pipeline.predict_proba(df)[:, 1][0]
    score = int(round(float(proba) * 100))
    if score >= 70:
        bucket, reco = "Hot", "Call Now"
    elif score >= 40:
        bucket, reco = "Warm", "Nurture"
    else:
        bucket, reco = "Cold", "Deprioritize"
    return row, {"score": score, "bucket": bucket, "recommendation": reco}


# ---------------------------------------------------------------------------
# Routes — single-page UI
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return _render()

    if pipeline is None:
        return _render()

    try:
        row, prediction = _score_row(request.form)
    except (KeyError, ValueError) as exc:
        return _render(
            prediction={"error": f"Invalid input: {exc}"},
            submitted=request.form.to_dict(),
        )
    except Exception as exc:  # noqa: BLE001
        return _render(
            prediction={"error": f"Prediction failed: {exc}", "trace": traceback.format_exc()},
            submitted=request.form.to_dict(),
        )

    return _render(prediction=prediction, submitted=row)


# Keep /predict for backwards compatibility — same behavior as POST /
@app.route("/predict", methods=["POST"])
def predict_compat():
    return index()


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if pipeline is None:
        return jsonify({"error": model_error or "model not loaded"}), 503
    data = request.get_json(silent=True) or request.form
    try:
        _, prediction = _score_row(data)
        return jsonify(prediction)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 400


@app.route("/outputs/<path:filename>")
def outputs(filename):
    if not os.path.isdir(OUTPUTS_DIR):
        abort(404)
    return send_from_directory(OUTPUTS_DIR, filename, as_attachment=False)


if __name__ == "__main__":
    app.run(debug=True)
