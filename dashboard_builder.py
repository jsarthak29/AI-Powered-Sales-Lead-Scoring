"""
Agent C - Dashboard Builder
Builds outputs/sales_dashboard.xlsx (rich KPIs + charts) and
outputs/power_bi_data.xlsx (flat tables for Power BI Desktop).

Designed to be robust: any missing upstream file (scored_leads, forecast,
priority queue, model_metrics, lift report) is skipped gracefully so the
workbook is always produced. The monitor agent re-runs this script once
upstream artifacts are available.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS = PROJECT_ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)

DASHBOARD_XLSX = OUTPUTS / "sales_dashboard.xlsx"
POWER_BI_XLSX = OUTPUTS / "power_bi_data.xlsx"

LEADS_CSV = PROJECT_ROOT / "leads_dataset.csv"
SALES_CSV = PROJECT_ROOT / "sales_forecasting.csv"
SCORED_CSV = OUTPUTS / "scored_leads.csv"
FORECAST_CSV = OUTPUTS / "monthly_forecast.csv"
PRIORITY_CSV = OUTPUTS / "crm_priority_queue.csv"
LIFT_JSON = OUTPUTS / "crm_lift_report.json"
METRICS_JSON = OUTPUTS / "model_metrics.json"

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
TITLE_FONT = Font(name="Calibri", size=16, bold=True, color="FFFFFF")
TITLE_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="2E75B6")
KPI_LABEL_FONT = Font(name="Calibri", size=11, bold=True)
KPI_VALUE_FONT = Font(name="Calibri", size=12)
THIN = Side(border_style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center")
LEFT = Alignment(horizontal="left", vertical="center")


def _title_row(ws, title: str, span_cols: int = 6) -> None:
    """Write a bold title row in row 1 and freeze it above the header row."""
    ws.cell(row=1, column=1, value=title)
    ws.cell(row=1, column=1).font = TITLE_FONT
    ws.cell(row=1, column=1).fill = TITLE_FILL
    ws.cell(row=1, column=1).alignment = LEFT
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=span_cols)
    ws.row_dimensions[1].height = 24


def _header_row(ws, headers: list[str], row: int = 2) -> None:
    for j, h in enumerate(headers, start=1):
        c = ws.cell(row=row, column=j, value=h)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL
        c.alignment = CENTER
        c.border = BORDER


def _autosize(ws, min_width: int = 10, max_width: int = 32) -> None:
    for col_cells in ws.columns:
        col_letter = None
        max_len = 0
        for cell in col_cells:
            # Skip merged title cells
            try:
                col_letter = cell.column_letter
            except AttributeError:
                continue
            val = cell.value
            if val is None:
                continue
            ln = len(str(val))
            if ln > max_len:
                max_len = ln
        if col_letter:
            ws.column_dimensions[col_letter].width = max(min_width, min(max_width, max_len + 2))


def _freeze_header(ws, freeze_at: str = "A3") -> None:
    ws.freeze_panes = freeze_at


# ---------------------------------------------------------------------------
# Safe loaders
# ---------------------------------------------------------------------------
def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        print(f"  WARN: could not read {path.name}: {exc}")
        return None


def _safe_read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:  # noqa: BLE001
        print(f"  WARN: could not read {path.name}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Bucket helper (used if priority_queue missing but scored_leads present)
# ---------------------------------------------------------------------------
def _bucket(score: float) -> str:
    if score >= 0.7:
        return "Hot"
    if score >= 0.4:
        return "Warm"
    return "Cold"


def _action_for_bucket(b: str) -> str:
    return {
        "Hot": "Call within 24h",
        "Warm": "Nurture via email",
        "Cold": "Add to drip campaign",
    }.get(b, "Review")


# ---------------------------------------------------------------------------
# Sheet builders
# ---------------------------------------------------------------------------
def build_summary(wb: Workbook, leads: pd.DataFrame | None, scored: pd.DataFrame | None,
                  sales: pd.DataFrame | None, forecast: pd.DataFrame | None,
                  metrics: dict | None, lift: dict | None,
                  missing: list[str]) -> None:
    ws = wb.create_sheet("Summary")
    _title_row(ws, "Sales Dashboard - Executive Summary", span_cols=4)
    _header_row(ws, ["KPI", "Value", "Unit", "Source"], row=2)
    _freeze_header(ws)

    rows: list[tuple[str, object, str, str]] = []

    # --- Leads KPIs ---
    base = scored if scored is not None else leads
    if base is not None:
        total_leads = int(len(base))
        rows.append(("Total Leads", total_leads, "leads", "scored_leads" if scored is not None else "leads_dataset"))

        if "converted" in base.columns:
            conv = base["converted"].mean() if len(base) else 0.0
            rows.append(("Conversion Rate", round(float(conv) * 100, 2), "%", "leads"))
            rows.append(("Converted Leads", int(base["converted"].sum()), "leads", "leads"))

        # Hot/Warm/Cold counts
        if scored is not None and "bucket" in scored.columns:
            counts = scored["bucket"].value_counts().to_dict()
        elif scored is not None and "score" in scored.columns:
            counts = scored["score"].apply(_bucket).value_counts().to_dict()
        else:
            counts = {}
        if counts:
            rows.append(("Hot Leads", int(counts.get("Hot", 0)), "leads", "scored_leads"))
            rows.append(("Warm Leads", int(counts.get("Warm", 0)), "leads", "scored_leads"))
            rows.append(("Cold Leads", int(counts.get("Cold", 0)), "leads", "scored_leads"))

        if scored is not None and "score" in scored.columns:
            rows.append(("Average Lead Score", round(float(scored["score"].mean()), 4), "score", "scored_leads"))

    # --- Model metrics ---
    if metrics:
        for key in ("roc_auc", "ROC_AUC", "auc"):
            if key in metrics:
                rows.append(("Model ROC-AUC", round(float(metrics[key]), 4), "auc", "model_metrics.json"))
                break
        if "accuracy" in metrics:
            rows.append(("Model Accuracy", round(float(metrics["accuracy"]), 4), "acc", "model_metrics.json"))
        if "precision" in metrics:
            rows.append(("Model Precision", round(float(metrics["precision"]), 4), "prec", "model_metrics.json"))
        if "recall" in metrics:
            rows.append(("Model Recall", round(float(metrics["recall"]), 4), "recall", "model_metrics.json"))

    # --- CRM lift ---
    if lift:
        for key in ("simulated_lift_pct", "lift_pct", "lift", "simulated_lift"):
            if key in lift:
                val = lift[key]
                try:
                    val = round(float(val) * (100 if abs(float(val)) < 1 else 1), 2)
                except Exception:  # noqa: BLE001
                    pass
                rows.append(("Simulated CRM Lift", val, "%", "crm_lift_report.json"))
                break
        if "baseline_conversion_rate" in lift:
            rows.append(("Baseline Conversion Rate", round(float(lift["baseline_conversion_rate"]) * 100, 2), "%", "crm_lift_report.json"))
        if "prioritized_conversion_rate" in lift:
            rows.append(("Prioritized Conversion Rate", round(float(lift["prioritized_conversion_rate"]) * 100, 2), "%", "crm_lift_report.json"))

    # --- Revenue / forecast KPIs ---
    if sales is not None and "revenue" in sales.columns:
        rows.append(("Historical Total Revenue", round(float(sales["revenue"].sum()), 2), "USD", "sales_forecasting"))
        if "deals_closed" in sales.columns and "deals_lost" in sales.columns:
            total_w = float(sales["deals_closed"].sum())
            total_l = float(sales["deals_lost"].sum())
            win_rate = total_w / (total_w + total_l) if (total_w + total_l) else 0.0
            rows.append(("Overall Win Rate", round(win_rate * 100, 2), "%", "sales_forecasting"))

    if forecast is not None and "forecast" in forecast.columns:
        # Next 6 months across all regions
        fc = forecast.copy()
        if "is_forecast" in fc.columns:
            fc_future = fc[fc["is_forecast"].astype(str).str.lower().isin(["true", "1", "yes"])]
        else:
            fc_future = fc.dropna(subset=["forecast"]) if "forecast" in fc.columns else fc
        next6 = fc_future["forecast"].sum() if "forecast" in fc_future.columns else 0.0
        rows.append(("Next 6-Month Forecast Revenue", round(float(next6), 2), "USD", "monthly_forecast"))

    # --- Missing artifacts notice ---
    if missing:
        rows.append(("Missing upstream files", ", ".join(missing), "info", "agent-c"))

    rows.append(("Report generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "timestamp", "agent-c"))

    for i, (label, val, unit, src) in enumerate(rows, start=3):
        ws.cell(row=i, column=1, value=label).font = KPI_LABEL_FONT
        ws.cell(row=i, column=2, value=val).font = KPI_VALUE_FONT
        ws.cell(row=i, column=3, value=unit)
        ws.cell(row=i, column=4, value=src)
        for c in range(1, 5):
            ws.cell(row=i, column=c).border = BORDER

    _autosize(ws)


def build_funnel(wb: Workbook, leads: pd.DataFrame | None, scored: pd.DataFrame | None) -> None:
    base = scored if scored is not None else leads
    if base is None:
        return
    ws = wb.create_sheet("Funnel")
    _title_row(ws, "Lead Conversion Funnel", span_cols=3)
    _header_row(ws, ["Stage", "Lead Count", "% of Total"], row=2)
    _freeze_header(ws)

    total = int(len(base))
    engaged = int((base["website_visits"] >= 5).sum()) if "website_visits" in base.columns else 0

    # Hot leads
    if scored is not None and "bucket" in scored.columns:
        hot = int((scored["bucket"] == "Hot").sum())
    elif scored is not None and "score" in scored.columns:
        hot = int((scored["score"] >= 0.7).sum())
    else:
        hot = 0

    demo = int((base["demo_requested"] == 1).sum()) if "demo_requested" in base.columns else 0
    converted = int((base["converted"] == 1).sum()) if "converted" in base.columns else 0

    stages = [
        ("Total Leads", total),
        ("Engaged (visits>=5)", engaged),
        ("Hot Leads", hot),
        ("Demo Requested", demo),
        ("Converted", converted),
    ]
    for i, (name, val) in enumerate(stages, start=3):
        ws.cell(row=i, column=1, value=name)
        ws.cell(row=i, column=2, value=val)
        ws.cell(row=i, column=3, value=round(val / total * 100, 2) if total else 0)
        for c in range(1, 4):
            ws.cell(row=i, column=c).border = BORDER

    chart = BarChart()
    chart.type = "col"
    chart.title = "Lead Conversion Funnel"
    chart.x_axis.title = "Stage"
    chart.y_axis.title = "Lead Count"
    data = Reference(ws, min_col=2, min_row=2, max_row=2 + len(stages), max_col=2)
    cats = Reference(ws, min_col=1, min_row=3, max_row=2 + len(stages))
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    chart.height = 10
    chart.width = 18
    ws.add_chart(chart, "E2")

    _autosize(ws)


def build_win_loss(wb: Workbook, sales: pd.DataFrame | None) -> None:
    if sales is None:
        return
    ws = wb.create_sheet("Win-Loss")
    _title_row(ws, "Win-Loss Analysis", span_cols=4)
    _freeze_header(ws)

    # By region
    by_region = sales.groupby("region")[["deals_closed", "deals_lost"]].sum().reset_index()
    by_region["win_rate_%"] = (
        by_region["deals_closed"] / (by_region["deals_closed"] + by_region["deals_lost"]) * 100
    ).round(2)
    by_region = by_region.sort_values("deals_closed", ascending=False)

    ws.cell(row=2, column=1, value="By Region").font = KPI_LABEL_FONT
    _header_row(ws, ["Region", "Deals Closed", "Deals Lost", "Win Rate %"], row=3)
    start_r = 4
    for i, row in enumerate(by_region.itertuples(index=False), start=start_r):
        ws.cell(row=i, column=1, value=row.region)
        ws.cell(row=i, column=2, value=int(row.deals_closed))
        ws.cell(row=i, column=3, value=int(row.deals_lost))
        ws.cell(row=i, column=4, value=float(row._3 if hasattr(row, "_3") else row[3]))
        for c in range(1, 5):
            ws.cell(row=i, column=c).border = BORDER
    end_r = start_r + len(by_region) - 1

    chart1 = BarChart()
    chart1.type = "col"
    chart1.style = 11
    chart1.title = "Wins vs Losses by Region"
    chart1.x_axis.title = "Region"
    chart1.y_axis.title = "Deals"
    data1 = Reference(ws, min_col=2, min_row=3, max_row=end_r, max_col=3)
    cats1 = Reference(ws, min_col=1, min_row=start_r, max_row=end_r)
    chart1.add_data(data1, titles_from_data=True)
    chart1.set_categories(cats1)
    chart1.height = 9
    chart1.width = 16
    ws.add_chart(chart1, "F2")

    # By product_category
    by_prod = sales.groupby("product_category")[["deals_closed", "deals_lost"]].sum().reset_index()
    by_prod["win_rate_%"] = (
        by_prod["deals_closed"] / (by_prod["deals_closed"] + by_prod["deals_lost"]) * 100
    ).round(2)
    by_prod = by_prod.sort_values("deals_closed", ascending=False)

    gap_r = end_r + 3
    ws.cell(row=gap_r, column=1, value="By Product Category").font = KPI_LABEL_FONT
    _header_row(ws, ["Product Category", "Deals Closed", "Deals Lost", "Win Rate %"], row=gap_r + 1)
    p_start = gap_r + 2
    for i, row in enumerate(by_prod.itertuples(index=False), start=p_start):
        ws.cell(row=i, column=1, value=row.product_category)
        ws.cell(row=i, column=2, value=int(row.deals_closed))
        ws.cell(row=i, column=3, value=int(row.deals_lost))
        ws.cell(row=i, column=4, value=float(row[3]))
        for c in range(1, 5):
            ws.cell(row=i, column=c).border = BORDER
    p_end = p_start + len(by_prod) - 1

    chart2 = BarChart()
    chart2.type = "col"
    chart2.style = 12
    chart2.title = "Wins vs Losses by Product Category"
    chart2.x_axis.title = "Product Category"
    chart2.y_axis.title = "Deals"
    data2 = Reference(ws, min_col=2, min_row=gap_r + 1, max_row=p_end, max_col=3)
    cats2 = Reference(ws, min_col=1, min_row=p_start, max_row=p_end)
    chart2.add_data(data2, titles_from_data=True)
    chart2.set_categories(cats2)
    chart2.height = 9
    chart2.width = 16
    ws.add_chart(chart2, f"F{gap_r}")

    _autosize(ws)


def build_monthly_forecast(wb: Workbook, sales: pd.DataFrame | None,
                            forecast: pd.DataFrame | None) -> None:
    if sales is None and forecast is None:
        return
    ws = wb.create_sheet("Monthly Forecast")
    _title_row(ws, "Monthly Revenue: Actual vs Forecast (All Regions)", span_cols=4)
    _header_row(ws, ["Month", "Actual Revenue", "Forecast Revenue", "Type"], row=2)
    _freeze_header(ws)

    # Aggregate actuals across regions per month
    series: dict[str, dict[str, float]] = {}
    if sales is not None and {"date", "revenue"}.issubset(sales.columns):
        s = sales.copy()
        s["date"] = pd.to_datetime(s["date"], errors="coerce")
        s = s.dropna(subset=["date"])
        s["month"] = s["date"].dt.to_period("M").dt.to_timestamp()
        m = s.groupby("month")["revenue"].sum().reset_index()
        for _, r in m.iterrows():
            key = r["month"].strftime("%Y-%m")
            series.setdefault(key, {"actual": 0.0, "forecast": 0.0})
            series[key]["actual"] = float(r["revenue"])

    if forecast is not None:
        f = forecast.copy()
        # Identify date column
        date_col = None
        for cand in ("month", "date", "period", "ds"):
            if cand in f.columns:
                date_col = cand
                break
        val_col = "forecast" if "forecast" in f.columns else ("yhat" if "yhat" in f.columns else None)
        if date_col and val_col:
            f[date_col] = pd.to_datetime(f[date_col], errors="coerce")
            f = f.dropna(subset=[date_col])
            f["__month"] = f[date_col].dt.to_period("M").dt.to_timestamp()
            agg = f.groupby("__month")[val_col].sum().reset_index()
            for _, r in agg.iterrows():
                key = r["__month"].strftime("%Y-%m")
                series.setdefault(key, {"actual": 0.0, "forecast": 0.0})
                series[key]["forecast"] = float(r[val_col])

    rows_sorted = sorted(series.items())
    for i, (mon, vals) in enumerate(rows_sorted, start=3):
        actual = vals["actual"] if vals["actual"] > 0 else None
        fc = vals["forecast"] if vals["forecast"] > 0 else None
        kind = "Actual+Forecast" if actual and fc else ("Actual" if actual else "Forecast")
        ws.cell(row=i, column=1, value=mon)
        ws.cell(row=i, column=2, value=round(actual, 2) if actual is not None else None)
        ws.cell(row=i, column=3, value=round(fc, 2) if fc is not None else None)
        ws.cell(row=i, column=4, value=kind)
        for c in range(1, 5):
            ws.cell(row=i, column=c).border = BORDER

    end_r = 2 + len(rows_sorted)
    if rows_sorted:
        chart = LineChart()
        chart.title = "Monthly Revenue: Actual vs Forecast"
        chart.x_axis.title = "Month"
        chart.y_axis.title = "Revenue (USD)"
        chart.height = 10
        chart.width = 20
        data = Reference(ws, min_col=2, min_row=2, max_row=end_r, max_col=3)
        cats = Reference(ws, min_col=1, min_row=3, max_row=end_r)
        chart.add_data(data, titles_from_data=True)
        chart.set_categories(cats)
        ws.add_chart(chart, "F2")

    _autosize(ws)


def build_territory(wb: Workbook, sales: pd.DataFrame | None) -> None:
    if sales is None:
        return
    ws = wb.create_sheet("Territory Planning")
    _title_row(ws, "Territory Planning - Revenue & Deals by Region x Product", span_cols=6)
    _freeze_header(ws)

    rev = sales.pivot_table(index="region", columns="product_category",
                            values="revenue", aggfunc="sum", fill_value=0).round(2)
    deals = sales.pivot_table(index="region", columns="product_category",
                              values="deals_closed", aggfunc="sum", fill_value=0)

    products = list(rev.columns)
    headers = ["Region"] + [f"{p} Revenue" for p in products] + ["Total Revenue"]
    _header_row(ws, headers, row=2)

    start_r = 3
    for i, region in enumerate(rev.index, start=start_r):
        ws.cell(row=i, column=1, value=region)
        total = 0.0
        for j, p in enumerate(products, start=2):
            v = float(rev.loc[region, p])
            ws.cell(row=i, column=j, value=v)
            total += v
        ws.cell(row=i, column=len(products) + 2, value=round(total, 2))
        for c in range(1, len(products) + 3):
            ws.cell(row=i, column=c).border = BORDER
    end_r = start_r + len(rev.index) - 1

    # Deals table below
    gap = end_r + 3
    ws.cell(row=gap, column=1, value="Deals Closed by Region x Product").font = KPI_LABEL_FONT
    headers2 = ["Region"] + [f"{p} Deals" for p in products] + ["Total Deals"]
    _header_row(ws, headers2, row=gap + 1)
    d_start = gap + 2
    for i, region in enumerate(deals.index, start=d_start):
        ws.cell(row=i, column=1, value=region)
        total = 0
        for j, p in enumerate(products, start=2):
            v = int(deals.loc[region, p])
            ws.cell(row=i, column=j, value=v)
            total += v
        ws.cell(row=i, column=len(products) + 2, value=total)
        for c in range(1, len(products) + 3):
            ws.cell(row=i, column=c).border = BORDER

    # Stacked bar chart for revenue
    chart = BarChart()
    chart.type = "col"
    chart.grouping = "stacked"
    chart.overlap = 100
    chart.style = 13
    chart.title = "Revenue by Region (Stacked by Product)"
    chart.x_axis.title = "Region"
    chart.y_axis.title = "Revenue (USD)"
    chart.height = 11
    chart.width = 20
    data = Reference(ws, min_col=2, min_row=2, max_row=end_r, max_col=1 + len(products))
    cats = Reference(ws, min_col=1, min_row=start_r, max_row=end_r)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    anchor_col = get_column_letter(len(products) + 4)
    ws.add_chart(chart, f"{anchor_col}2")

    _autosize(ws)


def build_top_leads(wb: Workbook, scored: pd.DataFrame | None,
                    priority: pd.DataFrame | None) -> None:
    src = priority if priority is not None else scored
    if src is None:
        return
    ws = wb.create_sheet("Top 50 Leads")
    _title_row(ws, "Top 50 Leads by Score", span_cols=7)
    _freeze_header(ws)

    df = src.copy()
    if "score" not in df.columns:
        return  # cannot meaningfully sort

    # Build bucket / recommended_action if missing
    if "bucket" not in df.columns:
        df["bucket"] = df["score"].apply(_bucket)
    if "recommended_action" not in df.columns:
        df["recommended_action"] = df["bucket"].apply(_action_for_bucket)

    keep_cols = ["lead_id", "score", "bucket", "lead_source", "region", "recommended_action"]
    # Include any that exist (lead_id may not; we add an index if missing)
    if "lead_id" not in df.columns:
        df = df.reset_index().rename(columns={"index": "lead_id"})
    available = [c for c in keep_cols if c in df.columns]
    top = df.sort_values("score", ascending=False).head(50)[available]

    _header_row(ws, [c.replace("_", " ").title() for c in available], row=2)
    for i, row in enumerate(top.itertuples(index=False), start=3):
        for j, col in enumerate(available, start=1):
            val = getattr(row, col, None)
            if col == "score" and val is not None:
                val = round(float(val), 4)
            ws.cell(row=i, column=j, value=val).border = BORDER

    _autosize(ws)


# ---------------------------------------------------------------------------
# Power BI flat workbook
# ---------------------------------------------------------------------------
def build_power_bi(leads: pd.DataFrame | None, scored: pd.DataFrame | None,
                   sales: pd.DataFrame | None, forecast: pd.DataFrame | None,
                   priority: pd.DataFrame | None) -> list[str]:
    """Write outputs/power_bi_data.xlsx with up to 4 flat sheets."""
    wb = Workbook()
    # Remove default sheet; we'll add only what we have
    default = wb.active
    wb.remove(default)
    written: list[str] = []

    def add_df(df: pd.DataFrame, name: str) -> None:
        ws = wb.create_sheet(name)
        ws.append(list(df.columns))
        for c in ws[1]:
            c.font = HEADER_FONT
            c.fill = HEADER_FILL
            c.alignment = CENTER
        for rec in df.itertuples(index=False, name=None):
            ws.append(list(rec))
        ws.freeze_panes = "A2"
        written.append(name)

    leads_for_bi = scored if scored is not None else leads
    if leads_for_bi is not None:
        add_df(leads_for_bi, "Leads")
    if sales is not None:
        add_df(sales, "Sales")
    if forecast is not None:
        add_df(forecast, "Forecast")
    if priority is not None:
        add_df(priority, "PriorityQueue")

    if not written:
        # Ensure at least one sheet exists so file is valid
        ws = wb.create_sheet("Empty")
        ws["A1"] = "No upstream data available yet."

    wb.save(POWER_BI_XLSX)
    return written


# ---------------------------------------------------------------------------
# DAX measures text
# ---------------------------------------------------------------------------
DAX_TEXT = """\
# Recommended DAX Measures for Power BI Desktop
# Generated by Agent C (Dashboarding) for the AI Lead Scoring & Forecasting System.
# Import outputs/power_bi_data.xlsx, then create the following measures.

# Counts total leads in the Leads table - top-of-funnel volume KPI.
Total Leads = COUNTROWS(Leads)

# Share of leads that ultimately converted - core marketing efficiency metric.
Conversion Rate = DIVIDE(CALCULATE(COUNTROWS(Leads), Leads[converted]=1), COUNTROWS(Leads))

# Number of leads classified as Hot by the model - sales prioritisation focus.
Hot Lead Count = CALCULATE(COUNTROWS(Leads), Leads[bucket]="Hot")

# Average predicted conversion probability across all scored leads.
Avg Score = AVERAGE(Leads[score])

# Sum of historical revenue from the Sales table - overall sales performance.
Total Revenue = SUM(Sales[revenue])

# Year-over-year revenue growth rate - tracks business momentum.
YoY Revenue Growth = DIVIDE([Total Revenue] - CALCULATE([Total Revenue], SAMEPERIODLASTYEAR(Sales[date])), CALCULATE([Total Revenue], SAMEPERIODLASTYEAR(Sales[date])))

# Closed deals divided by total opportunities - sales effectiveness KPI.
Win Rate = DIVIDE(SUM(Sales[deals_closed]), SUM(Sales[deals_closed]) + SUM(Sales[deals_lost]))

# Total predicted revenue for the next 6 months - forward-looking pipeline KPI.
Forecast Total Next 6 Months = CALCULATE(SUM(Forecast[forecast]), Forecast[is_forecast]=TRUE())

# Revenue grouped by region - used for territory planning visuals.
Revenue per Region = CALCULATE([Total Revenue], ALLEXCEPT(Sales, Sales[region]))
"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("Agent C - Dashboard Builder starting...")
    print(f"  PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"  OUTPUTS: {OUTPUTS}")

    # Load everything (None if missing)
    leads = _safe_read_csv(LEADS_CSV)
    sales = _safe_read_csv(SALES_CSV)
    scored = _safe_read_csv(SCORED_CSV)
    forecast = _safe_read_csv(FORECAST_CSV)
    priority = _safe_read_csv(PRIORITY_CSV)
    metrics = _safe_read_json(METRICS_JSON)
    lift = _safe_read_json(LIFT_JSON)

    missing = []
    for name, obj, _ in [
        ("scored_leads.csv", scored, SCORED_CSV),
        ("monthly_forecast.csv", forecast, FORECAST_CSV),
        ("crm_priority_queue.csv", priority, PRIORITY_CSV),
        ("model_metrics.json", metrics, METRICS_JSON),
        ("crm_lift_report.json", lift, LIFT_JSON),
    ]:
        if obj is None:
            missing.append(name)
    if missing:
        print("  Missing upstream artifacts (will be skipped):", ", ".join(missing))

    # ---------------- sales_dashboard.xlsx ----------------
    wb = Workbook()
    wb.remove(wb.active)  # we add named sheets

    build_summary(wb, leads, scored, sales, forecast, metrics, lift, missing)
    build_funnel(wb, leads, scored)
    build_win_loss(wb, sales)
    build_monthly_forecast(wb, sales, forecast)
    build_territory(wb, sales)
    build_top_leads(wb, scored, priority)

    if not wb.sheetnames:
        ws = wb.create_sheet("Empty")
        ws["A1"] = "No data available yet."

    wb.save(DASHBOARD_XLSX)
    print(f"  Wrote {DASHBOARD_XLSX} -- sheets: {wb.sheetnames}")

    # ---------------- power_bi_data.xlsx ----------------
    pbi_sheets = build_power_bi(leads, scored, sales, forecast, priority)
    print(f"  Wrote {POWER_BI_XLSX} -- sheets: {pbi_sheets}")

    # ---------------- DAX_measures.txt ----------------
    dax_path = PROJECT_ROOT / "DAX_measures.txt"
    dax_path.write_text(DAX_TEXT, encoding="utf-8")
    print(f"  Wrote {dax_path}")

    # Size report
    try:
        size_kb = os.path.getsize(DASHBOARD_XLSX) / 1024
        print(f"  sales_dashboard.xlsx size: {size_kb:.1f} KB")
    except OSError:
        pass

    print("Agent C - Done.")


if __name__ == "__main__":
    main()
