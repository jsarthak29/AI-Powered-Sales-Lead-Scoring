"""
Revenue forecasting for the AI Lead Scoring System.

Aggregates the monthly sales history (total and per-region) and produces
a 6-month forecast using Holt-Winters (with a linear-regression sanity
check / fallback). Reports MAPE on a 3-month holdout.

Outputs:
    outputs/monthly_forecast.csv

Run:
    python forecasting.py
"""

from __future__ import annotations

import os
import sys
import warnings
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAS_STATSMODELS = True
except Exception:  # pragma: no cover
    HAS_STATSMODELS = False


# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "sales_forecasting.csv")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
FORECAST_PATH = os.path.join(OUTPUTS_DIR, "monthly_forecast.csv")

FORECAST_HORIZON = 6
HOLDOUT_MONTHS = 3
SEASONAL_PERIODS = 12


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ensure_outputs_dir() -> None:
    os.makedirs(OUTPUTS_DIR, exist_ok=True)


def _load_monthly(df: pd.DataFrame, region: str | None = None) -> pd.Series:
    """Aggregate raw rows into a monthly revenue series."""
    work = df.copy()
    if region is not None:
        work = work[work["region"] == region]
    work["date"] = pd.to_datetime(work["date"])
    monthly = (
        work.groupby(pd.Grouper(key="date", freq="MS"))["revenue"].sum().sort_index()
    )
    # Use month-start timestamps as the canonical index
    monthly.index = monthly.index.to_period("M").to_timestamp()
    return monthly


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def _fit_holt_winters(series: pd.Series) -> "ExponentialSmoothing":
    """Fit Holt-Winters; use seasonality only if we have >=2 full cycles."""
    seasonal = "add" if len(series) >= 2 * SEASONAL_PERIODS else None
    sp = SEASONAL_PERIODS if seasonal else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal=seasonal,
            seasonal_periods=sp,
            initialization_method="estimated",
        ).fit(optimized=True)
    return model


def _fit_linear(series: pd.Series) -> LinearRegression:
    X = np.arange(len(series)).reshape(-1, 1)
    y = series.values.astype(float)
    return LinearRegression().fit(X, y)


def _linear_forecast(model: LinearRegression, start: int, horizon: int) -> np.ndarray:
    X_future = np.arange(start, start + horizon).reshape(-1, 1)
    return model.predict(X_future)


def _future_index(last: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(
        start=(last + pd.offsets.MonthBegin(1)),
        periods=horizon,
        freq="MS",
    )


def _forecast_series(
    series: pd.Series, horizon: int
) -> Tuple[pd.Series, pd.Series, str, float]:
    """
    Return (hw_forecast, lr_forecast, chosen_label, holdout_mape).
    Falls back to linear regression if Holt-Winters is unavailable or fails.
    """
    # ---- Holdout evaluation ---------------------------------------------
    holdout_mape = float("nan")
    if len(series) > HOLDOUT_MONTHS + 3:
        train = series.iloc[:-HOLDOUT_MONTHS]
        test = series.iloc[-HOLDOUT_MONTHS:]
        try:
            hw_train = _fit_holt_winters(train)
            preds = hw_train.forecast(HOLDOUT_MONTHS).values
            holdout_mape = _mape(test.values, preds)
            chosen_label = "holt_winters"
        except Exception:
            lr_train = _fit_linear(train)
            preds = _linear_forecast(lr_train, len(train), HOLDOUT_MONTHS)
            holdout_mape = _mape(test.values, preds)
            chosen_label = "linear_regression"
    else:
        chosen_label = "holt_winters" if HAS_STATSMODELS else "linear_regression"

    # ---- Fit on the full series & forecast forward ----------------------
    future_idx = _future_index(series.index[-1], horizon)
    try:
        if not HAS_STATSMODELS:
            raise RuntimeError("statsmodels unavailable")
        hw_full = _fit_holt_winters(series)
        hw_fc = pd.Series(hw_full.forecast(horizon).values, index=future_idx)
    except Exception:
        hw_fc = pd.Series([np.nan] * horizon, index=future_idx)
        chosen_label = "linear_regression"

    lr_full = _fit_linear(series)
    lr_fc = pd.Series(
        _linear_forecast(lr_full, len(series), horizon), index=future_idx
    )

    return hw_fc, lr_fc, chosen_label, holdout_mape


def _series_to_rows(
    actual: pd.Series, forecast: pd.Series, region: str
) -> pd.DataFrame:
    rows = []
    for ts, val in actual.items():
        rows.append(
            {
                "month": ts.strftime("%Y-%m"),
                "actual_or_forecast": "actual",
                "revenue": float(val),
                "region": region,
            }
        )
    for ts, val in forecast.items():
        rows.append(
            {
                "month": ts.strftime("%Y-%m"),
                "actual_or_forecast": "forecast",
                "revenue": float(val),
                "region": region,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    _ensure_outputs_dir()

    if not os.path.exists(DATA_PATH):
        print(
            f"[forecasting] ERROR: sales_forecasting.csv not found at {DATA_PATH}",
            file=sys.stderr,
        )
        return 1

    raw = pd.read_csv(DATA_PATH)

    # ----------- Overall (region == ALL) ---------------------------------
    monthly_all = _load_monthly(raw)
    hw_all, lr_all, chosen, mape_all = _forecast_series(monthly_all, FORECAST_HORIZON)

    # Prefer Holt-Winters output; if NaN, fall back to linear
    chosen_fc = hw_all if not hw_all.isna().any() else lr_all
    next6_total = float(chosen_fc.sum())

    all_rows = _series_to_rows(monthly_all, chosen_fc, "ALL")

    # ----------- Per-region ----------------------------------------------
    region_frames = []
    region_summaries = []
    for region in sorted(raw["region"].dropna().unique().tolist()):
        m_r = _load_monthly(raw, region=region)
        if m_r.empty:
            continue
        hw_r, lr_r, _, mape_r = _forecast_series(m_r, FORECAST_HORIZON)
        fc_r = hw_r if not hw_r.isna().any() else lr_r
        region_frames.append(_series_to_rows(m_r, fc_r, region))
        region_summaries.append(
            (region, float(fc_r.sum()), mape_r)
        )

    out = pd.concat([all_rows] + region_frames, ignore_index=True)
    out.to_csv(FORECAST_PATH, index=False)

    # ----------- Print summary -------------------------------------------
    print("=" * 64)
    print("Revenue Forecast — next {} months".format(FORECAST_HORIZON))
    print("=" * 64)
    print(
        f"History range : {monthly_all.index.min().strftime('%Y-%m')} -> "
        f"{monthly_all.index.max().strftime('%Y-%m')}  "
        f"({len(monthly_all)} months)"
    )
    print(f"Model used    : {chosen}")
    print(
        f"Holdout MAPE  : {mape_all:.2f}%  "
        f"(last {HOLDOUT_MONTHS} months)"
    )
    print(f"Next 6-month total forecast (ALL): {next6_total:,.0f}")
    print("-" * 64)
    print("Per-region next-6-month forecast:")
    for region, total, mape_r in region_summaries:
        mape_txt = f"{mape_r:.2f}%" if not np.isnan(mape_r) else "n/a"
        print(f"  {region:<8s}  total={total:>14,.0f}   holdout_MAPE={mape_txt}")
    print("-" * 64)
    print(f"Wrote forecast -> {FORECAST_PATH}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
