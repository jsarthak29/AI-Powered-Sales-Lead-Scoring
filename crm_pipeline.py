"""
Mock CRM Pipeline for the AI Lead Scoring System.

Simulates the impact of using ML-driven lead scoring versus a simple
rule-based prioritization, given that the sales team can realistically
contact only the top 30% of leads each cycle.

Outputs:
    outputs/crm_priority_queue.csv  ML-prioritized call list
    outputs/crm_lift_report.json    A vs B comparison metrics

Run:
    python crm_pipeline.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LEADS_PATH = os.path.join(BASE_DIR, "leads_dataset.csv")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
SCORED_PATH = os.path.join(OUTPUTS_DIR, "scored_leads.csv")
QUEUE_PATH = os.path.join(OUTPUTS_DIR, "crm_priority_queue.csv")
REPORT_PATH = os.path.join(OUTPUTS_DIR, "crm_lift_report.json")

# Capacity: sales reps can only contact the top 30% of leads each cycle
CAPACITY_FRACTION = 0.30


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ensure_outputs_dir() -> None:
    os.makedirs(OUTPUTS_DIR, exist_ok=True)


def _detect_score_column(df: pd.DataFrame) -> str:
    """Try several likely names for the ML probability/score column."""
    candidates = [
        "score",
        "lead_score",
        "ml_score",
        "probability",
        "proba",
        "predicted_proba",
        "conversion_probability",
        "prob",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    # fall back to the first numeric column that looks like a probability
    for c in df.columns:
        if df[c].dtype.kind in "fc":
            col = df[c].dropna()
            if not col.empty and col.min() >= 0 and col.max() <= 1:
                return c
    raise KeyError(
        "Could not find a probability/score column in scored_leads.csv. "
        "Expected one of: " + ", ".join(candidates)
    )


def _assign_bucket(score: float) -> str:
    # scored_leads.csv exposes ``score`` on a 0-100 scale. Support both 0-1
    # and 0-100 inputs so this helper stays correct if the upstream scale
    # ever changes.
    s = float(score)
    if s > 1.0:
        s = s / 100.0
    if s >= 0.70:
        return "Hot"
    if s >= 0.40:
        return "Warm"
    return "Cold"


def _bucket_to_action(bucket: str) -> str:
    return {
        "Hot": "Call Now",
        "Warm": "Nurture",
        "Cold": "Deprioritize",
    }.get(bucket, "Nurture")


def _rule_based_score(df: pd.DataFrame) -> pd.Series:
    """Simple human-engineered heuristic used as the baseline."""
    return (
        df["website_visits"].astype(float) * 2.0
        + df["email_clicks"].astype(float) * 3.0
        + df["demo_requested"].astype(float) * 10.0
    )


def _strategy_metrics(
    df: pd.DataFrame, rank_col: str, top_frac: float
) -> Dict[str, float]:
    """Compute capture/recall/precision when contacting the top fraction."""
    n = len(df)
    k = max(1, int(round(n * top_frac)))
    ranked = df.sort_values(rank_col, ascending=False).head(k)
    total_converters = int(df["converted"].sum())
    captured = int(ranked["converted"].sum())
    recall = captured / total_converters if total_converters else 0.0
    precision = captured / k if k else 0.0
    return {
        "called_n": int(k),
        "captured_converters": captured,
        "total_converters": total_converters,
        "recall": float(recall),
        "precision_conversion_rate": float(precision),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    _ensure_outputs_dir()

    if not os.path.exists(SCORED_PATH):
        print(
            "[crm_pipeline] ERROR: scored_leads.csv not found at\n"
            f"    {SCORED_PATH}\n"
            "Run score_leads.py first (Agent A produces this file).",
            file=sys.stderr,
        )
        return 1

    scored = pd.read_csv(SCORED_PATH)
    leads = pd.read_csv(LEADS_PATH)

    # Merge in any feature columns we need that may not be in scored_leads
    needed_cols = [
        "lead_id",
        "website_visits",
        "email_clicks",
        "demo_requested",
        "region",
        "lead_source",
        "converted",
    ]
    missing_in_scored = [c for c in needed_cols if c not in scored.columns]
    if missing_in_scored:
        scored = scored.merge(
            leads[["lead_id"] + [c for c in needed_cols[1:] if c not in scored.columns]],
            on="lead_id",
            how="left",
        )

    score_col = _detect_score_column(scored)

    # ---- Strategy A: rule-based baseline ---------------------------------
    scored["rule_score"] = _rule_based_score(scored)
    metrics_a = _strategy_metrics(scored, "rule_score", CAPACITY_FRACTION)

    # ---- Strategy B: ML score --------------------------------------------
    metrics_b = _strategy_metrics(scored, score_col, CAPACITY_FRACTION)

    # ---- Lift -------------------------------------------------------------
    a_rate = metrics_a["precision_conversion_rate"]
    b_rate = metrics_b["precision_conversion_rate"]
    lift_pct = ((b_rate - a_rate) / a_rate * 100.0) if a_rate > 0 else float("inf")

    recall_a = metrics_a["recall"]
    recall_b = metrics_b["recall"]
    recall_lift_pct = (
        (recall_b - recall_a) / recall_a * 100.0 if recall_a > 0 else float("inf")
    )

    # ---- Build the ML-prioritized queue ----------------------------------
    queue = scored.copy()
    queue["score"] = queue[score_col].astype(float)
    queue["bucket"] = queue["score"].apply(_assign_bucket)
    queue["recommended_action"] = queue["bucket"].apply(_bucket_to_action)
    queue = queue.sort_values("score", ascending=False)
    queue_out = queue[
        ["lead_id", "score", "bucket", "region", "lead_source", "recommended_action"]
    ]
    queue_out.to_csv(QUEUE_PATH, index=False)

    # ---- Persist the lift report -----------------------------------------
    report = {
        "capacity_fraction": CAPACITY_FRACTION,
        "n_leads": int(len(scored)),
        "strategy_a_rule_based": metrics_a,
        "strategy_b_ml_scored": metrics_b,
        "conversion_rate_lift_pct": float(lift_pct),
        "recall_lift_pct": float(recall_lift_pct),
        "bucket_counts": {
            k: int(v) for k, v in queue["bucket"].value_counts().to_dict().items()
        },
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # ---- Print summary ----------------------------------------------------
    print("=" * 64)
    print("CRM Pipeline Simulation — Top {:.0%} capacity".format(CAPACITY_FRACTION))
    print("=" * 64)
    print(f"Total leads scored : {len(scored):,}")
    print(
        f"Calls per cycle    : {metrics_b['called_n']:,}  "
        f"(total converters in pool: {metrics_b['total_converters']:,})"
    )
    print("-" * 64)
    print("Strategy A (rule-based)")
    print(
        f"  captured = {metrics_a['captured_converters']:,}  "
        f"recall = {metrics_a['recall']:.3f}  "
        f"conversion rate among called = {metrics_a['precision_conversion_rate']:.3f}"
    )
    print("Strategy B (ML)")
    print(
        f"  captured = {metrics_b['captured_converters']:,}  "
        f"recall = {metrics_b['recall']:.3f}  "
        f"conversion rate among called = {metrics_b['precision_conversion_rate']:.3f}"
    )
    print("-" * 64)
    print(f"Conversion-rate lift (B vs A): {lift_pct:+.1f}%")
    print(f"Recall lift           (B vs A): {recall_lift_pct:+.1f}%")
    print("-" * 64)
    print(f"Wrote queue  -> {QUEUE_PATH}")
    print(f"Wrote report -> {REPORT_PATH}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
