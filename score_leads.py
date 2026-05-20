"""
Inference script for the AI Lead Scoring System.

Loads the persisted sklearn pipeline produced by ``train_model.py``, scores
every lead in ``leads_dataset.csv`` on a 0-100 scale, assigns a Hot/Warm/Cold
bucket, and writes the result to ``outputs/scored_leads.csv``.

Run:
    python score_leads.py
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "leads_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "lead_scoring_model.pkl")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
SCORED_PATH = os.path.join(OUTPUTS_DIR, "scored_leads.csv")

os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Columns the pipeline was NOT trained on; drop before predict_proba.
NON_FEATURE_COLS = ["lead_id", "created_date", "converted"]


def bucket_for(score: int) -> str:
    if score >= 70:
        return "Hot"
    if score >= 40:
        return "Warm"
    return "Cold"


def main() -> None:
    print(f"Loading model from {MODEL_PATH}")
    pipeline = joblib.load(MODEL_PATH)

    print(f"Loading leads from {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"  rows={len(df)}")

    feature_df = df.drop(columns=[c for c in NON_FEATURE_COLS if c in df.columns])

    print("Scoring leads...")
    proba = pipeline.predict_proba(feature_df)[:, 1]
    scores = np.rint(proba * 100).astype(int)
    scores = np.clip(scores, 0, 100)

    scored = df.copy()
    scored["score"] = scores
    scored["bucket"] = [bucket_for(int(s)) for s in scores]

    scored.to_csv(SCORED_PATH, index=False)
    print(f"Saved -> {SCORED_PATH}")

    # ----- Reporting ----------------------------------------------------------
    print("\nBucket counts:")
    counts = scored["bucket"].value_counts().reindex(["Hot", "Warm", "Cold"]).fillna(0).astype(int)
    for bucket, count in counts.items():
        pct = 100.0 * count / len(scored)
        print(f"  {bucket:<5s} {count:>5d}  ({pct:5.1f}%)")

    print("\nAverage score by bucket:")
    avg = scored.groupby("bucket")["score"].mean().reindex(["Hot", "Warm", "Cold"])
    for bucket, mean in avg.items():
        mean_val = 0.0 if pd.isna(mean) else float(mean)
        print(f"  {bucket:<5s} avg_score={mean_val:.2f}")

    if "converted" in scored.columns:
        print("\nConversion rate by bucket (sanity check):")
        conv = scored.groupby("bucket")["converted"].mean().reindex(["Hot", "Warm", "Cold"])
        for bucket, rate in conv.items():
            rate_val = 0.0 if pd.isna(rate) else float(rate)
            print(f"  {bucket:<5s} conv_rate={rate_val:.3f}")

    print(f"\nTotal leads scored: {len(scored)}")
    print(f"Overall mean score: {scored['score'].mean():.2f}")


if __name__ == "__main__":
    main()
