"""
Production-quality training pipeline for the AI Lead Scoring System.

Trains and compares LogisticRegression, RandomForestClassifier, and
GradientBoostingClassifier on the lead conversion task, selects the best
model by ROC-AUC, persists the full sklearn Pipeline (preprocessor + model)
to disk, and also reports a rule-based baseline for comparison.

Run:
    python train_model.py
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "leads_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "lead_scoring_model.pkl")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
METRICS_PATH = os.path.join(OUTPUTS_DIR, "model_metrics.json")
FEATURE_IMPORTANCE_PATH = os.path.join(OUTPUTS_DIR, "feature_importance.csv")

os.makedirs(OUTPUTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Feature configuration
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "age",
    "income",
    "website_visits",
    "page_views",
    "time_on_site_minutes",
    "email_opens",
    "email_clicks",
    "downloads",
    "demo_requested",
    "days_since_last_visit",
    "previous_purchases",
    "total_spend_history",
    "days_in_pipeline",
]

CATEGORICAL_FEATURES = [
    "industry",
    "company_size",
    "job_title",
    "country",
    "region",
    "lead_source",
]

# Columns we never feed to the model
DROP_COLUMNS = ["lead_id", "created_date", "converted"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer: StandardScaler for numeric, OHE for categorical."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None) -> Dict[str, float]:
    """Compute the standard classification metrics for the test set."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def rule_based_predict(df: pd.DataFrame) -> np.ndarray:
    """Simple business-rule baseline used for sanity checking the ML model."""
    return (
        (df["demo_requested"] == 1)
        | ((df["website_visits"] >= 10) & (df["email_clicks"] >= 3))
    ).astype(int).to_numpy()


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return the expanded feature names after the ColumnTransformer fits."""
    names: list[str] = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "num":
            names.extend(cols)
        elif name == "cat":
            ohe: OneHotEncoder = transformer  # type: ignore[assignment]
            names.extend(ohe.get_feature_names_out(cols).tolist())
    return names


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"Loading dataset from {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"  rows={len(df)}, columns={len(df.columns)}, base rate={df['converted'].mean():.3f}")

    y = df["converted"].astype(int)
    X = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  train={len(X_train)}, test={len(X_test)}")

    # ----- Rule-based baseline ------------------------------------------------
    print("\n--- Rule-based baseline ---")
    baseline_pred = rule_based_predict(X_test)
    baseline_metrics = evaluate(y_test.to_numpy(), baseline_pred, None)
    print(
        f"  precision={baseline_metrics['precision']:.3f}  "
        f"recall={baseline_metrics['recall']:.3f}  "
        f"f1={baseline_metrics['f1']:.3f}  "
        f"accuracy={baseline_metrics['accuracy']:.3f}"
    )

    # ----- ML models ----------------------------------------------------------
    candidates: Dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, random_state=42, solver="liblinear"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }

    results: Dict[str, Dict[str, float]] = {}
    trained_pipelines: Dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        print(f"\n--- Training {name} ---")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test.to_numpy(), y_pred, y_proba)
        results[name] = metrics
        trained_pipelines[name] = pipeline

        print(
            f"  roc_auc={metrics['roc_auc']:.4f}  "
            f"precision={metrics['precision']:.3f}  "
            f"recall={metrics['recall']:.3f}  "
            f"f1={metrics['f1']:.3f}  "
            f"accuracy={metrics['accuracy']:.3f}"
        )

    # ----- Pick the best ------------------------------------------------------
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipeline = trained_pipelines[best_name]
    best_metrics = results[best_name]
    print(f"\nBest model: {best_name} (ROC-AUC={best_metrics['roc_auc']:.4f})")

    # Persist full pipeline
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved pipeline -> {MODEL_PATH}")

    # ----- Feature importance from best tree model ---------------------------
    tree_candidates = ["gradient_boosting", "random_forest"]
    tree_name = next(
        (n for n in tree_candidates if n in trained_pipelines and hasattr(
            trained_pipelines[n].named_steps["classifier"], "feature_importances_"
        )),
        None,
    )

    if tree_name is not None:
        tree_pipeline = trained_pipelines[tree_name]
        feature_names = get_feature_names(tree_pipeline.named_steps["preprocessor"])
        importances = tree_pipeline.named_steps["classifier"].feature_importances_
        fi_df = (
            pd.DataFrame({"feature": feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        fi_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
        print(f"Saved feature importance ({tree_name}) -> {FEATURE_IMPORTANCE_PATH}")
        print("Top 10 features:")
        for _, row in fi_df.head(10).iterrows():
            print(f"  {row['feature']:<40s} {row['importance']:.4f}")
    else:
        print("No tree model available for feature importance.")

    # ----- Persist metrics ----------------------------------------------------
    metrics_payload = {
        "dataset": {
            "rows": int(len(df)),
            "base_rate": float(df["converted"].mean()),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
        },
        "models": results,
        "rule_based_baseline": baseline_metrics,
        "best_model": best_name,
        "best_model_metrics": best_metrics,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Saved metrics -> {METRICS_PATH}")

    # ----- Final summary ------------------------------------------------------
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Rows: {len(df)}  |  Base rate: {df['converted'].mean():.3f}")
    print("\nModel comparison (test set):")
    print(f"  {'model':<22s} {'ROC-AUC':>8s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s} {'Acc':>7s}")
    for name, m in results.items():
        marker = "  <-- best" if name == best_name else ""
        print(
            f"  {name:<22s} "
            f"{m['roc_auc']:>8.4f} {m['precision']:>7.3f} "
            f"{m['recall']:>7.3f} {m['f1']:>7.3f} {m['accuracy']:>7.3f}"
            f"{marker}"
        )
    print(
        f"\nRule-based baseline:    "
        f"        -  {baseline_metrics['precision']:>7.3f} "
        f"{baseline_metrics['recall']:>7.3f} {baseline_metrics['f1']:>7.3f} "
        f"{baseline_metrics['accuracy']:>7.3f}"
    )
    print(f"\nBest model: {best_name}")
    print(f"  saved -> {MODEL_PATH}")
    print(f"  metrics -> {METRICS_PATH}")
    if tree_name is not None:
        print(f"  feature importance ({tree_name}) -> {FEATURE_IMPORTANCE_PATH}")


if __name__ == "__main__":
    main()
