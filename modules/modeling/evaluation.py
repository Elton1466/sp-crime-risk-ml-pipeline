"""Formal statistical comparison (95% CI, Friedman, Wilcoxon-Holm), holdout eval, and concept drift."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_confidence_intervals(
    df_results: pd.DataFrame,
    metric: str = "f1_score",
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Compute Student-t confidence intervals for each evaluated model."""
    if df_results.empty:
        raise ValueError("df_results must not be empty.")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")

    summary_rows: list[dict[str, Any]] = []

    for model_name, group in df_results.groupby("model"):
        scores = group[metric].to_numpy(dtype=float)
        n = len(scores)
        mean_val = float(np.mean(scores))
        median_val = float(np.median(scores))

        if n < 2:
            std_val = 0.0
            ci_low = mean_val
            ci_high = mean_val
        else:
            std_val = float(np.std(scores, ddof=1))
            se = std_val / np.sqrt(n)
            t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
            margin = t_crit * se
            ci_low = mean_val - margin
            ci_high = mean_val + margin

        summary_rows.append(
            {
                "model": model_name,
                "n": n,
                "mean": mean_val,
                "std": std_val,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "median": median_val,
            }
        )

    return (
        pd.DataFrame(summary_rows)
        .sort_values(by="mean", ascending=False)
        .reset_index(drop=True)
    )


def _pivot_paired_scores(df_results: pd.DataFrame, metric: str) -> pd.DataFrame:
    index_col = "split_id" if "split_id" in df_results.columns else "seed"
    return df_results.pivot(index=index_col, columns="model", values=metric).dropna()


def run_friedman_test(
    df_results: pd.DataFrame,
    metric: str = "f1_score",
    alpha: float = 0.05,
) -> tuple[float, float, bool]:
    """Run the non-parametric Friedman omnibus test across paired model splits."""
    pivot = _pivot_paired_scores(df_results, metric)
    if pivot.shape[1] < 3:
        raise ValueError(
            f"Friedman test requires at least 3 models, got {pivot.shape[1]}"
        )
    if pivot.shape[0] < 2:
        raise ValueError(
            f"Friedman test requires at least 2 paired splits, got {pivot.shape[0]}"
        )

    samples = [pivot[col].to_numpy(dtype=float) for col in pivot.columns]
    # Guard against all-equal scores across models where Friedman produces NaN
    if all(np.allclose(samples[0], s) for s in samples[1:]):
        return 0.0, 1.0, False

    stat, p_val = stats.friedmanchisquare(*samples)
    if np.isnan(stat) or np.isnan(p_val):
        return 0.0, 1.0, False

    return float(stat), float(p_val), bool(p_val < alpha)


def run_posthoc_wilcoxon(
    df_results: pd.DataFrame,
    metric: str = "f1_score",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run pairwise Wilcoxon signed-rank tests with Holm-Bonferroni FWER adjustment."""
    pivot = _pivot_paired_scores(df_results, metric)
    model_names = list(pivot.columns)
    pairs = list(combinations(model_names, 2))
    if not pairs:
        raise ValueError("At least 2 models are required for pairwise Wilcoxon testing.")

    raw_results: list[dict[str, Any]] = []
    for m1, m2 in pairs:
        s1 = pivot[m1].to_numpy(dtype=float)
        s2 = pivot[m2].to_numpy(dtype=float)
        diff = s1 - s2

        if np.allclose(diff, 0.0):
            stat_val = 0.0
            p_val = 1.0
        else:
            stat_res, p_res = stats.wilcoxon(s1, s2, zero_method="wilcox")
            stat_val = float(stat_res)
            p_val = float(p_res)

        raw_results.append(
            {
                "comparison": f"{m1} vs {m2}",
                "model_a": m1,
                "model_b": m2,
                "mean_diff": float(np.mean(diff)),
                "wins_a": int(np.sum(s1 > s2)),
                "wins_b": int(np.sum(s2 > s1)),
                "statistic": stat_val,
                "p_value_raw": p_val,
            }
        )

    df_posthoc = pd.DataFrame(raw_results).sort_values("p_value_raw").reset_index(drop=True)

    # Holm-Bonferroni step-down adjusted p-values (enforcing monotonicity)
    k = len(df_posthoc)
    adjusted_p: list[float] = []
    prev_adj = 0.0
    for idx, p_raw in enumerate(df_posthoc["p_value_raw"]):
        adj_p = min(1.0, max(prev_adj, float(p_raw) * (k - idx)))
        adjusted_p.append(adj_p)
        prev_adj = adj_p

    df_posthoc["p_value_holm"] = adjusted_p
    df_posthoc["significant"] = [p < alpha for p in adjusted_p]
    return df_posthoc


def evaluate_unseen_data(
    model: Any,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Fit ``model`` on the full development split and evaluate on the unseen holdout vs. Dummy."""
    model.fit(X_dev, y_dev)
    preds = model.predict(X_test)

    roc_auc: float | None = None
    if hasattr(model, "predict_proba") and y_test.nunique() >= 2:
        probs = model.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, probs))

    model_metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "f1_score": float(f1_score(y_test, preds, zero_division=0)),
        "precision_high_risk": float(precision_score(y_test, preds, zero_division=0)),
        "recall_high_risk": float(recall_score(y_test, preds, zero_division=0)),
        "roc_auc": roc_auc,
    }

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_dev, y_dev)
    dummy_preds = dummy.predict(X_test)

    baseline_metrics = {
        "accuracy": float(accuracy_score(y_test, dummy_preds)),
        "f1_score": float(f1_score(y_test, dummy_preds, zero_division=0)),
        "precision_high_risk": float(precision_score(y_test, dummy_preds, zero_division=0)),
        "recall_high_risk": float(recall_score(y_test, dummy_preds, zero_division=0)),
    }

    cm = confusion_matrix(y_test, preds, labels=[0, 1])

    return {
        "model_metrics": model_metrics,
        "baseline_metrics": baseline_metrics,
        "confusion_matrix": cm,
        "predictions": preds,
    }


def analyze_concept_drift(
    df_dev: pd.DataFrame,
    df_test: pd.DataFrame,
) -> dict[str, Any]:
    """Quantify temporal volume and class-prevalence shift between dev and unseen holdout."""
    dev_total = len(df_dev)
    test_total = len(df_test)

    dev_high = int(df_dev["RISCO_ALTO"].sum()) if dev_total else 0
    test_high = int(df_test["RISCO_ALTO"].sum()) if test_total else 0

    dev_high_pct = (dev_high / dev_total) * 100.0 if dev_total else 0.0
    test_high_pct = (test_high / test_total) * 100.0 if test_total else 0.0

    dev_crimes_mean = float(df_dev["QTD_CRIMES"].mean()) if dev_total else 0.0
    test_crimes_mean = float(df_test["QTD_CRIMES"].mean()) if test_total else 0.0
    if dev_crimes_mean > 0.0:
        crime_volume_drift_pct = ((test_crimes_mean - dev_crimes_mean) / dev_crimes_mean) * 100.0
    else:
        crime_volume_drift_pct = 0.0

    return {
        "dev_windows": dev_total,
        "test_windows": test_total,
        "dev_high_risk_prevalence_pct": round(dev_high_pct, 2),
        "test_high_risk_prevalence_pct": round(test_high_pct, 2),
        "prevalence_shift_pp": round(test_high_pct - dev_high_pct, 2),
        "dev_crimes_mean_per_window": round(dev_crimes_mean, 2),
        "test_crimes_mean_per_window": round(test_crimes_mean, 2),
        "crime_volume_drift_pct": round(crime_volume_drift_pct, 2),
    }
