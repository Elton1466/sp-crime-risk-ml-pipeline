"""Statistical evaluation and confusion-matrix plotting utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _maybe_save(fig: plt.Figure, save_path: Path | str | None) -> None:
    if save_path is not None:
        dest = Path(save_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=150, bbox_inches="tight")


def plot_f1_distributions(
    df_results: pd.DataFrame,
    metric: str = "f1_score",
    title: str | None = None,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot cross-validation metric distributions across evaluated classifier families."""
    fig, ax = plt.subplots(figsize=(10, 6))
    order = (
        df_results.groupby("model")[metric]
        .mean()
        .sort_values(ascending=False)
        .index
    )

    sns.boxplot(
        data=df_results,
        x="model",
        y=metric,
        order=order,
        palette="viridis",
        hue="model",
        legend=False,
        width=0.5,
        ax=ax,
    )
    sns.stripplot(
        data=df_results,
        x="model",
        y=metric,
        order=order,
        color=".25",
        size=4,
        alpha=0.6,
        ax=ax,
    )

    ax.set_title(
        title or f"{metric.replace('_', ' ').title()} Distribution Across Validation Splits",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Classifier Family", fontsize=11)
    ax.set_ylabel(metric.replace("_", " ").title(), fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_confidence_intervals(
    df_ci: pd.DataFrame,
    metric_label: str = "F1-Score",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot 95% Student-t confidence interval error bars per classifier."""
    fig, ax = plt.subplots(figsize=(9, 5))

    y_pos = np.arange(len(df_ci))
    means = df_ci["mean"].to_numpy(dtype=float)
    lows = means - df_ci["ci_low"].to_numpy(dtype=float)
    highs = df_ci["ci_high"].to_numpy(dtype=float) - means

    ax.errorbar(
        means,
        y_pos,
        xerr=[lows, highs],
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=2.5,
        capsize=6,
        markersize=8,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_ci["model"], fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel(f"{metric_label} (Mean & 95% Confidence Interval)", fontsize=11)
    ax.set_title(
        f"Classifier Comparison — 95% Confidence Intervals ({metric_label})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.6)

    for idx, row in df_ci.iterrows():
        ax.text(
            float(row["ci_high"]) + 0.002,
            int(idx),
            f"{row['mean']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]",
            va="center",
            fontsize=9.5,
            color="#333333",
        )

    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot an annotated 2x2 confusion matrix for the unseen chronological holdout."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    total = int(cm.sum())
    labels = ["Low Risk (0)", "High Risk (1)"]
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = (cm[i, j] / total * 100.0) if total > 0 else 0.0
            annot[i, j] = f"{cm[i, j]}\n({pct:.1f}%)"

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"Holdout Confusion Matrix — {model_name}",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("Observed Class", fontsize=11)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig
