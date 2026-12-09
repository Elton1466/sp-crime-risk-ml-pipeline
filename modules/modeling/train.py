"""Supervised model factories, sanity validation, temporal/Monte Carlo CV, and artifact export."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from modules.config import (
    BASE_RANDOM_SEED,
    CV_STRATEGY,
    DECISION_TREE_MAX_DEPTH,
    FINAL_MODEL_NAME,
    GRADIENT_BOOSTING_MAX_DEPTH,
    GRADIENT_BOOSTING_N_ESTIMATORS,
    LOG_EXPERIMENTS_NAME,
    LOGISTIC_REGRESSION_MAX_ITER,
    MODEL_METADATA_NAME,
    MODELS_CHECKPOINTS_DIR,
    MODELS_FINAL_DIR,
    N_EXPERIMENT_ITERATIONS,
    RANDOM_FOREST_MAX_DEPTH,
    RANDOM_FOREST_N_ESTIMATORS,
    TS_N_SPLITS,
)
from modules.util import logging_utils

logger = logging_utils.get_logger(__name__)

CVStrategy = Literal["timeseries", "montecarlo"]
ModelFactory = Callable[[int], Any]


def get_model_constructors() -> dict[str, ModelFactory]:
    """Return constructors for the four supervised classifier families compared in the study."""
    return {
        "Logistic Regression": lambda seed: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=LOGISTIC_REGRESSION_MAX_ITER,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Decision Tree": lambda seed: DecisionTreeClassifier(
            max_depth=DECISION_TREE_MAX_DEPTH,
            random_state=seed,
        ),
        "Random Forest": lambda seed: RandomForestClassifier(
            n_estimators=RANDOM_FOREST_N_ESTIMATORS,
            max_depth=RANDOM_FOREST_MAX_DEPTH,
            random_state=seed,
            n_jobs=-1,
        ),
        "Gradient Boosting": lambda seed: GradientBoostingClassifier(
            n_estimators=GRADIENT_BOOSTING_N_ESTIMATORS,
            max_depth=GRADIENT_BOOSTING_MAX_DEPTH,
            random_state=seed,
        ),
    }


def run_sanity_check(
    models_dict: dict[str, ModelFactory],
    X_sample: pd.DataFrame,
    y_sample: pd.Series,
    seed: int = BASE_RANDOM_SEED,
) -> dict[str, float]:
    """Validate input integrity, prediction shapes, and basic supervised convergence across models."""
    if len(X_sample) == 0 or len(X_sample) != len(y_sample):
        raise ValueError(
            f"Invalid sanity-check shapes: len(X)={len(X_sample)}, len(y)={len(y_sample)}"
        )
    if X_sample.isna().any().any():
        raise ValueError("X_sample contains NaN values.")
    if y_sample.isna().any():
        raise ValueError("y_sample contains NaN values.")
    if y_sample.nunique() < 2:
        raise ValueError("y_sample must contain at least two target classes for sanity checks.")

    accuracies: dict[str, float] = {}

    for name, factory in models_dict.items():
        model = factory(seed)
        model.fit(X_sample, y_sample)
        preds = model.predict(X_sample)

        if len(preds) != len(y_sample):
            raise ValueError(
                f"Model {name!r} returned {len(preds)} predictions for {len(y_sample)} samples."
            )
        if np.isnan(preds).any():
            raise ValueError(f"Model {name!r} produced NaN predictions.")

        accuracies[name] = float(accuracy_score(y_sample, preds))

    # Overfit memorization check with an unconstrained tree
    dt_overfit = DecisionTreeClassifier(max_depth=None, random_state=seed)
    dt_overfit.fit(X_sample, y_sample)
    overfit_acc = float(accuracy_score(y_sample, dt_overfit.predict(X_sample)))
    if overfit_acc < 0.95:
        raise ValueError(
            f"Unconstrained Decision Tree failed memorization sanity check (acc={overfit_acc:.2f})."
        )

    return accuracies


def run_experiments(
    models_dict: dict[str, ModelFactory],
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    *,
    n_iterations: int = N_EXPERIMENT_ITERATIONS,
    base_seed: int = BASE_RANDOM_SEED,
    val_size: float = 0.20,
    cv_strategy: CVStrategy = CV_STRATEGY,  # type: ignore[assignment]
    n_splits: int | None = None,
    gap: int = 4,
    save_checkpoints: bool = False,
    checkpoints_dir: Path | None = MODELS_CHECKPOINTS_DIR,
    log_name: str | None = LOG_EXPERIMENTS_NAME,
) -> pd.DataFrame:
    """Run paired model evaluation under either blocked temporal CV or stratified Monte Carlo.

    - ``timeseries`` (default, leakage-free): Expanding-window ``TimeSeriesSplit`` with a
      configurable ``gap`` (default 4 windows = 1 day) so lag features do not leak across
      train/validation boundaries.
    - ``montecarlo`` (legacy academic protocol): Random stratified 80/20 splits across
      ``n_iterations`` seeds, preserved to reproduce the methodology in ``docs/article.pdf``.
    """
    if cv_strategy not in {"timeseries", "montecarlo"}:
        raise ValueError(f"cv_strategy must be 'timeseries' or 'montecarlo', got {cv_strategy!r}")

    if save_checkpoints or (checkpoints_dir is not None and log_name is not None):
        if checkpoints_dir is not None:
            checkpoints_dir.mkdir(parents=True, exist_ok=True)

    splits: list[tuple[int, int, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]] = []

    if cv_strategy == "timeseries":
        effective_splits = n_splits if n_splits is not None else max(TS_N_SPLITS, min(n_iterations, 10))
        max_feasible = max(2, (len(X_dev) - gap) // 20)
        effective_splits = max(2, min(effective_splits, max_feasible))
        effective_gap = gap if len(X_dev) > (effective_splits + 1) * (gap + 4) else 0

        splitter = TimeSeriesSplit(n_splits=effective_splits, gap=effective_gap)
        for split_idx, (train_idx, val_idx) in enumerate(splitter.split(X_dev)):
            seed = base_seed + split_idx
            splits.append(
                (
                    split_idx,
                    seed,
                    X_dev.iloc[train_idx],
                    X_dev.iloc[val_idx],
                    y_dev.iloc[train_idx],
                    y_dev.iloc[val_idx],
                )
            )
    else:
        logger.warning(
            "Running legacy 'montecarlo' random split on time-series lag features; "
            "prefer cv_strategy='timeseries' to prevent temporal autocorrelation leakage."
        )
        for i in range(n_iterations):
            seed = base_seed + i
            X_train, X_val, y_train, y_val = train_test_split(
                X_dev,
                y_dev,
                test_size=val_size,
                random_state=seed,
                stratify=y_dev,
            )
            splits.append((i, seed, X_train, X_val, y_train, y_val))

    records: list[dict[str, Any]] = []
    for split_id, seed, X_train, X_val, y_train, y_val in splits:
        if y_train.nunique() < 2:
            logger.warning("Skipping split %d because y_train has only one class.", split_id)
            continue

        for model_name, factory in models_dict.items():
            model = factory(seed)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)

            records.append(
                {
                    "model": model_name,
                    "split_id": split_id,
                    "seed": seed,
                    "cv_strategy": cv_strategy,
                    "f1_score": float(f1_score(y_val, preds, zero_division=0)),
                    "accuracy": float(accuracy_score(y_val, preds)),
                    "precision": float(precision_score(y_val, preds, zero_division=0)),
                    "recall": float(recall_score(y_val, preds, zero_division=0)),
                }
            )

            if save_checkpoints and checkpoints_dir is not None:
                clean_name = model_name.lower().replace(" ", "_")
                joblib.dump(model, checkpoints_dir / f"{clean_name}_seed_{seed}.pkl")

    df_results = pd.DataFrame(records)
    if checkpoints_dir is not None and log_name is not None:
        df_results.to_csv(checkpoints_dir / log_name, index=False)

    return df_results


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a serialized artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_final_model(
    model_factory: ModelFactory,
    X_full: pd.DataFrame,
    y_full: pd.Series,
    *,
    seed: int = BASE_RANDOM_SEED,
    export_path: Path = MODELS_FINAL_DIR / FINAL_MODEL_NAME,
    metadata_path: Path | None = None,
    model_name: str = "Unknown",
    risk_threshold: float | None = None,
    cv_strategy: str = CV_STRATEGY,
    holdout_metrics: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Train the final deployment model on 100% of available data and export model + JSON manifest."""
    export_path.parent.mkdir(parents=True, exist_ok=True)
    final_model = model_factory(seed)
    final_model.fit(X_full, y_full)
    joblib.dump(final_model, export_path)

    model_sha256 = compute_file_sha256(export_path)
    metadata: dict[str, Any] = {
        "model_name": model_name,
        "artifact_filename": export_path.name,
        "model_sha256": model_sha256,
        "feature_columns": list(X_full.columns),
        "risk_threshold": risk_threshold,
        "cv_strategy": cv_strategy,
        "seed": seed,
        "n_training_samples": int(len(X_full)),
        "positive_rate": round(float(y_full.mean()), 4),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "holdout_metrics": holdout_metrics or {},
    }

    target_metadata = (
        metadata_path
        if metadata_path is not None
        else export_path.parent / MODEL_METADATA_NAME
    )
    target_metadata.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return final_model, metadata
