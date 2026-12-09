"""Model artifact loading (with SHA-256 & schema verification) and operational risk inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from modules.config import FINAL_MODEL_NAME, MODEL_METADATA_NAME, MODELS_FINAL_DIR
from modules.modeling.train import compute_file_sha256
from modules.util import logging_utils

logger = logging_utils.get_logger(__name__)


def load_model(model_path: Path | str | None = None) -> Any:
    """Load a serialized scikit-learn estimator from a trusted local ``.joblib`` file.

    Security note: ``joblib.load`` relies on Python's pickle protocol and should only be
    invoked on trusted artifacts produced by this pipeline.
    """
    path = Path(model_path) if model_path is not None else MODELS_FINAL_DIR / FINAL_MODEL_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `sp-crime-risk train` first."
        )
    return joblib.load(path)


def load_model_bundle(
    model_path: Path | str | None = None,
    metadata_path: Path | str | None = None,
    *,
    verify_checksum: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Load a model artifact together with its JSON manifest, validating SHA-256 integrity."""
    target_model = Path(model_path) if model_path is not None else MODELS_FINAL_DIR / FINAL_MODEL_NAME
    target_meta = (
        Path(metadata_path)
        if metadata_path is not None
        else target_model.parent / MODEL_METADATA_NAME
    )

    if not target_model.exists():
        raise FileNotFoundError(
            f"Trained model not found at {target_model}. Run `sp-crime-risk train` first."
        )

    metadata: dict[str, Any] = {}
    if target_meta.exists():
        metadata = json.loads(target_meta.read_text(encoding="utf-8"))
        expected_sha = metadata.get("model_sha256")
        if verify_checksum and expected_sha:
            actual_sha = compute_file_sha256(target_model)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Model checksum mismatch for {target_model}: "
                    f"expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
                )
        trained_sk = metadata.get("sklearn_version")
        if trained_sk and trained_sk != sklearn.__version__:
            logger.warning(
                "Model was trained with scikit-learn %s, current runtime has %s.",
                trained_sk,
                sklearn.__version__,
            )

    model = joblib.load(target_model)
    return model, metadata


def align_features(X_input: pd.DataFrame, feature_columns: list[str] | None) -> pd.DataFrame:
    """Validate and order input columns to match the training feature contract."""
    if not feature_columns:
        return X_input
    missing = [col for col in feature_columns if col not in X_input.columns]
    if missing:
        raise ValueError(f"Inference input is missing required feature column(s): {missing}")
    return X_input[feature_columns]


def predict_risk(
    model: Any,
    X_input: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Predict binary crime-risk classes (0=Low, 1=High) and optional high-risk probabilities."""
    aligned = align_features(X_input, feature_columns)
    preds = np.asarray(model.predict(aligned))
    probs: np.ndarray | None = None
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(aligned)[:, 1], dtype=float)
    return preds, probs


def format_risk_prediction(
    model: Any,
    X_single: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Return a structured prediction payload for a single 6-hour time window."""
    if len(X_single) != 1:
        raise ValueError(f"format_risk_prediction expects exactly 1 row, got {len(X_single)}")

    preds, probs = predict_risk(model, X_single, feature_columns=feature_columns)
    pred_class = int(preds[0])
    prob_high = float(probs[0]) if probs is not None else None

    label = "HIGH RISK" if pred_class == 1 else "LOW RISK"
    return {
        "risk_class": pred_class,
        "risk_label": label,
        "high_risk_probability": round(prob_high, 4) if prob_high is not None else None,
        "high_risk_probability_pct": round(prob_high * 100.0, 2) if prob_high is not None else None,
    }
