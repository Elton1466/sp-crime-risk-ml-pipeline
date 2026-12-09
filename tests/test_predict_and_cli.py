"""Integration tests for model manifest, SHA-256 verification, prediction, plots, logging, and CLI."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from modules.cli import main as cli_main
from modules.data.synthetic import generate_synthetic_crime_dataset
from modules.features import FEATURE_COLUMNS, build_inference_row
from modules.modeling.predict import format_risk_prediction, load_model, load_model_bundle
from modules.modeling.train import get_model_constructors, train_final_model
from modules.plots import plot_confidence_intervals, plot_confusion_matrix, plot_f1_distributions
from modules.util.logging_utils import setup_logger


def test_setup_logger_returns_configured_logger(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "pipeline.log"
    logger = setup_logger(level=logging.DEBUG, log_file=log_file, logger_name="modules.test_logger")
    assert isinstance(logger, logging.Logger)
    logger.info("test message")
    assert log_file.exists()
    assert "test message" in log_file.read_text(encoding="utf-8")


def test_train_final_model_manifest_checksum_and_tamper_detection(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {col: rng.integers(0, 5, size=40) for col in FEATURE_COLUMNS}
    )
    y = pd.Series([0, 1] * 20)

    model_path = tmp_path / "final_model.joblib"
    factory = get_model_constructors()["Decision Tree"]
    _, metadata = train_final_model(
        factory,
        X,
        y,
        export_path=model_path,
        model_name="Decision Tree",
        risk_threshold=3.0,
        cv_strategy="timeseries",
    )

    assert model_path.exists()
    meta_path = tmp_path / "model_metadata.json"
    assert meta_path.exists()
    assert metadata["feature_columns"] == list(FEATURE_COLUMNS)
    assert metadata["risk_threshold"] == 3.0

    loaded_model, loaded_meta = load_model_bundle(model_path)
    assert loaded_meta["model_name"] == "Decision Tree"

    row = build_inference_row("2026-04-15", "NOITE", 4, 3, 3.2)
    payload = format_risk_prediction(
        loaded_model,
        row,
        feature_columns=loaded_meta["feature_columns"],
    )
    assert payload["risk_label"] in {"HIGH RISK", "LOW RISK"}
    assert 0.0 <= payload["high_risk_probability"] <= 1.0

    # Missing required feature must raise ValueError
    with pytest.raises(ValueError, match="missing required feature"):
        format_risk_prediction(loaded_model, row.drop(columns=["CRIMES_LAG_1"]), feature_columns=loaded_meta["feature_columns"])

    # Tampering with serialized model bytes must trigger SHA-256 mismatch
    model_path.write_bytes(model_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_model_bundle(model_path, verify_checksum=True)

    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nonexistent.joblib")


def test_plots_smoke_export(tmp_path: Path) -> None:
    df_res = pd.DataFrame(
        {
            "model": ["Decision Tree", "Decision Tree", "Random Forest", "Random Forest"],
            "f1_score": [0.72, 0.75, 0.70, 0.74],
        }
    )
    df_ci = pd.DataFrame(
        {
            "model": ["Decision Tree", "Random Forest"],
            "mean": [0.735, 0.720],
            "ci_low": [0.710, 0.695],
            "ci_high": [0.760, 0.745],
        }
    )
    cm = np.array([[20, 5], [4, 21]])

    p1 = tmp_path / "f1.png"
    p2 = tmp_path / "ci.png"
    p3 = tmp_path / "cm.png"

    for fig in (
        plot_f1_distributions(df_res, save_path=p1),
        plot_confidence_intervals(df_ci, save_path=p2),
        plot_confusion_matrix(cm, model_name="Decision Tree", save_path=p3),
    ):
        plt.close(fig)

    assert p1.exists() and p1.stat().st_size > 0
    assert p2.exists() and p2.stat().st_size > 0
    assert p3.exists() and p3.stat().st_size > 0


def test_cli_end_to_end_synthetic_train_and_predict(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_out = tmp_path / "final" / "model.joblib"
    ckpt_dir = tmp_path / "checkpoints"
    plots_dir = tmp_path / "plots"

    rc_train = cli_main(
        [
            "train",
            "--synthetic",
            "--synthetic-days",
            "120",
            "--cv-strategy",
            "timeseries",
            "--iterations",
            "4",
            "--checkpoints-dir",
            str(ckpt_dir),
            "--model-output",
            str(model_out),
            "--plots-dir",
            str(plots_dir),
        ]
    )
    assert rc_train == 0
    assert model_out.exists()
    assert (model_out.parent / "model_metadata.json").exists()
    assert (plots_dir / "confusion_matrix.png").exists()

    capsys.readouterr()
    rc_predict = cli_main(
        [
            "predict",
            "--model",
            str(model_out),
            "--date",
            "2026-05-12",
            "--period",
            "TARDE",
            "--lag-1",
            "5",
            "--lag-4",
            "4",
            "--rolling-7d",
            "3.5",
            "--json",
        ]
    )
    assert rc_predict == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["risk_label"] in {"HIGH RISK", "LOW RISK"}
    assert payload["period"] == "TARDE"
    assert payload["risk_threshold"] is not None


def test_cli_preprocess_end_to_end(tmp_path: Path) -> None:
    interim_csv = tmp_path / "interim.csv"
    processed_csv = tmp_path / "processed.csv"

    df_raw = generate_synthetic_crime_dataset(n_days=35, seed=99)
    df_raw.to_csv(interim_csv, sep=";", index=False)

    rc = cli_main(["preprocess", "--input", str(interim_csv), "--output", str(processed_csv)])
    assert rc == 0
    assert processed_csv.exists()
    df_out = pd.read_csv(processed_csv, sep=";")
    assert len(df_out) == 35 * 4
