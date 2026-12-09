"""Unit tests for model factories, sanity checks, temporal/Monte Carlo CV, stats, and drift."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modules.modeling.evaluation import (
    analyze_concept_drift,
    compute_confidence_intervals,
    evaluate_unseen_data,
    run_friedman_test,
    run_posthoc_wilcoxon,
)
from modules.modeling.train import (
    get_model_constructors,
    run_experiments,
    run_sanity_check,
)


@pytest.fixture
def synthetic_ml_dataset() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    n = 160
    X = pd.DataFrame(
        {
            "ANO": [2023] * n,
            "MES": rng.integers(1, 13, size=n),
            "DIA_SEMANA": rng.integers(0, 7, size=n),
            "FLAG_FIM_DE_SEMANA": rng.integers(0, 2, size=n),
            "TRIMESTRE": rng.integers(1, 5, size=n),
            "PERIODO_LETIVO_IFSP": rng.integers(0, 2, size=n),
            "CRIMES_LAG_1": rng.integers(0, 10, size=n),
            "CRIMES_LAG_4": rng.integers(0, 10, size=n),
            "CRIMES_MEDIA_MOVEL_7D": rng.uniform(1.0, 8.0, size=n).round(2),
            "PERIODO_MADRUGADA": [1, 0, 0, 0] * (n // 4),
            "PERIODO_MANHÃ": [0, 1, 0, 0] * (n // 4),
            "PERIODO_TARDE": [0, 0, 1, 0] * (n // 4),
            "PERIODO_NOITE": [0, 0, 0, 1] * (n // 4),
        }
    )
    y = pd.Series(((X["CRIMES_LAG_1"] + X["CRIMES_MEDIA_MOVEL_7D"]) > 8.5).astype(int))
    return X, y


def test_model_constructors_count() -> None:
    models = get_model_constructors()
    assert set(models.keys()) == {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    }


def test_sanity_check_validates_all_models_and_rejects_bad_input(
    synthetic_ml_dataset: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = synthetic_ml_dataset
    models = get_model_constructors()
    accs = run_sanity_check(models, X.iloc[:40], y.iloc[:40])
    assert len(accs) == 4
    assert all(0.0 <= v <= 1.0 for v in accs.values())

    X_nan = X.iloc[:40].copy()
    X_nan.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        run_sanity_check(models, X_nan, y.iloc[:40])

    with pytest.raises(ValueError, match="at least two target classes"):
        run_sanity_check(models, X.iloc[:10], pd.Series([0] * 10))


def test_run_experiments_timeseries_and_montecarlo(
    synthetic_ml_dataset: tuple[pd.DataFrame, pd.Series],
    tmp_path: Path,
) -> None:
    X, y = synthetic_ml_dataset
    models = get_model_constructors()

    df_ts = run_experiments(
        models,
        X,
        y,
        cv_strategy="timeseries",
        n_splits=4,
        gap=4,
        save_checkpoints=False,
        checkpoints_dir=tmp_path,
    )
    assert set(df_ts["cv_strategy"]) == {"timeseries"}
    assert len(df_ts) == 4 * 4
    assert (tmp_path / "log_experimentos.csv").exists()
    assert list(tmp_path.glob("*.pkl")) == []

    df_mc = run_experiments(
        models,
        X,
        y,
        cv_strategy="montecarlo",
        n_iterations=3,
        save_checkpoints=True,
        checkpoints_dir=tmp_path / "mc",
    )
    assert set(df_mc["cv_strategy"]) == {"montecarlo"}
    assert len(df_mc) == 3 * 4
    assert len(list((tmp_path / "mc").glob("*_seed_*.pkl"))) == 12


def test_confidence_intervals_and_single_sample_edge_case() -> None:
    rng = np.random.default_rng(42)
    df_mock = pd.DataFrame(
        {
            "model": ["Model_A"] * 10 + ["Model_B"] * 10,
            "split_id": list(range(10)) * 2,
            "f1_score": list(rng.normal(0.75, 0.02, 10)) + list(rng.normal(0.65, 0.02, 10)),
        }
    )
    df_ci = compute_confidence_intervals(df_mock)
    assert len(df_ci) == 2
    assert df_ci.iloc[0]["model"] == "Model_A"
    for _, row in df_ci.iterrows():
        assert row["ci_low"] < row["mean"] < row["ci_high"]

    # Edge case: n == 1 must not return NaN
    df_one = pd.DataFrame({"model": ["Model_A"], "split_id": [0], "f1_score": [0.80]})
    df_ci_one = compute_confidence_intervals(df_one)
    assert df_ci_one.iloc[0]["std"] == 0.0
    assert df_ci_one.iloc[0]["ci_low"] == 0.80
    assert df_ci_one.iloc[0]["ci_high"] == 0.80


def test_friedman_and_wilcoxon_including_identical_scores() -> None:
    rng = np.random.default_rng(42)
    records = []
    for s in range(15):
        records.append({"model": "M1", "split_id": s, "f1_score": 0.80 + float(rng.normal(0, 0.01))})
        records.append({"model": "M2", "split_id": s, "f1_score": 0.78 + float(rng.normal(0, 0.01))})
        records.append({"model": "M3", "split_id": s, "f1_score": 0.70 + float(rng.normal(0, 0.01))})
        records.append({"model": "M4", "split_id": s, "f1_score": 0.60 + float(rng.normal(0, 0.01))})
    df_exp = pd.DataFrame(records)

    stat, p_val, is_sig = run_friedman_test(df_exp)
    assert isinstance(stat, float)
    assert isinstance(p_val, float)
    assert is_sig is True

    df_posthoc = run_posthoc_wilcoxon(df_exp)
    assert len(df_posthoc) == 6
    assert {"p_value_holm", "significant"}.issubset(df_posthoc.columns)

    # Edge case: identical scores across models must not raise ValueError
    identical_records = [
        {"model": m, "split_id": s, "f1_score": 0.75}
        for s in range(5)
        for m in ("M1", "M2", "M3")
    ]
    df_ident = pd.DataFrame(identical_records)
    stat_eq, p_eq, sig_eq = run_friedman_test(df_ident)
    assert stat_eq == 0.0
    assert p_eq == 1.0
    assert sig_eq is False

    df_post_eq = run_posthoc_wilcoxon(df_ident)
    assert (df_post_eq["p_value_holm"] == 1.0).all()
    assert not df_post_eq["significant"].any()


def test_evaluate_unseen_data_and_concept_drift_guards(
    synthetic_ml_dataset: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = synthetic_ml_dataset
    model = get_model_constructors()["Decision Tree"](42)
    res = evaluate_unseen_data(model, X.iloc[:120], y.iloc[:120], X.iloc[120:], y.iloc[120:])
    assert "roc_auc" in res["model_metrics"]
    assert res["confusion_matrix"].shape == (2, 2)

    # Edge case: single-class y_test returns roc_auc=None instead of crashing
    y_single = pd.Series([0] * 40)
    res_single = evaluate_unseen_data(model, X.iloc[:120], y.iloc[:120], X.iloc[120:], y_single)
    assert res_single["model_metrics"]["roc_auc"] is None

    # Concept drift normal & zero-mean guard
    df_dev = pd.DataFrame({"QTD_CRIMES": [4, 6, 5, 5], "RISCO_ALTO": [0, 1, 1, 1]})
    df_test = pd.DataFrame({"QTD_CRIMES": [2, 3, 2, 3], "RISCO_ALTO": [0, 0, 0, 0]})
    drift = analyze_concept_drift(df_dev, df_test)
    assert drift["crime_volume_drift_pct"] == -50.0
    assert drift["prevalence_shift_pp"] == -75.0

    df_empty = pd.DataFrame({"QTD_CRIMES": pd.Series(dtype=int), "RISCO_ALTO": pd.Series(dtype=int)})
    drift_empty = analyze_concept_drift(df_empty, df_empty)
    assert drift_empty["crime_volume_drift_pct"] == 0.0
