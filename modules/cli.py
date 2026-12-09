"""Unified command-line interface for the SP Crime Risk ML Pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any, cast

import pandas as pd

from modules.config import (
    ANALYSIS_RADIUS_KM,
    BASE_RANDOM_SEED,
    CONSOLIDATED_DATASET_NAME,
    CV_STRATEGY,
    DATA_INTERIM_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DEV_TEST_SPLIT_RATIO,
    FINAL_MODEL_NAME,
    IFSP_SPO_COORDINATES,
    INITIAL_YEAR,
    MODELS_CHECKPOINTS_DIR,
    MODELS_FINAL_DIR,
    N_EXPERIMENT_ITERATIONS,
    PROCESSED_DATASET_NAME,
)
from modules.data.make_dataset import download_dataset, unify_dataset
from modules.data.synthetic import generate_synthetic_crime_dataset
from modules.features import (
    FEATURE_COLUMNS,
    apply_risk_threshold_without_leakage,
    build_inference_row,
    preprocess_unified_dataset,
    split_dev_test_chronological,
)
from modules.modeling.evaluation import (
    analyze_concept_drift,
    compute_confidence_intervals,
    evaluate_unseen_data,
    run_friedman_test,
    run_posthoc_wilcoxon,
)
from modules.modeling.predict import format_risk_prediction, load_model_bundle
from modules.modeling.train import (
    CVStrategy,
    get_model_constructors,
    run_experiments,
    run_sanity_check,
    train_final_model,
)
from modules.util.logging_utils import setup_logger


def run_preprocess(
    input_path: Path = DATA_INTERIM_DIR / CONSOLIDATED_DATASET_NAME,
    output_path: Path = DATA_PROCESSED_DIR / PROCESSED_DATASET_NAME,
    *,
    radius_km: float = ANALYSIS_RADIUS_KM,
    initial_year: int = INITIAL_YEAR,
) -> dict[str, int | float]:
    """Load the unified interim CSV, preprocess it, and atomically write processed features."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Unified interim dataset not found at {input_path}. "
            "Run `sp-crime-risk download` and `sp-crime-risk unify` first, "
            "or run `sp-crime-risk train --synthetic` for an offline demo."
        )

    desired_cols = [
        "NUM_BO",
        "BAIRRO",
        "LATITUDE",
        "LONGITUDE",
        "DATA_COMUNICACAO_BO",
        "DATA_OCORRENCIA_BO",
        "HORA_OCORRENCIA_BO",
        "DESCR_PERIODO",
        "RUBRICA",
        "ano_referencia",
    ]
    header_cols = pd.read_csv(input_path, sep=";", nrows=0).columns.tolist()
    usecols = [c for c in desired_cols if c in header_cols]

    df_raw = pd.read_csv(input_path, sep=";", usecols=usecols, low_memory=False)
    df_processed, stats = preprocess_unified_dataset(
        df_raw,
        initial_year=initial_year,
        center_coords=IFSP_SPO_COORDINATES,
        radius_km=radius_km,
    )
    unify_dataset.save_csv(df_processed, output_path, sep=";")
    return stats


DEFAULT_CV_STRATEGY: CVStrategy = cast(CVStrategy, CV_STRATEGY)


def run_training_pipeline(
    *,
    processed_path: Path = DATA_PROCESSED_DIR / PROCESSED_DATASET_NAME,
    synthetic: bool = False,
    synthetic_days: int = 240,
    cv_strategy: CVStrategy = DEFAULT_CV_STRATEGY,
    n_iterations: int = N_EXPERIMENT_ITERATIONS,
    base_seed: int = BASE_RANDOM_SEED,
    split_ratio: float = DEV_TEST_SPLIT_RATIO,
    save_checkpoints: bool = False,
    checkpoints_dir: Path = MODELS_CHECKPOINTS_DIR,
    model_output_path: Path = MODELS_FINAL_DIR / FINAL_MODEL_NAME,
    plots_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the full experimental, statistical, holdout, drift, and final-model pipeline."""
    if synthetic:
        print(f"Generating deterministic synthetic dataset ({synthetic_days} days, seed={base_seed})...")
        df_raw_syn = generate_synthetic_crime_dataset(n_days=synthetic_days, seed=base_seed)
        df, prep_stats = preprocess_unified_dataset(df_raw_syn)
        print(
            f"Synthetic preprocessing complete: {prep_stats['within_radius_records']} in-radius events "
            f"({prep_stats['uncertain_period_pct']:.1f}% uncertain period) -> "
            f"{prep_stats['processed_windows']} 6-hour windows."
        )
    else:
        if not processed_path.exists():
            raise FileNotFoundError(
                f"Processed dataset not found at {processed_path}. "
                "Run `sp-crime-risk preprocess` first or pass `--synthetic` for offline execution."
            )
        df = pd.read_csv(processed_path, sep=";")

    df_dev_raw, df_test_raw = split_dev_test_chronological(df, split_ratio=split_ratio)
    df_dev, df_test, threshold = apply_risk_threshold_without_leakage(df_dev_raw, df_test_raw)

    feature_cols = list(FEATURE_COLUMNS)
    X_dev = df_dev[feature_cols]
    y_dev = df_dev["RISCO_ALTO"]
    X_test = df_test[feature_cols]
    y_test = df_test["RISCO_ALTO"]

    print("=" * 72)
    print(f"SP CRIME RISK ML PIPELINE | CV Strategy: {cv_strategy.upper()}")
    print("=" * 72)
    print(
        f"Dev windows:  {len(df_dev)} ({df_dev['DATA'].min()} -> {df_dev['DATA'].max()}) | "
        f"High-risk rate: {y_dev.mean() * 100:.2f}%"
    )
    print(
        f"Test windows: {len(df_test)} ({df_test['DATA'].min()} -> {df_test['DATA'].max()}) | "
        f"High-risk rate: {y_test.mean() * 100:.2f}%"
    )
    print(f"Leakage-free median threshold (fit on Dev only): > {threshold:.1f} crimes/window")

    models = get_model_constructors()

    # Step 1: Sanity check on a small subset containing both classes
    sanity_slice = min(60, len(X_dev))
    X_sanity = X_dev.iloc[:sanity_slice].copy()
    y_sanity = y_dev.iloc[:sanity_slice].copy()
    if y_sanity.nunique() < 2:
        X_sanity = X_dev.copy()
        y_sanity = y_dev.copy()
    sanity_accs = run_sanity_check(models, X_sanity, y_sanity, seed=base_seed)
    print("\n[1/5] Sanity Checks Passed:")
    for name, acc in sanity_accs.items():
        print(f"  - {name:<20}: subset accuracy = {acc * 100:.1f}%")

    # Step 2: Cross-validation experiments
    print(f"\n[2/5] Running {cv_strategy} validation...")
    df_results = run_experiments(
        models,
        X_dev,
        y_dev,
        n_iterations=n_iterations,
        base_seed=base_seed,
        cv_strategy=cv_strategy,
        save_checkpoints=save_checkpoints,
        checkpoints_dir=checkpoints_dir,
    )

    # Step 3: Formal statistical analysis
    print("\n[3/5] Formal Statistical Comparison (95% CI, Friedman, Wilcoxon-Holm):")
    df_ci = compute_confidence_intervals(df_results, metric="f1_score", confidence=0.95)
    print(df_ci[["model", "n", "mean", "std", "ci_low", "ci_high", "median"]].to_string(index=False))

    stat_f, p_f, is_sig_f = run_friedman_test(df_results, metric="f1_score")
    print(f"\nFriedman omnibus test: statistic={stat_f:.4f}, p-value={p_f:.4e}, significant={is_sig_f}")

    df_posthoc = run_posthoc_wilcoxon(df_results, metric="f1_score", alpha=0.05)
    print(
        df_posthoc[["comparison", "mean_diff", "wins_a", "wins_b", "p_value_holm", "significant"]]
        .to_string(index=False)
    )

    best_model_name = str(df_ci.iloc[0]["model"])

    # Step 4: Unseen chronological holdout & concept drift audit
    print(f"\n[4/5] Unseen Chronological Holdout Evaluation ({best_model_name}):")
    chosen_factory = models[best_model_name]
    eval_res = evaluate_unseen_data(chosen_factory(base_seed), X_dev, y_dev, X_test, y_test)
    model_m = eval_res["model_metrics"]
    base_m = eval_res["baseline_metrics"]
    print(
        f"  Model    -> Accuracy: {model_m['accuracy'] * 100:.2f}% | "
        f"F1: {model_m['f1_score']:.4f} | ROC-AUC: {model_m['roc_auc']}"
    )
    print(
        f"  Baseline -> Accuracy: {base_m['accuracy'] * 100:.2f}% | "
        f"F1: {base_m['f1_score']:.4f}"
    )

    drift = analyze_concept_drift(df_dev, df_test)
    print(
        f"  Concept Drift -> Dev mean={drift['dev_crimes_mean_per_window']:.2f} vs "
        f"Test mean={drift['test_crimes_mean_per_window']:.2f} "
        f"({drift['crime_volume_drift_pct']:+.1f}% volume shift)"
    )

    # Optional plots export
    if plots_dir is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from modules.plots import (
            plot_confidence_intervals,
            plot_confusion_matrix,
            plot_f1_distributions,
        )

        plots_dir.mkdir(parents=True, exist_ok=True)
        for fig in (
            plot_f1_distributions(df_results, save_path=plots_dir / "f1_distributions.png"),
            plot_confidence_intervals(df_ci, save_path=plots_dir / "confidence_intervals.png"),
            plot_confusion_matrix(
                eval_res["confusion_matrix"],
                model_name=best_model_name,
                save_path=plots_dir / "confusion_matrix.png",
            ),
        ):
            plt.close(fig)

    # Step 5: Final model training on 100% of available data + JSON manifest
    print("\n[5/5] Exporting Final Model & Metadata Manifest:")
    X_full = pd.concat([X_dev, X_test], ignore_index=True)
    y_full = pd.concat([y_dev, y_test], ignore_index=True)

    _, metadata = train_final_model(
        chosen_factory,
        X_full,
        y_full,
        seed=base_seed,
        export_path=model_output_path,
        model_name=best_model_name,
        risk_threshold=threshold,
        cv_strategy=cv_strategy,
        holdout_metrics=model_m,
    )
    print(f"  Model artifact : {model_output_path}")
    print(f"  SHA-256        : {metadata['model_sha256'][:16]}...")
    print("=" * 72)

    return {
        "best_model": best_model_name,
        "risk_threshold": threshold,
        "confidence_intervals": df_ci,
        "friedman": {"statistic": stat_f, "p_value": p_f, "significant": is_sig_f},
        "posthoc": df_posthoc,
        "holdout": eval_res,
        "drift": drift,
        "metadata": metadata,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sp-crime-risk",
        description="Geospatial urban crime-risk ML pipeline for IFSP Sao Paulo (SSP-SP data).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # download
    dl = sub.add_parser("download", help="Download official SSP-SP annual spreadsheets.")
    dl.add_argument("--dest-dir", type=Path, default=DATA_RAW_DIR)
    dl.add_argument("--initial-year", type=int, default=INITIAL_YEAR)
    dl.add_argument("--final-year", type=int, default=None)
    dl.add_argument("--timeout", type=float, default=30.0)
    dl.add_argument("--ca-bundle", type=str, default=None)
    dl.add_argument("--max-workers", type=int, default=1)

    # unify
    un = sub.add_parser("unify", help="Unify raw SSP-SP Excel spreadsheets into one interim CSV.")
    un.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR)
    un.add_argument("--output", type=Path, default=DATA_INTERIM_DIR / CONSOLIDATED_DATASET_NAME)

    # preprocess
    pr = sub.add_parser("preprocess", help="Filter by Haversine radius and engineer causal features.")
    pr.add_argument("--input", type=Path, default=DATA_INTERIM_DIR / CONSOLIDATED_DATASET_NAME)
    pr.add_argument("--output", type=Path, default=DATA_PROCESSED_DIR / PROCESSED_DATASET_NAME)
    pr.add_argument("--radius-km", type=float, default=ANALYSIS_RADIUS_KM)
    pr.add_argument("--initial-year", type=int, default=INITIAL_YEAR)

    # train
    tr = sub.add_parser("train", help="Run CV experiments, statistical tests, drift audit, and export final model.")
    tr.add_argument("--input", type=Path, default=DATA_PROCESSED_DIR / PROCESSED_DATASET_NAME)
    tr.add_argument("--synthetic", action="store_true", help="Run offline on a deterministic synthetic dataset.")
    tr.add_argument("--synthetic-days", type=int, default=240)
    tr.add_argument("--cv-strategy", choices=["timeseries", "montecarlo"], default=CV_STRATEGY)
    tr.add_argument("--iterations", type=int, default=N_EXPERIMENT_ITERATIONS)
    tr.add_argument("--seed", type=int, default=BASE_RANDOM_SEED)
    tr.add_argument("--split-ratio", type=float, default=DEV_TEST_SPLIT_RATIO)
    tr.add_argument("--save-checkpoints", action="store_true")
    tr.add_argument("--checkpoints-dir", type=Path, default=MODELS_CHECKPOINTS_DIR)
    tr.add_argument("--model-output", type=Path, default=MODELS_FINAL_DIR / FINAL_MODEL_NAME)
    tr.add_argument("--plots-dir", type=Path, default=None)

    # predict
    pd_cmd = sub.add_parser("predict", help="Predict crime risk for a single 6-hour window.")
    pd_cmd.add_argument("--model", type=Path, default=MODELS_FINAL_DIR / FINAL_MODEL_NAME)
    pd_cmd.add_argument("--date", required=True, help="Target date in YYYY-MM-DD format.")
    pd_cmd.add_argument(
        "--period",
        required=True,
        help="6-hour period block: MADRUGADA, MANHÃ (or MANHA), TARDE, NOITE.",
    )
    pd_cmd.add_argument("--lag-1", type=int, required=True, help="Crimes in previous 6-hour window (t-1).")
    pd_cmd.add_argument("--lag-4", type=int, required=True, help="Crimes in same period yesterday (t-4).")
    pd_cmd.add_argument("--rolling-7d", type=float, required=True, help="7-day causal rolling mean.")
    pd_cmd.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    setup_logger()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "download":
        verify: bool | str = args.ca_bundle if args.ca_bundle else True
        saved = download_dataset.download_dataset(
            dest_dir_path=args.dest_dir,
            timeout=args.timeout,
            initial_year=args.initial_year,
            final_year=args.final_year,
            verify=verify,
            max_workers=args.max_workers,
        )
        print(f"Downloaded {len(saved)} file(s) into {args.dest_dir}.")
        return 0

    if args.command == "unify":
        out = unify_dataset.unify_dataset(raw_dir_path=args.raw_dir, dest_file_path=args.output)
        print(f"Unified dataset exported to {out}.")
        return 0

    if args.command == "preprocess":
        stats = run_preprocess(
            input_path=args.input,
            output_path=args.output,
            radius_km=args.radius_km,
            initial_year=args.initial_year,
        )
        print(json.dumps(stats, indent=2))
        return 0

    if args.command == "train":
        run_training_pipeline(
            processed_path=args.input,
            synthetic=args.synthetic,
            synthetic_days=args.synthetic_days,
            cv_strategy=args.cv_strategy,
            n_iterations=args.iterations,
            base_seed=args.seed,
            split_ratio=args.split_ratio,
            save_checkpoints=args.save_checkpoints,
            checkpoints_dir=args.checkpoints_dir,
            model_output_path=args.model_output,
            plots_dir=args.plots_dir,
        )
        return 0

    if args.command == "predict":
        model, metadata = load_model_bundle(args.model)
        row = build_inference_row(
            target_date=args.date,
            period=args.period,
            crimes_lag_1=args.lag_1,
            crimes_lag_4=args.lag_4,
            crimes_rolling_7d=args.rolling_7d,
        )
        payload = format_risk_prediction(
            model,
            row,
            feature_columns=metadata.get("feature_columns"),
        )
        payload["date"] = args.date
        payload["period"] = args.period.strip().upper()
        payload["model_name"] = metadata.get("model_name", type(model).__name__)
        payload["risk_threshold"] = metadata.get("risk_threshold")

        if args.as_json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            prob_txt = (
                f"{payload['high_risk_probability_pct']:.2f}%"
                if payload["high_risk_probability_pct"] is not None
                else "N/A"
            )
            print(
                f"[{payload['date']} | {payload['period']}] "
                f"Prediction: {payload['risk_label']} (High-Risk Probability: {prob_txt}) "
                f"| Model: {payload['model_name']}"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
