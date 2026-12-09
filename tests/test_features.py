"""Unit tests for geospatial filtering, temporal grids, causal features, and chronological splits."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from modules.config import IFSP_SPO_COORDINATES
from modules.data.synthetic import generate_synthetic_crime_dataset
from modules.features import (
    FEATURE_COLUMNS,
    PERIOD_DUMMY_COLUMNS,
    aggregate_crime_counts,
    apply_risk_threshold_without_leakage,
    build_cartesian_grid,
    build_inference_row,
    calculate_haversine_distance,
    engineer_features,
    filter_by_radius,
    map_period,
    preprocess_unified_dataset,
    split_dev_test_chronological,
)


def test_haversine_zero_distance() -> None:
    lat, lon = IFSP_SPO_COORDINATES
    d = calculate_haversine_distance(lat, lon, lat, lon)
    assert d == pytest.approx(0.0, abs=1e-4)


def test_haversine_known_distance_ifsp_to_praca_da_se() -> None:
    lat_ifsp, lon_ifsp = IFSP_SPO_COORDINATES
    d = calculate_haversine_distance(lat_ifsp, lon_ifsp, -23.5505, -46.6333)
    assert isinstance(d, float)
    assert 2.0 < d < 4.0


def test_filter_by_radius_handles_far_and_invalid_coordinates() -> None:
    lat_ifsp, lon_ifsp = IFSP_SPO_COORDINATES
    df = pd.DataFrame(
        {
            "LATITUDE": [lat_ifsp, lat_ifsp + 0.005, -23.65, 999.0, np.nan],
            "LONGITUDE": [lon_ifsp, lon_ifsp + 0.005, -46.65, -46.62, -46.62],
            "NUM_BO": ["BO1", "BO2", "BO3", "BO4", "BO5"],
        }
    )
    filtered = filter_by_radius(df, radius_km=2.0)
    assert list(filtered["NUM_BO"]) == ["BO1", "BO2"]
    assert "distancia_km" in filtered.columns
    assert (filtered["distancia_km"] <= 2.0).all()

    with pytest.raises(ValueError, match="radius_km"):
        filter_by_radius(df, radius_km=-1.0)


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        ("2023-05-10 03:00:00", "MADRUGADA"),
        ("2023-05-10 09:30:00", "MANHÃ"),
        ("2023-05-10 14:15:00", "TARDE"),
        ("2023-05-10 21:45:00", "NOITE"),
    ],
)
def test_map_period_by_hour(timestamp: str, expected: str) -> None:
    row = pd.Series({"DATA_HORA_OCORRENCIA_BO": pd.Timestamp(timestamp), "DESCR_PERIODO": np.nan})
    assert map_period(row) == expected


def test_map_period_textual_fallback_and_uncertain() -> None:
    row_manha = pd.Series({"DATA_HORA_OCORRENCIA_BO": pd.NaT, "DESCR_PERIODO": "PELA MANHÃ"})
    assert map_period(row_manha) == "MANHÃ"

    row_madrugada = pd.Series({"DATA_HORA_OCORRENCIA_BO": pd.NaT, "DESCR_PERIODO": "DE MADRUGADA"})
    assert map_period(row_madrugada) == "MADRUGADA"

    row_tarde = pd.Series({"DATA_HORA_OCORRENCIA_BO": pd.NaT, "DESCR_PERIODO": "A TARDE"})
    assert map_period(row_tarde) == "TARDE"

    row_noite = pd.Series({"DATA_HORA_OCORRENCIA_BO": pd.NaT, "DESCR_PERIODO": "A NOITE"})
    assert map_period(row_noite) == "NOITE"

    row_unknown = pd.Series({"DATA_HORA_OCORRENCIA_BO": pd.NaT, "DESCR_PERIODO": "EM HORA INCERTA"})
    assert pd.isna(map_period(row_unknown))


def test_build_cartesian_grid_and_validation() -> None:
    grid = build_cartesian_grid(date(2023, 1, 1), date(2023, 1, 10))
    assert len(grid) == 40

    with pytest.raises(ValueError, match="start_date"):
        build_cartesian_grid(date(2023, 1, 10), date(2023, 1, 1))

    with pytest.raises(ValueError, match="periods"):
        build_cartesian_grid(date(2023, 1, 1), date(2023, 1, 2), periods=[])


def test_engineer_features_causal_lags_and_fixed_period_dummies() -> None:
    df_agg = pd.DataFrame(
        {
            "DATA": pd.date_range("2023-01-01", periods=10, freq="D").repeat(4).date,
            "DESCR_PERIODO_OCORRENCIA_BO": ["MADRUGADA", "MANHÃ", "TARDE", "NOITE"] * 10,
            "QTD_CRIMES": list(range(40)),
        }
    )
    df_feat = engineer_features(df_agg)

    assert df_feat["CRIMES_LAG_1"].iloc[0] == 0
    assert df_feat["CRIMES_LAG_1"].iloc[1] == 0
    assert df_feat["CRIMES_LAG_1"].iloc[2] == 1
    assert df_feat["CRIMES_LAG_4"].iloc[4] == 0
    assert df_feat["CRIMES_LAG_4"].iloc[5] == 1
    for col in FEATURE_COLUMNS:
        assert col in df_feat.columns

    # Single-row dataframe must still emit all 4 PERIODO_* dummy columns
    single = pd.DataFrame(
        {"DATA": [date(2024, 3, 15)], "DESCR_PERIODO_OCORRENCIA_BO": ["TARDE"], "QTD_CRIMES": [3]}
    )
    single_feat = engineer_features(single)
    for col in PERIOD_DUMMY_COLUMNS:
        assert col in single_feat.columns
    assert int(single_feat["PERIODO_TARDE"].iloc[0]) == 1
    assert int(single_feat["PERIODO_NOITE"].iloc[0]) == 0


def test_chronological_split_preserves_intraday_period_order() -> None:
    df_agg = pd.DataFrame(
        {
            "DATA": pd.date_range("2023-01-01", periods=10, freq="D").repeat(4).date,
            "DESCR_PERIODO_OCORRENCIA_BO": ["NOITE", "TARDE", "MANHÃ", "MADRUGADA"] * 10,
            "QTD_CRIMES": list(range(40)),
        }
    )
    df_feat = engineer_features(df_agg)
    # Shuffle rows intentionally to verify split restores strict (date, period_order)
    df_shuffled = df_feat.sample(frac=1.0, random_state=7).reset_index(drop=True)

    df_dev, df_test = split_dev_test_chronological(df_shuffled, split_ratio=0.80)
    assert len(df_dev) == 32
    assert len(df_test) == 8
    assert df_dev["DATA"].max() < df_test["DATA"].min()

    # Verify first day's 4 rows are strictly MADRUGADA -> MANHÃ -> TARDE -> NOITE
    first_day = df_dev.iloc[:4]
    assert first_day["PERIODO_MADRUGADA"].tolist() == [1, 0, 0, 0]
    assert first_day["PERIODO_MANHÃ"].tolist() == [0, 1, 0, 0]
    assert first_day["PERIODO_TARDE"].tolist() == [0, 0, 1, 0]
    assert first_day["PERIODO_NOITE"].tolist() == [0, 0, 0, 1]


def test_risk_threshold_without_leakage() -> None:
    df_dev = pd.DataFrame({"QTD_CRIMES": [1, 2, 3, 4, 10]})
    df_test = pd.DataFrame({"QTD_CRIMES": [1, 2, 3, 4, 100, 200]})

    dev_res, test_res, thresh = apply_risk_threshold_without_leakage(df_dev, df_test)
    assert thresh == 3.0
    assert dev_res["RISCO_ALTO"].tolist() == [0, 0, 0, 1, 1]
    assert test_res["RISCO_ALTO"].tolist() == [0, 0, 0, 1, 1, 1]


def test_build_inference_row_and_validation() -> None:
    row = build_inference_row("2026-03-10", "MANHA", crimes_lag_1=2, crimes_lag_4=5, crimes_rolling_7d=3.456)
    assert list(row.columns) == list(FEATURE_COLUMNS)
    assert int(row["PERIODO_MANHÃ"].iloc[0]) == 1
    assert int(row["PERIODO_LETIVO_IFSP"].iloc[0]) == 1
    assert float(row["CRIMES_MEDIA_MOVEL_7D"].iloc[0]) == 3.46

    with pytest.raises(ValueError, match="Invalid period"):
        build_inference_row("2026-03-10", "INVALID", 1, 1, 1.0)

    with pytest.raises(ValueError, match="non-negative"):
        build_inference_row("2026-03-10", "NOITE", -1, 1, 1.0)


def test_aggregate_and_preprocess_synthetic_pipeline() -> None:
    df_raw = generate_synthetic_crime_dataset(n_days=40, seed=42)
    df_proc, stats = preprocess_unified_dataset(df_raw)
    assert len(df_proc) == 40 * 4
    assert stats["processed_windows"] == 160
    assert stats["within_radius_records"] > 0

    grid = build_cartesian_grid(date(2023, 1, 1), date(2023, 1, 2))
    incidents = pd.DataFrame(
        {
            "DATA_OCORRENCIA_BO": [pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-01")],
            "DESCR_PERIODO_OCORRENCIA_BO": ["MANHÃ", np.nan],
        }
    )
    agg = aggregate_crime_counts(incidents, grid)
    assert len(agg) == 8
    assert int(agg["QTD_CRIMES"].sum()) == 1
