"""Geospatial filtering, temporal grid construction, causal feature engineering, and leakage-free splits."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd

from modules.config import (
    ANALYSIS_RADIUS_KM,
    EARTH_RADIUS_KM,
    IFSP_SPO_COORDINATES,
    INITIAL_YEAR,
    PERIOD_BLOCKS,
)

PERIOD_ORDER_MAP: dict[str, int] = {period: idx for idx, period in enumerate(PERIOD_BLOCKS)}
PERIOD_DUMMY_COLUMNS: tuple[str, ...] = tuple(f"PERIODO_{period}" for period in PERIOD_BLOCKS)
FEATURE_COLUMNS: tuple[str, ...] = (
    "ANO",
    "MES",
    "DIA_SEMANA",
    "FLAG_FIM_DE_SEMANA",
    "TRIMESTRE",
    "PERIODO_LETIVO_IFSP",
    "CRIMES_LAG_1",
    "CRIMES_LAG_4",
    "CRIMES_MEDIA_MOVEL_7D",
    *PERIOD_DUMMY_COLUMNS,
)

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "NUM_BO",
    "LATITUDE",
    "LONGITUDE",
    "DATA_OCORRENCIA_BO",
    "HORA_OCORRENCIA_BO",
    "DESCR_PERIODO",
)


def calculate_haversine_distance(
    lat1: float | np.ndarray | pd.Series,
    lon1: float | np.ndarray | pd.Series,
    lat2: float | np.ndarray | pd.Series,
    lon2: float | np.ndarray | pd.Series,
) -> float | np.ndarray:
    """Compute vectorized geodesic distance in kilometers using the WGS-84 Haversine formula."""
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    result = EARTH_RADIUS_KM * c
    if np.ndim(result) == 0:
        return float(result)
    return np.asarray(result, dtype=float)


def filter_by_radius(
    df: pd.DataFrame,
    lat_col: str = "LATITUDE",
    lon_col: str = "LONGITUDE",
    center_lat: float = IFSP_SPO_COORDINATES[0],
    center_lon: float = IFSP_SPO_COORDINATES[1],
    radius_km: float = ANALYSIS_RADIUS_KM,
    include_distance: bool = True,
) -> pd.DataFrame:
    """Filter records to valid coordinates within ``radius_km`` of ``(center_lat, center_lon)``."""
    if radius_km <= 0:
        raise ValueError(f"radius_km must be positive, got {radius_km}")

    df_copy = df.copy()
    lat_vals = pd.to_numeric(df_copy[lat_col], errors="coerce")
    lon_vals = pd.to_numeric(df_copy[lon_col], errors="coerce")
    valid_coords = (
        lat_vals.between(-90.0, 90.0)
        & lon_vals.between(-180.0, 180.0)
    )

    distances = pd.Series(np.nan, index=df_copy.index, dtype=float)
    if valid_coords.any():
        distances.loc[valid_coords] = calculate_haversine_distance(
            lat_vals.loc[valid_coords].to_numpy(dtype=float),
            lon_vals.loc[valid_coords].to_numpy(dtype=float),
            center_lat,
            center_lon,
        )

    mask = valid_coords & (distances <= radius_km)
    filtered = df_copy.loc[mask].copy()
    if include_distance:
        filtered["distancia_km"] = distances.loc[mask].to_numpy(dtype=float)

    return filtered.reset_index(drop=True)


def map_period(row: pd.Series) -> object:
    """Map an incident row to one of the four 6-hour period blocks with textual fallback."""
    dt = row.get("DATA_HORA_OCORRENCIA_BO")
    if pd.notna(dt):
        hour = pd.Timestamp(dt).hour
        if 0 <= hour < 6:
            return "MADRUGADA"
        if 6 <= hour < 12:
            return "MANHÃ"
        if 12 <= hour < 18:
            return "TARDE"
        return "NOITE"

    raw_desc = row.get("DESCR_PERIODO")
    if pd.notna(raw_desc):
        desc = str(raw_desc).strip().upper()
        if "MADRUGADA" in desc:
            return "MADRUGADA"
        if "MANHÃ" in desc or "MANHA" in desc:
            return "MANHÃ"
        if "TARDE" in desc:
            return "TARDE"
        if "NOITE" in desc:
            return "NOITE"

    return np.nan


def build_cartesian_grid(
    start_date: date | pd.Timestamp,
    end_date: date | pd.Timestamp,
    periods: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Construct the complete (date x period) Cartesian grid so zero-incident windows are preserved."""
    active_periods = tuple(PERIOD_BLOCKS if periods is None else periods)
    if not active_periods:
        raise ValueError("periods must contain at least one period label")

    dates = pd.date_range(start=start_date, end=end_date, freq="D").date
    if len(dates) == 0:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")

    grid = pd.MultiIndex.from_product(
        [dates, active_periods],
        names=["DATA", "DESCR_PERIODO_OCORRENCIA_BO"],
    ).to_frame(index=False)
    return grid


def aggregate_crime_counts(
    df_incidents: pd.DataFrame,
    grid: pd.DataFrame,
    date_col: str = "DATA_OCORRENCIA_BO",
    period_col: str = "DESCR_PERIODO_OCORRENCIA_BO",
) -> pd.DataFrame:
    """Aggregate incident counts onto the complete temporal grid, filling safe windows with 0."""
    valid_df = df_incidents.dropna(subset=[period_col]).copy()
    valid_df["DATA"] = pd.to_datetime(valid_df[date_col]).dt.date

    counts = (
        valid_df.groupby(["DATA", period_col])
        .size()
        .reset_index(name="QTD_CRIMES")
    )

    df_merged = pd.merge(
        grid,
        counts,
        left_on=["DATA", "DESCR_PERIODO_OCORRENCIA_BO"],
        right_on=["DATA", period_col],
        how="left",
    )
    if period_col != "DESCR_PERIODO_OCORRENCIA_BO" and period_col in df_merged.columns:
        df_merged = df_merged.drop(columns=[period_col])

    df_merged["QTD_CRIMES"] = df_merged["QTD_CRIMES"].fillna(0).astype(int)
    return df_merged


def _infer_period_order(df: pd.DataFrame) -> pd.Series:
    """Recover deterministic intra-day turn order (0..3) from either raw period or one-hot columns."""
    if "DESCR_PERIODO_OCORRENCIA_BO" in df.columns:
        return df["DESCR_PERIODO_OCORRENCIA_BO"].map(PERIOD_ORDER_MAP).fillna(99).astype(int)

    if any(col in df.columns for col in PERIOD_DUMMY_COLUMNS):
        order = pd.Series(99, index=df.index, dtype=int)
        for idx, col in enumerate(PERIOD_DUMMY_COLUMNS):
            if col in df.columns:
                order = order.where(df[col] != 1, idx)
        return order

    return pd.Series(np.arange(len(df)), index=df.index, dtype=int)


def engineer_features(df_aggregated: pd.DataFrame) -> pd.DataFrame:
    """Engineer calendar indicators, strictly causal lag/rolling features, and fixed period dummies.

    All lag and rolling statistics apply ``.shift(1)`` so the current 6-hour window target
    never leaks into its own feature vector.
    """
    if df_aggregated.empty:
        raise ValueError("Cannot engineer features from an empty dataframe.")

    df = df_aggregated.copy()
    df["_period_order"] = _infer_period_order(df)
    df["DATA"] = pd.to_datetime(df["DATA"])
    df = df.sort_values(["DATA", "_period_order"], kind="mergesort").reset_index(drop=True)

    # Calendar & IFSP academic term features
    df["ANO"] = df["DATA"].dt.year.astype(int)
    df["MES"] = df["DATA"].dt.month.astype(int)
    df["DIA_SEMANA"] = df["DATA"].dt.day_of_week.astype(int)
    df["FLAG_FIM_DE_SEMANA"] = (df["DIA_SEMANA"] >= 5).astype(int)
    df["TRIMESTRE"] = df["DATA"].dt.quarter.astype(int)
    df["PERIODO_LETIVO_IFSP"] = df["MES"].isin([2, 3, 4, 5, 6, 8, 9, 10, 11, 12]).astype(int)

    # Strictly causal lag and 7-day (28-window) rolling mean features
    df["CRIMES_LAG_1"] = df["QTD_CRIMES"].shift(1).fillna(0).astype(int)
    df["CRIMES_LAG_4"] = df["QTD_CRIMES"].shift(4).fillna(0).astype(int)
    df["CRIMES_MEDIA_MOVEL_7D"] = (
        df["QTD_CRIMES"].shift(1).rolling(window=28, min_periods=1).mean().fillna(0.0).round(2)
    )

    # Deterministic one-hot encoding guaranteeing all four PERIODO_* columns exist
    raw_period = df["DESCR_PERIODO_OCORRENCIA_BO"]
    for period, dummy_col in zip(PERIOD_BLOCKS, PERIOD_DUMMY_COLUMNS, strict=True):
        df[dummy_col] = (raw_period == period).astype(int)

    df = df.drop(columns=["DESCR_PERIODO_OCORRENCIA_BO", "_period_order"])
    return df


def build_inference_row(
    target_date: date | str,
    period: str,
    crimes_lag_1: int,
    crimes_lag_4: int,
    crimes_rolling_7d: float,
) -> pd.DataFrame:
    """Build a single-row feature DataFrame aligned with ``FEATURE_COLUMNS`` for CLI inference."""
    normalized_period = period.strip().upper()
    if normalized_period == "MANHA":
        normalized_period = "MANHÃ"
    if normalized_period not in PERIOD_ORDER_MAP:
        raise ValueError(f"Invalid period {period!r}. Must be one of: {', '.join(PERIOD_BLOCKS)}")
    if crimes_lag_1 < 0 or crimes_lag_4 < 0 or crimes_rolling_7d < 0:
        raise ValueError("Lag and rolling crime counts must be non-negative.")

    ts = pd.Timestamp(target_date)
    row: dict[str, int | float] = {
        "ANO": int(ts.year),
        "MES": int(ts.month),
        "DIA_SEMANA": int(ts.day_of_week),
        "FLAG_FIM_DE_SEMANA": int(ts.day_of_week >= 5),
        "TRIMESTRE": int(ts.quarter),
        "PERIODO_LETIVO_IFSP": int(ts.month in {2, 3, 4, 5, 6, 8, 9, 10, 11, 12}),
        "CRIMES_LAG_1": int(crimes_lag_1),
        "CRIMES_LAG_4": int(crimes_lag_4),
        "CRIMES_MEDIA_MOVEL_7D": round(float(crimes_rolling_7d), 2),
    }
    for block, col in zip(PERIOD_BLOCKS, PERIOD_DUMMY_COLUMNS, strict=True):
        row[col] = int(block == normalized_period)

    return pd.DataFrame([row], columns=list(FEATURE_COLUMNS))


def preprocess_unified_dataset(
    df_raw: pd.DataFrame,
    *,
    initial_year: int = INITIAL_YEAR,
    center_coords: tuple[float, float] = IFSP_SPO_COORDINATES,
    radius_km: float = ANALYSIS_RADIUS_KM,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Run deduplication, geodesic filtering, period fallback mapping, grid creation, and feature engineering."""
    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in df_raw.columns]
    if missing:
        raise ValueError(f"Unified dataset is missing required column(s): {missing}")

    df = df_raw.copy()
    raw_count = len(df)

    df["DATA_OCORRENCIA_BO"] = pd.to_datetime(df["DATA_OCORRENCIA_BO"], errors="coerce")
    df["LATITUDE"] = pd.to_numeric(df["LATITUDE"], errors="coerce")
    df["LONGITUDE"] = pd.to_numeric(df["LONGITUDE"], errors="coerce")

    start_date = date(initial_year, 1, 1)
    valid_dates = df["DATA_OCORRENCIA_BO"].dropna()
    if valid_dates.empty:
        raise ValueError("No valid occurrence dates found in dataset.")
    end_date = valid_dates.dt.date.max()

    mask_universe = (
        df["DATA_OCORRENCIA_BO"].notna()
        & (df["DATA_OCORRENCIA_BO"].dt.date >= start_date)
        & df["LATITUDE"].notna()
        & df["LONGITUDE"].notna()
    )
    df_filtered = df.loc[mask_universe].drop_duplicates(subset=["NUM_BO"]).reset_index(drop=True)
    dedup_count = len(df_filtered)

    df_filtered = filter_by_radius(
        df_filtered,
        lat_col="LATITUDE",
        lon_col="LONGITUDE",
        center_lat=center_coords[0],
        center_lon=center_coords[1],
        radius_km=radius_km,
        include_distance=True,
    )
    in_radius_count = len(df_filtered)
    if in_radius_count == 0:
        raise ValueError(
            f"No crime records found within {radius_km} km of {center_coords} starting {start_date}."
        )

    date_part = df_filtered["DATA_OCORRENCIA_BO"].dt.strftime("%Y-%m-%d")
    hour_part = df_filtered["HORA_OCORRENCIA_BO"].astype(str).str.strip()
    df_filtered["DATA_HORA_OCORRENCIA_BO"] = pd.to_datetime(
        date_part + " " + hour_part,
        errors="coerce",
    )
    df_filtered["DESCR_PERIODO_OCORRENCIA_BO"] = df_filtered.apply(map_period, axis=1)

    n_with_period = int(df_filtered["DESCR_PERIODO_OCORRENCIA_BO"].notna().sum())
    n_without_period = int(df_filtered["DESCR_PERIODO_OCORRENCIA_BO"].isna().sum())

    grid = build_cartesian_grid(start_date, end_date)
    df_agg = aggregate_crime_counts(df_filtered, grid)
    df_processed = engineer_features(df_agg)

    stats: dict[str, int | float] = {
        "raw_records": raw_count,
        "after_dedup_and_date_filter": dedup_count,
        "within_radius_records": in_radius_count,
        "records_with_period": n_with_period,
        "records_without_period": n_without_period,
        "uncertain_period_pct": round((n_without_period / in_radius_count) * 100.0, 2),
        "processed_windows": len(df_processed),
    }
    return df_processed, stats


def split_dev_test_chronological(
    df: pd.DataFrame,
    split_ratio: float = 0.85,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a strict chronological split preserving intra-day period order."""
    if df.empty or len(df) < 2:
        raise ValueError("DataFrame must contain at least 2 rows to split.")
    if not (0.0 < split_ratio < 1.0):
        raise ValueError(f"split_ratio must be strictly between 0 and 1, got {split_ratio}")

    df_work = df.copy()
    df_work["_sort_date"] = pd.to_datetime(df_work["DATA"])
    df_work["_sort_period"] = _infer_period_order(df_work)
    df_sorted = (
        df_work.sort_values(["_sort_date", "_sort_period"], kind="mergesort")
        .drop(columns=["_sort_date", "_sort_period"])
        .reset_index(drop=True)
    )

    split_idx = max(1, min(len(df_sorted) - 1, int(len(df_sorted) * split_ratio)))
    df_dev = df_sorted.iloc[:split_idx].copy().reset_index(drop=True)
    df_test = df_sorted.iloc[split_idx:].copy().reset_index(drop=True)
    return df_dev, df_test


def apply_risk_threshold_without_leakage(
    df_dev: pd.DataFrame,
    df_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Compute the median crime threshold strictly on ``df_dev`` and apply it to both partitions."""
    if df_dev.empty:
        raise ValueError("df_dev must not be empty when computing risk threshold.")

    threshold = float(df_dev["QTD_CRIMES"].median())

    dev_res = df_dev.copy()
    test_res = df_test.copy()

    dev_res["RISCO_ALTO"] = (dev_res["QTD_CRIMES"] > threshold).astype(int)
    test_res["RISCO_ALTO"] = (test_res["QTD_CRIMES"] > threshold).astype(int)

    return dev_res, test_res, threshold
