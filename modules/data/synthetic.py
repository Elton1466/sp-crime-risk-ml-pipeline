"""Deterministic synthetic SSP-SP-like dataset generator for offline pipeline verification."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from modules.config import IFSP_SPO_COORDINATES, INITIAL_YEAR


def generate_synthetic_crime_dataset(
    n_days: int = 240,
    seed: int = 42,
    *,
    start_date: date | None = None,
    drift_start_ratio: float = 0.85,
    drift_multiplier: float = 0.60,
) -> pd.DataFrame:
    """Generate a realistic synthetic incident table matching the unified SSP-SP schema.

    Includes:
    - Geodesic points clustered within 2.0 km of IFSP-SPO plus out-of-radius noise (~15%).
    - Realistic diurnal/weekday seasonality across the 4 6-hour period blocks.
    - ~10% uncertain-hour records (testing the missing-period audit path).
    - Simulated post-cutoff concept drift (volume decline in the final partition).
    """
    if n_days < 30:
        raise ValueError(f"n_days must be >= 30 for meaningful temporal splits, got {n_days}")

    rng = np.random.default_rng(seed)
    origin_date = start_date if start_date is not None else date(INITIAL_YEAR, 1, 1)
    center_lat, center_lon = IFSP_SPO_COORDINATES
    drift_day = int(n_days * drift_start_ratio)

    # Base Poisson means per 6-hour block: MADRUGADA, MANHÃ, TARDE, NOITE
    period_means = [1.2, 2.8, 4.2, 3.5]
    period_hour_ranges = [(0, 5), (6, 11), (12, 17), (18, 23)]
    period_text = ["DE MADRUGADA", "PELA MANHÃ", "A TARDE", "A NOITE"]
    rubricas = ["Furto (art. 155)", "Roubo (art. 157)", "Furto de veículo"]

    rows: list[dict[str, object]] = []
    bo_counter = 1
    prev_window_rate = 0.0

    for day_offset in range(n_days):
        current_date = origin_date + timedelta(days=day_offset)
        is_weekend = current_date.weekday() >= 5
        is_academic = current_date.month in {2, 3, 4, 5, 6, 8, 9, 10, 11, 12}
        drift_factor = drift_multiplier if day_offset >= drift_day else 1.0

        for period_idx in range(4):
            lam = period_means[period_idx]
            if is_weekend:
                lam *= 0.78 if period_idx in {1, 2} else 1.25
            if is_academic:
                lam *= 1.15
            # Add mild positive temporal autocorrelation
            lam = max(0.3, (lam + 0.25 * prev_window_rate) * drift_factor)

            n_events = int(rng.poisson(lam))
            prev_window_rate = float(n_events)

            for _ in range(n_events):
                # ~15% outside the 2.0 km analysis radius to exercise Haversine filtering
                if rng.random() < 0.15:
                    lat = center_lat + float(rng.uniform(0.04, 0.08))
                    lon = center_lon + float(rng.uniform(0.04, 0.08))
                else:
                    lat = center_lat + float(rng.normal(0.0, 0.005))
                    lon = center_lon + float(rng.normal(0.0, 0.005))

                roll = rng.random()
                if roll < 0.10:
                    hour_str: object = np.nan
                    descr_periodo = "EM HORA INCERTA"
                elif roll < 0.20:
                    hour_str = np.nan
                    descr_periodo = period_text[period_idx]
                else:
                    lo, hi = period_hour_ranges[period_idx]
                    hour = int(rng.integers(lo, hi + 1))
                    minute = int(rng.integers(0, 60))
                    hour_str = f"{hour:02d}:{minute:02d}:00"
                    descr_periodo = period_text[period_idx]

                rows.append(
                    {
                        "NUM_BO": f"SYN-{bo_counter:07d}",
                        "BAIRRO": "CANINDE",
                        "LATITUDE": round(lat, 6),
                        "LONGITUDE": round(lon, 6),
                        "DATA_COMUNICACAO_BO": current_date.isoformat(),
                        "DATA_OCORRENCIA_BO": current_date.isoformat(),
                        "HORA_OCORRENCIA_BO": hour_str,
                        "DESCR_PERIODO": descr_periodo,
                        "RUBRICA": str(rng.choice(rubricas)),
                        "ano_referencia": current_date.year,
                    }
                )
                bo_counter += 1

    return pd.DataFrame(rows)
