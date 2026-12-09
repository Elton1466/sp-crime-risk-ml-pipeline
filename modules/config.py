"""Global configuration, paths, environment loading, and model hyperparameters."""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv_file(env_path: Path | None = None, *, override: bool = False) -> dict[str, str]:
    """Load key=value pairs from a .env file into os.environ without external dependencies.

    Existing process environment variables take precedence unless ``override=True``.
    """
    target = env_path if env_path is not None else Path(__file__).resolve().parent.parent / ".env"
    loaded: dict[str, str] = {}
    if not target.is_file():
        return loaded

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value

    return loaded


def _get_float_env(name: str, default: float, *, min_value: float | None = None, max_value: float | None = None) -> float:
    raw = os.getenv(name)
    val = default if raw is None or not raw.strip() else float(raw)
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val}")
    return val


def _get_int_env(name: str, default: int, *, min_value: int | None = None) -> int:
    raw = os.getenv(name)
    val = default if raw is None or not raw.strip() else int(raw)
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


def _resolve_base_dir() -> Path:
    """Resolve project/runtime base directory for both repo checkouts and installed wheels."""
    override = os.getenv("SP_CRIME_BASE_DIR")
    if override and override.strip():
        return Path(override).expanduser().resolve()

    package_parent = Path(__file__).resolve().parent.parent
    if (package_parent / "pyproject.toml").is_file():
        return package_parent
    return Path.cwd().resolve()


# Load optional .env before reading runtime settings
load_dotenv_file(_resolve_base_dir() / ".env")

# Base directories
BASE_DIR = _resolve_base_dir()
DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_INTERIM_DIR = DATA_DIR / "interim"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
MODELS_CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
MODELS_FINAL_DIR = MODELS_DIR / "final"

# Canonical artifact filenames (shared across ingestion, preprocessing, modeling, and inference)
CONSOLIDATED_DATASET_NAME = "SPDadosCriminais_Unificado.csv"
PROCESSED_DATASET_NAME = "dados_processados.csv"
FINAL_MODEL_NAME = "modelo_risco_ifsp_final.joblib"
MODEL_METADATA_NAME = "model_metadata.json"
LOG_EXPERIMENTS_NAME = "log_experimentos.csv"

# Geodesic coordinates of IFSP - Campus Sao Paulo (Rua Pedro Vicente, 625)
IFSP_SPO_COORDINATES: tuple[float, float] = (-23.5237759, -46.624897)

# Analysis radius in kilometers
ANALYSIS_RADIUS_KM = _get_float_env("ANALYSIS_RADIUS_KM", 2.0, min_value=0.1, max_value=100.0)

# Mean Earth radius in km (WGS-84 / IUGG)
EARTH_RADIUS_KM = 6371.0088

# Temporal parameters (SSP-SP official Portuguese period block identifiers)
INITIAL_YEAR = 2022
PERIOD_BLOCKS: tuple[str, ...] = ("MADRUGADA", "MANHÃ", "TARDE", "NOITE")

# Partitioning, cross-validation, and reproducibility parameters
DEV_TEST_SPLIT_RATIO = _get_float_env("DEV_TEST_SPLIT_RATIO", 0.85, min_value=0.5, max_value=0.95)
N_EXPERIMENT_ITERATIONS = _get_int_env("N_EXPERIMENT_ITERATIONS", 30, min_value=2)
BASE_RANDOM_SEED = _get_int_env("BASE_RANDOM_SEED", 42, min_value=0)
CV_STRATEGY = os.getenv("CV_STRATEGY", "timeseries").strip().lower()
if CV_STRATEGY not in {"timeseries", "montecarlo"}:
    raise ValueError(f"CV_STRATEGY must be 'timeseries' or 'montecarlo', got {CV_STRATEGY!r}")
TS_N_SPLITS = _get_int_env("TS_N_SPLITS", 5, min_value=2)

# Baseline supervised classifier hyperparameters
LOGISTIC_REGRESSION_MAX_ITER = 500
DECISION_TREE_MAX_DEPTH = 6
RANDOM_FOREST_N_ESTIMATORS = 100
RANDOM_FOREST_MAX_DEPTH = 6
GRADIENT_BOOSTING_N_ESTIMATORS = 100
GRADIENT_BOOSTING_MAX_DEPTH = 3
