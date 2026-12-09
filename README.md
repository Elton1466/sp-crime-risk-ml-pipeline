<div align="center">

# SP Crime Risk ML Pipeline

**Modular geospatial machine learning pipeline estimating urban crime-risk windows around IFSP São Paulo using SSP-SP open data, leakage-free temporal validation, formal non-parametric testing, and concept drift auditing.**

[![CI](https://img.shields.io/github/actions/workflow/status/Elton1466/sp-crime-risk-ml-pipeline/ci.yml?style=flat-square&label=CI)](https://github.com/Elton1466/sp-crime-risk-ml-pipeline/actions)
[![Research Paper](https://img.shields.io/badge/Research_Paper-PDF-B42318?style=flat-square&logo=adobeacrobatreader&logoColor=white)](docs/article.pdf)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Non--Root-2496ED?style=flat-square&logo=docker&logoColor=white)](#running-with-docker)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

*Leia em Português: [README.pt-BR.md](README.pt-BR.md)*

</div>

---

## 1. Project Overview

**SP Crime Risk ML Pipeline** answers a focused applied machine learning question:

> *"Given a specific 6-hour time window on a specific date, can we classify the urban crime-risk level (`HIGH RISK` / `LOW RISK`) within a 2.0 km geodesic radius around the IFSP São Paulo campus?"*

The project ingests public safety records published by São Paulo's Secretariat of Public Security (SSP-SP, 2022–2026), reconstructs complete daily time-window grids including zero-incident periods, engineers strictly causal temporal features, compares four supervised classifier families using formal statistical tests, audits post-2025 concept drift, and exports a verified model bundle (`.joblib` + `model_metadata.json` with SHA-256 checksum) accessible through an installable CLI (`sp-crime-risk`).

---

## 2. Problem Statement

Raw SSP-SP spreadsheets cannot be fed directly into supervised classifiers without introducing bias and data leakage:

1. **Spatial noise & invalid coordinates:** Statewide police reports include missing or out-of-range coordinates that must be filtered geodesically around the target campus (`-23.5237759, -46.624897`).
2. **Survivorship bias:** Raw tables only contain rows where incidents occurred; zero-crime windows are absent until reconstructed via a complete `(date × 4 period blocks)` Cartesian grid.
3. **Uncertain timestamps (~40.48% in the 2.0 km study area):** Records labeled `EM HORA INCERTA` cannot be assigned to a 6-hour turn without injecting synthetic noise, so they are audited explicitly and excluded from window counts.
4. **Target & temporal leakage:** Computing the binary risk median on the full dataset leaks future crime counts into training labels, and random train/validation shuffles on lag features (`t-1`, `t-4`, 7-day rolling mean) leak adjacent temporal autocorrelation.

---

## 3. Key Features

- **TLS-Verified Ingestion & Atomic Storage:** Downloads official SSP-SP annual `.xlsx` workbooks with strict TLS verification (`verify=True`, optional `--ca-bundle`), smart retries via `tenacity` (retrying transient failures while failing fast on HTTP 404), optional controlled concurrency (`--max-workers`), and atomic temp-file writes (`os.replace`).
- **Geospatial & Causal Feature Engineering:** Vectorized WGS-84 Haversine distance filtering (`<= 2.0 km`), complete 4-block daily Cartesian grids (`MADRUGADA`, `MANHÃ`, `TARDE`, `NOITE`), IFSP academic calendar flag, deterministic 4-column one-hot encoding, and strictly causal lag/rolling features using `.shift(1)`.
- **Leakage-Free Splitting & Validation:** Stable intra-day chronological 85/15 dev/test split, median risk threshold fit strictly on the development split, blocked expanding-window temporal cross-validation (`TimeSeriesSplit` with `gap=4` by default), plus `--cv-strategy montecarlo` preserved for reproducing the published academic paper.
- **Formal Non-Parametric Evaluation & Drift Audit:** Compares `Logistic Regression`, `Decision Tree`, `Random Forest`, and `Gradient Boosting` with 95% Student-$t$ confidence intervals, Friedman omnibus test, Holm-Bonferroni adjusted pairwise Wilcoxon signed-rank tests, `DummyClassifier` holdout comparison, and quantitative concept drift metrics.
- **Reproducible Offline Mode & Verified Inference CLI:** Includes `--synthetic` mode for instant offline end-to-end execution without downloading external government spreadsheets, and exports `model_metadata.json` (feature contract, risk threshold, scikit-learn version, SHA-256 checksum) validated before inference.

---

## 4. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Core Data & ML** | Python 3.10+, `pandas`, `numpy`, `scipy`, `scikit-learn`, `joblib` |
| **Ingestion & Logging** | `requests`, `tenacity`, `openpyxl`, `colorlog` |
| **Visualization & EDA** | `matplotlib`, `seaborn`, `folium` *(optional `[notebooks]` extra)* |
| **Quality, CI & Packaging** | `pyproject.toml`, `pytest`, `pytest-cov`, `ruff`, `mypy`, Docker (non-root), GitHub Actions |

---

## 5. Architecture

```mermaid
flowchart LR
    Raw["SSP-SP XLSX (TLS + Atomic I/O)"] --> Unify["Multi-Sheet CSV Unifier"]
    Unify --> Filter["Haversine <= 2.0 km & 4-Block Grid"]
    Filter --> Feat["Causal Lags (.shift(1)) & Fixed Dummies"]
    Feat --> Split["Stable Chronological 85/15 Split"]
    Split --> Thresh["Dev-Only Median Risk Threshold"]
    Thresh --> CV["Blocked TimeSeriesSplit (gap=4) / Monte Carlo"]
    CV --> Stats["95% CI + Friedman + Wilcoxon-Holm"]
    Stats --> Holdout["Unseen Holdout & Concept Drift Audit"]
    Holdout --> Export["Model (.joblib) + Metadata (SHA-256) + CLI Predict"]
```

---

## 6. Project Structure

```text
sp-crime-risk-ml-pipeline/
├── .github/workflows/ci.yml                # Ruff, Mypy, Pytest (>=80% cov), CLI & Docker checks
├── docs/
│   └── article.pdf                         # Published academic study (SSP-SP 2022-2026)
├── modules/
│   ├── cli.py                              # Installable `sp-crime-risk` CLI entry point
│   ├── config.py                           # Paths, .env loader, validated runtime settings
│   ├── features.py                         # Haversine filter, Cartesian grid, causal lags & splits
│   ├── plots.py                            # F1 boxplot, 95% CI error bars & confusion matrix
│   ├── core/dataset_file.py                # TLS-verified downloader with tenacity & atomic writes
│   ├── data/
│   │   ├── synthetic.py                    # Deterministic synthetic SSP-SP-like dataset generator
│   │   └── make_dataset/                   # Annual download & multi-sheet Excel unification
│   ├── modeling/
│   │   ├── train.py                        # 4 classifiers, sanity check, CV & manifest export
│   │   ├── evaluation.py                   # 95% CI, Friedman, Wilcoxon-Holm, holdout & drift
│   │   └── predict.py                      # SHA-256 bundle loader, feature alignment & inference
│   └── util/logging_utils.py               # Package-scoped colored logging
├── notebooks/                              # Exploratory & modeling Jupyter notebooks (outputs stripped)
├── scripts/                                # Thin CLI wrapper scripts (`reprocess_data.py`, `run_experiments.py`)
├── tests/                                  # Unit & end-to-end integration test suite
├── .dockerignore
├── .env.example
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── LICENSE
├── README.md
└── README.pt-BR.md
```

---

## 7. Installation

```bash
git clone https://github.com/Elton1466/sp-crime-risk-ml-pipeline.git
cd sp-crime-risk-ml-pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Optional Jupyter / Folium EDA extras:

```bash
pip install -e ".[notebooks]"
```

`.env` is loaded automatically by `modules/config.py` (without overwriting variables already exported in your shell).

---

## 8. Usage

### Quick Offline Verification (Synthetic Dataset)

Run the full preprocessing, sanity check, blocked temporal cross-validation, statistical testing, holdout/drift audit, and model export without downloading external files:

```bash
sp-crime-risk train --synthetic --synthetic-days 240 --iterations 5
sp-crime-risk predict --date 2026-05-12 --period TARDE --lag-1 5 --lag-4 4 --rolling-7d 3.5 --json
```

### Full Pipeline with Official SSP-SP Data

```bash
# 1. Download official annual spreadsheets from SSP-SP (2022 -> current year)
sp-crime-risk download --initial-year 2022 --max-workers 2

# 2. Unify all semester sheets into data/interim/SPDadosCriminais_Unificado.csv
sp-crime-risk unify

# 3. Filter within 2.0 km of IFSP-SPO, build 4-block grid, and engineer causal lags
sp-crime-risk preprocess

# 4. Run leakage-free TimeSeriesSplit validation (default) or legacy Monte Carlo protocol
sp-crime-risk train --cv-strategy timeseries
# Legacy academic paper protocol:
sp-crime-risk train --cv-strategy montecarlo --iterations 30 --save-checkpoints

# 5. Predict crime risk for a target 6-hour window
sp-crime-risk predict --date 2026-05-12 --period TARDE --lag-1 5 --lag-4 4 --rolling-7d 3.5
```

### Running with Docker

The container installs only core runtime dependencies and executes as a non-root user (`uid=10001`):

```bash
docker build -t sp-crime-risk-ml-pipeline .
docker run --rm sp-crime-risk-ml-pipeline
```

---

## 9. Examples & Published Study Results

### Published Study Results (`docs/article.pdf` — SSP-SP 2022–2026)

Results reported in the academic paper using the original 30-seed stratified Monte Carlo protocol (`--cv-strategy montecarlo`):

| Classifier | Mean F1-Score (30 Partitions) | 95% Confidence Interval |
| :--- | :---: | :---: |
| **Gradient Boosting** *(Co-Winner)* | `0.7307` | `[0.7254, 0.7360]` |
| **Decision Tree** *(Co-Winner)* | `0.7281` | `[0.7231, 0.7331]` |
| **Random Forest** | `0.7222` | `[0.7171, 0.7273]` |
| **Logistic Regression** | `0.6996` | `[0.6950, 0.7042]` |

- **Friedman omnibus test:** rejects $H_0$ ($p = 1.0396 \times 10^{-13}$).
- **Post-hoc Wilcoxon-Holm:** statistical tie between Gradient Boosting and Decision Tree ($p_{\text{adj}} = 0.2129 > 0.05$).
- **Unseen 2026 holdout:** **ROC-AUC = `0.7871`**, **Accuracy = `76.85%`**, with **$-43.4\%$** post-2025 crime-volume drift.
- *Methodological note:* In `v2.0.0`, blocked expanding-window `TimeSeriesSplit` (`gap=4`) was introduced as the default CV strategy to avoid temporal autocorrelation leakage across adjacent 6-hour lag windows while preserving `--cv-strategy montecarlo` for paper reproducibility.

### Example CLI Inference Output (Synthetic Mode)

```json
{
  "risk_class": 1,
  "risk_label": "HIGH RISK",
  "high_risk_probability": 0.6546,
  "high_risk_probability_pct": 65.46,
  "date": "2026-05-12",
  "period": "TARDE",
  "model_name": "Logistic Regression",
  "risk_threshold": 3.0
}
```

---

## 10. Testing

All automated tests run offline using deterministic synthetic data, temporary Excel workbooks, and mocked HTTP calls:

```bash
ruff check modules scripts tests
mypy modules
pytest --cov=modules --cov-report=term-missing --cov-fail-under=80
```

Test suites cover:
- `tests/test_features.py`: WGS-84 Haversine distance, invalid coordinate filtering, period mapping + textual fallback, Cartesian grid, causal lag alignment, fixed 4-column dummies, intra-day chronological split stability, and zero-leakage risk thresholding.
- `tests/test_ingestion.py`: `.env` precedence loader, TLS `verify=True` enforcement, HTTP 404 fast-fail retry rules, atomic disk persistence, string year casting, multi-sheet Excel unification, and path contract alignment.
- `tests/test_modeling.py`: Classifier constructors, sanity-check guards, `TimeSeriesSplit` and legacy `montecarlo` CV, confidence intervals (including `n=1`), Friedman/Wilcoxon (including identical-score ties), single-class ROC-AUC handling, and concept drift zero-division guards.
- `tests/test_predict_and_cli.py`: `model_metadata.json` export, SHA-256 tamper detection, feature schema validation, plot generation (`Agg`), package logger setup, and full CLI end-to-end workflows.

---

## 11. Roadmap

- [ ] Optional Parquet storage backend alongside CSV for faster I/O and strict dtype preservation
- [ ] Automated SSP-SP input schema drift report comparing expected vs. observed raw column sets
- [ ] Optional lightweight FastAPI inference wrapper (`/health`, `/model/metadata`, `/predict`) reusing `modules.modeling.predict`

---

## 12. Known Limitations

- **Temporal under-reporting (~40.48%):** SSP-SP occurrences recorded as `EM HORA INCERTA` without a valid period cannot be assigned to a 6-hour window, so modeled counts act as a lower bound of actual crime volume.
- **Severe Concept Drift (2026):** The post-2025 holdout exhibited a `-43.4%` drop in average crimes per window relative to 2022–2025, requiring periodic retraining and threshold recalibration for operational deployment.
- **Single-campus configuration:** Default coordinates, 2.0 km radius, and academic calendar indicators target IFSP São Paulo; changing location via `.env` requires retraining.
- **External data availability:** Official SSP-SP `.xlsx` files are hosted by a third-party public portal and are excluded from Git; use `--synthetic` for offline verification.
- **Trusted model deserialization:** `joblib.load` uses Python's pickle protocol; only load artifacts produced by this pipeline (verified via SHA-256 in `model_metadata.json`).

---

## 13. Author & Academic Context

Originally developed as the final project for **Introduction to Data Science** (*Introdução à Ciência de Dados — SPOINCD*) in the B.Sc. in Information Systems program at **IFSP — Campus São Paulo**, in collaboration with:

- **Andrey Gustavo Segantin dos Santos** — [GitHub (@AndreyGustavo267)](https://github.com/AndreyGustavo267) · [LinkedIn](https://linkedin.com/in/andrey-gustavo-s-dos-santos-6691a333a)
- **Elton Lima Araujo** — [GitHub (@Elton1466)](https://github.com/Elton1466) · [LinkedIn](https://www.linkedin.com/in/elton-lima-araujo/)
- **Felipe Teixeira de Lima** — [GitHub (@felipeteixeiradelima)](https://github.com/felipeteixeiradelima) · [LinkedIn](https://linkedin.com/in/felipe-teixeira-de-lima)
- **João Gustavo dos Santos** — [GitHub (@joaogust)](https://github.com/joaogust) · [LinkedIn](https://linkedin.com/in/joao-gustavo-dos-santos)

*Upstream academic repository:* [felipeteixeiradelima/spoincd-projeto-final](https://github.com/felipeteixeiradelima/spoincd-projeto-final). Full commit history is preserved.

**Portfolio Engineering Maintainer (`v2.0.0`) — Elton Lima Araujo:** Led the post-course engineering hardening and packaging refactor, including TLS certificate verification remediation (`CWE-295`), atomic file persistence, ingestion-to-preprocessing path unification, blocked `TimeSeriesSplit` (`gap=4`) temporal validation, stable intra-day splitting, `model_metadata.json` with SHA-256 verification, installable `sp-crime-risk` CLI with `--synthetic` offline mode, expanded pytest suite with `>= 80%` coverage gate, Ruff + Mypy static checks, non-root Docker hardening, and bilingual documentation.

Licensed under the [MIT License](LICENSE). · [LinkedIn](https://www.linkedin.com/in/elton-lima-araujo/) · [Email](mailto:eltonlimaaraujo@outlook.com) · [Portfolio](https://portfolio-elton-araujo.vercel.app/)
