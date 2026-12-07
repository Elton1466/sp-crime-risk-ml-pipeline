<div align="center">

# SP Crime Risk ML Pipeline

**Geospatial machine learning pipeline predicting urban crime-risk windows around IFSP São Paulo using SSP-SP open data, leakage-free temporal splits, and Monte Carlo statistical validation.**

[🇺🇸 English](#-english) · [🇧🇷 Português](#-português)

[![CI](https://img.shields.io/github/actions/workflow/status/Elton1466/sp-crime-risk-ml-pipeline/ci.yml?style=flat-square&label=CI)](https://github.com/Elton1466/sp-crime-risk-ml-pipeline/actions)
[![Paper](https://img.shields.io/badge/Research_Paper-PDF-B42318?style=flat-square&logo=adobeacrobatreader&logoColor=white)](docs/article.pdf)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](#running-with-docker)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

</div>

---

## 🇺🇸 English

### Research Question & Overview

> *"Given a specific time window on a specific day, is it possible to predict/classify the urban crime risk level (High / Low) in the vicinity of the IFSP São Paulo campus?"*

- **Problem:** Raw public safety records from São Paulo's Secretariat of Public Security (SSP-SP, 2022–2026) require rigorous spatial filtering, complete temporal grid construction (including zero-incident periods), and strict anti-leakage safeguards before supervised modeling can be trusted.
- **Solution:** A modular, reproducible Data Science and Machine Learning pipeline implementing vectorized Haversine geodesic sampling ($d \le 2.0\text{ km}$), causal lag feature engineering, chronological dev/test splitting, 30-seed Monte Carlo evaluation across 4 model families, non-parametric hypothesis testing (Friedman + Wilcoxon-Holm), and 2026 concept drift auditing.

### Pipeline Architecture

```mermaid
flowchart LR
    Raw[SSP-SP Open Data 2022-2026] --> Geo[Haversine 2.0 km Filter]
    Geo --> Grid[4-Block Daily Cartesian Grid]
    Grid --> Split[Chronological 85/15 Split]
    Split --> Feat[Causal Lags & Zero-Leakage Threshold]
    Feat --> MC[30-Seed Monte Carlo - 4 Classifiers]
    MC --> Stats[Friedman + Wilcoxon-Holm + 95% CI]
    Stats --> Holdout[Unseen 2026 Holdout & Concept Drift]
```

### Summary of Experimental Results

| Classifier | Mean F1-Score (30 Partitions) | 95% Confidence Interval |
| :--- | :---: | :---: |
| **Gradient Boosting** *(Co-Winner)* | `0.7307` | `[0.7254, 0.7360]` |
| **Decision Tree** *(Co-Winner)* | `0.7281` | `[0.7231, 0.7331]` |
| **Random Forest** | `0.7222` | `[0.7171, 0.7273]` |
| **Logistic Regression** | `0.6996` | `[0.6950, 0.7042]` |

- **Statistical Validation:** Friedman omnibus test rejects $H_0$ ($p = 1.0396 \times 10^{-13}$). Post-Hoc Wilcoxon-Holm confirms a statistical tie between Gradient Boosting and Decision Tree ($p_{\text{adj}} = 0.2129 > 0.05$).
- **Unseen Holdout Performance (2026):** **ROC-AUC = `0.7871`** · **Accuracy = `76.85%`**.
- **Concept Drift Audit:** Detected a **$-43.4\%$** drop in average crime volume post-2025. Full methodology, statistical analysis, and discussion are published in the scientific paper: **[docs/article.pdf](docs/article.pdf)**.

### Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Core Data & ML** | Python 3.10+, `pandas`, `numpy`, `scipy`, `scikit-learn`, `joblib` |
| **Geospatial & Visualization** | Haversine formula (WGS-84), `folium`, `matplotlib`, `seaborn` |
| **Ingestion & Notebooks** | `requests`, `tenacity`, `openpyxl`, `colorlog`, Jupyter Notebooks |
| **Testing & DevOps** | `unittest`, `pytest`, `pytest-cov`, `ruff`, Docker, GitHub Actions CI |

### Project Structure

```text
sp-crime-risk-ml-pipeline/
├── .github/workflows/ci.yml                  # Ruff lint, unittest/pytest coverage & Docker build
├── docs/
│   └── article.pdf                           # Full scientific paper (methodology, stats & drift analysis)
├── data/{raw,interim,processed}/             # Ignored locally; populated by pipeline scripts
├── models/{checkpoints,final}/               # Trained model artifacts (.pkl / .joblib)
├── modules/
│   ├── config.py                             # Paths, IFSP coordinates, env overrides & hyperparameters
│   ├── features.py                           # Haversine filter, Cartesian grid, causal lags & splits
│   ├── plots.py                              # F1 distribution, CI & confusion matrix plots
│   ├── core/                                 # Dataset file abstractions
│   ├── data/make_dataset/                    # Multithreaded SSP-SP downloader & unification
│   ├── modeling/{train,evaluation,predict}.py # Sanity checks, Monte Carlo, stats & inference
│   └── util/logging_utils.py
├── notebooks/
│   ├── 01-extracao-unificacao-dados.ipynb    # SSP-SP data extraction & unification
│   ├── 02-analise-exploratoria.ipynb         # EDA, spatial heatmaps & Cartesian grid
│   └── 03-modelagem-risco.ipynb              # End-to-end modeling & statistical evaluation
├── scripts/                                  # CLI automation & notebook runners
├── tests/
│   ├── test_features.py                      # Haversine, causal lags & chronological split tests
│   └── test_modeling.py                      # Model constructors, sanity check, Friedman & Wilcoxon tests
├── .env.example
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

### Getting Started

#### 1. Clone & Install
```bash
git clone https://github.com/Elton1466/sp-crime-risk-ml-pipeline.git
cd sp-crime-risk-ml-pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

#### 2. Run Unit Tests
```bash
make test
# or: python3 -m unittest discover -s tests -v
```

#### 3. Run the Full Experimental Pipeline
```bash
make experiments
# or: python3 scripts/run_experiments.py
```

#### 4. Running with Docker
```bash
docker build -t sp-crime-risk-ml-pipeline .
docker run --rm sp-crime-risk-ml-pipeline
```

### Academic Context & Contributors

Developed as the final project for **Introduction to Data Science** (*Introdução à Ciência de Dados — SPOINCD*) in the B.Sc. in Information Systems program at **IFSP — Campus São Paulo**, in collaboration with:

- **Andrey Gustavo Segantin dos Santos** — [GitHub (@AndreyGustavo267)](https://github.com/AndreyGustavo267) · [LinkedIn](https://linkedin.com/in/andrey-gustavo-s-dos-santos-6691a333a)
- **Elton Lima Araujo** — [GitHub (@Elton1466)](https://github.com/Elton1466) · [LinkedIn](https://www.linkedin.com/in/elton-lima-araujo/)
- **Felipe Teixeira de Lima** — [GitHub (@felipeteixeiradelima)](https://github.com/felipeteixeiradelima) · [LinkedIn](https://linkedin.com/in/felipe-teixeira-de-lima)
- **João Gustavo dos Santos** — [GitHub (@joaogust)](https://github.com/joaogust) · [LinkedIn](https://linkedin.com/in/joao-gustavo-dos-santos)

*Original academic team repository:* [felipeteixeiradelima/spoincd-projeto-final](https://github.com/felipeteixeiradelima/spoincd-projeto-final). This portfolio version preserves full Git commit history while adding UTF-8 dependency packaging, Docker, CI/CD, and bilingual documentation.

### AI Assistance Note

AI coding tools were used as a development assistant during repository standardization, dependency/CI setup, and bilingual documentation. All modeling decisions, statistical validations, and code reviews were conducted and verified by the authors.

### License & Contact

Licensed under the [MIT License](LICENSE).  
**Portfolio Maintainer:** Elton Lima Araujo · [LinkedIn](https://www.linkedin.com/in/elton-lima-araujo/) · [Email](mailto:eltonlimaaraujo@outlook.com) · [Portfolio](https://portfolio-elton-araujo.vercel.app/)

---

## 🇧🇷 Português

### Questão de Pesquisa & Visão Geral

> *"Dada uma determinada janela de horário em um dia específico, é possível prever/classificar o nível de risco de ocorrências criminais (Alto/Baixo) no entorno do campus do IFSP-SPO?"*

- **Problema:** Os boletins públicos da Secretaria de Segurança Pública de São Paulo (SSP-SP, 2022–2026) exigem filtragem geoespacial rigorosa, construção de grade temporal completa (incluindo turnos sem ocorrências) e proteção estrita contra *target leakage* antes de qualquer modelagem preditiva.
- **Solução:** Pipeline modular e reproduzível de Ciência de Dados e Machine Learning com amostragem geodésica de Haversine ($d \le 2{,}0\text{ km}$), engenharia de *lags* causais, divisão cronológica treino/teste, replicação Monte Carlo em 30 sementes para 4 famílias de classificadores, testes estatísticos não paramétricos (Friedman + Wilcoxon-Holm) e auditoria de *concept drift* em 2026.

### Síntese dos Resultados Experimentais

| Classificador | F1-Score Médio (30 Partições) | Intervalo de Confiança (95%) |
| :--- | :---: | :---: |
| **Gradient Boosting** *(Empate Técnico)* | `0,7307` | `[0,7254; 0,7360]` |
| **Decision Tree** *(Empate Técnico)* | `0,7281` | `[0,7231; 0,7331]` |
| **Random Forest** | `0,7222` | `[0,7171; 0,7273]` |
| **Logistic Regression** | `0,6996` | `[0,6950; 0,7042]` |

- **Validação Estatística:** Teste omnibus de Friedman rejeita $H_0$ ($p = 1{,}0396 \times 10^{-13}$); teste Post-Hoc de Wilcoxon-Holm confirma empate técnico entre Gradient Boosting e Decision Tree ($p_{\text{ajustado}} = 0{,}2129 > 0{,}05$).
- **Generalização em Dados Não Vistos (2026):** **ROC-AUC = `0,7871`** · **Acurácia = `76,85%`**.
- **Concept Drift:** Queda de **$-43{,}4\%$** no volume criminal médio no período pós-2025. A metodologia completa, testes estatísticos e discussão dos resultados estão disponíveis no artigo científico: **[docs/article.pdf](docs/article.pdf)**.

### Como Executar Localmente

```bash
git clone https://github.com/Elton1466/sp-crime-risk-ml-pipeline.git
cd sp-crime-risk-ml-pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Executar testes unitários
make test

# Executar o pipeline experimental completo
make experiments
```

### Executar com Docker

```bash
docker build -t sp-crime-risk-ml-pipeline .
docker run --rm sp-crime-risk-ml-pipeline
```

### Contexto Acadêmico & Equipe

Projeto final da disciplina **Introdução à Ciência de Dados (SPOINCD)** do curso de Bacharelado em Sistemas de Informação do **IFSP — Campus São Paulo**, desenvolvido em conjunto com:

- **Andrey Gustavo Segantin dos Santos** — [GitHub (@AndreyGustavo267)](https://github.com/AndreyGustavo267) · [LinkedIn](https://linkedin.com/in/andrey-gustavo-s-dos-santos-6691a333a)
- **Elton Lima Araujo** — [GitHub (@Elton1466)](https://github.com/Elton1466) · [LinkedIn](https://www.linkedin.com/in/elton-lima-araujo/)
- **Felipe Teixeira de Lima** — [GitHub (@felipeteixeiradelima)](https://github.com/felipeteixeiradelima) · [LinkedIn](https://linkedin.com/in/felipe-teixeira-de-lima)
- **João Gustavo dos Santos** — [GitHub (@joaogust)](https://github.com/joaogust) · [LinkedIn](https://linkedin.com/in/joao-gustavo-dos-santos)

*Repositório acadêmico original da equipe:* [felipeteixeiradelima/spoincd-projeto-final](https://github.com/felipeteixeiradelima/spoincd-projeto-final). Esta versão de portfólio preserva integralmente o histórico de commits da equipe e adiciona padronização de dependências em UTF-8, Docker, CI/CD e documentação bilíngue.

### Nota sobre Uso de IA

Ferramentas de IA foram utilizadas como apoio na padronização do repositório, configuração de dependências/CI e elaboração da documentação bilíngue. Todas as decisões de modelagem, validações estatísticas e revisões de código foram conduzidas e verificadas pelos autores.

### Licença & Contato

Distribuído sob a licença [MIT](LICENSE).  
**Responsável pelo portfólio:** Elton Lima Araujo · [LinkedIn](https://www.linkedin.com/in/elton-lima-araujo/) · [E-mail](mailto:eltonlimaaraujo@outlook.com) · [Portfólio](https://portfolio-elton-araujo.vercel.app/)

---

<div align="center">

[↑ Back to Top / Voltar ao topo](#sp-crime-risk-ml-pipeline)

</div>
