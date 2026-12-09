<div align="center">

# SP Crime Risk ML Pipeline

**Pipeline modular de Machine Learning geoespacial para estimar janelas de risco criminal no entorno do IFSP São Paulo usando dados públicos da SSP-SP, validação temporal sem vazamento, testes estatísticos não paramétricos e auditoria de concept drift.**

[![CI](https://img.shields.io/github/actions/workflow/status/Elton1466/sp-crime-risk-ml-pipeline/ci.yml?style=flat-square&label=CI)](https://github.com/Elton1466/sp-crime-risk-ml-pipeline/actions)
[![Artigo Científico](https://img.shields.io/badge/Artigo_Científico-PDF-B42318?style=flat-square&logo=adobeacrobatreader&logoColor=white)](docs/article.pdf)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Non--Root-2496ED?style=flat-square&logo=docker&logoColor=white)](#execução-com-docker)
[![Licença: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

*Read in English: [README.md](README.md)*

</div>

---

## 1. Visão Geral

O **SP Crime Risk ML Pipeline** responde à seguinte questão aplicada de ciência de dados:

> *"Dada uma janela de 6 horas em uma data específica, é possível classificar o nível de risco criminal urbano (`HIGH RISK` / `LOW RISK`) em um raio geodésico de 2,0 km no entorno do campus São Paulo do IFSP?"*

O projeto realiza a ingestão de boletins públicos da Secretaria de Segurança Pública de São Paulo (SSP-SP, 2022–2026), reconstrói grades temporais completas (incluindo turnos sem ocorrências), gera variáveis temporais estritamente causais, compara quatro famílias de classificadores supervisionados via testes estatísticos formais, audita *concept drift* pós-2025 e exporta o modelo serializado (`.joblib` + `model_metadata.json` com checksum SHA-256) acessível pela CLI instalável `sp-crime-risk`.

---

## 2. Definição do Problema

Planilhas brutas da SSP-SP não podem ser submetidas diretamente a modelos supervisionados sem introduzir vieses e vazamento de dados:

1. **Ruído espacial e coordenadas inválidas:** Registros estaduais contêm coordenadas nulas ou fora de faixa que precisam ser filtradas geodesicamente ao redor do campus (`-23.5237759, -46.624897`).
2. **Viés de sobrevivência:** As planilhas registram apenas turnos em que houve ocorrências; janelas seguras com zero crimes só existem após a reconstrução de uma grade cartesiana completa `(data × 4 blocos horários)`.
3. **Horários incertos (~40,48% no raio de 2,0 km):** Registros marcados como `EM HORA INCERTA` não podem ser alocados arbitrariamente a um turno sem distorcer a sazonalidade; por isso são auditados e excluídos da contagem por janela.
4. **Vazamento de alvo e autocorrelação temporal:** Calcular a mediana de risco sobre todo o conjunto vaza o futuro para o treino, e divisões aleatórias em séries com *lags* (`t-1`, `t-4`, média móvel de 7 dias) vazam autocorrelação entre turnos adjacentes.

---

## 3. Principais Funcionalidades

- **Ingestão com verificação TLS e escrita atômica:** Download das planilhas anuais da SSP-SP com verificação de certificado ativa (`verify=True`, suporte a `--ca-bundle`), retentativas inteligentes via `tenacity` (sem repetir HTTP 404), concorrência opcional controlada (`--max-workers`) e gravação atômica (`os.replace`).
- **Engenharia geoespacial e causal:** Filtro geodésico de Haversine vetorizado (`<= 2,0 km`, WGS-84), grade cartesiana de 4 turnos (`MADRUGADA`, `MANHÃ`, `TARDE`, `NOITE`), indicador de período letivo do IFSP, *one-hot encoding* determinístico com 4 colunas fixas e *lags* estritamente causais via `.shift(1)`.
- **Particionamento e validação sem vazamento:** Divisão cronológica 85/15 estável preservando a ordem intra-diária dos turnos, limiar da mediana calculado exclusivamente no conjunto de desenvolvimento, validação cruzada temporal bloqueada (`TimeSeriesSplit` com `gap=4` como padrão) e suporte a `--cv-strategy montecarlo` para reproduzir o artigo acadêmico original.
- **Avaliação estatística formal e auditoria de drift:** Comparação entre `Logistic Regression`, `Decision Tree`, `Random Forest` e `Gradient Boosting` com intervalos de confiança de 95% (Student-$t$), teste omnibus de Friedman, Wilcoxon pareado com correção de Holm-Bonferroni, baseline `DummyClassifier` e métricas quantitativas de *concept drift*.
- **Modo offline sintético e CLI de inferência verificada:** Flag `--synthetic` para execução ponta a ponta sem baixar arquivos externos, além de manifesto `model_metadata.json` (schema de features, limiar, versão do `scikit-learn` e checksum SHA-256) validado na inferência.

---

## 4. Stack Tecnológica

| Camada | Tecnologias |
| :--- | :--- |
| **Dados & ML** | Python 3.10+, `pandas`, `numpy`, `scipy`, `scikit-learn`, `joblib` |
| **Ingestão & Logs** | `requests`, `tenacity`, `openpyxl`, `colorlog` |
| **Visualização & EDA** | `matplotlib`, `seaborn`, `folium` *(extra opcional `[notebooks]`)* |
| **Qualidade, CI & Entrega** | `pyproject.toml`, `pytest`, `pytest-cov`, `ruff`, `mypy`, Docker (non-root), GitHub Actions |

---

## 5. Arquitetura

```mermaid
flowchart LR
    Raw["SSP-SP XLSX (TLS + I/O Atômico)"] --> Unify["Unificador CSV Multi-Aba"]
    Unify --> Filter["Haversine <= 2,0 km e Grade 4 Turnos"]
    Filter --> Feat["Lags Causais (.shift(1)) e Dummies Fixas"]
    Feat --> Split["Split Cronológico Estável 85/15"]
    Split --> Thresh["Limiar Mediana Somente no Dev"]
    Thresh --> CV["TimeSeriesSplit Bloqueado (gap=4) / Monte Carlo"]
    CV --> Stats["IC 95% + Friedman + Wilcoxon-Holm"]
    Stats --> Holdout["Holdout Futuro e Auditoria de Concept Drift"]
    Holdout --> Export["Modelo (.joblib) + Manifesto (SHA-256) + CLI Predict"]
```

---

## 6. Instalação

```bash
git clone https://github.com/Elton1466/sp-crime-risk-ml-pipeline.git
cd sp-crime-risk-ml-pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Extras opcionais para notebooks exploratórios (`folium`, `jupyter`):

```bash
pip install -e ".[notebooks]"
```

O arquivo `.env` é carregado automaticamente por `modules/config.py` sem sobrescrever variáveis já definidas no ambiente.

---

## 7. Como Usar

### Verificação Rápida Offline (Dataset Sintético)

```bash
sp-crime-risk train --synthetic --synthetic-days 240 --iterations 5
sp-crime-risk predict --date 2026-05-12 --period TARDE --lag-1 5 --lag-4 4 --rolling-7d 3.5 --json
```

### Pipeline Completo com Dados Oficiais da SSP-SP

```bash
# 1. Baixar planilhas anuais oficiais da SSP-SP (2022 -> ano atual)
sp-crime-risk download --initial-year 2022 --max-workers 2

# 2. Unificar abas semestrais em data/interim/SPDadosCriminais_Unificado.csv
sp-crime-risk unify

# 3. Filtrar no raio de 2,0 km do IFSP-SPO, gerar grade e variáveis causais
sp-crime-risk preprocess

# 4. Executar validação temporal sem vazamento (padrão) ou protocolo Monte Carlo do artigo
sp-crime-risk train --cv-strategy timeseries
# Protocolo legado do artigo científico:
sp-crime-risk train --cv-strategy montecarlo --iterations 30 --save-checkpoints

# 5. Consultar predição de risco para uma janela de 6 horas
sp-crime-risk predict --date 2026-05-12 --period TARDE --lag-1 5 --lag-4 4 --rolling-7d 3.5
```

### Execução com Docker

A imagem instala apenas dependências de runtime e executa como usuário não-root (`uid=10001`):

```bash
docker build -t sp-crime-risk-ml-pipeline .
docker run --rm sp-crime-risk-ml-pipeline
```

---

## 8. Resultados Publicados (`docs/article.pdf` — SSP-SP 2022–2026)

Resultados publicados no artigo científico sob o protocolo original de 30 partições Monte Carlo (`--cv-strategy montecarlo`):

| Classificador | F1-Score Médio (30 Partições) | Intervalo de Confiança (95%) |
| :--- | :---: | :---: |
| **Gradient Boosting** *(Co-Vencedor)* | `0.7307` | `[0.7254, 0.7360]` |
| **Decision Tree** *(Co-Vencedor)* | `0.7281` | `[0.7231, 0.7331]` |
| **Random Forest** | `0.7222` | `[0.7171, 0.7273]` |
| **Logistic Regression** | `0.6996` | `[0.6950, 0.7042]` |

- **Teste de Friedman:** rejeita $H_0$ ($p = 1{,}0396 \times 10^{-13}$).
- **Wilcoxon-Holm pós-hoc:** empate estatístico entre Gradient Boosting e Decision Tree ($p_{\text{adj}} = 0{,}2129 > 0{,}05$).
- **Holdout não visto (2026):** **ROC-AUC = `0.7871`**, **Acurácia = `76,85%`**, com **$-43{,}4\%$** de queda no volume médio criminal pós-2025 (*concept drift*).
- *Nota metodológica:* Na versão `v2.0.0`, `TimeSeriesSplit` bloqueado (`gap=4`) passou a ser a estratégia padrão para evitar vazamento de autocorrelação temporal em séries com *lags*, mantendo `--cv-strategy montecarlo` para reprodutibilidade do artigo.

---

## 9. Testes e Qualidade

```bash
ruff check modules scripts tests
mypy modules
pytest --cov=modules --cov-report=term-missing --cov-fail-under=80
```

Todos os testes rodam 100% offline com dados sintéticos, planilhas temporárias e mocks HTTP.

---

## 10. Limitações Conhecidas

- **Subnotificação horária (~40,48%):** Boletins registrados como `EM HORA INCERTA` são descartados na contagem por janela de 6 horas, fazendo das contagens modeladas um limite inferior da criminalidade real.
- **Concept drift acentuado (2026):** A queda de `-43,4%` no volume criminal exige recalibração periódica do limiar e retreinamento contínuo em cenários operacionais.
- **Escopo de um campus:** Coordenadas, raio (2,0 km) e calendário letivo padrão referem-se ao IFSP São Paulo.
- **Disponibilidade externa de dados:** As planilhas oficiais `.xlsx` dependem do portal público da SSP-SP e não são versionadas no Git; utilize `--synthetic` para validação offline.
- **Desserialização confiável:** `joblib.load` utiliza `pickle`; carregue apenas artefatos confiáveis validados pelo SHA-256 em `model_metadata.json`.

---

## 11. Autoria e Contexto Acadêmico

Desenvolvido originalmente como projeto final de **Introdução à Ciência de Dados (SPOINCD)** no Bacharelado em Sistemas de Informação do **IFSP — Campus São Paulo**, por:

- **Andrey Gustavo Segantin dos Santos** — [GitHub (@AndreyGustavo267)](https://github.com/AndreyGustavo267) · [LinkedIn](https://linkedin.com/in/andrey-gustavo-s-dos-santos-6691a333a)
- **Elton Lima Araujo** — [GitHub (@Elton1466)](https://github.com/Elton1466) · [LinkedIn](https://www.linkedin.com/in/elton-lima-araujo/)
- **Felipe Teixeira de Lima** — [GitHub (@felipeteixeiradelima)](https://github.com/felipeteixeiradelima) · [LinkedIn](https://linkedin.com/in/felipe-teixeira-de-lima)
- **João Gustavo dos Santos** — [GitHub (@joaogust)](https://github.com/joaogust) · [LinkedIn](https://linkedin.com/in/joao-gustavo-dos-santos)

*Repositório acadêmico original:* [felipeteixeiradelima/spoincd-projeto-final](https://github.com/felipeteixeiradelima/spoincd-projeto-final). O histórico completo de commits foi preservado.

**Mantenedor da Evolução de Engenharia (`v2.0.0`) — Elton Lima Araujo:** Responsável pela refatoração e endurecimento pós-disciplina: correção da verificação TLS (`CWE-295`), escrita atômica, alinhamento de contratos entre ingestão e pré-processamento, validação temporal bloqueada (`TimeSeriesSplit`, `gap=4`), split cronológico estável, manifesto `model_metadata.json` com verificação SHA-256, CLI instalável `sp-crime-risk` com modo `--synthetic`, expansão da suíte de testes (`>= 80%` de cobertura no CI), Ruff + Mypy, container Docker non-root e documentação bilíngue.

Licenciado sob a [Licença MIT](LICENSE). · [LinkedIn](https://www.linkedin.com/in/elton-lima-araujo/) · [Email](mailto:eltonlimaaraujo@outlook.com) · [Portfólio](https://portfolio-elton-araujo.vercel.app/)
