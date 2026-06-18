# MLOps Churn Pipeline

**An end-to-end, production-shaped machine-learning pipeline for customer-churn prediction — built to run anywhere with zero external infrastructure.**

[![CI](https://github.com/OWNER/mlops-churn-pipeline/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Serving: FastAPI](https://img.shields.io/badge/serving-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Why this project](#why-this-project)
- [Architecture](#architecture)
- [Project layout](#project-layout)
- [Requirements](#requirements)
- [Quickstart](#quickstart)
- [Usage](#usage)
  - [Scoring from the CLI](#scoring-from-the-cli)
  - [Scoring via the API](#scoring-via-the-api)
  - [Feature schema](#feature-schema)
- [Data drift monitoring](#data-drift-monitoring)
- [Experiment tracking](#experiment-tracking)
- [Docker](#docker)
- [Testing](#testing)
- [Continuous integration](#continuous-integration)
- [License](#license)

---

## Overview

This repository demonstrates the **complete MLOps loop** for a binary
classification problem (will a telecom customer churn?). It covers every stage a
real ML system needs — data, training, evaluation, tracking, monitoring, serving,
testing, and CI — while staying small enough to read in one sitting and run with a
single command.

Everything works **out of the box with no cloud accounts, databases, or secrets**.
MLflow and Docker are optional: the code detects what's available and degrades
gracefully.

| Stage | Tool / approach | Entry point |
| --- | --- | --- |
| Data generation | Seeded synthetic dataset (NumPy) | `src/generate_data.py` |
| Training | `GradientBoostingClassifier` (scikit-learn) | `src/train.py` |
| Experiment tracking | JSONL log, mirrors to MLflow if installed | `src/tracking.py` |
| Drift monitoring | Population Stability Index (PSI) | `src/drift.py` |
| Serving | FastAPI REST service | `api/main.py` |
| Shared scoring | One code path for API + CLI + tests | `src/predict.py` |
| Tests | `unittest` suite | `tests/test_pipeline.py` |
| CI | GitHub Actions | `.github/workflows/ci.yml` |

---

## Why this project

- **Reproducible** — fixed random seeds mean data, training, and metrics are
  identical on every run and every machine.
- **No infrastructure required** — runs fully offline; nothing to provision.
- **Single source of truth for scoring** — the API, the CLI, and the tests all
  call the same `predict_one()` function, so they can never drift apart.
- **MLflow-ready** — install MLflow and you get the real tracking UI for free,
  with no code changes.
- **Monitoring built in** — drift detection is a first-class step, not an
  afterthought.

---

## Architecture

```mermaid
flowchart LR
    A[generate_data.py] -->|churn_train.csv| B[train.py]
    A -->|churn_live.csv| D[drift.py]
    B -->|churn_model.joblib| P[predict.py]
    B -->|run record| T[(mlruns/runs.jsonl)]
    B -.->|optional| M[(MLflow UI)]
    P --> API[FastAPI /predict]
    P --> CLI[CLI predict.py]
    P --> TEST[tests]
    D -->|drift.json| R[(reports/)]
```

**Flow:** synthetic data is generated → a model is trained, evaluated on a holdout
split, and saved as a versioned bundle (model + feature order + AUC) → the bundle
is served through the API/CLI → a separate drifted "live" dataset is scored by the
PSI monitor to flag distribution shift.

---

## Project layout

```
.
├── api/
│   └── main.py            # FastAPI scoring service (/health, /predict)
├── src/
│   ├── generate_data.py   # seeded synthetic train + drifted live datasets
│   ├── train.py           # train model, log run, save versioned bundle
│   ├── predict.py         # shared scoring logic (API + CLI + tests)
│   ├── drift.py           # PSI-based data-drift report
│   └── tracking.py        # minimal JSONL tracker, mirrors to MLflow if present
├── tests/
│   └── test_pipeline.py   # unittest suite (data, drift, prediction)
├── data/                  # generated CSVs              (gitignored)
├── models/                # trained model bundle        (gitignored)
├── mlruns/                # experiment logs             (gitignored)
├── reports/               # drift.json                  (gitignored)
├── .github/workflows/ci.yml
├── Dockerfile             # trains at build time, serves the API
├── docker-compose.yml
├── requirements.txt
├── run.sh                 # one-shot: data → train → test → drift → predict
└── LICENSE
```

---

## Requirements

- **Python 3.11+**
- Install dependencies:

  ```bash
  pip install -r requirements.txt
  ```

Core libraries: `pandas`, `numpy`, `scikit-learn`, `joblib`. Serving adds
`fastapi`, `uvicorn`, `pydantic`. MLflow is optional (commented in
`requirements.txt`).

---

## Quickstart

Run the entire pipeline — data, training, tests, drift, and a sample prediction —
with one command:

```bash
./run.sh
```

<details>
<summary>Prefer to run each step yourself?</summary>

```bash
# 1. Generate the train + live datasets
python3 src/generate_data.py

# 2. Train the model (logs metrics to mlruns/runs.jsonl)
python3 src/train.py

# 3. Run the test suite
python3 -m unittest discover -s tests -v

# 4. Check for data drift (PSI: train vs. live)
python3 src/drift.py
```

</details>

A successful training run prints something like:

```
[tracking] logged run 'gbm': {'roc_auc': 0.768, 'f1': 0.3784}
ROC-AUC=0.7680  F1=0.3784  -> saved models/churn_model.joblib
```

---

## Usage

### Scoring from the CLI

```bash
python3 src/predict.py '{"tenure":2,"monthly_charges":99,"contract":0,"tech_support":0,"senior":1}'
```

```json
{
  "input": { "tenure": 2, "monthly_charges": 99, "contract": 0, "tech_support": 0, "senior": 1 },
  "prediction": { "churn_probability": 0.6763, "churn": 1, "model_auc": 0.768 }
}
```

### Scoring via the API

Start the server:

```bash
uvicorn api.main:app --reload --port 8000
```

Send a request:

```bash
curl -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure":2,"monthly_charges":99,"contract":0,"tech_support":0,"senior":1}'
```

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | GET | Liveness check → `{"status": "ok"}` |
| `/predict` | POST | Score one customer (see schema below) |
| `/docs` | GET | Interactive Swagger UI |

### Feature schema

| Field             | Type  | Meaning                                               |
| ----------------- | ----- | ----------------------------------------------------- |
| `tenure`          | int   | Months the customer has been active                   |
| `monthly_charges` | float | Monthly bill amount                                   |
| `contract`        | int   | `0` = month-to-month, `1` = one year, `2` = two year  |
| `tech_support`    | int   | `0` = no, `1` = yes                                   |
| `senior`          | int   | `0` = no, `1` = senior citizen                        |

Response fields: `churn_probability` (0–1), `churn` (0/1 at a 0.5 threshold),
`model_auc` (holdout ROC-AUC of the loaded model).

---

## Data drift monitoring

`src/drift.py` compares the live feature distribution against training using the
**Population Stability Index (PSI)**. The conventional reading: `< 0.1` stable,
`0.1–0.25` moderate, `> 0.25` significant drift to investigate. Results are
written to `reports/drift.json`.

```
Population Stability Index (PSI) by feature:
  tenure              0.994  <-- DRIFT
  monthly_charges     0.348  <-- DRIFT
  contract            0.003
  tech_support        0.001
  senior              0.002

Drifted features: ['tenure', 'monthly_charges']  -> reports/drift.json
```

The synthetic "live" dataset is intentionally shifted (older tenure, higher
charges) so the monitor has real drift to surface.

---

## Experiment tracking

Out of the box, every training run is appended to `mlruns/runs.jsonl` with its
params and metrics — no setup required.

To also get the full **MLflow UI**, uncomment `mlflow` in `requirements.txt`,
install it, retrain, and launch:

```bash
pip install mlflow
python3 src/train.py
mlflow ui            # then open http://localhost:5000
```

No code changes needed — `src/tracking.py` automatically mirrors to MLflow when
it's importable.

---

## Docker

The image generates data and trains the model **at build time**, so the container
ships ready to serve:

```bash
docker compose up --build
```

The API is then available at `http://localhost:8000` (try `/docs`). A
`.dockerignore` keeps host-generated artifacts (`mlruns/`, `models/`, `data/`)
out of the build so the image always trains a fresh model.

---

## Testing

```bash
python3 -m unittest discover -s tests -v
```

The suite covers dataset shape/labels, that drift actually shifts the
distribution (PSI sanity), that PSI is ~0 for identical distributions, and that
`predict_one` returns a valid probability when a trained model is present.

---

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and on pull requests:

1. Install dependencies
2. Generate data and train the model
3. Run the test suite
4. Execute the drift check

---

## License

Released under the [MIT License](LICENSE).
