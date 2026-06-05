# 🔧 Predictive Maintenance System

> **An end-to-end machine learning system for industrial motor failure prediction** — from synthetic data generation through REST API serving, powered by Random Forest and XGBoost classifiers with a 4-tier risk stratification engine.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-orange)](https://xgboost.readthedocs.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📋 Table of Contents

1. [Project Overview & Value Proposition](#1-project-overview--value-proposition)
2. [Architecture & Tech Stack](#2-architecture--tech-stack)
3. [Key Features & Deep Dive](#3-key-features--deep-dive)
4. [Prerequisites & Installation Guide](#4-prerequisites--installation-guide)
5. [Usage Guide & Code Examples](#5-usage-guide--code-examples)
6. [API Endpoint Reference](#6-api-endpoint-reference)
7. [Development & Testing](#7-development--testing)
8. [Contributing Guidelines](#8-contributing-guidelines)
9. [Roadmap](#9-roadmap)

---

## 1. Project Overview & Value Proposition

### What This Project Does

The **Predictive Maintenance System** is a production-ready machine learning pipeline that monitors industrial motor health in real time and predicts equipment failures **before they happen**. By continuously analyzing six key sensor signals — temperature, vibration, pressure, operating hours, RPM, and current draw — the system outputs a calibrated failure probability alongside a human-readable risk tier (LOW / MEDIUM / HIGH / CRITICAL), enabling maintenance teams to act with surgical precision rather than on fixed schedules.

### The Problem It Solves

Traditional maintenance strategies fall into two expensive traps:

- **Reactive maintenance** — teams fix equipment after it breaks, resulting in costly unplanned downtime, collateral damage, and safety incidents.
- **Time-based preventive maintenance** — components are replaced on a fixed calendar schedule regardless of actual wear, wasting money on healthy parts while still missing early-onset failures.

Predictive maintenance solves both problems. Studies from the U.S. Department of Energy estimate it reduces maintenance costs by **25–30%**, cuts unplanned downtime by **70–75%**, and extends machinery lifespan significantly. This project delivers that capability as a modular, API-first system that any engineering team can integrate into existing industrial dashboards, SCADA systems, or IoT telemetry pipelines.

### Target Audience

| Audience | How They Use This System |
|---|---|
| **ML / Data Engineers** | Extend the training pipeline, add new features, swap in newer models |
| **Backend Engineers** | Integrate the FastAPI endpoints into industrial dashboards or alert systems |
| **DevOps / SRE Teams** | Containerize and deploy the API; hook `/health` into monitoring stacks |
| **Researchers / Students** | Study a complete, well-structured ML pipeline with data generation included |

### Why Built This Way

The project is intentionally designed as a **layered, decoupled pipeline** — each Python module owns exactly one concern (generation → preprocessing → training → inference → serving). This separation makes every stage independently testable, replaceable, and deployable. The choice to include a synthetic data generator means anyone can reproduce results from zero, without proprietary sensor datasets.

---

## 2. Architecture & Tech Stack

### System Design Overview

```
┌─────────────────────────────────────────────────────────┐
│                    DATA LAYER                           │
│  data_generation.py → data/synthetic_data.csv           │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│                PREPROCESSING LAYER                      │
│  preprocessing.py                                       │
│  clean → engineer features → split → scale              │
│  Outputs: X_train, X_test, y_train, y_test, scaler.pkl  │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│                 TRAINING LAYER                          │
│  train_model.py                                         │
│  RandomForest + XGBoost → CV → best_model.pkl           │
│  Outputs: random_forest.pkl, xgboost_model.pkl,         │
│           best_model.pkl, model_meta.json               │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│                EVALUATION LAYER                         │
│  evaluate.py → reports/figures/ (ROC, CM, PR, FI plots) │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│                INFERENCE LAYER                          │
│  predict.py → predict_failure() / batch_predict()       │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│                  API LAYER                              │
│  app.py (FastAPI) → POST /predict, POST /predict/batch  │
│                      GET /health, GET /model/info       │
└─────────────────────────────────────────────────────────┘
```

### Technology Choices & Rationale

| Technology | Version | Role | Why Chosen |
|---|---|---|---|
| **Python** | 3.9+ | Core runtime | Dominant ML ecosystem; wide library support |
| **pandas** | ≥2.0.0 | Data wrangling | Best-in-class tabular data manipulation with time-series support |
| **NumPy** | ≥1.24.0 | Numerical ops | Underpins all array-level feature transformations |
| **scikit-learn** | ≥1.3.0 | ML pipeline primitives | `StandardScaler`, `StratifiedKFold`, `RandomForestClassifier`, metrics |
| **XGBoost** | ≥2.0.0 | Gradient boosting model | State-of-the-art on tabular data; built-in class imbalance handling via `scale_pos_weight` |
| **FastAPI** | ≥0.110.0 | REST API framework | Async-native, auto-generates OpenAPI docs, Pydantic validation built in |
| **Pydantic** | ≥2.0.0 | Request/response schemas | Runtime type safety with field-level validation (ranges, required fields) |
| **Uvicorn** | ≥0.27.0 | ASGI server | Production-grade async server for FastAPI |
| **joblib** | ≥1.3.0 | Model serialization | Efficient pickle replacement; handles large NumPy arrays inside sklearn objects |
| **Matplotlib / Seaborn** | ≥3.7 / ≥0.12 | Evaluation plots | Publication-quality diagnostic charts (ROC, PR, feature importance) |

---

## 3. Key Features & Deep Dive

### 🔬 Synthetic Sensor Data Generation (`data_generation.py`)

The data generator creates statistically realistic motor telemetry by modeling **two distinct operational regimes** independently: a normal distribution centred at healthy operating baselines (temperature µ=65°C, vibration µ=2.5 mm/s, RPM µ=1480) and a degraded-condition distribution with elevated means (temperature µ=92°C, vibration µ=7.5 mm/s) reflecting pre-failure motor behaviour. After sampling, Gaussian sensor noise is superimposed (σ=0.5°C temperature noise, σ=0.1 mm/s vibration noise) to mimic real ADC quantisation error. A 0.5% random `NaN` mask is injected into sensor columns to simulate dropped telemetry packets — a critical real-world scenario the downstream cleaning step must handle. The generator supports configurable sample counts, class imbalance ratios (default 15% failure rate), and reproducible seeds.

### 🧹 Intelligent Preprocessing Pipeline (`preprocessing.py`)

The preprocessing module executes a four-stage pipeline:

- **Missing Value Imputation** — median imputation per sensor column, chosen over mean because sensor distributions can be skewed by fault events, making the median a more robust central estimate.
- **Outlier Filtering** — physics-based bounds (e.g., temperature must be 20–150°C, RPM > 0) remove rows with sensor malfunction rather than propagating corrupt readings into model training.
- **Feature Engineering** — six derived features are computed per-motor using `groupby` + `rolling` windows: 5-reading rolling means for temperature and vibration (capturing gradual thermal/mechanical drift), lag-1 features for both (detecting sudden step changes), a temperature-to-vibration ratio (a classical bearing degradation indicator), and an operating-hours × RPM product as a cumulative mechanical load proxy.
- **Stratified Train/Test Split + Scaling** — an 80/20 stratified split preserves class ratios in both partitions; `StandardScaler` is fit only on the training set and persisted via joblib to prevent data leakage at inference time.

### 🤖 Dual-Model Training with Automatic Selection (`train_model.py`)

Two classifiers are trained in parallel:

- **Random Forest** (300 trees, `max_depth=10`, `class_weight='balanced'`) — the ensemble's variance reduction makes it robust to noisy sensor readings. `class_weight='balanced'` automatically up-weights the minority failure class, avoiding the accuracy paradox on imbalanced data.
- **XGBoost** (400 estimators, `learning_rate=0.05`, `subsample=0.8`) — uses `scale_pos_weight` computed from the training set ratio, sub-sampling for regularization, and column sub-sampling for feature diversity. The lower learning rate with more trees produces a better-calibrated probability output.

Both models undergo **5-fold stratified cross-validation** reporting mean ± std for ROC-AUC, F1, Precision, and Recall. The model achieving the higher test-set ROC-AUC is automatically promoted to `best_model.pkl` and is the one served by the API. All metadata (winning model name, feature column order, per-model AUC, CV scores) is written to `model_meta.json` — the single source of truth at inference time.

### 📊 Comprehensive Evaluation Suite (`evaluate.py`)

The evaluation module generates **six diagnostic plots** saved to `reports/figures/`: styled confusion matrices for each model, overlaid ROC curves with AUC annotations, Precision-Recall curves (critical for imbalanced datasets where ROC can be overly optimistic), feature importance bar charts for the top 12 features of each model, and predicted probability histograms split by true label to reveal model calibration quality. All plots use a consistent style sheet with whitespace spines removed and a `#f8f9fa` background for readability.

### ⚡ Real-Time Inference with Risk Stratification (`predict.py`)

At inference, single-point engineered features that normally require historical windows (rolling means, lag values) are approximated using the current reading itself (`temp_rolling_mean ≈ temperature_C`) and a 1% dampening factor for lag features. This stateless approximation is a deliberate design trade-off enabling the API to operate without maintaining per-motor state, while still providing a representative feature vector. The raw probability output is mapped to a **4-tier risk scale**: LOW (<30%), MEDIUM (30–60%), HIGH (60–80%), CRITICAL (>80%) — thresholds calibrated to match typical maintenance escalation workflows.

### 🌐 Production-Ready REST API (`app.py`)

The FastAPI application uses the `lifespan` context manager to load model artifacts exactly once at startup and hold them in module-level globals — eliminating per-request I/O overhead. All request bodies are validated by Pydantic schemas with field-level bounds (e.g., `temperature_C` is constrained to 0–200°C), returning structured 422 errors for invalid inputs before any model code is invoked. CORS middleware is configured to allow all origins, making the API immediately consumable from browser-based dashboards. The `/predict/batch` endpoint processes lists of readings in a single call, reducing HTTP round-trip overhead for fleet monitoring scenarios.

---

## 4. Prerequisites & Installation Guide

### Prerequisites

- **Python 3.9 or higher** (3.11 recommended for performance)
- **pip** package manager
- **Git**
- 1 GB free disk space (for dependencies and generated model artifacts)

### Step-by-Step Setup

**Step 1 — Clone the repository**
```bash
git clone https://github.com/wittyswayam/predictive_maintenance.git
cd predictive_maintenance
```

**Step 2 — Create and activate a virtual environment**
```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Step 3 — Install dependencies**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Step 4 — Generate synthetic training data**
```bash
python data_generation.py
# Creates: data/synthetic_data.csv (5,000 rows, 15% failure rate)
```

**Step 5 — Train the models**
```bash
python train_model.py
# Creates: models/random_forest.pkl
#          models/xgboost_model.pkl
#          models/best_model.pkl
#          models/scaler.pkl
#          models/model_meta.json
```

**Step 6 — (Optional) Run evaluation and generate plots**
```bash
python evaluate.py
# Creates: reports/figures/*.png
```

**Step 7 — Start the API server**
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
# API available at: http://localhost:8000
# Interactive docs at: http://localhost:8000/docs
```

### Troubleshooting Common Setup Errors

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'xgboost'` | XGBoost not installed | `pip install xgboost>=2.0.0` |
| `FileNotFoundError: Model not found at 'models/best_model.pkl'` | API started before training | Run `python train_model.py` first |
| `503 Service Unavailable` on `/predict` | Model failed to load at startup | Check console for `[API] WARNING` messages |
| `ValueError` in preprocessing | CSV missing expected columns | Regenerate data with `python data_generation.py` |
| Port 8000 already in use | Another process on port 8000 | Use `--port 8001` or `lsof -ti:8000 \| xargs kill` |

> **Note:** No environment variables are required for local development. The system uses relative paths from the project root. For containerized deployments, override `MODEL_DIR`, `DATA_DIR`, and API host/port via environment variables passed to Uvicorn.

---

## 5. Usage Guide & Code Examples

### Running a Single Prediction via CLI

```bash
# Run the inference script directly with built-in examples
python predict.py

# Output:
# === Normal motor ===
#   failure: 0
#   failure_probability: 0.0412
#   risk_level: LOW
#   model_used: XGBoost
#   threshold: 0.5
#
# === Failing motor ===
#   failure: 1
#   failure_probability: 0.9317
#   risk_level: CRITICAL
#   model_used: XGBoost
#   threshold: 0.5
```

### Calling the API with `curl`

**Single motor prediction:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "motor_id": "MTR-003",
    "temperature_C": 97.5,
    "vibration_mm_s": 8.1,
    "pressure_bar": 3.7,
    "operating_hours": 8750,
    "rpm": 1365,
    "current_A": 19.0
  }'
```

**Expected response:**
```json
{
  "motor_id": "MTR-003",
  "failure": 1,
  "failure_probability": 0.9214,
  "risk_level": "CRITICAL",
  "model_used": "XGBoost",
  "threshold": 0.5
}
```

### Using a Custom Decision Threshold

For safety-critical applications, lower the threshold to catch more potential failures (at the cost of more false positives):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "motor_id": "MTR-001",
    "temperature_C": 72.0,
    "vibration_mm_s": 4.2,
    "pressure_bar": 4.5,
    "operating_hours": 5500,
    "rpm": 1450,
    "current_A": 14.5,
    "threshold": 0.30
  }'
```

### Batch Fleet Monitoring with Python `requests`

```python
import requests

fleet_readings = [
    {"motor_id": "MTR-001", "temperature_C": 63.0, "vibration_mm_s": 2.3,
     "pressure_bar": 5.1, "operating_hours": 1200, "rpm": 1485, "current_A": 11.9},
    {"motor_id": "MTR-002", "temperature_C": 94.0, "vibration_mm_s": 7.9,
     "pressure_bar": 3.8, "operating_hours": 8900, "rpm": 1355, "current_A": 18.8},
    {"motor_id": "MTR-004", "temperature_C": 78.0, "vibration_mm_s": 5.1,
     "pressure_bar": 4.3, "operating_hours": 5400, "rpm": 1420, "current_A": 15.2},
]

response = requests.post(
    "http://localhost:8000/predict/batch",
    json={"readings": fleet_readings}
)
data = response.json()

print(f"Total motors scanned: {data['total']}")
print(f"Failures detected: {data['failures_detected']}")
for result in data["results"]:
    print(f"  {result['motor_id']}: {result['risk_level']} ({result['failure_probability']:.1%})")
```

### Using the Python Inference Module Directly

```python
from predict import load_artifacts, predict_failure, batch_predict
import pandas as pd

# Load once at application startup
model, scaler, meta = load_artifacts()

# Single-shot prediction
result = predict_failure(
    {"temperature_C": 88.0, "vibration_mm_s": 6.5,
     "pressure_bar": 4.0, "operating_hours": 7200,
     "rpm": 1390, "current_A": 17.1},
    model=model, scaler=scaler, meta=meta, threshold=0.4
)
print(result)

# Batch prediction on a DataFrame
df = pd.read_csv("data/synthetic_data.csv")
df_results = batch_predict(df.head(100), model=model, scaler=scaler, meta=meta)
print(df_results[["motor_id", "failure_probability", "risk_level"]].head())
```

---

## 6. API Endpoint Reference

### Base URL: `http://localhost:8000`

Interactive Swagger UI is available at `/docs`. ReDoc is at `/redoc`.

---

#### `POST /predict` — Single Motor Prediction

**Request Body (`SensorReading`)**

| Field | Type | Required | Range | Description |
|---|---|---|---|---|
| `motor_id` | string | No | — | Identifier for the motor (passed through to response) |
| `temperature_C` | float | **Yes** | 0–200 | Motor temperature in °C |
| `vibration_mm_s` | float | **Yes** | 0–50 | Vibration amplitude in mm/s |
| `pressure_bar` | float | **Yes** | 0–20 | Operating pressure in bar |
| `operating_hours` | float | **Yes** | ≥0 | Cumulative runtime hours |
| `rpm` | float | **Yes** | 0–5000 | Shaft speed in RPM |
| `current_A` | float | **Yes** | 0–100 | Current draw in Amperes |
| `threshold` | float | No | 0.0–1.0 | Decision threshold (default: 0.5) |

**Response (`PredictionResponse`)**

```json
{
  "motor_id": "MTR-001",
  "failure": 0,
  "failure_probability": 0.0873,
  "risk_level": "LOW",
  "model_used": "XGBoost",
  "threshold": 0.5
}
```

---

#### `POST /predict/batch` — Fleet Batch Prediction

**Request Body:** `{ "readings": [ ...SensorReading ] }`

**Response (`BatchPredictionResponse`)**

```json
{
  "total": 3,
  "failures_detected": 1,
  "results": [ ...PredictionResponse ]
}
```

---

#### `GET /health` — Liveness Check

```json
{ "status": "healthy", "model_loaded": true }
```

#### `GET /model/info` — Model Metadata

Returns the contents of `model_meta.json`, including the winning model name, feature column list, test-set AUC scores, and cross-validation statistics for both models.

---

## 7. Development & Testing

### Local Development Workflow

```bash
# Install dev dependencies
pip install pytest pytest-cov ruff

# Run the full pipeline end-to-end
python data_generation.py && python train_model.py && python evaluate.py

# Start API with live reload
uvicorn app:app --reload --port 8000
```

### Running Tests

The project uses `pytest` for all testing. Place test files in `tests/`:

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=. --cov-report=term-missing

# Run a specific test module
pytest tests/test_preprocessing.py -v
```

**Recommended test structure:**
```
tests/
├── test_data_generation.py   # Validates shape, column names, failure rate
├── test_preprocessing.py     # Tests cleaning, feature engineering, split
├── test_train_model.py       # Checks model artifacts are saved correctly
├── test_predict.py           # Unit tests for predict_failure() output keys
└── test_api.py               # FastAPI TestClient integration tests
```

**Sample API integration test:**
```python
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_valid_input():
    payload = {
        "temperature_C": 65.0, "vibration_mm_s": 2.5,
        "pressure_bar": 5.0, "operating_hours": 1200,
        "rpm": 1480, "current_A": 12.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "failure_probability" in data
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
```

### Linting & Code Style

This project targets **PEP 8** compliance. Use `ruff` for fast linting:

```bash
# Check for issues
ruff check .

# Auto-fix safe issues
ruff check . --fix

# Format code
ruff format .
```

---

## 8. Contributing Guidelines

Contributions are welcome and appreciated! Please follow the process below to keep the codebase clean and collaborative.

### Getting Started

1. **Fork** the repository on GitHub.
2. **Clone** your fork locally: `git clone https://github.com/<your-username>/predictive_maintenance.git`
3. Create a feature branch (see naming convention below).
4. Make your changes with clear commits.
5. Push and open a Pull Request.

### Branch Naming Convention

| Type | Pattern | Example |
|---|---|---|
| New feature | `feat/<short-description>` | `feat/streaming-inference` |
| Bug fix | `fix/<short-description>` | `fix/scaler-path-error` |
| Documentation | `docs/<short-description>` | `docs/api-reference-update` |
| Refactor | `refactor/<short-description>` | `refactor/preprocessing-pipeline` |
| Testing | `test/<short-description>` | `test/add-api-integration-tests` |

### Commit Message Format

Follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

```
<type>(<scope>): <short summary>

[Optional body — explain *what* and *why*, not *how*]

[Optional footer: Breaking changes, issue references]
```

**Examples:**
```
feat(api): add per-motor state tracking for rolling features
fix(preprocessing): handle NaN values in rpm column
docs(readme): add Docker deployment section
test(predict): add unit tests for CRITICAL risk threshold
```

### Pull Request Process

1. **Ensure all tests pass** before opening a PR: `pytest tests/ -v`
2. **Update documentation** — if you change function signatures or add a module, update the relevant docstrings and README sections.
3. **Describe your changes** clearly in the PR body: what problem does it solve, how was it tested?
4. **Keep PRs focused** — one logical change per PR. Large PRs are hard to review.
5. **A maintainer will review** within 48–72 hours. Address feedback promptly with new commits (do not force-push to a PR branch under review).
6. PRs are merged via **squash and merge** to keep the main branch history linear.

### Code Standards

- All public functions **must have a docstring** with parameters and return types documented.
- New model types or preprocessing steps must include a corresponding test file.
- Do not commit model artifact files (`*.pkl`, `*.json` in `models/`) or generated data to the repository — these are in `.gitignore`.

---

## 9. Roadmap

### ✅ Completed (v1.0)
- [x] Synthetic sensor data generator with realistic failure distributions
- [x] Full preprocessing pipeline with feature engineering
- [x] Dual-model training (Random Forest + XGBoost) with auto-selection
- [x] Stratified cross-validation and comprehensive evaluation suite
- [x] FastAPI REST API with single and batch prediction endpoints
- [x] 4-tier risk stratification engine

### 🔄 In Progress
- [ ] **Docker & Docker Compose support** — containerize the API and add a `docker-compose.yml` for one-command deployment
- [ ] **Jupyter Notebook polish** — clean up `predictive_maintenance.ipynb` with narrative explanations for each pipeline stage

### 🗺️ Planned (v1.1 – v2.0)

**Short-term (v1.1)**
- [ ] **Per-motor state store (Redis)** — maintain a rolling window of recent readings per `motor_id` to compute true rolling-mean and lag features at inference time, eliminating the current stateless approximation
- [ ] **Hyperparameter tuning** — integrate `Optuna` for Bayesian hyperparameter search on both classifiers
- [ ] **Model calibration** — apply `CalibratedClassifierCV` (Platt scaling / isotonic regression) to improve probability reliability
- [ ] **Alerting webhook** — send a POST notification to a configurable URL whenever a motor transitions to HIGH or CRITICAL risk

**Medium-term (v1.2)**
- [ ] **Prometheus metrics endpoint** — expose `/metrics` with prediction latency histograms, error rates, and per-risk-tier counters for Grafana dashboards
- [ ] **SHAP explainability** — add a `/predict/explain` endpoint returning per-feature SHAP values, enabling maintenance engineers to understand *why* a failure was flagged
- [ ] **MLflow experiment tracking** — log all training runs, parameters, and metrics to an MLflow server for full experiment reproducibility

**Long-term (v2.0)**
- [ ] **Real-time streaming** — MQTT/Kafka consumer to ingest live sensor telemetry and trigger predictions as data arrives
- [ ] **Anomaly detection layer** — complement the binary failure classifier with an unsupervised Isolation Forest or Autoencoder to flag novel failure modes not seen during training
- [ ] **Multi-sensor fusion** — extend the feature set to support vibration spectrum (FFT bands), thermal imaging signals, and acoustic emission sensors

### ⚠️ Known Issues

| Issue | Impact | Workaround |
|---|---|---|
| Rolling/lag features approximated at single-point inference | Slight reduction in CRITICAL precision | Use batch mode for better feature context |
| No auth on API endpoints | Security risk in production | Add OAuth2 / API key middleware before public deployment |
| `evaluate.py` requires re-training to run standalone | Inconvenient for iterative evaluation | Pass pre-loaded model objects or add CLI argument for model path |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Samrat Yaduvanshi**

- GitHub: [@wittyswayam](https://github.com/wittyswayam)

---

<p align="center">Built with ❤️ for industrial reliability engineering</p>
