<div align="center">

<h1>🏭 Predictive Maintenance System</h1>
<h3>Motor Failure Prediction · ML Pipeline · REST API</h3>

<p>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  </a>
  <a href="https://fastapi.tiangolo.com/">
    <img src="https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  </a>
  <a href="https://xgboost.readthedocs.io/">
    <img src="https://img.shields.io/badge/XGBoost-2.0%2B-EC6C00?style=for-the-badge&logo=xgboost&logoColor=white" alt="XGBoost">
  </a>
  <a href="https://scikit-learn.org/">
    <img src="https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  </a>
  <a href="https://pandas.pydata.org/">
    <img src="https://img.shields.io/badge/Pandas-2.0%2B-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
  </a>
  <a href="https://opensource.org/licenses/MIT">
    <img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge" alt="MIT License">
  </a>
</p>

<p>
  <a href="https://github.com/wittyswayam/predictive-maintenance">
    <img src="https://img.shields.io/badge/GitHub-wittyswayam%2Fpredictive--maintenance-181717?style=flat-square&logo=github" alt="GitHub Repo">
  </a>
  <img src="https://img.shields.io/badge/Status-Production--Ready-22C55E?style=flat-square" alt="Status">
  <img src="https://img.shields.io/badge/Models-RandomForest%20%7C%20XGBoost-blueviolet?style=flat-square" alt="Models">
  <img src="https://img.shields.io/badge/ROC--AUC-~0.99-blue?style=flat-square" alt="ROC AUC">
  <img src="https://img.shields.io/badge/API-REST%20%7C%20FastAPI-009688?style=flat-square&logo=fastapi" alt="API">
</p>

<br/>

<p>
A production-ready <strong>machine learning system</strong> that predicts industrial motor failures <em>before they happen</em>.<br/>
Analyses real-time sensor streams — temperature, vibration, pressure, RPM, current, and operating hours —<br/>
to classify each motor as <strong>Normal</strong> or <strong>Failure Imminent</strong>, with a four-tier risk score served via a FastAPI REST endpoint.
</p>

</div>

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [How It Works](#-how-it-works)
- [Key Features](#-key-features)
- [Architecture & Workflow](#-architecture--workflow)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
  - [uv Setup (Recommended)](#1-uv-setup-recommended)
  - [pip Setup (Alternative)](#2-pip-setup-alternative)
- [Step-by-Step Pipeline](#-step-by-step-pipeline)
- [Running the Jupyter Notebook](#-running-the-jupyter-notebook)
- [Running the REST API](#-running-the-rest-api)
- [API Reference](#-api-reference)
- [Dataset Details](#-dataset-details)
- [Preprocessing & Feature Engineering](#-preprocessing--feature-engineering)
- [Model Training Details](#-model-training-details)
- [Evaluation Metrics & Results](#-evaluation-metrics--results)
- [Sensor Thresholds Reference](#-sensor-thresholds-reference)
- [Visualizations](#-visualizations)
- [Troubleshooting](#-troubleshooting)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [Conventional Commits](#-conventional-commits)
- [Citation](#-citation)
- [Acknowledgements](#-acknowledgements)
- [License](#-license)
- [Contact](#-contact)

---

## 🎯 Problem Statement

Unplanned motor failures in manufacturing are a silent productivity killer:

| Impact Area | Cost |
|---|---|
| Emergency repair vs planned maintenance | **3–9× more expensive** |
| Production downtime | **Thousands of dollars per hour** |
| Safety incidents from overheated/vibrating equipment | **Regulatory fines + liability** |
| Missed SLA penalties in contract manufacturing | **Customer churn + penalties** |

Traditional threshold-based alarm systems fail because motor degradation is multi-dimensional — a motor running at 88 °C may be fine at low vibration, but critical at high vibration and low pressure simultaneously. **Single-sensor thresholds miss these interaction effects entirely.**

This system uses machine learning to:
- Learn the *joint* failure signature across all six sensor dimensions
- Detect degradation hours or days before a hard failure
- Serve predictions in milliseconds via a REST API, enabling integration with SCADA, PLCs, or IoT dashboards

---

## 🔍 How It Works

At a high level:

1. **Sensor data** (temperature, vibration, pressure, RPM, current, hours) arrives as a JSON payload to the API
2. **Feature engineering** computes rolling means, lag features, and interaction terms that capture temporal degradation patterns
3. **StandardScaler** normalises features to the same distribution seen during training
4. **XGBoost or Random Forest** (whichever scored higher on the test set) outputs a failure probability in [0, 1]
5. A **risk tier** (LOW / MEDIUM / HIGH / CRITICAL) is assigned based on probability buckets
6. The response is returned in under 50 ms, ready to trigger dashboard alerts or automated shutdown sequences

---

## ✨ Key Features

| Feature | Detail |
|---|---|
| 🔄 **Synthetic Data Generator** | Configurable `n_samples` and `failure_rate`; Gaussian sensor noise; timestamps; motor IDs; 0.5% missing-value injection |
| 🧹 **Automated Preprocessing** | Median imputation for missing sensor values; impossible-reading removal; per-motor-ID group sorting |
| ⚙️ **Feature Engineering** | Rolling mean (window=5), lag-1 features, temperature×vibration ratio, operating-hours×RPM load proxy |
| 🧠 **Dual Model Training** | Random Forest (300 trees, `class_weight="balanced"`) + XGBoost (`scale_pos_weight` for imbalance); automatic best-model selection by test ROC-AUC |
| 🔁 **Stratified Cross-Validation** | 5-fold CV reporting mean ± std for ROC-AUC, F1, Precision, Recall |
| 📊 **Comprehensive Evaluation Suite** | Confusion matrix, ROC curves, Precision-Recall curves, feature importance bar charts, predicted-probability histograms |
| 🚀 **Production REST API** | FastAPI + Pydantic v2 validation; single and batch prediction endpoints; lifespan-managed model loading; CORS enabled |
| 📓 **Interactive Jupyter Notebook** | Full EDA → feature engineering → training → evaluation walkthrough, self-contained and reproducible |
| 💾 **Model Serialisation** | `joblib`-serialised model + scaler + JSON metadata; metadata includes feature column order for safe inference |
| 🔐 **No Secrets Exposed** | No API keys, credentials, or PII in any file |

---

## 🏗️ Architecture & Workflow

```
┌─────────────────────────────────────────────────────────────────────┐
│                       OFFLINE TRAINING PIPELINE                     │
│                                                                     │
│  data_generation.py                                                 │
│  ┌──────────────────┐                                               │
│  │  Synthetic CSV   │  5,000 rows × 9 cols (85% Normal / 15% Fail) │
│  │  + sensor noise  │                                               │
│  └────────┬─────────┘                                               │
│           │                                                         │
│           ▼                                                         │
│  preprocessing.py                                                   │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  1. Median imputation   2. Outlier removal                   │  │
│  │  3. Rolling mean / lag features  4. Interaction terms        │  │
│  │  5. Stratified train/test split (80/20)                      │  │
│  │  6. StandardScaler fit on train → transform train+test       │  │
│  └────────┬─────────────────────────────────────────────────────┘  │
│           │                                                         │
│           ▼                                                         │
│  train_model.py                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  Random Forest (n=300, balanced weights)                     │  │
│  │  XGBoost       (n=400, scale_pos_weight)                     │  │
│  │  5-Fold Stratified CV → best model selected by ROC-AUC       │  │
│  │  → models/best_model.pkl + scaler.pkl + model_meta.json      │  │
│  └────────┬─────────────────────────────────────────────────────┘  │
│           │                                                         │
│           ▼                                                         │
│  evaluate.py                                                        │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  ROC · PR · Confusion Matrix · Feature Importance · Prob Dist│  │
│  │  → reports/figures/*.png                                     │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                       ONLINE INFERENCE (API)                        │
│                                                                     │
│  IoT Sensor / SCADA / PLC / Dashboard                               │
│         │                                                           │
│         │  POST /predict  JSON payload                              │
│         ▼                                                           │
│  app.py (FastAPI)                                                   │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  Pydantic validation → feature vector → scaler.transform()   │  │
│  │  → model.predict_proba() → risk_level → JSON response        │  │
│  └──────────────────────────────────────────────────────────────┘  │
│         │                                                           │
│         ▼                                                           │
│  { failure: 1, probability: 0.92, risk_level: "CRITICAL" }         │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python 3.10+ | Core runtime |
| Data manipulation | Pandas 2.0+, NumPy 1.24+ | Data wrangling, feature engineering |
| ML — ensemble | scikit-learn 1.3+ (RandomForestClassifier) | Primary classifier baseline |
| ML — gradient boosting | XGBoost 2.0+ | High-performance classifier |
| Preprocessing | scikit-learn StandardScaler, StratifiedKFold | Feature scaling, CV |
| Visualisation | Matplotlib 3.7+, Seaborn 0.12+ | Evaluation plots |
| API framework | FastAPI 0.110+ | REST endpoint serving |
| API server | Uvicorn 0.27+ | ASGI server |
| Schema validation | Pydantic v2 | Request/response validation |
| Serialisation | Joblib 1.3+ | Model/scaler persistence |
| Notebook | Jupyter | EDA and training walkthrough |

---

## 📁 Project Structure

```
predictive-maintenance/
│
├── data/
│   └── synthetic_data.csv              ← Generated sensor data (5,000 rows)
│
├── models/                             ← Auto-created after training
│   ├── random_forest.pkl               ← Serialised Random Forest
│   ├── xgboost_model.pkl               ← Serialised XGBoost
│   ├── best_model.pkl                  ← Best model by ROC-AUC (served by API)
│   ├── scaler.pkl                      ← Fitted StandardScaler
│   └── model_meta.json                 ← Feature column order + training metrics
│
├── reports/
│   └── figures/                        ← Auto-created by evaluate.py
│       ├── confusion_matrix_random_forest.png
│       ├── confusion_matrix_xgboost.png
│       ├── roc_curves.png
│       ├── precision_recall_curves.png
│       ├── feature_importance_random_forest.png
│       ├── feature_importance_xgboost.png
│       └── probability_distributions.png
│
├── src/
│   ├── data_generation.py              ← Synthetic dataset generator
│   ├── preprocessing.py                ← Cleaning & feature engineering
│   ├── train_model.py                  ← Dual-model training pipeline
│   ├── evaluate.py                     ← Metrics & diagnostic plots
│   └── predict.py                      ← Inference module (single + batch)
│
├── api/
│   └── app.py                          ← FastAPI application
│
├── notebooks/
│   └── predictive_maintenance.ipynb    ← Full EDA, training & evaluation walkthrough
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚡ Quick Start

### Prerequisites

- Python 3.10 or higher
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/wittyswayam/predictive-maintenance.git
cd predictive-maintenance
```

---

### 2. uv Setup (Recommended)

[`uv`](https://github.com/astral-sh/uv) is a modern, ultra-fast Python package manager. It is significantly faster than pip and handles virtual environments automatically.

**Install uv** (if not already installed):

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Create the environment and install dependencies:**

```bash
# Create a virtual environment and install all dependencies in one command
uv venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

uv pip install -r requirements.txt
```

Verify installation:

```bash
python -c "import xgboost, fastapi, sklearn; print('All dependencies installed ✓')"
```

---

### 3. pip Setup (Alternative)

If you prefer the standard toolchain:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🔁 Step-by-Step Pipeline

Follow these steps in order to run the full ML pipeline from data to a live API.

### Step 1 — Generate Synthetic Data

```bash
python src/data_generation.py
```

This creates `data/synthetic_data.csv` with 5,000 labelled motor sensor readings (85% Normal, 15% Failure). The generator supports custom configuration:

```python
# In data_generation.py — customise before running
df = generate_sensor_data(
    n_samples=10000,      # increase for more data
    failure_rate=0.20,    # increase failure class proportion
    random_seed=42,       # change for a different synthetic draw
    output_path="data/synthetic_data.csv"
)
```

**Output schema:**

| Column | Type | Description |
|---|---|---|
| `timestamp` | datetime | Reading timestamp (10-min intervals from 2023-01-01) |
| `motor_id` | string | Motor identifier (MTR-001 to MTR-004) |
| `temperature_C` | float | Motor body temperature in °C |
| `vibration_mm_s` | float | Vibration amplitude in mm/s |
| `pressure_bar` | float | Operating pressure in bar |
| `operating_hours` | float | Total accumulated operating hours |
| `rpm` | float | Motor rotational speed in RPM |
| `current_A` | float | Electrical current draw in Amperes |
| `failure` | int | Target label: 0 = Normal, 1 = Failure Imminent |

---

### Step 2 — Preprocess & Engineer Features

The preprocessing pipeline runs automatically as part of training, but you can invoke it standalone to inspect the output:

```bash
python src/preprocessing.py
```

Expected console output:

```
[preprocessing] Loaded 5,000 rows from data/synthetic_data.csv
[preprocessing] Filled 3 missing values in 'temperature_C' with median=66.12
[preprocessing] After cleaning: 4,997 rows
[preprocessing] Feature engineering complete. Shape: (4997, 15)
[preprocessing] Scaler saved → models/scaler.pkl
[preprocessing] Train: (3997, 12) | Test: (1000, 12)
[preprocessing] Train failure rate: 14.99% | Test: 14.80%
Ready for training. Features used: ['temperature_C', 'vibration_mm_s', ...]
```

---

### Step 3 — Train Models

```bash
python src/train_model.py
```

This runs the complete training pipeline:

1. Preprocessing (load → clean → engineer → split → scale)
2. Random Forest training (300 trees, `class_weight="balanced"`)
3. XGBoost training (400 estimators, `scale_pos_weight` for imbalance)
4. Stratified 5-fold cross-validation for both models
5. Test-set evaluation with classification reports
6. Best model selection by ROC-AUC
7. Serialisation of all artifacts to `models/`

Expected console output (abbreviated):

```
[train] Training RandomForest …
[train] RandomForest training complete.
[train] Training XGBoost …
[train] XGBoost training complete.

── RandomForest CV ──
  CV roc_auc   : 0.9812 ± 0.0043
  CV f1        : 0.9523 ± 0.0071
  CV precision : 0.9489 ± 0.0084
  CV recall    : 0.9561 ± 0.0059

── XGBoost CV ──
  CV roc_auc   : 0.9901 ± 0.0031
  CV f1        : 0.9687 ± 0.0052
  ...

[eval] XGBoost — Test ROC-AUC: 0.9923
[train] Best model: XGBoost (AUC=0.9923)
[train] Model saved → models/best_model.pkl
[train] Metadata saved → models/model_meta.json
```

---

### Step 4 — Evaluate Models

```bash
python src/evaluate.py
```

Generates seven diagnostic figures to `reports/figures/`:

- `confusion_matrix_random_forest.png`
- `confusion_matrix_xgboost.png`
- `roc_curves.png` — overlaid ROC curves for both models
- `precision_recall_curves.png`
- `feature_importance_random_forest.png`
- `feature_importance_xgboost.png`
- `probability_distributions.png` — predicted probability histograms split by true label

---

### Step 5 — Run Single Inference

```bash
python src/predict.py
```

This runs two sample predictions (a healthy motor and a degraded motor) and prints the results:

```
=== Normal motor ===
  failure: 0
  failure_probability: 0.0312
  risk_level: LOW
  model_used: XGBoost
  threshold: 0.5

=== Failing motor ===
  failure: 1
  failure_probability: 0.9471
  risk_level: CRITICAL
  model_used: XGBoost
  threshold: 0.5
```

---

## 📓 Running the Jupyter Notebook

```bash
pip install jupyter          # if not already installed
jupyter notebook notebooks/predictive_maintenance.ipynb
```

Or with JupyterLab:

```bash
pip install jupyterlab
jupyter lab notebooks/predictive_maintenance.ipynb
```

**Notebook sections:**

| Section | Contents |
|---|---|
| 1. Introduction | Problem statement, approach overview |
| 2. Setup & Data Generation | Imports, synthetic dataset creation |
| 3. Exploratory Data Analysis | Class distribution, sensor histograms, box plots, correlation heatmap |
| 4. Preprocessing | Missing-value handling, feature engineering, train/test split |
| 5. Model Training | Random Forest and XGBoost training, cross-validation |
| 6. Evaluation | ROC, PR, confusion matrix, feature importance, probability distributions |
| 7. Inference Demo | Live prediction on custom sensor readings |

> **Tip:** The notebook is fully self-contained. All data generation and model training happen inside it — no external files are required to start.

---

## 🚀 Running the REST API

### Start the API server

```bash
# From the project root
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

Or run the app module directly:

```bash
python api/app.py
```

> **Important:** You must run `python src/train_model.py` at least once before starting the API, otherwise the model artifacts will not exist and the server will warn that predictions are unavailable.

### Verify the server is running

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### Interactive API documentation

FastAPI auto-generates interactive docs — open in your browser:

- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

---

## 📡 API Reference

### `GET /health` — Liveness Check

```bash
curl http://localhost:8000/health
```

**Response:**

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

---

### `GET /model/info` — Model Metadata

```bash
curl http://localhost:8000/model/info
```

**Response:**

```json
{
  "best_model": "XGBoost",
  "feature_cols": [
    "temperature_C", "vibration_mm_s", "pressure_bar",
    "operating_hours", "rpm", "current_A",
    "temp_rolling_mean", "vib_rolling_mean",
    "temp_lag1", "vib_lag1",
    "temp_vib_ratio", "hours_rpm_product"
  ],
  "rf_test_auc": 0.9812,
  "xgb_test_auc": 0.9923,
  "rf_cv": { "roc_auc": { "mean": 0.9812, "std": 0.0043 }, ... },
  "xgb_cv": { "roc_auc": { "mean": 0.9901, "std": 0.0031 }, ... }
}
```

---

### `POST /predict` — Single Prediction

**Request body:**

| Field | Type | Required | Range | Description |
|---|---|---|---|---|
| `motor_id` | string | No | — | Motor identifier for logging |
| `temperature_C` | float | **Yes** | 0–200 | Body temperature in °C |
| `vibration_mm_s` | float | **Yes** | 0–50 | Vibration amplitude in mm/s |
| `pressure_bar` | float | **Yes** | 0–20 | Operating pressure in bar |
| `operating_hours` | float | **Yes** | ≥ 0 | Cumulative operating hours |
| `rpm` | float | **Yes** | 0–5000 | Rotational speed in RPM |
| `current_A` | float | **Yes** | 0–100 | Current draw in Amperes |
| `threshold` | float | No | 0–1 | Decision threshold (default: 0.5) |

**Example — CRITICAL motor:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "motor_id": "MTR-001",
    "temperature_C": 95.0,
    "vibration_mm_s": 8.2,
    "pressure_bar": 3.5,
    "operating_hours": 8500,
    "rpm": 1360,
    "current_A": 18.5
  }'
```

**Response:**

```json
{
  "motor_id": "MTR-001",
  "failure": 1,
  "failure_probability": 0.9231,
  "risk_level": "CRITICAL",
  "model_used": "XGBoost",
  "threshold": 0.5
}
```

**Example — Healthy motor:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "motor_id": "MTR-003",
    "temperature_C": 62.0,
    "vibration_mm_s": 2.1,
    "pressure_bar": 5.2,
    "operating_hours": 1200,
    "rpm": 1490,
    "current_A": 11.8
  }'
```

**Response:**

```json
{
  "motor_id": "MTR-003",
  "failure": 0,
  "failure_probability": 0.0312,
  "risk_level": "LOW",
  "model_used": "XGBoost",
  "threshold": 0.5
}
```

---

### `POST /predict/batch` — Batch Prediction

Send multiple motor readings in a single HTTP call. Useful for fleet-level health sweeps.

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "readings": [
      {
        "motor_id": "MTR-001",
        "temperature_C": 62.0,
        "vibration_mm_s": 2.1,
        "pressure_bar": 5.2,
        "operating_hours": 1200,
        "rpm": 1490,
        "current_A": 11.8
      },
      {
        "motor_id": "MTR-002",
        "temperature_C": 97.0,
        "vibration_mm_s": 8.0,
        "pressure_bar": 3.4,
        "operating_hours": 9000,
        "rpm": 1340,
        "current_A": 19.5
      }
    ]
  }'
```

**Response:**

```json
{
  "total": 2,
  "failures_detected": 1,
  "results": [
    {
      "motor_id": "MTR-001",
      "failure": 0,
      "failure_probability": 0.0312,
      "risk_level": "LOW",
      "model_used": "XGBoost",
      "threshold": 0.5
    },
    {
      "motor_id": "MTR-002",
      "failure": 1,
      "failure_probability": 0.9471,
      "risk_level": "CRITICAL",
      "model_used": "XGBoost",
      "threshold": 0.5
    }
  ]
}
```

---

### Risk Level Reference

| Failure Probability | Risk Level | Recommended Action |
|---|---|---|
| < 0.30 | 🟢 **LOW** | Normal operation — continue monitoring |
| 0.30 – 0.60 | 🟡 **MEDIUM** | Schedule inspection at next opportunity |
| 0.60 – 0.80 | 🟠 **HIGH** | Inspect within 24 hours |
| > 0.80 | 🔴 **CRITICAL** | Immediate intervention required — consider shutdown |

---

## 📊 Dataset Details

This project uses **synthetic data** generated by `src/data_generation.py`. No external download is required.

### Generation Parameters

| Parameter | Default | Description |
|---|---|---|
| `n_samples` | 5,000 | Total number of sensor readings |
| `failure_rate` | 0.15 | Proportion of failure-class samples |
| `random_seed` | 42 | Reproducibility seed |

### Sensor Distribution Summary

| Sensor | Normal (mean ± σ) | Failure (mean ± σ) | Unit |
|---|---|---|---|
| Temperature | 65 ± 8 | 92 ± 10 | °C |
| Vibration | 2.5 ± 0.8 | 7.5 ± 1.5 | mm/s |
| Pressure | 5.0 ± 0.5 | 3.8 ± 0.7 | bar |
| Operating hours | 0–8,000 (uniform) | 6,000–10,000 (uniform) | h |
| RPM | 1,480 ± 30 | 1,380 ± 60 | rpm |
| Current | 12.0 ± 1.2 | 17.5 ± 2.0 | A |

**Additional realism injected:**
- Gaussian sensor noise (σ ≈ 0.5 °C, 0.1 mm/s, 0.05 bar)
- 0.5% missing-value rate in temperature, vibration, and pressure
- 4 distinct motor IDs (MTR-001 through MTR-004) randomly assigned
- Timestamps at 10-minute intervals from 2023-01-01 00:00

> **Note for real-world use:** Replace `data/synthetic_data.csv` with real sensor telemetry from your SCADA/IoT system. Ensure columns match the schema above, then re-run the pipeline from Step 3.

---

## 🧬 Preprocessing & Feature Engineering

All preprocessing logic is encapsulated in `src/preprocessing.py`.

### Cleaning Steps

1. **Median imputation** — missing sensor values filled with the per-column median
2. **Impossible-reading removal** — rows filtered on physically unreasonable values:
   - Temperature outside [20, 150] °C
   - Vibration < 0 mm/s
   - Pressure ≤ 0 bar
   - RPM ≤ 0

### Engineered Features

| Feature | Formula | Purpose |
|---|---|---|
| `temp_rolling_mean` | Rolling mean of `temperature_C` (window=5, per motor) | Smooth short-term spikes; capture trend |
| `vib_rolling_mean` | Rolling mean of `vibration_mm_s` (window=5, per motor) | Trend in vibration degradation |
| `temp_lag1` | `temperature_C` shifted by 1 reading | Rate-of-change proxy |
| `vib_lag1` | `vibration_mm_s` shifted by 1 reading | Rate-of-change proxy |
| `temp_vib_ratio` | `temperature_C / (vibration_mm_s + ε)` | Captures overheating-without-vibration signature |
| `hours_rpm_product` | `operating_hours × rpm` | Total mechanical load accumulated |

These features are computed per motor ID in sorted timestamp order, so they respect the temporal structure of sensor data.

### Train/Test Split

- **80/20 stratified split** preserving the 85/15 class ratio in both sets
- `random_state=42` for reproducibility
- StandardScaler fit **only on the training set** to prevent data leakage

---

## 🧠 Model Training Details

### Random Forest

| Hyperparameter | Value | Rationale |
|---|---|---|
| `n_estimators` | 300 | Sufficient ensemble size for stable predictions |
| `max_depth` | 10 | Prevents overfitting on 12-feature input |
| `min_samples_leaf` | 4 | Regularisation for leaf nodes |
| `class_weight` | `"balanced"` | Compensates for 85/15 class imbalance |
| `random_state` | 42 | Reproducibility |
| `n_jobs` | -1 | Parallelise across all CPU cores |

### XGBoost

| Hyperparameter | Value | Rationale |
|---|---|---|
| `n_estimators` | 400 | More trees with lower learning rate |
| `max_depth` | 6 | Standard depth for tabular data |
| `learning_rate` | 0.05 | Conservative step size for stability |
| `subsample` | 0.8 | Row subsampling for regularisation |
| `colsample_bytree` | 0.8 | Feature subsampling per tree |
| `scale_pos_weight` | `count(0) / count(1)` | Exact imbalance correction |
| `eval_metric` | `logloss` | Probabilistic loss for calibration |

### Model Selection

After training, both models are evaluated on the held-out test set. The model with higher **ROC-AUC** is saved as `models/best_model.pkl` and served by the API. In practice, XGBoost typically wins by a small margin (~0.99 vs ~0.98).

### Cross-Validation Protocol

```
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
Metrics: ROC-AUC, F1, Precision, Recall
Reported as: mean ± std across folds
```

---

## 📈 Evaluation Metrics & Results

### Typical Test-Set Performance

| Metric | Random Forest | XGBoost |
|---|---|---|
| **ROC-AUC** | ~0.98 | ~0.99 |
| **PR-AUC** | ~0.95 | ~0.97 |
| **Precision (Failure class)** | ~0.95 | ~0.97 |
| **Recall (Failure class)** | ~0.96 | ~0.97 |
| **F1-Score (Failure class)** | ~0.95 | ~0.97 |
| **Accuracy** | ~0.97 | ~0.98 |

> Results are approximate and will vary slightly with different `random_seed` values in `data_generation.py`.

### Cross-Validation Summary (XGBoost, typical run)

| Metric | Mean | Std |
|---|---|---|
| ROC-AUC | 0.9901 | ±0.0031 |
| F1 | 0.9687 | ±0.0052 |
| Precision | 0.9712 | ±0.0048 |
| Recall | 0.9663 | ±0.0061 |

### Confusion Matrix Interpretation

For the failure-prediction task, **false negatives are more costly than false positives** — missing a real failure causes unplanned downtime, while a false alarm causes an unnecessary inspection. The models are tuned with `class_weight`/`scale_pos_weight` to minimise false negatives. The decision threshold (default 0.5) can be lowered via the `threshold` field in the API request to further reduce false negatives at the cost of more false alarms.

---

## 📐 Sensor Thresholds Reference

These are the empirical thresholds encoded in the synthetic data generation. Use them to sanity-check incoming sensor readings before submitting to the API.

| Sensor | Unit | 🟢 Normal | 🟡 Warning | 🔴 Critical |
|---|---|---|---|---|
| Temperature | °C | 55–75 | 75–90 | > 90 |
| Vibration | mm/s | 1.5–3.5 | 3.5–6.0 | > 6.0 |
| Pressure | bar | 4.5–5.5 | 3.5–4.5 | < 3.5 |
| Operating hours | h | 0–5,000 | 5,000–7,500 | > 7,500 |
| RPM | rpm | 1,450–1,510 | 1,400–1,450 | < 1,400 |
| Current | A | 10–14 | 14–17 | > 17 |

> **Important:** These are single-sensor thresholds for reference only. The ML model evaluates all six sensors jointly and will catch failure signatures that no single threshold would detect.

---

## 🖼️ Visualizations

All figures below are generated by running `python src/evaluate.py`. Placeholder paths shown — actual plots are saved to `reports/figures/` after evaluation.

### ROC Curves — Model Comparison

```
reports/figures/roc_curves.png
```

> Overlaid ROC curves for Random Forest and XGBoost with AUC annotations and random-classifier baseline.

### Precision-Recall Curves

```
reports/figures/precision_recall_curves.png
```

> PR curves are particularly informative under class imbalance — they show the precision-recall trade-off as the decision threshold varies.

### Confusion Matrices

```
reports/figures/confusion_matrix_random_forest.png
reports/figures/confusion_matrix_xgboost.png
```

> True/false positive and negative counts for each model on the held-out test set.

### Feature Importance

```
reports/figures/feature_importance_random_forest.png
reports/figures/feature_importance_xgboost.png
```

> Horizontal bar charts of the top 12 features by Gini importance. Engineered features (`hours_rpm_product`, `temp_vib_ratio`) typically appear in the top 5.

### Predicted Probability Distributions

```
reports/figures/probability_distributions.png
```

> Histograms of predicted failure probabilities split by true label. Well-separated distributions indicate good model calibration.

---

## 🛠️ Troubleshooting

### `FileNotFoundError: Model not found at 'models/best_model.pkl'`

The API starts but models do not exist yet. Run the training pipeline first:

```bash
python src/train_model.py
```

---

### `FileNotFoundError: data/synthetic_data.csv`

Training was run before data generation. Generate data first:

```bash
python src/data_generation.py
python src/train_model.py
```

---

### `ModuleNotFoundError: No module named 'xgboost'`

Dependencies are not installed in the current environment. Activate your virtual environment and reinstall:

```bash
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

### API returns `503 Service Unavailable` for `/predict`

The model was not loaded at startup. Check the server logs for the warning:

```
[API] WARNING: Model not found at 'models/best_model.pkl'. Run 'python src/train_model.py' first.
```

Run training, then restart the API server.

---

### `uvicorn: command not found`

Uvicorn is not installed or the environment is not activated:

```bash
source .venv/bin/activate
pip install "uvicorn[standard]>=0.27.0"
```

---

### Feature mismatch at inference time

If you modify `FEATURE_COLS` in `preprocessing.py` and retrain, always delete the old `models/` directory first to avoid stale `model_meta.json` feature lists:

```bash
rm -rf models/
python src/train_model.py
```

---

### Very low model performance (AUC < 0.80)

This should not occur with default settings. Possible causes:

- Dataset is corrupted or not generated fresh: `python src/data_generation.py`
- Wrong Python or dependency versions: verify with `pip list | grep -E "xgboost|scikit"`
- Custom `failure_rate` set to extreme values (e.g. 0.01): increase to at least 0.10

---

## 🔮 Roadmap

### Near-Term (v1.x)

- [ ] **Docker containerisation** — `Dockerfile` + `docker-compose.yml` for one-command deployment
- [ ] **SHAP explainability** — per-prediction SHAP values returned in API response
- [ ] **Threshold calibration endpoint** — `GET /model/threshold_analysis` returning F1/precision/recall at each threshold
- [ ] **Streamlit dashboard** — real-time fleet monitoring UI consuming the API

### Medium-Term (v2.x)

- [ ] **LSTM / Transformer model** — sequential modelling for better temporal degradation capture
- [ ] **Isolation Forest pre-screening** — unsupervised anomaly detection as a first-stage filter
- [ ] **MQTT / OPC-UA connector** — real sensor stream ingestion from industrial hardware
- [ ] **Alert system** — email/Slack/SMS notifications on CRITICAL predictions

### Long-Term (v3.x)

- [ ] **Model drift detection** — Evidently AI integration for production data distribution monitoring
- [ ] **Active learning loop** — flag uncertain predictions for human labelling and periodic retraining
- [ ] **Multi-site support** — parameterise by facility/motor type with separate model artifacts per site
- [ ] **Kubernetes deployment** — Helm chart for scalable production serving

---

## 🤝 Contributing

Contributions are welcome and appreciated! Please read this section before opening a pull request.

### Getting Started

1. **Fork** the repository on GitHub
2. **Clone** your fork locally:

   ```bash
   git clone https://github.com/YOUR_USERNAME/predictive-maintenance.git
   cd predictive-maintenance
   ```

3. **Create a feature branch** from `main`:

   ```bash
   git checkout -b feature/your-feature-name
   ```

4. **Set up the development environment:**

   ```bash
   uv venv .venv
   source .venv/bin/activate
   uv pip install -r requirements.txt
   ```

5. **Make your changes.** Run the full pipeline to verify nothing is broken:

   ```bash
   python src/data_generation.py
   python src/train_model.py
   python src/evaluate.py
   python src/predict.py
   ```

6. **Commit** using the conventional commits format (see below)

7. **Push** to your fork and open a **Pull Request** against `main`

### Pull Request Guidelines

- Keep PRs focused — one feature or fix per PR
- Add or update docstrings for any new functions
- If adding a new feature, update the README to document it
- For major changes, open an issue first to discuss the approach

---

## 📝 Conventional Commits

This project follows the [Conventional Commits](https://www.conventionalcommits.org/) specification. All commit messages must use one of the following prefixes:

| Prefix | When to use |
|---|---|
| `feat:` | A new feature |
| `fix:` | A bug fix |
| `docs:` | Documentation-only changes |
| `style:` | Formatting changes with no logic impact |
| `refactor:` | Code restructuring without behaviour changes |
| `perf:` | Performance improvements |
| `test:` | Adding or correcting tests |
| `chore:` | Maintenance tasks (deps, config, CI) |
| `ci:` | CI/CD configuration changes |

**Examples:**

```bash
git commit -m "feat: add SHAP explainability to predict endpoint"
git commit -m "fix: correct scaler loading path in predict.py"
git commit -m "docs: add sensor threshold table to README"
git commit -m "refactor: extract risk_level logic into standalone function"
git commit -m "chore: pin xgboost to 2.0.3 for reproducibility"
```

**Breaking changes** should include `BREAKING CHANGE:` in the commit body:

```bash
git commit -m "feat!: rename failure_probability to risk_score in API response

BREAKING CHANGE: Clients parsing 'failure_probability' must update to 'risk_score'."
```

---

## 📄 Citation

If you use this project in academic work, research, or a published report, please cite it as:

```bibtex
@software{wittyswayam_predictive_maintenance_2024,
  author       = {wittyswayam},
  title        = {{Predictive Maintenance System: Motor Failure Prediction with Random Forest and XGBoost}},
  year         = {2024},
  publisher    = {GitHub},
  url          = {https://github.com/wittyswayam/predictive-maintenance},
  note         = {ML pipeline for multi-sensor industrial motor failure prediction, served via FastAPI REST endpoint}
}
```

Or in plain text:

> wittyswayam. (2024). *Predictive Maintenance System: Motor Failure Prediction with Random Forest and XGBoost*. GitHub. https://github.com/wittyswayam/predictive-maintenance

---

## 🙏 Acknowledgements

- [scikit-learn](https://scikit-learn.org/) — the gold standard for classical ML in Python; `RandomForestClassifier` and `StratifiedKFold` form the backbone of this pipeline
- [XGBoost](https://xgboost.readthedocs.io/) — Chen & Guestrin's gradient boosting library; the `scale_pos_weight` parameter was particularly useful for this imbalanced dataset
- [FastAPI](https://fastapi.tiangolo.com/) — modern, fast (high-performance), web framework for building APIs with Python; Pydantic v2 integration made request validation clean and declarative
- [Seaborn](https://seaborn.pydata.org/) and [Matplotlib](https://matplotlib.org/) — the visualisation duo that powers all diagnostic plots
- [Uvicorn](https://www.uvicorn.org/) — lightning-fast ASGI server making FastAPI production-ready
- [uv](https://github.com/astral-sh/uv) — the modern Python package manager recommended for this project's setup
- Community resources and industry guidance on condition-based maintenance (CBM) and ISO 13373 vibration monitoring standards, which informed the synthetic data generation parameters

---
