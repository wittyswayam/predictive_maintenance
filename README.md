# 🏭 Predictive Maintenance System — Motor Failure Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green)](https://fastapi.tiangolo.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-orange)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📌 Project Overview

A production-ready **machine learning system** that predicts motor failures in small manufacturing units **before they occur** — using real-time sensor data. The system analyses temperature, vibration, pressure, RPM, current draw, and operating hours to classify motors as **Normal** or **Failure Imminent**.

This project includes a fully automated ML pipeline from data generation to model serving via a REST API.

---

## 🎯 Problem Statement

Unplanned motor failures in manufacturing cause:
- **3–9× higher repair costs** compared to planned maintenance
- **Production downtime** that costs thousands per hour
- **Safety hazards** from overheated or vibrating machinery

Traditional threshold-based alarms miss subtle, multi-sensor degradation patterns. This system uses machine learning to detect failure signatures **hours or days early**.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔄 Synthetic Data Generation | Realistic motor sensor data with configurable failure rate |
| 🧹 Automated Preprocessing | Missing value imputation, outlier removal |
| ⚙️ Feature Engineering | Rolling means, lag features, interaction terms |
| 🧠 Dual Model Training | Random Forest + XGBoost with class imbalance handling |
| 📊 Comprehensive Evaluation | ROC, PR curves, confusion matrix, feature importance |
| 🚀 REST API | FastAPI endpoint for real-time inference |
| 📓 Jupyter Notebook | Full EDA + training walkthrough |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| ML Models | Scikit-learn (RandomForest), XGBoost |
| Data | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| API | FastAPI + Uvicorn |
| Serialisation | Joblib |

---

## 📁 Project Structure

```
predictive-maintenance/
│
├── data/
│   └── synthetic_data.csv          ← Generated sensor data (5,000 rows)
│
├── notebooks/
│   └── predictive_maintenance.ipynb ← Full EDA, training & evaluation
│
├── src/
│   ├── data_generation.py          ← Synthetic dataset generator
│   ├── preprocessing.py            ← Cleaning & feature engineering
│   ├── train_model.py              ← Model training pipeline
│   ├── evaluate.py                 ← Metrics & diagnostic plots
│   └── predict.py                  ← Inference module
│
├── api/
│   └── app.py                      ← FastAPI application
│
├── models/                         ← Saved models (generated after training)
│   ├── random_forest.pkl
│   ├── xgboost_model.pkl
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── model_meta.json
│
├── reports/
│   └── figures/                    ← Generated evaluation plots
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/predictive-maintenance.git
cd predictive-maintenance

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Generate Data

```bash
python src/data_generation.py
```
Creates `data/synthetic_data.csv` with 5,000 motor sensor readings.

### 3. Train Models

```bash
python src/train_model.py
```
Trains RandomForest + XGBoost, saves the best model to `models/`.

### 4. Evaluate (Optional)

```bash
python src/evaluate.py
```
Generates all diagnostic plots in `reports/figures/`.

### 5. Run Predictions

```bash
python src/predict.py
```
Runs sample single-sensor inference.

---

## 📓 Running the Jupyter Notebook

```bash
jupyter notebook notebooks/predictive_maintenance.ipynb
```

The notebook covers:
1. Dataset overview & EDA
2. Feature engineering walkthrough
3. Model training & cross-validation
4. ROC / PR / confusion matrix plots
5. Feature importance analysis
6. Live inference on new sensor readings

---

## 🚀 Running the API

### Start the server

```bash
cd api
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at: **http://localhost:8000/docs**

### Health check

```bash
curl http://localhost:8000/health
```

```json
{"status": "healthy", "model_loaded": true}
```

---

## 📡 API Reference

### `POST /predict` — Single Prediction

**Request:**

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

### `POST /predict/batch` — Batch Prediction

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

### `GET /model/info` — Model Metadata

```bash
curl http://localhost:8000/model/info
```

### Risk Levels

| Probability | Risk Level | Action |
|-------------|-----------|--------|
| < 30% | 🟢 LOW | Normal operation |
| 30–60% | 🟡 MEDIUM | Schedule inspection |
| 60–80% | 🟠 HIGH | Inspect within 24 hrs |
| > 80% | 🔴 CRITICAL | Immediate action required |

---

## 🧪 Sensor Thresholds Reference

| Sensor | Unit | Normal | Warning | Critical |
|--------|------|--------|---------|----------|
| Temperature | °C | 55–75 | 75–90 | > 90 |
| Vibration | mm/s | 1.5–3.5 | 3.5–6.0 | > 6.0 |
| Pressure | bar | 4.5–5.5 | 3.5–4.5 | < 3.5 |
| Operating hours | h | 0–5000 | 5000–7500 | > 7500 |
| RPM | rpm | 1450–1510 | 1400–1450 | < 1400 |
| Current | A | 10–14 | 14–17 | > 17 |

---

## 📊 Model Performance (Typical)

| Metric | RandomForest | XGBoost |
|--------|-------------|---------|
| ROC-AUC | ~0.98 | ~0.99 |
| Precision (Failure) | ~0.95 | ~0.97 |
| Recall (Failure) | ~0.96 | ~0.97 |
| F1 (Failure) | ~0.95 | ~0.97 |

---

## 🔮 Future Improvements

- [ ] **Real sensor integration** — connect MQTT/OPC-UA data streams
- [ ] **LSTM / Transformer model** — better temporal sequence modelling
- [ ] **Anomaly detection** — unsupervised pre-screening with Isolation Forest
- [ ] **Dashboard** — Grafana / Streamlit real-time monitoring UI
- [ ] **Alert system** — email/SMS/Slack notifications on CRITICAL risk
- [ ] **Docker deployment** — containerised API with docker-compose
- [ ] **Model drift detection** — Evidently AI integration for production monitoring
- [ ] **Explainability** — SHAP values per prediction in API response

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🤝 Contributing

Pull requests welcome. For major changes, open an issue first.

1. Fork the repo
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request
