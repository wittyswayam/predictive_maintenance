"""
predict.py
----------
Inference module: loads the trained model + scaler and predicts
failure probability for new sensor readings.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

MODEL_PATH  = "models/best_model.pkl"
SCALER_PATH = "models/scaler.pkl"
META_PATH   = "models/model_meta.json"


def load_artifacts(model_path: str = MODEL_PATH,
                   scaler_path: str = SCALER_PATH,
                   meta_path: str   = META_PATH):
    """Load the trained model, scaler, and metadata from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. Run train_model.py first."
        )
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    with open(meta_path) as f:
        meta = json.load(f)

    print(f"[predict] Loaded {meta['best_model']} model from '{model_path}'")
    return model, scaler, meta


def build_feature_vector(sensor_input: dict, feature_cols: list) -> np.ndarray:
    """
    Convert a dictionary of raw sensor readings into a feature vector.

    Derived features that require historical context (rolling mean, lags)
    are approximated at inference time using the provided values.

    Parameters
    ----------
    sensor_input : dict with keys: temperature_C, vibration_mm_s,
                   pressure_bar, operating_hours, rpm, current_A
    feature_cols : ordered list of feature column names from training

    Returns
    -------
    np.ndarray of shape (1, n_features)
    """
    temp  = sensor_input.get("temperature_C", 65.0)
    vib   = sensor_input.get("vibration_mm_s", 2.5)
    pres  = sensor_input.get("pressure_bar", 5.0)
    hours = sensor_input.get("operating_hours", 1000.0)
    rpm   = sensor_input.get("rpm", 1480.0)
    curr  = sensor_input.get("current_A", 12.0)

    # Approximations for engineered features at inference time
    features = {
        "temperature_C":    temp,
        "vibration_mm_s":   vib,
        "pressure_bar":     pres,
        "operating_hours":  hours,
        "rpm":              rpm,
        "current_A":        curr,
        "temp_rolling_mean":  temp,          # proxy: same as current reading
        "vib_rolling_mean":   vib,
        "temp_lag1":          temp * 0.99,   # slight historical approximation
        "vib_lag1":           vib  * 0.99,
        "temp_vib_ratio":     temp / (vib + 1e-6),
        "hours_rpm_product":  hours * rpm,
    }

    # Build vector in the exact column order used during training
    vector = np.array([[features[col] for col in feature_cols]])
    return vector


def predict_failure(sensor_input: dict,
                    model=None,
                    scaler=None,
                    meta: dict = None,
                    threshold: float = 0.5) -> dict:
    """
    Predict motor failure probability for a single sensor reading.

    Parameters
    ----------
    sensor_input : dict of sensor values
    model, scaler, meta : pre-loaded artifacts (loaded if None)
    threshold    : decision threshold for binary label

    Returns
    -------
    dict with keys: failure (0/1), failure_probability, risk_level, model_used
    """
    if model is None or scaler is None or meta is None:
        model, scaler, meta = load_artifacts()

    feature_cols = meta["feature_cols"]
    X = build_feature_vector(sensor_input, feature_cols)
    X_scaled = scaler.transform(X)

    prob    = float(model.predict_proba(X_scaled)[0, 1])
    failure = int(prob >= threshold)

    # Risk categorisation
    if prob < 0.30:
        risk = "LOW"
    elif prob < 0.60:
        risk = "MEDIUM"
    elif prob < 0.80:
        risk = "HIGH"
    else:
        risk = "CRITICAL"

    return {
        "failure":              failure,
        "failure_probability":  round(prob, 4),
        "risk_level":           risk,
        "model_used":           meta["best_model"],
        "threshold":            threshold,
    }


def batch_predict(df: pd.DataFrame,
                  model=None, scaler=None, meta: dict = None,
                  threshold: float = 0.5) -> pd.DataFrame:
    """
    Run predictions on a DataFrame of sensor readings.

    Returns the original DataFrame augmented with:
        predicted_failure, failure_probability, risk_level
    """
    if model is None or scaler is None or meta is None:
        model, scaler, meta = load_artifacts()

    feature_cols = meta["feature_cols"]
    # Keep only columns that exist; fill missing engineered cols
    df = df.copy()
    if "temp_rolling_mean" not in df.columns:
        df["temp_rolling_mean"]  = df["temperature_C"]
        df["vib_rolling_mean"]   = df["vibration_mm_s"]
        df["temp_lag1"]          = df["temperature_C"] * 0.99
        df["vib_lag1"]           = df["vibration_mm_s"] * 0.99
        df["temp_vib_ratio"]     = df["temperature_C"] / (df["vibration_mm_s"] + 1e-6)
        df["hours_rpm_product"]  = df["operating_hours"] * df["rpm"]

    X = df[feature_cols].values
    X_scaled = scaler.transform(X)

    probs  = model.predict_proba(X_scaled)[:, 1]
    labels = (probs >= threshold).astype(int)

    df["predicted_failure"]    = labels
    df["failure_probability"]  = probs.round(4)
    df["risk_level"]           = pd.cut(
        probs,
        bins=[-0.001, 0.30, 0.60, 0.80, 1.001],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    )
    return df


if __name__ == "__main__":
    # ── Single inference example ──────────────────────────────────────────────
    sample_normal = {
        "temperature_C":   62.0,
        "vibration_mm_s":  2.1,
        "pressure_bar":    5.2,
        "operating_hours": 1200,
        "rpm":             1490,
        "current_A":       11.8,
    }

    sample_failing = {
        "temperature_C":   98.0,
        "vibration_mm_s":  8.5,
        "pressure_bar":    3.6,
        "operating_hours": 8800,
        "rpm":             1350,
        "current_A":       19.2,
    }

    print("=== Normal motor ===")
    result = predict_failure(sample_normal)
    for k, v in result.items():
        print(f"  {k}: {v}")

    print("\n=== Failing motor ===")
    result = predict_failure(sample_failing)
    for k, v in result.items():
        print(f"  {k}: {v}")
