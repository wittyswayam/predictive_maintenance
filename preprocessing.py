"""
preprocessing.py
----------------
Data cleaning, feature engineering, and train/test splitting
for the predictive maintenance pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os


# ── Constants ────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "temperature_C", "vibration_mm_s", "pressure_bar",
    "operating_hours", "rpm", "current_A",
    # engineered features added later:
    "temp_rolling_mean", "vib_rolling_mean", "temp_lag1", "vib_lag1",
    "temp_vib_ratio", "hours_rpm_product"
]
TARGET_COL = "failure"
SCALER_PATH = "models/scaler.pkl"


def load_data(path: str) -> pd.DataFrame:
    """Load raw CSV data."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    print(f"[preprocessing] Loaded {len(df):,} rows from {path}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values and remove obvious outliers.
    Uses median imputation for sensor columns.
    """
    sensor_cols = ["temperature_C", "vibration_mm_s", "pressure_bar", "current_A", "rpm"]

    for col in sensor_cols:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"[preprocessing] Filled {n_missing} missing values in '{col}' with median={median_val:.2f}")

    # Remove rows with impossible sensor readings
    df = df[df["temperature_C"].between(20, 150)]
    df = df[df["vibration_mm_s"] >= 0]
    df = df[df["pressure_bar"] > 0]
    df = df[df["rpm"] > 0]

    print(f"[preprocessing] After cleaning: {len(df):,} rows")
    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Create derived features to capture temporal degradation patterns.

    Features added:
    - Rolling mean of temperature & vibration (window=5)
    - Lag-1 features for temperature & vibration
    - Temperature-to-vibration ratio
    - Operating-hours × RPM product (load proxy)
    """
    # Sort by motor and time so rolling/lag makes sense
    df = df.sort_values(["motor_id", "timestamp"]).reset_index(drop=True)

    for motor, grp in df.groupby("motor_id"):
        idx = grp.index

        # Rolling means
        df.loc[idx, "temp_rolling_mean"] = grp["temperature_C"].rolling(window, min_periods=1).mean().values
        df.loc[idx, "vib_rolling_mean"]  = grp["vibration_mm_s"].rolling(window, min_periods=1).mean().values

        # Lag features
        df.loc[idx, "temp_lag1"] = grp["temperature_C"].shift(1).fillna(grp["temperature_C"].iloc[0]).values
        df.loc[idx, "vib_lag1"]  = grp["vibration_mm_s"].shift(1).fillna(grp["vibration_mm_s"].iloc[0]).values

    # Interaction features
    df["temp_vib_ratio"]     = df["temperature_C"] / (df["vibration_mm_s"] + 1e-6)
    df["hours_rpm_product"]  = df["operating_hours"] * df["rpm"]

    print(f"[preprocessing] Feature engineering complete. Shape: {df.shape}")
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return only the feature columns that actually exist in the DataFrame."""
    return [c for c in FEATURE_COLS if c in df.columns]


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    save_scaler: bool = True
):
    """
    Split into train/test sets and scale numeric features.

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler
    """
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].values
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    if save_scaler:
        os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
        print(f"[preprocessing] Scaler saved → {SCALER_PATH}")

    print(f"[preprocessing] Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"[preprocessing] Train failure rate: {y_train.mean():.2%} | Test: {y_test.mean():.2%}")

    return X_train, X_test, y_train, y_test, scaler


def run_preprocessing_pipeline(data_path: str):
    """End-to-end preprocessing: load → clean → engineer → split → scale."""
    df = load_data(data_path)
    df = clean_data(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
    return X_train, X_test, y_train, y_test, scaler, df


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, df = run_preprocessing_pipeline(
        "data/synthetic_data.csv"
    )
    print(f"\nReady for training. Features used: {get_feature_columns(df)}")
