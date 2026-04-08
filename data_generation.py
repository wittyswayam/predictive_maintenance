"""
data_generation.py
------------------
Generates synthetic sensor data for a predictive maintenance system.
Simulates motor behavior with realistic failure patterns.
"""

import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta


def generate_sensor_data(
    n_samples: int = 5000,
    failure_rate: float = 0.15,
    random_seed: int = 42,
    output_path: str = None
) -> pd.DataFrame:
    """
    Generate synthetic sensor readings for industrial motors.

    Parameters
    ----------
    n_samples    : Total number of sensor readings to generate
    failure_rate : Proportion of samples labeled as failure (class 1)
    random_seed  : Random seed for reproducibility
    output_path  : If provided, saves the CSV to this path

    Returns
    -------
    pd.DataFrame with columns:
        timestamp, motor_id, temperature_C, vibration_mm_s,
        pressure_bar, operating_hours, rpm, current_A, failure
    """
    np.random.seed(random_seed)

    n_failure = int(n_samples * failure_rate)
    n_normal = n_samples - n_failure

    # ── Normal operating conditions ──────────────────────────────────────────
    normal = pd.DataFrame({
        "temperature_C":    np.random.normal(loc=65,  scale=8,  size=n_normal).clip(40, 100),
        "vibration_mm_s":   np.random.normal(loc=2.5, scale=0.8, size=n_normal).clip(0.5, 10),
        "pressure_bar":     np.random.normal(loc=5.0, scale=0.5, size=n_normal).clip(3.0, 8.0),
        "operating_hours":  np.random.uniform(0, 8000, size=n_normal),
        "rpm":              np.random.normal(loc=1480, scale=30, size=n_normal).clip(1200, 1600),
        "current_A":        np.random.normal(loc=12.0, scale=1.2, size=n_normal).clip(8, 20),
        "failure":          0
    })

    # ── Pre-failure / degraded conditions ────────────────────────────────────
    failure = pd.DataFrame({
        "temperature_C":    np.random.normal(loc=92,  scale=10, size=n_failure).clip(75, 130),
        "vibration_mm_s":   np.random.normal(loc=7.5, scale=1.5, size=n_failure).clip(4, 15),
        "pressure_bar":     np.random.normal(loc=3.8, scale=0.7, size=n_failure).clip(2.0, 6.0),
        "operating_hours":  np.random.uniform(6000, 10000, size=n_failure),
        "rpm":              np.random.normal(loc=1380, scale=60, size=n_failure).clip(1100, 1500),
        "current_A":        np.random.normal(loc=17.5, scale=2.0, size=n_failure).clip(13, 25),
        "failure":          1
    })

    df = pd.concat([normal, failure], ignore_index=True)

    # ── Add timestamps and motor IDs ─────────────────────────────────────────
    start_time = datetime(2023, 1, 1)
    df["timestamp"] = [
        start_time + timedelta(minutes=10 * i)
        for i in np.random.permutation(n_samples)
    ]
    df["motor_id"] = np.random.choice(["MTR-001", "MTR-002", "MTR-003", "MTR-004"], size=n_samples)

    # ── Add sensor noise ─────────────────────────────────────────────────────
    df["temperature_C"]  += np.random.normal(0, 0.5, n_samples)
    df["vibration_mm_s"] += np.random.normal(0, 0.1, n_samples)
    df["pressure_bar"]   += np.random.normal(0, 0.05, n_samples)

    # ── Introduce a few missing values (realistic) ────────────────────────────
    for col in ["temperature_C", "vibration_mm_s", "pressure_bar"]:
        mask = np.random.random(n_samples) < 0.005   # 0.5% missing
        df.loc[mask, col] = np.nan

    # ── Shuffle and sort by timestamp ─────────────────────────────────────────
    df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── Reorder columns ───────────────────────────────────────────────────────
    cols = [
        "timestamp", "motor_id", "temperature_C", "vibration_mm_s",
        "pressure_bar", "operating_hours", "rpm", "current_A", "failure"
    ]
    df = df[cols]

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"[data_generation] Saved {len(df):,} rows → {output_path}")

    return df


if __name__ == "__main__":
    df = generate_sensor_data(
        n_samples=5000,
        failure_rate=0.15,
        output_path="data/synthetic_data.csv"
    )
    print(df.head())
    print(f"\nClass distribution:\n{df['failure'].value_counts()}")
