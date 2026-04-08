"""
api/app.py
----------
FastAPI application for the Predictive Maintenance system.

Endpoints:
  POST /predict        → single-sensor-reading prediction
  POST /predict/batch  → batch CSV-style predictions
  GET  /health         → liveness check
  GET  /model/info     → model metadata
"""

import os
import sys
import json
from typing import Optional, List
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

# Allow importing from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from predict import load_artifacts, predict_failure, batch_predict

# ── Global model artifacts (loaded once at startup) ───────────────────────────
_model  = None
_scaler = None
_meta   = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model at startup; release at shutdown."""
    global _model, _scaler, _meta
    try:
        _model, _scaler, _meta = load_artifacts()
        print("[API] Model artifacts loaded successfully.")
    except FileNotFoundError as e:
        print(f"[API] WARNING: {e}")
        print("[API] Run 'python src/train_model.py' first to generate models.")
    yield
    _model = _scaler = _meta = None


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Predictive Maintenance API",
    description=(
        "Motor failure prediction system using real-time sensor data. "
        "Trained on temperature, vibration, pressure, operating hours, RPM, and current."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic schemas ──────────────────────────────────────────────────────────
class SensorReading(BaseModel):
    """Single motor sensor reading."""
    motor_id:         Optional[str]  = Field(None, example="MTR-001")
    temperature_C:    float = Field(..., ge=0,   le=200,  example=65.0,
                                    description="Motor temperature in °C")
    vibration_mm_s:   float = Field(..., ge=0,   le=50,   example=2.5,
                                    description="Vibration level in mm/s")
    pressure_bar:     float = Field(..., ge=0,   le=20,   example=5.0,
                                    description="Operating pressure in bar")
    operating_hours:  float = Field(..., ge=0,           example=1200.0,
                                    description="Total accumulated operating hours")
    rpm:              float = Field(..., ge=0,   le=5000, example=1480.0,
                                    description="Motor speed in RPM")
    current_A:        float = Field(..., ge=0,   le=100,  example=12.0,
                                    description="Current drawn in Amperes")
    threshold:        float = Field(0.5, ge=0.0, le=1.0,
                                    description="Decision threshold for failure label")


class PredictionResponse(BaseModel):
    """Model response for a single prediction."""
    motor_id:             Optional[str]
    failure:              int   = Field(..., description="0=Normal, 1=Failure predicted")
    failure_probability:  float = Field(..., description="Probability of failure [0, 1]")
    risk_level:           str   = Field(..., description="LOW | MEDIUM | HIGH | CRITICAL")
    model_used:           str
    threshold:            float


class BatchSensorReading(BaseModel):
    """List of sensor readings for batch prediction."""
    readings: List[SensorReading]


class BatchPredictionResponse(BaseModel):
    total:     int
    failures_detected: int
    results:   List[PredictionResponse]


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
def health_check():
    """Liveness probe — returns 200 if the API is running."""
    return {
        "status":       "healthy",
        "model_loaded": _model is not None,
    }


@app.get("/model/info", tags=["System"])
def model_info():
    """Return model metadata and training performance."""
    if _meta is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run train_model.py first."
        )
    return _meta


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_single(reading: SensorReading):
    """
    Predict failure probability for a single motor sensor snapshot.

    ### Request body example
    ```json
    {
      "motor_id": "MTR-002",
      "temperature_C": 95.0,
      "vibration_mm_s": 8.2,
      "pressure_bar": 3.5,
      "operating_hours": 8500,
      "rpm": 1360,
      "current_A": 18.5
    }
    ```

    ### Response
    Returns `failure` (0 or 1), `failure_probability`, and `risk_level`.
    """
    if _model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run train_model.py first."
        )

    sensor_dict = reading.dict(exclude={"motor_id", "threshold"})
    try:
        result = predict_failure(
            sensor_dict,
            model=_model,
            scaler=_scaler,
            meta=_meta,
            threshold=reading.threshold,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return PredictionResponse(
        motor_id=reading.motor_id,
        **result,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchSensorReading):
    """
    Predict failures for multiple motor sensor readings in one call.
    Returns a list of individual predictions plus a summary.
    """
    if _model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run train_model.py first."
        )

    results = []
    for reading in payload.readings:
        sensor_dict = reading.dict(exclude={"motor_id", "threshold"})
        result = predict_failure(
            sensor_dict,
            model=_model,
            scaler=_scaler,
            meta=_meta,
            threshold=reading.threshold,
        )
        results.append(PredictionResponse(motor_id=reading.motor_id, **result))

    failures = sum(r.failure for r in results)
    return BatchPredictionResponse(
        total=len(results),
        failures_detected=failures,
        results=results,
    )


# ── Run directly ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
