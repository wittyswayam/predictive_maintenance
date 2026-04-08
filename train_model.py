"""
train_model.py
--------------
Trains RandomForest and XGBoost classifiers for predictive maintenance.
Saves the best model to disk for API serving.
"""

import os
import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score
import xgboost as xgb

from preprocessing import run_preprocessing_pipeline, get_feature_columns

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_DIR   = "models"
RF_PATH     = os.path.join(MODEL_DIR, "random_forest.pkl")
XGB_PATH    = os.path.join(MODEL_DIR, "xgboost_model.pkl")
BEST_PATH   = os.path.join(MODEL_DIR, "best_model.pkl")
META_PATH   = os.path.join(MODEL_DIR, "model_meta.json")


def train_random_forest(X_train, y_train, params: dict = None) -> RandomForestClassifier:
    """Train a Random Forest classifier."""
    default_params = {
        "n_estimators":    300,
        "max_depth":       10,
        "min_samples_leaf": 4,
        "class_weight":    "balanced",   # handles class imbalance
        "random_state":    42,
        "n_jobs":          -1
    }
    if params:
        default_params.update(params)

    print("[train] Training RandomForest …")
    rf = RandomForestClassifier(**default_params)
    rf.fit(X_train, y_train)
    print("[train] RandomForest training complete.")
    return rf


def train_xgboost(X_train, y_train, params: dict = None) -> xgb.XGBClassifier:
    """Train an XGBoost classifier."""
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    default_params = {
        "n_estimators":      400,
        "max_depth":         6,
        "learning_rate":     0.05,
        "subsample":         0.8,
        "colsample_bytree":  0.8,
        "scale_pos_weight":  scale_pos_weight,   # handle imbalance
        "use_label_encoder": False,
        "eval_metric":       "logloss",
        "random_state":      42,
        "n_jobs":            -1
    }
    if params:
        default_params.update(params)

    print("[train] Training XGBoost …")
    xgb_model = xgb.XGBClassifier(**default_params)
    xgb_model.fit(X_train, y_train, verbose=False)
    print("[train] XGBoost training complete.")
    return xgb_model


def cross_validate_model(model, X_train, y_train, cv: int = 5) -> dict:
    """Run stratified k-fold CV and return mean ± std for key metrics."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    metrics = {}
    for metric in ["roc_auc", "f1", "precision", "recall"]:
        scores = cross_val_score(model, X_train, y_train, cv=skf, scoring=metric, n_jobs=-1)
        metrics[metric] = {"mean": scores.mean(), "std": scores.std()}
        print(f"  CV {metric:10s}: {scores.mean():.4f} ± {scores.std():.4f}")
    return metrics


def evaluate_on_test(model, X_test, y_test, model_name: str) -> dict:
    """Compute test-set metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)

    report = classification_report(y_test, y_pred, output_dict=True)
    print(f"\n[eval] {model_name} — Test ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred))
    return {"roc_auc": auc, "report": report}


def save_model(model, path: str):
    """Serialize model with joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"[train] Model saved → {path}")


def select_best_model(rf_auc: float, xgb_auc: float, rf, xgb_model) -> tuple:
    """Return the model with higher ROC-AUC."""
    if xgb_auc >= rf_auc:
        print(f"[train] Best model: XGBoost (AUC={xgb_auc:.4f})")
        return xgb_model, "XGBoost"
    else:
        print(f"[train] Best model: RandomForest (AUC={rf_auc:.4f})")
        return rf, "RandomForest"


def train_pipeline(data_path: str = "data/synthetic_data.csv"):
    """Full training pipeline — preprocessing → train → evaluate → save."""
    # ── Preprocessing ─────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test, scaler, df = run_preprocessing_pipeline(data_path)
    feature_cols = get_feature_columns(df)

    # ── Train models ──────────────────────────────────────────────────────────
    rf        = train_random_forest(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)

    # ── Cross-validate ────────────────────────────────────────────────────────
    print("\n── RandomForest CV ──")
    rf_cv = cross_validate_model(rf, X_train, y_train)

    print("\n── XGBoost CV ──")
    xgb_cv = cross_validate_model(xgb_model, X_train, y_train)

    # ── Test evaluation ───────────────────────────────────────────────────────
    rf_metrics  = evaluate_on_test(rf,        X_test, y_test, "RandomForest")
    xgb_metrics = evaluate_on_test(xgb_model, X_test, y_test, "XGBoost")

    # ── Save models ───────────────────────────────────────────────────────────
    save_model(rf,        RF_PATH)
    save_model(xgb_model, XGB_PATH)

    best_model, best_name = select_best_model(
        rf_metrics["roc_auc"], xgb_metrics["roc_auc"], rf, xgb_model
    )
    save_model(best_model, BEST_PATH)

    # ── Save metadata ─────────────────────────────────────────────────────────
    meta = {
        "best_model":    best_name,
        "feature_cols":  feature_cols,
        "rf_test_auc":   rf_metrics["roc_auc"],
        "xgb_test_auc":  xgb_metrics["roc_auc"],
        "rf_cv":         rf_cv,
        "xgb_cv":        xgb_cv,
    }
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[train] Metadata saved → {META_PATH}")

    return rf, xgb_model, best_model, feature_cols


if __name__ == "__main__":
    train_pipeline("data/synthetic_data.csv")
