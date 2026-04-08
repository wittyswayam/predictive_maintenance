"""
evaluate.py
-----------
Comprehensive model evaluation: metrics + diagnostic plots.
Saves all plots to reports/figures/.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
    ConfusionMatrixDisplay
)

FIGURES_DIR = "reports/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)


# ── Styling ───────────────────────────────────────────────────────────────────
PALETTE = {"normal": "#2ecc71", "failure": "#e74c3c", "rf": "#3498db", "xgb": "#e67e22"}
plt.rcParams.update({
    "figure.facecolor": "#f8f9fa",
    "axes.facecolor":   "#ffffff",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "font.family":      "DejaVu Sans",
})


def print_metrics(y_test, y_pred, y_prob, model_name: str):
    """Print classification report + ROC-AUC."""
    from sklearn.metrics import roc_auc_score
    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"\n{'='*50}")
    print(f" {model_name} — Evaluation Report")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Failure"]))
    print(f" ROC-AUC : {roc_auc:.4f}")
    print(f"{'='*50}\n")
    return roc_auc


def plot_confusion_matrix(y_test, y_pred, model_name: str, save: bool = True):
    """Styled confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Failure"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    if save:
        path = os.path.join(FIGURES_DIR, f"confusion_matrix_{model_name.lower().replace(' ','_')}.png")
        fig.savefig(path, dpi=150)
        print(f"[evaluate] Saved → {path}")
    return fig


def plot_roc_curves(models_data: list, save: bool = True):
    """
    Overlay ROC curves for multiple models.

    models_data: list of dicts with keys: name, y_test, y_prob, color
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    for m in models_data:
        fpr, tpr, _ = roc_curve(m["y_test"], m["y_prob"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2.5, color=m["color"],
                label=f'{m["name"]} (AUC = {roc_auc:.3f})')

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random classifier")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    if save:
        path = os.path.join(FIGURES_DIR, "roc_curves.png")
        fig.savefig(path, dpi=150)
        print(f"[evaluate] Saved → {path}")
    return fig


def plot_precision_recall(models_data: list, save: bool = True):
    """Precision-Recall curve for each model."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for m in models_data:
        prec, rec, _ = precision_recall_curve(m["y_test"], m["y_prob"])
        pr_auc = auc(rec, prec)
        ax.plot(rec, prec, lw=2.5, color=m["color"],
                label=f'{m["name"]} (PR-AUC = {pr_auc:.3f})')

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=11)
    plt.tight_layout()
    if save:
        path = os.path.join(FIGURES_DIR, "precision_recall_curves.png")
        fig.savefig(path, dpi=150)
        print(f"[evaluate] Saved → {path}")
    return fig


def plot_feature_importance(model, feature_cols: list, model_name: str,
                            top_n: int = 12, save: bool = True):
    """Horizontal bar chart of top-N feature importances."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    feat_names = [feature_cols[i] for i in indices]
    feat_vals  = importances[indices]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = sns.color_palette("viridis", top_n)
    bars = ax.barh(range(top_n), feat_vals[::-1], color=colors[::-1], edgecolor="none")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(feat_names[::-1], fontsize=11)
    ax.set_xlabel("Feature Importance (Gini)", fontsize=12)
    ax.set_title(f"Top {top_n} Features — {model_name}", fontsize=14, fontweight="bold")

    for bar, val in zip(bars, feat_vals[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    if save:
        path = os.path.join(FIGURES_DIR, f"feature_importance_{model_name.lower().replace(' ','_')}.png")
        fig.savefig(path, dpi=150)
        print(f"[evaluate] Saved → {path}")
    return fig


def plot_probability_distribution(models_data: list, save: bool = True):
    """Histogram of predicted failure probabilities, split by true label."""
    fig, axes = plt.subplots(1, len(models_data), figsize=(7 * len(models_data), 5), sharey=True)
    if len(models_data) == 1:
        axes = [axes]

    for ax, m in zip(axes, models_data):
        for label, color, lname in [(0, PALETTE["normal"], "Normal"),
                                     (1, PALETTE["failure"], "Failure")]:
            mask = m["y_test"] == label
            ax.hist(m["y_prob"][mask], bins=40, alpha=0.65, color=color,
                    label=lname, edgecolor="white")
        ax.axvline(0.5, color="black", linestyle="--", lw=1.5, label="Threshold 0.5")
        ax.set_xlabel("Predicted Failure Probability", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_title(m["name"], fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)

    plt.suptitle("Predicted Probability Distribution", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save:
        path = os.path.join(FIGURES_DIR, "probability_distributions.png")
        fig.savefig(path, dpi=150)
        print(f"[evaluate] Saved → {path}")
    return fig


def run_evaluation(rf, xgb_model, X_test, y_test, feature_cols: list):
    """Run full evaluation suite for both models."""
    rf_prob  = rf.predict_proba(X_test)[:, 1]
    xgb_prob = xgb_model.predict_proba(X_test)[:, 1]
    rf_pred  = rf.predict(X_test)
    xgb_pred = xgb_model.predict(X_test)

    # Metrics
    rf_auc  = print_metrics(y_test, rf_pred,  rf_prob,  "Random Forest")
    xgb_auc = print_metrics(y_test, xgb_pred, xgb_prob, "XGBoost")

    models_data = [
        {"name": "Random Forest", "y_test": y_test, "y_prob": rf_prob,  "color": PALETTE["rf"]},
        {"name": "XGBoost",       "y_test": y_test, "y_prob": xgb_prob, "color": PALETTE["xgb"]},
    ]

    # Plots
    plot_confusion_matrix(y_test, rf_pred,  "Random Forest")
    plot_confusion_matrix(y_test, xgb_pred, "XGBoost")
    plot_roc_curves(models_data)
    plot_precision_recall(models_data)
    plot_feature_importance(rf,        feature_cols, "Random Forest")
    plot_feature_importance(xgb_model, feature_cols, "XGBoost")
    plot_probability_distribution(models_data)

    print(f"\n[evaluate] All figures saved to '{FIGURES_DIR}/'")
    return {"rf_auc": rf_auc, "xgb_auc": xgb_auc}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from preprocessing import run_preprocessing_pipeline, get_feature_columns
    from train_model import train_random_forest, train_xgboost

    X_train, X_test, y_train, y_test, scaler, df = run_preprocessing_pipeline("data/synthetic_data.csv")
    feature_cols = get_feature_columns(df)

    rf        = train_random_forest(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)

    run_evaluation(rf, xgb_model, X_test, y_test, feature_cols)
