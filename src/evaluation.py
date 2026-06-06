"""Evaluation utilities for convergence-risk models."""

from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_classifier(name: str, y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    """Compute classification metrics for a risk model."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "method": name,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def make_prediction_frame(meta: pd.DataFrame, y_true, baseline_prob, improved_prob) -> pd.DataFrame:
    """Create a row-level prediction output for auditability."""
    out = meta.copy().reset_index(drop=True)
    out["actual_high_risk"] = list(y_true)
    out["baseline_prob"] = baseline_prob
    out["improved_prob"] = improved_prob
    out["baseline_pred"] = (out["baseline_prob"] >= 0.5).astype(int)
    out["improved_pred"] = (out["improved_prob"] >= 0.5).astype(int)
    return out


def roc_curve_frame(method: str, y_true, y_prob) -> pd.DataFrame:
    """Return ROC curve coordinates as a DataFrame."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return pd.DataFrame({"method": method, "fpr": fpr, "tpr": tpr, "threshold": thresholds})
