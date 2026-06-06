"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_roc_curves(roc_df: pd.DataFrame, output_path: str | Path) -> None:
    """Plot ROC curves for all methods in roc_df."""
    output_path = Path(output_path)
    plt.figure(figsize=(7, 5))
    for method, group in roc_df.groupby("method"):
        plt.plot(group["fpr"], group["tpr"], label=method)
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Routing Convergence High-Risk Classification")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_feature_importance(importance_df: pd.DataFrame, output_path: str | Path, top_n: int = 10) -> None:
    """Plot the top feature importances from the improved model."""
    output_path = Path(output_path)
    top = importance_df.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, 5))
    plt.barh(top["feature"], top["importance"])
    plt.xlabel("Importance")
    plt.title("Topology-Aware Model Feature Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_convergence_distribution(df: pd.DataFrame, output_path: str | Path) -> None:
    """Plot simulated convergence-time distribution by risk label."""
    output_path = Path(output_path)
    plt.figure(figsize=(7, 5))
    for label, group in df.groupby("high_risk"):
        name = "High risk" if int(label) == 1 else "Normal risk"
        plt.hist(group["convergence_ms"], bins=30, alpha=0.55, label=name)
    plt.xlabel("Simulated convergence time (ms)")
    plt.ylabel("Scenario count")
    plt.title("Synthetic Convergence-Time Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
