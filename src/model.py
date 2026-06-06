"""Improved topology-aware model for convergence-risk classification."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def train_topology_aware_model(x_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    """Train a lightweight random forest on topology and stress features.

    The model is intentionally chosen from scikit-learn to keep the prototype
    laptop-runnable while still capturing nonlinear interactions among failure
    size, redundancy loss, traffic skew, and update pressure.
    """
    model = RandomForestClassifier(
        n_estimators=220,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    return model


def feature_importance_frame(model: RandomForestClassifier, feature_names) -> pd.DataFrame:
    """Return sorted feature importances for model inspection."""
    return pd.DataFrame(
        {"feature": list(feature_names), "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
