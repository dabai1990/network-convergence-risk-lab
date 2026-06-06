"""Baseline model for convergence-risk classification."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression


def train_baseline(x_train, y_train) -> LogisticRegression:
    """Train a simple logistic regression on coarse failure-count features."""
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(x_train, y_train)
    return model
