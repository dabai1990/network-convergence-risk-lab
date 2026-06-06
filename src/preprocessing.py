"""Preprocessing utilities for convergence-risk experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASELINE_FEATURES = [
    "failed_leaf_count",
    "failed_spine_count",
    "failed_link_count",
]

TOPOLOGY_FEATURES = [
    "failed_leaf_count",
    "failed_spine_count",
    "failed_link_count",
    "failed_link_ratio",
    "active_spine_count",
    "active_leaf_count",
    "min_leaf_degree",
    "mean_leaf_degree",
    "std_leaf_degree",
    "isolated_leaf_count",
    "redundancy_loss",
    "path_diversity_ratio",
    "impacted_host_ratio",
    "traffic_skew",
    "update_batch_size",
    "update_pressure",
]


@dataclass
class SplitData:
    """Container for train/test data used by both baseline and improved models."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_meta: pd.DataFrame
    test_meta: pd.DataFrame


def validate_columns(df: pd.DataFrame, features: List[str]) -> None:
    """Raise a clear error if expected feature columns are missing."""
    required = set(features + ["high_risk", "convergence_ms", "scenario_id", "scenario_type"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def split_dataset(
    df: pd.DataFrame,
    features: List[str],
    test_size: float = 0.30,
    random_seed: int = 42,
) -> SplitData:
    """Create a stratified train/test split for risk classification."""
    validate_columns(df, features)
    x = df[features].copy()
    y = df["high_risk"].astype(int).copy()
    meta = df[["scenario_id", "scenario_type", "convergence_ms"]].copy()
    x_train, x_test, y_train, y_test, meta_train, meta_test = train_test_split(
        x, y, meta, test_size=test_size, random_state=random_seed, stratify=y
    )
    return SplitData(x_train, x_test, y_train, y_test, meta_train, meta_test)


def scale_for_linear_model(split: SplitData) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Standardize features for the logistic-regression baseline."""
    scaler = StandardScaler()
    x_train_scaled = pd.DataFrame(
        scaler.fit_transform(split.x_train),
        columns=split.x_train.columns,
        index=split.x_train.index,
    )
    x_test_scaled = pd.DataFrame(
        scaler.transform(split.x_test),
        columns=split.x_test.columns,
        index=split.x_test.index,
    )
    return x_train_scaled, x_test_scaled, scaler
