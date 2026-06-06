"""Synthetic data generation for data-center fabric routing convergence research.

The generator builds a compact leaf-spine topology and samples failure scenarios.
It does not claim to represent any specific vendor protocol. The goal is to
produce reproducible, structured data for evaluating convergence-risk models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple
import itertools
import numpy as np
import pandas as pd

Edge = Tuple[str, str]


@dataclass(frozen=True)
class FabricConfig:
    """Configuration for a synthetic leaf-spine network fabric."""

    n_leaves: int = 16
    n_spines: int = 8
    hosts_per_leaf: int = 48
    convergence_threshold_ms: float = 450.0
    random_seed: int = 42


def build_leaf_spine_edges(config: FabricConfig) -> List[Edge]:
    """Return all leaf-spine links in a full bipartite fabric."""
    leaves = [f"leaf_{i}" for i in range(config.n_leaves)]
    spines = [f"spine_{j}" for j in range(config.n_spines)]
    return [(leaf, spine) for leaf in leaves for spine in spines]


def _sample_failed_components(
    rng: np.random.Generator, config: FabricConfig
) -> Tuple[List[str], List[str], List[Edge], str]:
    """Sample failed leaves, spines, and links with a scenario type label."""
    scenario_type = rng.choice(
        ["single_link", "rack_event", "spine_event", "correlated_fabric_event"],
        p=[0.38, 0.27, 0.22, 0.13],
    )
    leaves = [f"leaf_{i}" for i in range(config.n_leaves)]
    spines = [f"spine_{j}" for j in range(config.n_spines)]
    failed_leaves: List[str] = []
    failed_spines: List[str] = []
    failed_links: List[Edge] = []

    if scenario_type == "single_link":
        failed_links.append((rng.choice(leaves).item(), rng.choice(spines).item()))
    elif scenario_type == "rack_event":
        n_failed_leaves = int(rng.integers(1, min(4, config.n_leaves) + 1))
        failed_leaves = rng.choice(leaves, size=n_failed_leaves, replace=False).tolist()
        extra_links = int(rng.integers(1, 5))
        for _ in range(extra_links):
            failed_links.append((rng.choice(leaves).item(), rng.choice(spines).item()))
    elif scenario_type == "spine_event":
        n_failed_spines = int(rng.integers(1, min(3, config.n_spines) + 1))
        failed_spines = rng.choice(spines, size=n_failed_spines, replace=False).tolist()
        extra_links = int(rng.integers(0, 6))
        for _ in range(extra_links):
            failed_links.append((rng.choice(leaves).item(), rng.choice(spines).item()))
    else:
        n_failed_leaves = int(rng.integers(2, min(6, config.n_leaves) + 1))
        n_failed_spines = int(rng.integers(1, min(4, config.n_spines) + 1))
        failed_leaves = rng.choice(leaves, size=n_failed_leaves, replace=False).tolist()
        failed_spines = rng.choice(spines, size=n_failed_spines, replace=False).tolist()
        extra_links = int(rng.integers(4, 16))
        for _ in range(extra_links):
            failed_links.append((rng.choice(leaves).item(), rng.choice(spines).item()))

    # Remove duplicate links while preserving order.
    failed_links = list(dict.fromkeys(failed_links))
    return failed_leaves, failed_spines, failed_links, scenario_type


def _compute_features(
    config: FabricConfig,
    failed_leaves: List[str],
    failed_spines: List[str],
    failed_links: List[Edge],
    traffic_skew: float,
    update_batch_size: int,
) -> Dict[str, float]:
    """Compute transparent topology and control-plane stress features."""
    all_edges = build_leaf_spine_edges(config)
    failed_edges = set(failed_links)

    # Node failures imply all incident links are down.
    for leaf in failed_leaves:
        for s in range(config.n_spines):
            failed_edges.add((leaf, f"spine_{s}"))
    for spine in failed_spines:
        for l in range(config.n_leaves):
            failed_edges.add((f"leaf_{l}", spine))

    total_links = len(all_edges)
    failed_link_count = len(failed_edges)
    failed_link_ratio = failed_link_count / total_links

    active_spines = max(config.n_spines - len(failed_spines), 0)
    active_leaves = max(config.n_leaves - len(failed_leaves), 0)

    leaf_remaining_degree = []
    isolated_leaf_count = 0
    for leaf_idx in range(config.n_leaves):
        leaf = f"leaf_{leaf_idx}"
        if leaf in failed_leaves:
            degree = 0
        else:
            degree = sum((leaf, f"spine_{s}") not in failed_edges for s in range(config.n_spines))
        leaf_remaining_degree.append(degree)
        isolated_leaf_count += int(degree == 0)

    if leaf_remaining_degree:
        min_leaf_degree = float(np.min(leaf_remaining_degree))
        mean_leaf_degree = float(np.mean(leaf_remaining_degree))
        std_leaf_degree = float(np.std(leaf_remaining_degree))
    else:
        min_leaf_degree = mean_leaf_degree = std_leaf_degree = 0.0

    redundancy_loss = 1.0 - (mean_leaf_degree / max(config.n_spines, 1))
    path_diversity_after_failure = active_spines * active_leaves
    path_diversity_ratio = path_diversity_after_failure / max(config.n_leaves * config.n_spines, 1)

    impacted_hosts = len(failed_leaves) * config.hosts_per_leaf + isolated_leaf_count * config.hosts_per_leaf
    impacted_host_ratio = min(1.0, impacted_hosts / max(config.n_leaves * config.hosts_per_leaf, 1))

    control_plane_updates = failed_link_count * (1 + active_leaves) + len(failed_spines) * config.n_leaves
    update_pressure = control_plane_updates / max(update_batch_size, 1)

    return {
        "failed_leaf_count": len(failed_leaves),
        "failed_spine_count": len(failed_spines),
        "failed_link_count": failed_link_count,
        "failed_link_ratio": failed_link_ratio,
        "active_spine_count": active_spines,
        "active_leaf_count": active_leaves,
        "min_leaf_degree": min_leaf_degree,
        "mean_leaf_degree": mean_leaf_degree,
        "std_leaf_degree": std_leaf_degree,
        "isolated_leaf_count": isolated_leaf_count,
        "redundancy_loss": redundancy_loss,
        "path_diversity_ratio": path_diversity_ratio,
        "impacted_host_ratio": impacted_host_ratio,
        "traffic_skew": traffic_skew,
        "update_batch_size": update_batch_size,
        "update_pressure": update_pressure,
    }


def _simulate_convergence_ms(features: Dict[str, float], rng: np.random.Generator) -> float:
    """Simulate convergence time using interpretable stress terms."""
    base_ms = 85.0
    nonlinear_penalty = 260.0 * (features["redundancy_loss"] ** 1.7)
    isolation_penalty = 115.0 * features["isolated_leaf_count"]
    spine_penalty = 70.0 * features["failed_spine_count"]
    update_penalty = 38.0 * np.log1p(features["update_pressure"])
    traffic_penalty = 90.0 * features["traffic_skew"] * features["impacted_host_ratio"]
    diversity_credit = -85.0 * features["path_diversity_ratio"]
    noise = rng.normal(0.0, 35.0)
    convergence_ms = (
        base_ms
        + nonlinear_penalty
        + isolation_penalty
        + spine_penalty
        + update_penalty
        + traffic_penalty
        + diversity_credit
        + noise
    )
    return float(max(20.0, convergence_ms))


def generate_dataset(
    n_samples: int = 2500,
    config: FabricConfig | None = None,
) -> pd.DataFrame:
    """Generate a reproducible synthetic scenario dataset.

    Returns a DataFrame with topology features, simulated convergence time, and
    a binary high-risk target label.
    """
    config = config or FabricConfig()
    rng = np.random.default_rng(config.random_seed)
    rows: List[Dict[str, float]] = []

    for scenario_id in range(n_samples):
        failed_leaves, failed_spines, failed_links, scenario_type = _sample_failed_components(rng, config)
        traffic_skew = float(rng.beta(2.0, 5.0))
        update_batch_size = int(rng.choice([32, 64, 128, 256], p=[0.15, 0.35, 0.35, 0.15]))
        features = _compute_features(
            config, failed_leaves, failed_spines, failed_links, traffic_skew, update_batch_size
        )
        convergence_ms = _simulate_convergence_ms(features, rng)
        row: Dict[str, float] = {
            "scenario_id": scenario_id,
            "scenario_type": scenario_type,
            "convergence_ms": convergence_ms,
            "high_risk": int(convergence_ms >= config.convergence_threshold_ms),
            **features,
        }
        rows.append(row)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_dataset(n_samples=10)
    print(df.head())
