"""Run the full reproducible convergence-risk experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import FabricConfig, generate_dataset
from src.preprocessing import BASELINE_FEATURES, TOPOLOGY_FEATURES, split_dataset, scale_for_linear_model
from src.baseline import train_baseline
from src.model import train_topology_aware_model, feature_importance_frame
from src.evaluation import evaluate_classifier, make_prediction_frame, roc_curve_frame
from src.visualization import plot_roc_curves, plot_feature_importance, plot_convergence_distribution


def main() -> None:
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    config = FabricConfig(
        n_leaves=16,
        n_spines=8,
        hosts_per_leaf=48,
        convergence_threshold_ms=450.0,
        random_seed=42,
    )

    df = generate_dataset(n_samples=3000, config=config)
    df.to_csv(output_dir / "synthetic_scenarios.csv", index=False)

    baseline_split = split_dataset(df, BASELINE_FEATURES, random_seed=config.random_seed)
    bx_train, bx_test, _ = scale_for_linear_model(baseline_split)
    baseline = train_baseline(bx_train, baseline_split.y_train)
    baseline_prob = baseline.predict_proba(bx_test)[:, 1]

    improved_split = split_dataset(df, TOPOLOGY_FEATURES, random_seed=config.random_seed)
    improved = train_topology_aware_model(improved_split.x_train, improved_split.y_train)
    improved_prob = improved.predict_proba(improved_split.x_test)[:, 1]

    metrics = pd.DataFrame(
        [
            evaluate_classifier("BaselineLogisticCounts", baseline_split.y_test, baseline_prob),
            evaluate_classifier("TopologyAwareRF", improved_split.y_test, improved_prob),
        ]
    )
    metrics.to_csv(output_dir / "metrics.csv", index=False)

    predictions = make_prediction_frame(
        improved_split.test_meta,
        improved_split.y_test.reset_index(drop=True),
        baseline_prob,
        improved_prob,
    )
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    importance = feature_importance_frame(improved, TOPOLOGY_FEATURES)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)

    roc_df = pd.concat(
        [
            roc_curve_frame("BaselineLogisticCounts", baseline_split.y_test, baseline_prob),
            roc_curve_frame("TopologyAwareRF", improved_split.y_test, improved_prob),
        ],
        ignore_index=True,
    )
    roc_df.to_csv(output_dir / "roc_curve_points.csv", index=False)

    plot_roc_curves(roc_df, output_dir / "roc_curve.png")
    plot_feature_importance(importance, output_dir / "feature_importance.png")
    plot_convergence_distribution(df, output_dir / "convergence_distribution.png")

    display_cols = ["method", "roc_auc", "f1", "precision", "recall", "accuracy"]
    print("\nExperiment completed. Metrics:")
    print(metrics[display_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nOutputs written to: {output_dir}")


if __name__ == "__main__":
    main()
