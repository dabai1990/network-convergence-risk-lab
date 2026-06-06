# Network Convergence Risk Lab

A lightweight research prototype for simulating data-center fabric failure scenarios and predicting whether routing convergence will exceed an operational risk threshold.

## Project overview

Large cloud and enterprise data centers depend on network fabrics that must continue operating when links, switches, or whole failure domains degrade. This repository implements a reproducible Python prototype that generates synthetic leaf-spine network failure scenarios, simulates convergence behavior, extracts topology-aware features, and compares a simple baseline against an improved machine-learning model.

The prototype is intentionally narrow: it focuses on **risk classification for slow routing convergence under large-scale failure scenarios**, not on building a production network controller.

## Research problem

Given a data-center fabric topology and a failure scenario, predict whether the network is likely to experience **high-risk routing convergence**, defined as a simulated convergence time above a configured threshold.

This problem matters because slow convergence can increase packet loss, queue buildup, service instability, and operational uncertainty during failures. A compact risk-scoring workflow can help researchers evaluate which topology and failure features are most associated with delayed convergence.

## Why the topic matters

Reliable data-center networks are part of national-scale digital infrastructure. Cloud platforms, public-sector systems, logistics platforms, financial services, and AI infrastructure all rely on predictable network recovery after failures. This project studies one focused piece of that challenge: how to identify failure scenarios that are likely to produce delayed convergence, using reproducible simulation and validation.

## Repository structure

```text
network-convergence-risk-lab/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
  outputs/
    .gitkeep
```

## Installation

```bash
git clone <your-repo-url>
cd network-convergence-risk-lab
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
python -m pytest tests
```

The experiment generates synthetic data, trains the baseline and improved models, evaluates both methods, and writes outputs to `outputs/`.

## Methodology summary

The workflow has five stages:

1. Generate synthetic leaf-spine fabric failure scenarios.
2. Simulate routing-convergence time using transparent assumptions about failure size, redundancy loss, path diversity, and control-plane pressure.
3. Convert each scenario into structured features.
4. Compare two methods:
   - **Baseline:** logistic regression using only coarse failure-count features.
   - **Improved method:** random forest using topology-aware, redundancy, and stress features.
5. Evaluate using ROC-AUC, F1, precision, recall, accuracy, confusion matrix, and convergence-time error summaries.

## Example output

A typical run prints a table similar to:

```text
Method                 ROC-AUC   F1     Precision  Recall  Accuracy
Baseline               0.78      0.70   0.68       0.73    0.74
TopologyAwareRF        0.91      0.84   0.82       0.86    0.86
```

Exact values may vary slightly because the synthetic data includes controlled random variation. The experiment uses a fixed random seed by default for reproducibility.

Generated files include:

```text
outputs/metrics.csv
outputs/predictions.csv
outputs/feature_importance.csv
outputs/roc_curve.png
outputs/feature_importance.png
outputs/convergence_distribution.png
```

## Limitations

This is a research prototype. It does not emulate a specific vendor router, BGP implementation, or production control-plane stack. The data is synthetic, and the convergence model is an interpretable approximation rather than a packet-level simulator. See `docs/limitations.md` for details.

## Future work

Future versions could connect the generator to public topology traces, add protocol-specific convergence models, incorporate reinforcement-learning based adaptive routing policies, and validate against lab-testbed measurements.

## Disclaimer

This repository is a research prototype for experimentation and demonstration. It is not a production network-management system, does not make operational guarantees, and should not be used as the sole basis for infrastructure decisions.
