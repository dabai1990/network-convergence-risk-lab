# Methodology

## Research objective

This prototype studies a focused data-center networking problem: predicting whether a large-scale failure scenario will lead to high-risk routing convergence. The goal is to provide a reproducible workflow that connects simulation, feature engineering, model comparison, and evaluation.

## Synthetic topology

The experiment uses a compact leaf-spine topology with configurable numbers of leaf switches, spine switches, and hosts per leaf. Each leaf normally connects to every spine, producing multiple equal-cost paths and substantial redundancy.

The default topology is intentionally small enough to run on a laptop while still representing important fabric concepts:

- path diversity across spines;
- rack-level impact through leaf failures;
- control-plane update pressure after link and node failures;
- redundancy loss when available paths shrink.

## Failure scenarios

The generator samples four scenario classes:

1. `single_link`: one isolated leaf-spine link failure.
2. `rack_event`: one or more leaf failures plus additional link failures.
3. `spine_event`: one or more spine failures plus additional link failures.
4. `correlated_fabric_event`: combined leaf, spine, and link failures.

These are synthetic categories designed to create a range of convergence conditions. They should be interpreted as modeling assumptions, not production incident labels.

## Simulated convergence time

The convergence-time function is deliberately transparent. It combines several stress factors:

- redundancy loss;
- isolated leaf count;
- failed spine count;
- update pressure;
- traffic skew;
- impacted host ratio;
- remaining path diversity.

A random noise term introduces realistic variation while keeping the experiment reproducible through a fixed random seed.

## Prediction task

The target is binary classification:

```text
high_risk = 1 if simulated convergence time >= 450 ms else 0
```

The threshold can be changed through `FabricConfig.convergence_threshold_ms`.

## Baseline method

The baseline is logistic regression using only coarse failure-count features:

- failed leaf count;
- failed spine count;
- failed link count.

This baseline represents a simple operational heuristic: larger failures are assumed to be more dangerous.

## Improved method

The improved model is a topology-aware random forest using a richer feature set:

- failure counts;
- failed link ratio;
- active leaf and spine counts;
- minimum, mean, and standard deviation of remaining leaf degree;
- isolated leaf count;
- redundancy loss;
- path diversity ratio;
- impacted host ratio;
- traffic skew;
- update batch size and update pressure.

The random forest is used because it captures nonlinear interactions while remaining lightweight and interpretable enough for a small research prototype.

## Evaluation

The experiment reports:

- ROC-AUC;
- F1 score;
- precision;
- recall;
- accuracy;
- confusion-matrix counts.

It also exports row-level predictions and feature importances to make the results auditable.

## Reproducibility

The experiment uses fixed random seeds and writes all outputs to `outputs/`. Running the command below should reproduce the workflow after dependencies are installed:

```bash
python experiments/run_experiment.py
```
