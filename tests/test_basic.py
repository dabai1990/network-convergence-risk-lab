"""Basic tests for the network convergence risk prototype."""

from src.data_generator import FabricConfig, generate_dataset
from src.preprocessing import BASELINE_FEATURES, TOPOLOGY_FEATURES, split_dataset
from src.model import train_topology_aware_model


def test_generate_dataset_has_expected_columns():
    df = generate_dataset(n_samples=100, config=FabricConfig(random_seed=7))
    expected = set(TOPOLOGY_FEATURES + ["scenario_id", "scenario_type", "convergence_ms", "high_risk"])
    assert expected.issubset(df.columns)
    assert len(df) == 100
    assert df["convergence_ms"].min() > 0
    assert set(df["high_risk"].unique()).issubset({0, 1})


def test_split_dataset_shapes():
    df = generate_dataset(n_samples=200, config=FabricConfig(random_seed=9))
    split = split_dataset(df, BASELINE_FEATURES, test_size=0.25, random_seed=9)
    assert len(split.x_train) == 150
    assert len(split.x_test) == 50
    assert list(split.x_train.columns) == BASELINE_FEATURES


def test_topology_aware_model_predicts_probabilities():
    df = generate_dataset(n_samples=300, config=FabricConfig(random_seed=11))
    split = split_dataset(df, TOPOLOGY_FEATURES, test_size=0.30, random_seed=11)
    model = train_topology_aware_model(split.x_train, split.y_train)
    probs = model.predict_proba(split.x_test)[:, 1]
    assert len(probs) == len(split.x_test)
    assert ((probs >= 0) & (probs <= 1)).all()
