import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.baseline import memory_safe_heuristic_policy, threshold_heuristic_policy
from src.data_generator import BACKENDS, STRATEGIES, generate_dataset
from src.evaluation import evaluate_policies
from src.model import CostAwareIKBOPolicy
from src.preprocessing import add_derived_features


def test_dataset_has_expected_shape_and_columns():
    df = generate_dataset(n_shapes=10, random_seed=7)
    assert len(df) == 10 * len(BACKENDS)
    for strategy in STRATEGIES:
        assert f"latency_us__{strategy}" in df.columns
        assert f"peak_memory_mb__{strategy}" in df.columns
    assert "oracle_strategy" in df.columns


def test_feature_engineering_adds_derived_columns():
    df = generate_dataset(n_shapes=4, random_seed=11)
    enriched = add_derived_features(df)
    assert "total_pairs" in enriched.columns
    assert "broadcast_amplification" in enriched.columns
    assert (enriched["total_pairs"] == enriched["batch_size"] * enriched["candidates_per_request"]).all()


def test_baseline_and_evaluation_run():
    df = generate_dataset(n_shapes=16, random_seed=12)
    policies = {
        "threshold": threshold_heuristic_policy(df),
        "memory_safe": memory_safe_heuristic_policy(df),
    }
    summary = evaluate_policies(df, policies)
    assert set(summary["policy"]) == {"threshold", "memory_safe"}
    assert (summary["mean_latency_us"] > 0).all()


def test_cost_aware_policy_trains_and_predicts():
    df = generate_dataset(n_shapes=60, random_seed=5)
    policy = CostAwareIKBOPolicy(random_seed=5)
    result = policy.fit(df)
    choices = policy.choose(result.test_df)
    assert len(choices) == len(result.test_df)
    assert set(choices).issubset(set(STRATEGIES))
    assert 0.0 <= result.classifier_accuracy <= 1.0
