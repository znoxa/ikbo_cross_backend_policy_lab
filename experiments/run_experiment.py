"""Run the full cross-backend IKBO policy experiment.

Example:
    python experiments/run_experiment.py --n-shapes 1200 --output-dir outputs
"""

from __future__ import annotations

import argparse
import os
import sys

# Make repository root importable when the script is run from the project root.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.baseline import fixed_materialized_policy, memory_safe_heuristic_policy, threshold_heuristic_policy
from src.data_generator import generate_dataset
from src.evaluation import backend_breakdown, evaluate_policies, strategy_confusion
from src.model import CostAwareIKBOPolicy
from src.visualization import plot_backend_speedup, plot_memory_vs_latency, plot_policy_latency


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-backend IKBO policy-selection experiment")
    parser.add_argument("--n-shapes", type=int, default=800, help="Number of unique request shapes to simulate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for CSVs and figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = generate_dataset(n_shapes=args.n_shapes, random_seed=args.seed)
    dataset_path = os.path.join(args.output_dir, "synthetic_cross_backend_trace.csv")
    df.to_csv(dataset_path, index=False)

    policy_model = CostAwareIKBOPolicy(random_seed=args.seed)
    training_result = policy_model.fit(df)
    test_df = training_result.test_df.copy()

    policies = {
        "fixed_materialized": fixed_materialized_policy(test_df),
        "threshold_heuristic": threshold_heuristic_policy(test_df),
        "memory_safe_heuristic": memory_safe_heuristic_policy(test_df),
        "learned_cost_policy": policy_model.choose(test_df),
        "direct_classifier": policy_model.direct_classify(test_df),
    }

    summary = evaluate_policies(test_df, policies)
    backend_summary = backend_breakdown(test_df, policies)
    confusion = strategy_confusion(test_df, policies["learned_cost_policy"])

    summary_path = os.path.join(args.output_dir, "policy_summary.csv")
    backend_path = os.path.join(args.output_dir, "backend_breakdown.csv")
    confusion_path = os.path.join(args.output_dir, "learned_policy_confusion.csv")
    summary.to_csv(summary_path, index=False)
    backend_summary.to_csv(backend_path, index=False)
    confusion.to_csv(confusion_path)

    plot_policy_latency(summary, os.path.join(args.output_dir, "latency_comparison.png"))
    plot_memory_vs_latency(summary, os.path.join(args.output_dir, "memory_latency_tradeoff.png"))
    plot_backend_speedup(backend_summary, os.path.join(args.output_dir, "backend_speedup.png"))

    print("Experiment complete.")
    print(f"Synthetic trace: {dataset_path}")
    print(f"Policy summary: {summary_path}")
    print(f"Backend breakdown: {backend_path}")
    print(f"Learned policy direct-classifier accuracy: {training_result.classifier_accuracy:.3f}")
    print("\nSummary:")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
