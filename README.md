# IKBO Cross-Backend Policy Lab

A lightweight research prototype for studying **IKBO-style execution-policy selection** in cross-hardware recommendation inference.

This repository simulates how a recommendation inference system can choose among different request-to-candidate broadcast execution strategies across multiple backend profiles. It compares simple baselines with a learned, cost-aware policy that selects the fastest feasible strategy under memory constraints.

## Research problem

Large-scale recommendation inference often scores many candidate items against each user or request embedding. A straightforward implementation may explicitly replicate the request embedding across all candidate rows. This materialized broadcast is easy to implement, but it can create significant memory movement and peak-memory overhead.

The research problem in this repository is:

> Can a lightweight policy model select an IKBO-style execution strategy for each recommendation workload shape and backend, reducing latency and memory overhead compared with materialized broadcast and fixed heuristics?

The prototype studies three strategies:

1. `materialized_broadcast` — explicitly replicate request embeddings for candidate scoring.
2. `indexed_lookup` — avoid replication by using index-driven request lookup.
3. `tiled_index_cache` — an IKBO-inspired strategy that models locality-aware indexed reuse.

## Why the topic matters

Recommendation inference is a major workload for search, advertising, content ranking, e-commerce, social platforms, and public-interest information systems. Improving the efficiency of recommendation inference can reduce serving latency, hardware cost, and energy usage. Because real production systems run across different accelerators and CPU fallback paths, an execution strategy that works well on one backend may not be optimal on another.

This project focuses on a practical systems question: how to select the right execution primitive for the workload shape and backend instead of relying on a single implementation pattern.

## Repository structure

```text
ikbo_cross_backend_policy_lab/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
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
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment:

```bash
python experiments/run_experiment.py --n-shapes 800 --output-dir outputs
```

Run a smaller smoke test:

```bash
python experiments/run_experiment.py --n-shapes 200 --output-dir outputs_smoke
```

Run tests:

```bash
pytest tests
```

## Methodology summary

The experiment generates a synthetic benchmark table of recommendation inference request shapes. Each row combines:

- batch size;
- embedding dimension;
- candidates per request;
- interaction depth;
- candidate feature grouping;
- reuse factor;
- sparsity;
- backend profile.

For every row, the simulator estimates latency, peak memory, and an energy proxy for three execution strategies. The oracle strategy is the fastest strategy that satisfies the backend memory budget.

The project compares five policies:

1. `fixed_materialized` — always use explicit materialized broadcast.
2. `threshold_heuristic` — use hand-written thresholds based on candidate count, dimension, reuse, and depth.
3. `memory_safe_heuristic` — threshold heuristic with memory-budget fallback.
4. `learned_cost_policy` — train per-strategy latency regressors and choose the fastest feasible strategy.
5. `direct_classifier` — directly classify the oracle strategy.

Evaluation metrics include:

- mean latency;
- p95 latency;
- mean peak memory;
- p95 peak memory;
- regret versus oracle;
- speedup versus materialized broadcast;
- memory reduction versus materialized broadcast;
- memory violation rate;
- oracle strategy match rate;
- backend-specific breakdown.

## Example output

A typical run produces:

```text
outputs/
  synthetic_cross_backend_trace.csv
  policy_summary.csv
  backend_breakdown.csv
  learned_policy_confusion.csv
  latency_comparison.png
  memory_latency_tradeoff.png
  backend_speedup.png
```

Example console output:

```text
Experiment complete.
Synthetic trace: outputs/synthetic_cross_backend_trace.csv
Policy summary: outputs/policy_summary.csv
Backend breakdown: outputs/backend_breakdown.csv
Learned policy direct-classifier accuracy: 0.94
```

The exact values vary slightly with the random seed and sample size.

## Limitations

This is a research prototype, not a production benchmark. It uses a synthetic cost model rather than real GPU, accelerator, or CPU kernels. The backend profiles are simplified abstractions intended to test methodology, not to claim exact performance for any device. The energy metric is a proxy, not a measured power value.

## Future work

Possible extensions include:

- replacing the synthetic cost model with measured microbenchmark traces;
- adding real CUDA, Triton, CuTeDSL, CK, or CPU vectorized kernels;
- modeling multi-level interaction hierarchies;
- adding online policy adaptation under changing traffic;
- integrating uncertainty-aware policy selection;
- adding fairness-aware or service-level objective constraints;
- validating against public recommendation benchmarks or anonymized production traces.

## Disclaimer

This repository is a research prototype. It is designed to demonstrate a focused technical idea and reproducible experimental workflow. It does not claim production readiness, measured hardware speedups, real deployment, or adoption by any organization.
