# Methodology

## 1. Motivation

Recommendation inference frequently expands a small number of request-side vectors across many candidate items. Explicit expansion is convenient, but it can create redundant memory traffic and high peak memory. IKBO-style execution avoids materializing the repeated request tensor and instead performs index-driven lookup inside the computational path.

This repository studies a higher-level systems question: given multiple execution strategies and multiple hardware-like backend profiles, can a lightweight policy choose the best strategy for each workload shape?

## 2. Workload generation

The synthetic data generator creates request shapes with the following features:

- `batch_size`: number of requests served together;
- `embedding_dim`: request and candidate embedding dimension;
- `candidates_per_request`: number of candidates scored for each request;
- `interaction_depth`: number of interaction layers or scoring stages;
- `candidate_feature_groups`: number of grouped candidate features;
- `reuse_factor`: how much request-side data can be reused;
- `sparsity`: fraction of candidate-side feature sparsity;
- `backend`: a hardware-like execution profile.

The generator intentionally includes heavy-tailed candidate counts to mimic the fact that ranking workloads often contain both small and very large request shapes.

## 3. Backend profiles

The project defines four abstract backend profiles:

- `nvidia_h100_like`;
- `mtia_like`;
- `amd_mi_like`;
- `cpu_vectorized`.

Each profile has simplified parameters for memory bandwidth scale, compute scale, index overhead, cache reuse benefit, launch overhead, and memory budget. These are not claims about real hardware. They exist to test whether a policy can adapt to backend-dependent trade-offs.

## 4. Execution strategies

### 4.1 Materialized broadcast

The baseline strategy explicitly repeats request embeddings across candidate rows. It has no index lookup overhead, but it increases memory movement and peak memory roughly in proportion to `batch_size * candidates_per_request * embedding_dim`.

### 4.2 Indexed lookup

The indexed strategy does not materialize the repeated request tensor. It reads request vectors by index when scoring candidate rows. This reduces memory pressure but introduces index lookup overhead.

### 4.3 Tiled index cache

The tiled strategy models a more advanced IKBO-style implementation. It combines index-driven lookup with locality-aware tiling and cache reuse. The strategy is expected to help most when reuse is high and interaction depth is larger.

## 5. Label construction

For each workload and backend, the simulator estimates latency, peak memory, and energy proxy for every strategy. The oracle strategy is the fastest strategy that satisfies the backend memory budget. If all strategies violate memory budget, the oracle chooses the lowest-memory strategy.

## 6. Policies evaluated

The experiment evaluates:

1. fixed materialized baseline;
2. threshold heuristic;
3. memory-safe heuristic;
4. learned cost-aware policy;
5. direct classifier.

The learned cost-aware policy trains one latency regressor per strategy. At inference time, it predicts strategy latencies and selects the fastest feasible strategy under the backend memory budget.

## 7. Metrics

The main metrics are:

- mean and p95 latency;
- mean and p95 peak memory;
- regret versus oracle;
- speedup versus materialized broadcast;
- memory reduction versus materialized broadcast;
- memory violation rate;
- oracle match rate;
- backend-specific speedup;
- confusion matrix against oracle strategy.

## 8. Reproducibility

The entire experiment can be reproduced with:

```bash
python experiments/run_experiment.py --n-shapes 800 --seed 42 --output-dir outputs
```

All generated CSV files and plots are written to the chosen output directory.
