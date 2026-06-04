"""Synthetic workload and backend cost generator for recommendation inference.

The generator creates trace-like rows for batched ranking requests. Each row
represents one request shape and one backend. The labels are simulated costs for
three execution strategies:

1. materialized_broadcast: explicitly repeat request embeddings for candidates.
2. indexed_lookup: avoid replication and read request vectors by index.
3. tiled_index_cache: an IKBO-style variant that models better locality for
   repeated request/candidate groups.

The purpose is not to reproduce a specific production system. It provides a
controlled, reproducible environment for studying policy selection under
cross-hardware cost differences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


STRATEGIES = ["materialized_broadcast", "indexed_lookup", "tiled_index_cache"]
BACKENDS = ["nvidia_h100_like", "mtia_like", "amd_mi_like", "cpu_vectorized"]


@dataclass(frozen=True)
class BackendProfile:
    """Simple backend parameters used by the synthetic cost model."""

    name: str
    memory_bandwidth_scale: float
    compute_scale: float
    index_overhead_scale: float
    cache_reuse_bonus: float
    launch_overhead_us: float
    memory_budget_mb: float


BACKEND_PROFILES: Dict[str, BackendProfile] = {
    "nvidia_h100_like": BackendProfile(
        "nvidia_h100_like", 1.00, 1.00, 0.72, 0.82, 7.0, 4096.0
    ),
    "mtia_like": BackendProfile(
        "mtia_like", 0.78, 0.92, 0.60, 0.74, 5.5, 3072.0
    ),
    "amd_mi_like": BackendProfile(
        "amd_mi_like", 0.86, 0.95, 0.80, 0.79, 7.5, 4096.0
    ),
    "cpu_vectorized": BackendProfile(
        "cpu_vectorized", 0.18, 0.30, 1.18, 0.93, 18.0, 1024.0
    ),
}


def _sample_request_shapes(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample recommendation request shapes with heavy-tailed candidate counts."""

    batch_size = rng.choice([16, 32, 64, 128, 256, 512], size=n, p=[0.08, 0.14, 0.22, 0.25, 0.2, 0.11])
    embedding_dim = rng.choice([64, 96, 128, 192, 256, 384, 512], size=n, p=[0.08, 0.08, 0.26, 0.18, 0.22, 0.12, 0.06])
    candidates_per_request = rng.choice(
        [32, 64, 128, 256, 512, 1024, 2048],
        size=n,
        p=[0.08, 0.12, 0.20, 0.23, 0.19, 0.13, 0.05],
    )
    interaction_depth = rng.choice([1, 2, 3, 4], size=n, p=[0.24, 0.36, 0.28, 0.12])
    candidate_feature_groups = rng.choice([2, 4, 8, 16], size=n, p=[0.16, 0.34, 0.34, 0.16])
    reuse_factor = rng.uniform(0.15, 0.95, size=n)
    sparsity = rng.uniform(0.05, 0.75, size=n)

    df = pd.DataFrame(
        {
            "batch_size": batch_size,
            "embedding_dim": embedding_dim,
            "candidates_per_request": candidates_per_request,
            "interaction_depth": interaction_depth,
            "candidate_feature_groups": candidate_feature_groups,
            "reuse_factor": reuse_factor,
            "sparsity": sparsity,
        }
    )
    return df


def _base_workload_terms(row: pd.Series) -> Dict[str, float]:
    total_pairs = float(row.batch_size * row.candidates_per_request)
    bytes_per_float = 4.0
    request_bytes_materialized = total_pairs * row.embedding_dim * bytes_per_float
    request_bytes_indexed = row.batch_size * row.embedding_dim * bytes_per_float
    candidate_bytes = total_pairs * row.embedding_dim * bytes_per_float * (1.0 - 0.28 * row.sparsity)
    compute_ops = total_pairs * row.embedding_dim * (1.0 + 0.35 * row.interaction_depth)
    locality = 0.30 + 0.70 * row.reuse_factor
    return {
        "total_pairs": total_pairs,
        "request_bytes_materialized": request_bytes_materialized,
        "request_bytes_indexed": request_bytes_indexed,
        "candidate_bytes": candidate_bytes,
        "compute_ops": compute_ops,
        "locality": locality,
    }


def _strategy_cost(row: pd.Series, profile: BackendProfile, strategy: str, rng: np.random.Generator) -> Dict[str, float]:
    t = _base_workload_terms(row)
    mb = 1024.0 * 1024.0

    if strategy == "materialized_broadcast":
        memory_bytes = t["request_bytes_materialized"] + t["candidate_bytes"]
        memory_term = memory_bytes / mb / (950.0 * profile.memory_bandwidth_scale)
        compute_term = t["compute_ops"] / (1.7e7 * profile.compute_scale)
        index_term = 0.0
        cache_term = 1.0
    elif strategy == "indexed_lookup":
        memory_bytes = t["request_bytes_indexed"] + t["candidate_bytes"] + 8.0 * t["total_pairs"]
        memory_term = memory_bytes / mb / (950.0 * profile.memory_bandwidth_scale)
        compute_term = t["compute_ops"] / (1.62e7 * profile.compute_scale)
        index_term = (t["total_pairs"] / 1.0e6) * profile.index_overhead_scale * (1.15 - 0.45 * row.reuse_factor)
        cache_term = 1.0
    elif strategy == "tiled_index_cache":
        group_bonus = np.log2(row.candidate_feature_groups + 1.0) / 5.0
        memory_bytes = (
            t["request_bytes_indexed"] * (1.0 + 0.08 * row.interaction_depth)
            + t["candidate_bytes"] * (1.0 - 0.10 * row.reuse_factor)
            + 4.0 * t["total_pairs"]
        )
        memory_term = memory_bytes / mb / (950.0 * profile.memory_bandwidth_scale)
        compute_term = t["compute_ops"] / (1.55e7 * profile.compute_scale)
        index_term = (t["total_pairs"] / 1.0e6) * profile.index_overhead_scale * (0.78 - 0.32 * row.reuse_factor)
        cache_term = profile.cache_reuse_bonus * (1.0 - 0.12 * group_bonus)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    jitter = rng.normal(1.0, 0.035)
    latency_us = profile.launch_overhead_us + 1000.0 * (memory_term + compute_term + index_term) * cache_term * jitter
    peak_memory_mb = memory_bytes / mb
    energy_proxy = latency_us * (0.55 + 0.45 * profile.compute_scale) + peak_memory_mb * 0.18
    return {
        f"latency_us__{strategy}": max(latency_us, 1.0),
        f"peak_memory_mb__{strategy}": peak_memory_mb,
        f"energy_proxy__{strategy}": energy_proxy,
    }


def generate_dataset(n_shapes: int = 1200, random_seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic cross-backend benchmark table.

    Parameters
    ----------
    n_shapes:
        Number of unique request shapes. The final dataset has n_shapes times
        the number of backends.
    random_seed:
        Seed for reproducibility.
    """

    rng = np.random.default_rng(random_seed)
    shapes = _sample_request_shapes(n_shapes, rng)
    rows: List[Dict[str, float]] = []
    for shape_id, row in shapes.iterrows():
        for backend in BACKENDS:
            profile = BACKEND_PROFILES[backend]
            record = row.to_dict()
            record.update({"shape_id": int(shape_id), "backend": backend, "memory_budget_mb": profile.memory_budget_mb})
            for strategy in STRATEGIES:
                record.update(_strategy_cost(row, profile, strategy, rng))
            latencies = {s: record[f"latency_us__{s}"] for s in STRATEGIES}
            feasible = [s for s in STRATEGIES if record[f"peak_memory_mb__{s}"] <= profile.memory_budget_mb]
            if feasible:
                best = min(feasible, key=lambda s: latencies[s])
            else:
                best = min(STRATEGIES, key=lambda s: record[f"peak_memory_mb__{s}"])
            record["oracle_strategy"] = best
            record["oracle_latency_us"] = record[f"latency_us__{best}"]
            record["oracle_peak_memory_mb"] = record[f"peak_memory_mb__{best}"]
            rows.append(record)
    return pd.DataFrame(rows)


def save_dataset(path: str, n_shapes: int = 1200, random_seed: int = 42) -> pd.DataFrame:
    """Generate and save a synthetic dataset to CSV."""

    df = generate_dataset(n_shapes=n_shapes, random_seed=random_seed)
    df.to_csv(path, index=False)
    return df
