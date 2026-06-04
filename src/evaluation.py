"""Evaluation metrics for execution-policy experiments."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data_generator import STRATEGIES


def attach_policy_costs(df: pd.DataFrame, choices: pd.Series, label: str) -> pd.DataFrame:
    """Attach selected latency/memory columns for a policy."""

    out = df.copy()
    out[f"{label}_strategy"] = choices.values
    out[f"{label}_latency_us"] = [row[f"latency_us__{strategy}"] for (_, row), strategy in zip(out.iterrows(), choices)]
    out[f"{label}_peak_memory_mb"] = [row[f"peak_memory_mb__{strategy}"] for (_, row), strategy in zip(out.iterrows(), choices)]
    out[f"{label}_energy_proxy"] = [row[f"energy_proxy__{strategy}"] for (_, row), strategy in zip(out.iterrows(), choices)]
    out[f"{label}_memory_violation"] = out[f"{label}_peak_memory_mb"] > out["memory_budget_mb"]
    return out


def summarize_policy(df: pd.DataFrame, label: str) -> Dict[str, float]:
    """Summarize latency, memory, regret, and feasibility for one policy."""

    latency = df[f"{label}_latency_us"]
    memory = df[f"{label}_peak_memory_mb"]
    oracle_latency = df["oracle_latency_us"]
    materialized_latency = df["latency_us__materialized_broadcast"]
    materialized_memory = df["peak_memory_mb__materialized_broadcast"]

    return {
        "mean_latency_us": float(latency.mean()),
        "p50_latency_us": float(latency.quantile(0.50)),
        "p95_latency_us": float(latency.quantile(0.95)),
        "mean_peak_memory_mb": float(memory.mean()),
        "p95_peak_memory_mb": float(memory.quantile(0.95)),
        "mean_regret_vs_oracle_pct": float(((latency / oracle_latency) - 1.0).mean() * 100.0),
        "mean_speedup_vs_materialized": float((materialized_latency / latency).mean()),
        "mean_memory_reduction_vs_materialized_pct": float((1.0 - memory.mean() / materialized_memory.mean()) * 100.0),
        "memory_violation_rate_pct": float(df[f"{label}_memory_violation"].mean() * 100.0),
        "oracle_match_rate_pct": float((df[f"{label}_strategy"] == df["oracle_strategy"]).mean() * 100.0),
    }


def evaluate_policies(df: pd.DataFrame, policies: Dict[str, pd.Series]) -> pd.DataFrame:
    """Evaluate multiple policies and return one summary table."""

    working = df.copy()
    rows = []
    for label, choices in policies.items():
        working = attach_policy_costs(working, choices, label)
        row = summarize_policy(working, label)
        row["policy"] = label
        rows.append(row)
    cols = ["policy"] + [c for c in rows[0].keys() if c != "policy"]
    return pd.DataFrame(rows)[cols]


def backend_breakdown(df: pd.DataFrame, policies: Dict[str, pd.Series]) -> pd.DataFrame:
    """Evaluate policy quality by backend."""

    parts = []
    for backend, sub in df.groupby("backend"):
        local_policies = {name: choices.loc[sub.index] for name, choices in policies.items()}
        summary = evaluate_policies(sub, local_policies)
        summary.insert(0, "backend", backend)
        parts.append(summary)
    return pd.concat(parts, ignore_index=True)


def strategy_confusion(df: pd.DataFrame, choices: pd.Series) -> pd.DataFrame:
    """Return a confusion matrix against oracle strategy labels."""

    matrix = confusion_matrix(df["oracle_strategy"], choices, labels=STRATEGIES)
    return pd.DataFrame(matrix, index=[f"oracle:{s}" for s in STRATEGIES], columns=[f"pred:{s}" for s in STRATEGIES])
