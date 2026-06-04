"""Baseline execution-policy heuristics."""

from __future__ import annotations

import pandas as pd

from src.data_generator import STRATEGIES


def fixed_materialized_policy(df: pd.DataFrame) -> pd.Series:
    """Always choose explicit materialized broadcast.

    This reflects a conservative implementation that optimizes developer
    simplicity rather than memory movement.
    """

    return pd.Series(["materialized_broadcast"] * len(df), index=df.index)


def threshold_heuristic_policy(df: pd.DataFrame) -> pd.Series:
    """A hand-written policy based on candidate count and reuse.

    The heuristic uses simple intuition: explicit materialization may be
    acceptable for small candidate sets, indexed lookup helps for large
    candidate sets, and tiled index caching helps when reuse is high.
    """

    choices = []
    for _, row in df.iterrows():
        if row.candidates_per_request <= 128 and row.embedding_dim <= 128:
            choices.append("materialized_broadcast")
        elif row.reuse_factor >= 0.62 and row.interaction_depth >= 2:
            choices.append("tiled_index_cache")
        else:
            choices.append("indexed_lookup")
    return pd.Series(choices, index=df.index)


def memory_safe_heuristic_policy(df: pd.DataFrame) -> pd.Series:
    """Heuristic with a memory-budget fallback."""

    choices = threshold_heuristic_policy(df)
    safe_choices = []
    for idx, row in df.iterrows():
        choice = choices.loc[idx]
        if row[f"peak_memory_mb__{choice}"] <= row.memory_budget_mb:
            safe_choices.append(choice)
            continue
        feasible = [s for s in STRATEGIES if row[f"peak_memory_mb__{s}"] <= row.memory_budget_mb]
        if feasible:
            safe_choices.append(min(feasible, key=lambda s: row[f"latency_us__{s}"]))
        else:
            safe_choices.append(min(STRATEGIES, key=lambda s: row[f"peak_memory_mb__{s}"]))
    return pd.Series(safe_choices, index=df.index)
