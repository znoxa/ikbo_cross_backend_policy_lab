"""Feature preparation utilities."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES: List[str] = [
    "batch_size",
    "embedding_dim",
    "candidates_per_request",
    "interaction_depth",
    "candidate_feature_groups",
    "reuse_factor",
    "sparsity",
    "memory_budget_mb",
]
CATEGORICAL_FEATURES: List[str] = ["backend"]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable shape features used by policies."""

    out = df.copy()
    out["total_pairs"] = out["batch_size"] * out["candidates_per_request"]
    out["broadcast_amplification"] = out["candidates_per_request"]
    out["workload_size"] = out["total_pairs"] * out["embedding_dim"]
    out["reuse_x_depth"] = out["reuse_factor"] * out["interaction_depth"]
    out["sparsity_adjusted_work"] = out["workload_size"] * (1.0 - out["sparsity"])
    return out


def get_feature_columns() -> Tuple[List[str], List[str]]:
    """Return numeric and categorical feature names after feature expansion."""

    numeric = NUMERIC_FEATURES + [
        "total_pairs",
        "broadcast_amplification",
        "workload_size",
        "reuse_x_depth",
        "sparsity_adjusted_work",
    ]
    return numeric, CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Build a scikit-learn preprocessor for mixed tabular features."""

    numeric, categorical = get_feature_columns()
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("scaler", StandardScaler())]), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
