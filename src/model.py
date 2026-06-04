"""Improved cost-aware policy model for IKBO-style execution selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_generator import STRATEGIES
from src.preprocessing import add_derived_features, build_preprocessor, get_feature_columns


@dataclass
class PolicyTrainingResult:
    """Container for trained models and holdout split."""

    classifier: Pipeline
    regressors: Dict[str, Pipeline]
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    classifier_accuracy: float


class CostAwareIKBOPolicy:
    """Predict strategy costs and choose the fastest feasible strategy.

    The model represents a lightweight policy layer that could sit above
    backend-specific kernels. It uses request shape, backend, reuse, sparsity,
    and memory budget features to select among materialized broadcast,
    indexed lookup, and tiled index caching.
    """

    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self.classifier: Pipeline | None = None
        self.regressors: Dict[str, Pipeline] = {}
        self.feature_columns = None

    def fit(self, df: pd.DataFrame) -> PolicyTrainingResult:
        """Train direct classifier and per-strategy latency regressors."""

        enriched = add_derived_features(df)
        numeric, categorical = get_feature_columns()
        self.feature_columns = numeric + categorical
        train_df, test_df = train_test_split(
            enriched, test_size=0.25, random_state=self.random_seed, stratify=enriched["backend"]
        )

        x_train = train_df[self.feature_columns]
        x_test = test_df[self.feature_columns]
        y_train = train_df["oracle_strategy"]
        y_test = test_df["oracle_strategy"]

        self.classifier = Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=10,
                        min_samples_leaf=6,
                        random_state=self.random_seed,
                        class_weight="balanced",
                    ),
                ),
            ]
        )
        self.classifier.fit(x_train, y_train)
        classifier_accuracy = accuracy_score(y_test, self.classifier.predict(x_test))

        self.regressors = {}
        for strategy in STRATEGIES:
            target = f"latency_us__{strategy}"
            reg = Pipeline(
                steps=[
                    ("prep", build_preprocessor()),
                    (
                        "reg",
                        DecisionTreeRegressor(
                            max_depth=10,
                            min_samples_leaf=6,
                            random_state=self.random_seed,
                        ),
                    ),
                ]
            )
            reg.fit(x_train, train_df[target])
            self.regressors[strategy] = reg

        return PolicyTrainingResult(
            classifier=self.classifier,
            regressors=self.regressors,
            train_df=train_df,
            test_df=test_df,
            classifier_accuracy=classifier_accuracy,
        )

    def predict_latency_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return predicted latency for each strategy."""

        if not self.regressors or self.feature_columns is None:
            raise RuntimeError("Policy must be fitted before prediction.")
        enriched = add_derived_features(df)
        x = enriched[self.feature_columns]
        preds = {}
        for strategy, reg in self.regressors.items():
            preds[strategy] = reg.predict(x)
        return pd.DataFrame(preds, index=df.index)

    def choose(self, df: pd.DataFrame, prefer_memory_safe: bool = True) -> pd.Series:
        """Choose strategies with predicted latency and memory feasibility."""

        pred_latency = self.predict_latency_table(df)
        choices = []
        for idx, row in df.iterrows():
            candidate_strategies = STRATEGIES
            if prefer_memory_safe:
                feasible = [s for s in STRATEGIES if row[f"peak_memory_mb__{s}"] <= row.memory_budget_mb]
                candidate_strategies = feasible if feasible else STRATEGIES
            best = min(candidate_strategies, key=lambda s: pred_latency.loc[idx, s])
            choices.append(best)
        return pd.Series(choices, index=df.index, name="cost_aware_policy")

    def direct_classify(self, df: pd.DataFrame) -> pd.Series:
        """Predict the oracle strategy class directly."""

        if self.classifier is None or self.feature_columns is None:
            raise RuntimeError("Policy must be fitted before prediction.")
        enriched = add_derived_features(df)
        return pd.Series(self.classifier.predict(enriched[self.feature_columns]), index=df.index)
