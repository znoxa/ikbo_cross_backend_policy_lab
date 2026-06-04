"""Plotting utilities for experiment outputs."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import pandas as pd


def plot_policy_latency(summary: pd.DataFrame, output_path: str) -> None:
    """Plot mean and p95 latency by policy."""

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = range(len(summary))
    ax.bar(x, summary["mean_latency_us"], label="mean")
    ax.plot(x, summary["p95_latency_us"], marker="o", label="p95")
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary["policy"], rotation=25, ha="right")
    ax.set_ylabel("Latency (microseconds)")
    ax.set_title("Execution-policy latency comparison")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_memory_vs_latency(summary: pd.DataFrame, output_path: str) -> None:
    """Plot policy trade-off between memory and latency."""

    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.scatter(summary["mean_peak_memory_mb"], summary["mean_latency_us"], s=90)
    for _, row in summary.iterrows():
        ax.annotate(row["policy"], (row["mean_peak_memory_mb"], row["mean_latency_us"]), xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Mean peak memory (MB)")
    ax.set_ylabel("Mean latency (microseconds)")
    ax.set_title("Memory-latency trade-off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_backend_speedup(backend_summary: pd.DataFrame, output_path: str) -> None:
    """Plot speedup versus materialized broadcast by backend."""

    pivot = backend_summary.pivot(index="backend", columns="policy", values="mean_speedup_vs_materialized")
    fig, ax = plt.subplots(figsize=(9, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Mean speedup vs materialized")
    ax.set_title("Policy speedup by backend")
    ax.legend(title="policy", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
