from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any


def _import_plotting() -> Any:
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "specdecselect-mpl"))
    os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required to generate plots.") from exc
    return plt


def plot_speedup_vs_candidate(path: Path, candidate_scores: list[dict[str, Any]]) -> None:
    plt = _import_plotting()
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [row["model_id"].split("/")[-1] for row in candidate_scores]
    values = [row["predicted_speedup"] for row in candidate_scores]
    ax.bar(labels, values, color="#2f6fed")
    ax.axhline(1.0, linestyle="--", color="#aa3333")
    ax.set_ylabel("Predicted Speedup")
    ax.set_title("Speedup vs Candidate")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_tar_vs_gamma(path: Path, gamma_metrics: dict[int, dict[str, Any]]) -> None:
    plt = _import_plotting()
    fig, ax = plt.subplots(figsize=(6, 4))
    gammas = list(sorted(gamma_metrics))
    tars = [gamma_metrics[gamma]["tar"] for gamma in gammas]
    ax.plot(gammas, tars, marker="o", color="#cc7a00")
    ax.set_xlabel("Gamma")
    ax.set_ylabel("TAR")
    ax.set_title("TAR vs Gamma")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_acceptance_vs_latency(path: Path, candidate_scores: list[dict[str, Any]]) -> None:
    plt = _import_plotting()
    fig, ax = plt.subplots(figsize=(6, 4))
    acceptances = [row["acceptance"] for row in candidate_scores]
    latencies = [row["gamma_metrics"][row["gamma"]]["speculative_round_latency"] for row in candidate_scores]
    ax.scatter(acceptances, latencies, color="#008a5c")
    ax.set_xlabel("Acceptance")
    ax.set_ylabel("Speculative Round Latency")
    ax.set_title("Acceptance vs Latency")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_draft_cost_vs_acceptance(path: Path, candidate_scores: list[dict[str, Any]]) -> None:
    plt = _import_plotting()
    fig, ax = plt.subplots(figsize=(6, 4))
    costs = [row["gamma_metrics"][row["gamma"]]["draft_latency_per_token"] for row in candidate_scores]
    acceptances = [row["acceptance"] for row in candidate_scores]
    ax.scatter(costs, acceptances, color="#6f42c1")
    ax.set_xlabel("Draft Latency Per Token")
    ax.set_ylabel("Acceptance")
    ax.set_title("Draft Cost vs Acceptance")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
