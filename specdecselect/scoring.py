from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from specdecselect.acceptance import acceptance_stability


@dataclass
class CandidateScore:
    model_id: str
    gamma: int
    predicted_speedup: float
    acceptance: float
    tar: float
    size_ratio: float
    compatibility_confidence: float
    memory_efficiency: float
    stability: float
    score: float
    category: str
    warnings: list[str]
    gamma_metrics: dict[int, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def categorize(score: float, predicted_speedup: float) -> str:
    if predicted_speedup >= 1.05 and score >= 0.6:
        return "Recommended"
    if predicted_speedup >= 0.95 and score >= 0.4:
        return "Borderline"
    return "Not Recommended"


def choose_recommended_gamma(gamma_metrics: dict[int, dict[str, Any]]) -> int:
    ranked = sorted(gamma_metrics.items(), key=lambda item: (item[1]["predicted_speedup"], -item[0]), reverse=True)
    return ranked[0][0]


def score_candidate(
    model_id: str,
    target_parameters: int,
    draft_parameters: int,
    compatibility_confidence: float,
    estimated_vram_gb: float,
    device_memory_gb: float,
    gamma_metrics: dict[int, dict[str, Any]],
) -> CandidateScore:
    gamma = choose_recommended_gamma(gamma_metrics)
    chosen = gamma_metrics[gamma]
    size_ratio = draft_parameters / target_parameters if target_parameters else 1.0
    memory_efficiency = max(0.0, min(1.0, 1.0 - (estimated_vram_gb / max(device_memory_gb, 1.0))))
    stability = acceptance_stability(metric["acceptance"] for metric in gamma_metrics.values())
    score = (
        chosen["predicted_speedup"] * 0.45
        + stability * 0.15
        + (1.0 - size_ratio) * 0.15
        + compatibility_confidence * 0.15
        + memory_efficiency * 0.10
    )
    warnings: list[str] = []
    if chosen["predicted_speedup"] < 1.0:
        warnings.append("likely slowdown")
    if chosen["acceptance"] < chosen["tar"]:
        warnings.append("acceptance below break-even threshold")
    if compatibility_confidence < 0.75:
        warnings.append("compatibility confidence is low")

    return CandidateScore(
        model_id=model_id,
        gamma=gamma,
        predicted_speedup=chosen["predicted_speedup"],
        acceptance=chosen["acceptance"],
        tar=chosen["tar"],
        size_ratio=size_ratio,
        compatibility_confidence=compatibility_confidence,
        memory_efficiency=memory_efficiency,
        stability=stability,
        score=score,
        category=categorize(score, chosen["predicted_speedup"]),
        warnings=warnings,
        gamma_metrics=gamma_metrics,
    )

