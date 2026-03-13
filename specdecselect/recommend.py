from __future__ import annotations

from pathlib import Path
from typing import Any

from specdecselect.benchmark import benchmark_pair
from specdecselect.candidates import build_candidate_list, filter_candidates
from specdecselect.models import HFBackend, check_compatibility
from specdecselect.report import write_run_bundle
from specdecselect.scoring import score_candidate
from specdecselect.utils import (
    DEFAULT_GAMMAS,
    builtin_prompt_paths,
    ensure_dir,
    load_prompts,
    repo_root,
    utc_timestamp,
)


def _resolve_prompt_paths(prompt_args: list[str] | None) -> list[Path]:
    if prompt_args:
        return [Path(path) for path in prompt_args]
    return builtin_prompt_paths()


def _serialize_gamma_benchmark(result: Any) -> dict[str, Any]:
    return {
        "acceptance": result.acceptance,
        "per_position_acceptance": result.per_position_acceptance,
        "empirical_expected_tokens": result.empirical_expected_tokens,
        "tar": result.iid_tar,
        "iid_tar": result.iid_tar,
        "baseline_latency_per_token": result.baseline_latency_per_token,
        "draft_latency_per_token": result.draft_latency_per_token,
        "speculative_round_latency": result.speculative_round_latency,
        "predicted_speedup": result.predicted_speedup,
        "prompt_acceptance_std": result.prompt_acceptance_std,
    }


def recommend_drafts(
    target_model: str,
    *,
    draft_candidates: list[str] | None = None,
    include_speculators: bool = False,
    device: str = "auto",
    prompt_paths: list[str] | None = None,
    top_k: int = 5,
    gammas: list[int] | None = None,
    output_dir: str | None = None,
    backend: Any | None = None,
) -> dict[str, Any]:
    backend = backend or HFBackend()
    resolved_device = backend.resolve_device(device) if hasattr(backend, "resolve_device") else device
    gammas = gammas or list(DEFAULT_GAMMAS)
    prompts = load_prompts(_resolve_prompt_paths(prompt_paths))
    target_profile = backend.get_model_profile(target_model, resolved_device)
    candidate_ids = build_candidate_list(
        target_profile.family,
        draft_candidates,
        include_speculators=include_speculators,
    )
    selection = filter_candidates(backend, target_profile, candidate_ids, resolved_device, gamma=max(gammas))
    device_profile = backend.get_device_profile(resolved_device)

    ranked = []
    for candidate_profile in selection.candidates:
        per_gamma = benchmark_pair(backend, target_model, candidate_profile.model_id, prompts, gammas, resolved_device)
        compatibility = check_compatibility(target_profile, candidate_profile, device_profile, gamma=max(gammas))
        score = score_candidate(
            model_id=candidate_profile.model_id,
            target_parameters=target_profile.parameter_count,
            draft_parameters=candidate_profile.parameter_count,
            compatibility_confidence=compatibility.confidence,
            estimated_vram_gb=compatibility.estimated_vram_gb,
            device_memory_gb=device_profile.total_memory_gb,
            gamma_metrics={gamma: _serialize_gamma_benchmark(result) for gamma, result in per_gamma.items()},
        )
        ranked.append(score.to_dict())

    ranked.sort(key=lambda item: item["score"], reverse=True)
    recommendations = ranked[:top_k]
    run_dir = ensure_dir(Path(output_dir) if output_dir else repo_root() / "results" / utc_timestamp())
    payload = {
        "mode": "recommend",
        "device": resolved_device,
        "target": target_profile.to_dict(),
        "prompt_bundles": sorted({prompt["bundle"] for prompt in prompts}),
        "rejected_candidates": selection.rejected,
        "recommendations": recommendations,
        "artifacts": {},
    }
    payload["artifacts"] = write_run_bundle(run_dir, payload, "recommend")
    return payload
