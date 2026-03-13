from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from specdecselect.models import CompatibilityResult, ModelProfile, RuntimeBackend, check_compatibility
from specdecselect.utils import data_dir, load_yaml_mapping_list


@dataclass
class CandidateSelection:
    target_profile: ModelProfile
    candidates: list[ModelProfile]
    rejected: list[dict[str, object]]


def registry_path() -> Path:
    return data_dir() / "candidate_registry.yaml"


def load_registry(path: Path | None = None) -> dict[str, list[str]]:
    return load_yaml_mapping_list(path or registry_path())


def registry_candidates_for_family(family: str, path: Path | None = None) -> list[str]:
    registry = load_registry(path)
    if family not in registry:
        raise ValueError(f"No candidate registry entries found for target family '{family}'.")
    return registry[family]


def build_candidate_list(target_family: str, user_candidates: list[str] | None = None, path: Path | None = None) -> list[str]:
    registry_candidates = registry_candidates_for_family(target_family, path)
    ordered: list[str] = []
    for model_id in registry_candidates + (user_candidates or []):
        if model_id not in ordered:
            ordered.append(model_id)
    return ordered


def filter_candidates(
    backend: RuntimeBackend,
    target_profile: ModelProfile,
    candidate_ids: list[str],
    device: str,
    *,
    gamma: int,
) -> CandidateSelection:
    device_profile = backend.get_device_profile(device)
    accepted: list[ModelProfile] = []
    rejected: list[dict[str, object]] = []

    for model_id in candidate_ids:
        draft_profile = backend.get_model_profile(model_id, device)
        compatibility: CompatibilityResult = check_compatibility(target_profile, draft_profile, device_profile, gamma=gamma)
        if compatibility.compatible:
            accepted.append(draft_profile)
        else:
            rejected.append(
                {
                    "model_id": model_id,
                    "profile": draft_profile.to_dict(),
                    "compatibility": compatibility.to_dict(),
                }
            )
    return CandidateSelection(target_profile=target_profile, candidates=accepted, rejected=rejected)

