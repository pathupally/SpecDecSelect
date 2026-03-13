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


def speculator_registry_path() -> Path:
    return data_dir() / "speculator_registry.yaml"


def load_registry(path: Path | None = None) -> dict[str, list[str]]:
    return load_yaml_mapping_list(path or registry_path())


def load_speculator_registry(path: Path | None = None) -> dict[str, list[str]]:
    return load_yaml_mapping_list(path or speculator_registry_path())


def registry_candidates_for_family(family: str, path: Path | None = None) -> list[str]:
    registry = load_registry(path)
    if family not in registry:
        raise ValueError(f"No candidate registry entries found for target family '{family}'.")
    return registry[family]


def speculator_candidates_for_family(family: str, path: Path | None = None) -> list[str]:
    registry = load_speculator_registry(path)
    return registry.get(family, [])


def build_candidate_list(
    target_family: str,
    user_candidates: list[str] | None = None,
    path: Path | None = None,
    *,
    include_speculators: bool = False,
    speculator_path: Path | None = None,
) -> list[str]:
    registry_candidates = registry_candidates_for_family(target_family, path)
    speculator_candidates = speculator_candidates_for_family(target_family, speculator_path) if include_speculators else []
    ordered: list[str] = []
    for model_id in registry_candidates + speculator_candidates + (user_candidates or []):
        if model_id not in ordered:
            ordered.append(model_id)
    return ordered


SPECULATOR_MODEL_HINTS = ("eagle", "speculator", "medusa", "mlp")


def is_specialized_speculator_checkpoint(model_id: str) -> bool:
    normalized = model_id.lower()
    return any(hint in normalized for hint in SPECULATOR_MODEL_HINTS)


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
        if is_specialized_speculator_checkpoint(model_id):
            rejected.append(
                {
                    "model_id": model_id,
                    "profile": None,
                    "compatibility": {
                        "compatible": False,
                        "reasons": [
                            "specialized speculator checkpoint is not benchmarkable with the current HF causal-LM backend"
                        ],
                        "confidence": 0.0,
                        "memory_fit": False,
                        "estimated_vram_gb": 0.0,
                    },
                    "rejection_kind": "unsupported_speculator",
                }
            )
            continue

        try:
            draft_profile = backend.get_model_profile(model_id, device)
        except Exception as exc:  # pragma: no cover - exercised by tests using fake backend
            rejected.append(
                {
                    "model_id": model_id,
                    "profile": None,
                    "compatibility": {
                        "compatible": False,
                        "reasons": [f"failed to load model profile: {exc}"],
                        "confidence": 0.0,
                        "memory_fit": False,
                        "estimated_vram_gb": 0.0,
                    },
                    "error": {"type": exc.__class__.__name__, "message": str(exc)},
                    "rejection_kind": "profile_load_error",
                }
            )
            continue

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
