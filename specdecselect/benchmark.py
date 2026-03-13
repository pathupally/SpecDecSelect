from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from specdecselect.acceptance import acceptance_rate, empirical_expected_tokens, per_position_acceptance
from specdecselect.tar import solve_tar
from specdecselect.utils import safe_mean


@dataclass
class PromptBenchmark:
    prompt_id: str
    bundle: str
    prompt: str
    gamma: int
    accepted_tokens: int
    drafted_tokens: int
    acceptance: float
    accepted_prefix_length: int
    draft_latency: float
    target_latency: float
    verification_latency: float
    speculative_round_latency: float
    target_tokens: list[int]
    draft_tokens: list[int]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AggregateBenchmark:
    gamma: int
    prompts: list[PromptBenchmark]
    accepted_tokens: int
    drafted_tokens: int
    acceptance: float
    per_position_acceptance: list[float]
    empirical_expected_tokens: float
    iid_tar: float
    baseline_latency_per_token: float
    draft_latency_per_token: float
    speculative_round_latency: float
    predicted_speedup: float
    prompt_acceptance_std: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["prompts"] = [prompt.to_dict() for prompt in self.prompts]
        return payload


def _accepted_prefix_length(draft_tokens: list[int], target_tokens: list[int]) -> int:
    accepted = 0
    for draft_token, target_token in zip(draft_tokens, target_tokens):
        if draft_token != target_token:
            break
        accepted += 1
    return accepted


def benchmark_prompt(
    backend: Any,
    target_model: str,
    draft_model: str,
    prompt_row: dict[str, str],
    gamma: int,
    device: str,
) -> PromptBenchmark:
    prompt = prompt_row["prompt"]
    draft_tokens = backend.draft_tokens(draft_model, prompt, gamma, device)
    target_tokens = backend.verify_tokens(target_model, prompt, draft_tokens, device)
    accepted_prefix = _accepted_prefix_length(draft_tokens, target_tokens)
    drafted = len(draft_tokens)
    target_latency = backend.baseline_latency(target_model, prompt, device)
    draft_latency = backend.draft_latency(draft_model, prompt, gamma, device)
    verification_latency = backend.verification_latency(target_model, prompt, draft_tokens, device)
    warnings: list[str] = []
    if drafted < gamma:
        warnings.append("draft generated fewer tokens than requested")

    return PromptBenchmark(
        prompt_id=prompt_row["prompt_id"],
        bundle=prompt_row["bundle"],
        prompt=prompt,
        gamma=gamma,
        accepted_tokens=accepted_prefix,
        drafted_tokens=drafted,
        acceptance=acceptance_rate(accepted_prefix, drafted),
        accepted_prefix_length=accepted_prefix,
        draft_latency=draft_latency / max(drafted, 1),
        target_latency=target_latency,
        verification_latency=verification_latency,
        speculative_round_latency=draft_latency + verification_latency,
        target_tokens=target_tokens,
        draft_tokens=draft_tokens,
        warnings=warnings,
    )


def aggregate_benchmark(prompts: list[PromptBenchmark], gamma: int) -> AggregateBenchmark:
    accepted_tokens = sum(prompt.accepted_tokens for prompt in prompts)
    drafted_tokens = sum(prompt.drafted_tokens for prompt in prompts)
    acceptance = acceptance_rate(accepted_tokens, drafted_tokens)
    position_acceptance = per_position_acceptance((prompt.accepted_prefix_length for prompt in prompts), gamma)
    expectation = empirical_expected_tokens(position_acceptance)
    baseline_latency = safe_mean(prompt.target_latency for prompt in prompts)
    draft_latency = safe_mean(prompt.draft_latency for prompt in prompts)
    speculative_round_latency = safe_mean(prompt.speculative_round_latency for prompt in prompts)
    cost_ratio = speculative_round_latency / baseline_latency if baseline_latency else float(gamma + 1)
    tar = solve_tar(cost_ratio, gamma)
    predicted_speedup = (baseline_latency * expectation) / speculative_round_latency if speculative_round_latency else 0.0
    acceptances = [prompt.acceptance for prompt in prompts]
    mean = safe_mean(acceptances)
    variance = safe_mean((value - mean) ** 2 for value in acceptances)
    return AggregateBenchmark(
        gamma=gamma,
        prompts=prompts,
        accepted_tokens=accepted_tokens,
        drafted_tokens=drafted_tokens,
        acceptance=acceptance,
        per_position_acceptance=position_acceptance,
        empirical_expected_tokens=expectation,
        iid_tar=tar,
        baseline_latency_per_token=baseline_latency,
        draft_latency_per_token=draft_latency,
        speculative_round_latency=speculative_round_latency,
        predicted_speedup=predicted_speedup,
        prompt_acceptance_std=variance ** 0.5,
    )


def benchmark_pair(
    backend: Any,
    target_model: str,
    draft_model: str,
    prompts: list[dict[str, str]],
    gammas: list[int],
    device: str,
) -> dict[int, AggregateBenchmark]:
    results: dict[int, AggregateBenchmark] = {}
    for gamma in gammas:
        per_prompt = [benchmark_prompt(backend, target_model, draft_model, prompt_row, gamma, device) for prompt_row in prompts]
        results[gamma] = aggregate_benchmark(per_prompt, gamma)
    return results

