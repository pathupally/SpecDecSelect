from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Protocol


FAMILY_ALIASES = {
    "llama": ("llama", "tinyllama", "llama3", "llama31", "llama32"),
    "qwen": ("qwen", "qwen2", "qwen25", "qwen3"),
    "mistral": ("mistral",),
    "phi": ("phi",),
    "gpt_neox": ("gptneox", "gpt_neox", "pythia"),
}


@dataclass
class DeviceProfile:
    name: str
    total_memory_gb: float


@dataclass
class ModelProfile:
    model_id: str
    family: str
    architecture: str
    tokenizer_class: str
    parameter_count: int
    dtype: str = "float16"
    max_position_embeddings: int = 4096
    vocab_size: int = 0
    eos_token_id: int | None = None
    bos_token_id: int | None = None
    pad_token_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompatibilityResult:
    compatible: bool
    reasons: list[str]
    confidence: float
    memory_fit: bool
    estimated_vram_gb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RuntimeBackend(Protocol):
    def get_model_profile(self, model_id: str, device: str) -> ModelProfile: ...
    def get_device_profile(self, device: str) -> DeviceProfile: ...
    def baseline_latency(self, model_id: str, prompt: str, device: str) -> float: ...
    def draft_tokens(self, model_id: str, prompt: str, gamma: int, device: str) -> list[int]: ...
    def verify_tokens(self, model_id: str, prompt: str, draft_tokens: list[int], device: str) -> list[int]: ...
    def target_next_tokens(self, model_id: str, prompt: str, count: int, device: str) -> list[int]: ...
    def verification_latency(self, model_id: str, prompt: str, draft_tokens: list[int], device: str) -> float: ...
    def draft_latency(self, model_id: str, prompt: str, gamma: int, device: str) -> float: ...


def infer_family(model_id: str, architecture: str) -> str:
    haystack = f"{model_id} {architecture}".lower().replace("-", "").replace(".", "")
    for family, aliases in FAMILY_ALIASES.items():
        if any(alias in haystack for alias in aliases):
            return family
    return architecture.lower()


def estimate_runtime_vram_gb(parameter_count: int, dtype: str, batch_size: int = 1, gamma: int = 8) -> float:
    bytes_per_param = 2 if "16" in dtype else 4
    weights_gb = parameter_count * bytes_per_param / (1024 ** 3)
    kv_cache_gb = batch_size * max(gamma, 1) * 0.06
    overhead_gb = max(0.8, weights_gb * 0.15)
    return weights_gb + kv_cache_gb + overhead_gb


def check_compatibility(
    target: ModelProfile,
    draft: ModelProfile,
    device: DeviceProfile,
    *,
    gamma: int = 8,
) -> CompatibilityResult:
    reasons: list[str] = []
    compatible = True

    if draft.parameter_count >= target.parameter_count:
        compatible = False
        reasons.append("draft has equal or more parameters than target")
    if draft.tokenizer_class != target.tokenizer_class:
        compatible = False
        reasons.append("tokenizer classes differ")
    if draft.architecture != target.architecture:
        compatible = False
        reasons.append("architectures differ")
    if draft.vocab_size and target.vocab_size and draft.vocab_size != target.vocab_size:
        compatible = False
        reasons.append("token vocab sizes differ")

    estimated_vram = estimate_runtime_vram_gb(draft.parameter_count + target.parameter_count, draft.dtype, gamma=gamma)
    memory_fit = estimated_vram <= device.total_memory_gb
    if not memory_fit:
        compatible = False
        reasons.append("estimated VRAM exceeds device capacity")

    confidence = 1.0
    confidence -= 0.25 * len(reasons)
    if memory_fit:
        confidence += 0.05
    return CompatibilityResult(
        compatible=compatible,
        reasons=reasons,
        confidence=max(0.0, min(1.0, confidence)),
        memory_fit=memory_fit,
        estimated_vram_gb=estimated_vram,
    )


class HFBackend:
    """Runtime backend backed by transformers and torch."""

    def __init__(self) -> None:
        self._profile_cache: dict[tuple[str, str], ModelProfile] = {}
        self._model_cache: dict[tuple[str, str], Any] = {}
        self._tokenizer_cache: dict[tuple[str, str], Any] = {}

    def _import_runtime(self) -> tuple[Any, Any]:
        try:
            import torch  # type: ignore
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "SpecDecSelect requires torch and transformers for real benchmarking."
            ) from exc
        return torch, (AutoConfig, AutoModelForCausalLM, AutoTokenizer)

    def resolve_device(self, requested_device: str) -> str:
        torch, _ = self._import_runtime()
        normalized = requested_device.lower()

        has_cuda = torch.cuda.is_available()
        has_mps = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()

        if normalized == "auto":
            if has_cuda:
                return "cuda"
            if has_mps:
                return "mps"
            return "cpu"

        if normalized.startswith("cuda"):
            if not has_cuda:
                raise RuntimeError("Requested device 'cuda' but CUDA is not available.")
            return normalized

        if normalized == "mps":
            if not has_mps:
                raise RuntimeError("Requested device 'mps' but MPS is not available.")
            return normalized

        if normalized == "cpu":
            return normalized

        raise RuntimeError(f"Unsupported device '{requested_device}'. Use one of: auto, cuda, mps, cpu.")

    def _device_dtype(self, device: str) -> str:
        if device.startswith("cuda") or device == "mps":
            return "float16"
        return "float32"

    def _load_model_and_tokenizer(self, model_id: str, device: str) -> tuple[Any, Any]:
        resolved_device = self.resolve_device(device)
        key = (model_id, resolved_device)
        if key in self._model_cache and key in self._tokenizer_cache:
            return self._model_cache[key], self._tokenizer_cache[key]

        torch, (_, AutoModelForCausalLM, AutoTokenizer) = self._import_runtime()
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=getattr(torch, self._device_dtype(resolved_device)),
        )
        model.eval()
        model.to(resolved_device)
        self._model_cache[key] = model
        self._tokenizer_cache[key] = tokenizer
        return model, tokenizer

    def get_model_profile(self, model_id: str, device: str) -> ModelProfile:
        resolved_device = self.resolve_device(device)
        key = (model_id, resolved_device)
        if key in self._profile_cache:
            return self._profile_cache[key]

        _, (AutoConfig, _, AutoTokenizer) = self._import_runtime()
        config = AutoConfig.from_pretrained(model_id)
        tokenizer = AutoTokenizer.from_pretrained(model_id)

        parameter_count = int(getattr(config, "num_parameters", 0) or getattr(config, "n_parameters", 0) or 0)
        if not parameter_count:
            architectures = getattr(config, "architectures", ["unknown"])
            hidden = int(getattr(config, "hidden_size", getattr(config, "n_embd", 0)) or 0)
            layers = int(getattr(config, "num_hidden_layers", getattr(config, "n_layer", 0)) or 0)
            vocab = int(getattr(config, "vocab_size", 0) or 0)
            parameter_count = max(hidden * hidden * max(layers, 1) * 12 + vocab * max(hidden, 1), 1)

        architecture = (getattr(config, "architectures", ["unknown"]) or ["unknown"])[0]
        profile = ModelProfile(
            model_id=model_id,
            family=infer_family(model_id, architecture),
            architecture=architecture,
            tokenizer_class=tokenizer.__class__.__name__,
            parameter_count=parameter_count,
            dtype=self._device_dtype(resolved_device),
            max_position_embeddings=int(getattr(config, "max_position_embeddings", 4096) or 4096),
            vocab_size=int(getattr(config, "vocab_size", 0) or 0),
            eos_token_id=getattr(config, "eos_token_id", None),
            bos_token_id=getattr(config, "bos_token_id", None),
            pad_token_id=getattr(config, "pad_token_id", None),
        )
        self._profile_cache[key] = profile
        return profile

    def get_device_profile(self, device: str) -> DeviceProfile:
        resolved_device = self.resolve_device(device)
        torch, _ = self._import_runtime()
        if resolved_device.startswith("cuda"):
            index = 0
            props = torch.cuda.get_device_properties(index)
            return DeviceProfile(name=props.name, total_memory_gb=props.total_memory / (1024 ** 3))
        if resolved_device == "mps":
            return DeviceProfile(name="Apple Silicon (MPS)", total_memory_gb=32.0)
        return DeviceProfile(name="cpu", total_memory_gb=32.0)

    def _tokenize(self, tokenizer: Any, prompt: str, device: str) -> dict[str, Any]:
        resolved_device = self.resolve_device(device)
        torch, _ = self._import_runtime()
        inputs = tokenizer(prompt, return_tensors="pt")
        return {
            name: tensor.to(resolved_device) if isinstance(tensor, torch.Tensor) else tensor
            for name, tensor in inputs.items()
        }

    def _generate_greedy(self, model_id: str, prompt: str, count: int, device: str) -> tuple[list[int], float]:
        torch, _ = self._import_runtime()
        resolved_device = self.resolve_device(device)
        model, tokenizer = self._load_model_and_tokenizer(model_id, resolved_device)
        inputs = self._tokenize(tokenizer, prompt, resolved_device)
        use_cuda_timing = resolved_device.startswith("cuda") and torch.cuda.is_available()
        use_mps_sync = resolved_device == "mps" and bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
        if use_cuda_timing:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            if use_mps_sync:
                torch.mps.synchronize()
            start_time = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=count,
                min_new_tokens=count,
                pad_token_id=tokenizer.eos_token_id or tokenizer.pad_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1]:].tolist()
        if use_cuda_timing:
            end.record()
            torch.cuda.synchronize()
            elapsed = start.elapsed_time(end) / 1000.0
        else:
            if use_mps_sync:
                torch.mps.synchronize()
            elapsed = time.perf_counter() - start_time
        return generated, elapsed

    def baseline_latency(self, model_id: str, prompt: str, device: str) -> float:
        _, elapsed = self._generate_greedy(model_id, prompt, 1, device)
        return elapsed

    def draft_tokens(self, model_id: str, prompt: str, gamma: int, device: str) -> list[int]:
        tokens, _ = self._generate_greedy(model_id, prompt, gamma, device)
        return tokens

    def verify_tokens(self, model_id: str, prompt: str, draft_tokens: list[int], device: str) -> list[int]:
        tokens, _ = self._generate_greedy(model_id, prompt, len(draft_tokens), device)
        return tokens

    def target_next_tokens(self, model_id: str, prompt: str, count: int, device: str) -> list[int]:
        tokens, _ = self._generate_greedy(model_id, prompt, count, device)
        return tokens

    def verification_latency(self, model_id: str, prompt: str, draft_tokens: list[int], device: str) -> float:
        _, elapsed = self._generate_greedy(model_id, prompt, len(draft_tokens), device)
        return elapsed

    def draft_latency(self, model_id: str, prompt: str, gamma: int, device: str) -> float:
        _, elapsed = self._generate_greedy(model_id, prompt, gamma, device)
        return elapsed
