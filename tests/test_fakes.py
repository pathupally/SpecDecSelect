from __future__ import annotations

from dataclasses import replace

from specdecselect.models import DeviceProfile, ModelProfile


class FakeBackend:
    def __init__(self) -> None:
        self.device_profile = DeviceProfile(name="fake-gpu", total_memory_gb=24.0)
        self.profiles = {
            "target-llama": ModelProfile(
                model_id="target-llama",
                family="llama",
                architecture="LlamaForCausalLM",
                tokenizer_class="LlamaTokenizerFast",
                parameter_count=8_000_000_000,
                vocab_size=128256,
            ),
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0": ModelProfile(
                model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                family="llama",
                architecture="LlamaForCausalLM",
                tokenizer_class="LlamaTokenizerFast",
                parameter_count=1_100_000_000,
                vocab_size=128256,
            ),
            "meta-llama/Llama-3.2-1B-Instruct": ModelProfile(
                model_id="meta-llama/Llama-3.2-1B-Instruct",
                family="llama",
                architecture="LlamaForCausalLM",
                tokenizer_class="LlamaTokenizerFast",
                parameter_count=1_000_000_000,
                vocab_size=128256,
            ),
            "meta-llama/Llama-3.2-3B-Instruct": ModelProfile(
                model_id="meta-llama/Llama-3.2-3B-Instruct",
                family="llama",
                architecture="LlamaForCausalLM",
                tokenizer_class="LlamaTokenizerFast",
                parameter_count=3_000_000_000,
                vocab_size=128256,
            ),
            "bad-tokenizer": ModelProfile(
                model_id="bad-tokenizer",
                family="llama",
                architecture="LlamaForCausalLM",
                tokenizer_class="QwenTokenizerFast",
                parameter_count=900_000_000,
                vocab_size=151936,
            ),
        }

        self.latencies = {
            ("target-llama", 1): 0.120,
            ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", 1): 0.030,
            ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", 2): 0.055,
            ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", 4): 0.100,
            ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", 6): 0.145,
            ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", 8): 0.190,
            ("meta-llama/Llama-3.2-1B-Instruct", 1): 0.028,
            ("meta-llama/Llama-3.2-1B-Instruct", 2): 0.052,
            ("meta-llama/Llama-3.2-1B-Instruct", 4): 0.093,
            ("meta-llama/Llama-3.2-1B-Instruct", 6): 0.137,
            ("meta-llama/Llama-3.2-1B-Instruct", 8): 0.180,
            ("meta-llama/Llama-3.2-3B-Instruct", 1): 0.042,
            ("meta-llama/Llama-3.2-3B-Instruct", 2): 0.081,
            ("meta-llama/Llama-3.2-3B-Instruct", 4): 0.160,
            ("meta-llama/Llama-3.2-3B-Instruct", 6): 0.230,
            ("meta-llama/Llama-3.2-3B-Instruct", 8): 0.295,
        }

    def get_model_profile(self, model_id: str, device: str) -> ModelProfile:
        if model_id not in self.profiles:
            raise KeyError(model_id)
        return replace(self.profiles[model_id])

    def get_device_profile(self, device: str) -> DeviceProfile:
        return self.device_profile

    def baseline_latency(self, model_id: str, prompt: str, device: str) -> float:
        return self.latencies[(model_id, 1)]

    def draft_latency(self, model_id: str, prompt: str, gamma: int, device: str) -> float:
        return self.latencies[(model_id, gamma)]

    def verification_latency(self, model_id: str, prompt: str, draft_tokens: list[int], device: str) -> float:
        return 0.115 + (0.002 * len(draft_tokens))

    def draft_tokens(self, model_id: str, prompt: str, gamma: int, device: str) -> list[int]:
        base = list(range(10, 10 + gamma))
        if "3B" in model_id:
            return base[:-1] + [999]
        if "TinyLlama" in model_id and gamma >= 6:
            return base[:4] + [999] + base[5:]
        return base

    def verify_tokens(self, model_id: str, prompt: str, draft_tokens: list[int], device: str) -> list[int]:
        return list(range(10, 10 + len(draft_tokens)))

    def target_next_tokens(self, model_id: str, prompt: str, count: int, device: str) -> list[int]:
        return list(range(10, 10 + count))

