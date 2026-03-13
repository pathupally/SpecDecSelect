from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from specdecselect.acceptance import empirical_expected_tokens, iid_expected_tokens, per_position_acceptance
from specdecselect.benchmark import benchmark_pair
from specdecselect.candidates import build_candidate_list, filter_candidates
from specdecselect.cli import build_parser, main
from specdecselect.models import DeviceProfile, ModelProfile, check_compatibility
from specdecselect.recommend import recommend_drafts
from specdecselect.report import regenerate_report
from specdecselect.scoring import categorize, choose_recommended_gamma, score_candidate
from specdecselect.tar import solve_tar
from tests.test_fakes import FakeBackend


class AcceptanceTests(unittest.TestCase):
    def test_iid_expected_tokens(self) -> None:
        self.assertAlmostEqual(iid_expected_tokens(0.5, 2), 1.75)

    def test_empirical_expected_tokens(self) -> None:
        self.assertAlmostEqual(empirical_expected_tokens([0.8, 0.5]), 2.2)

    def test_per_position_acceptance(self) -> None:
        self.assertEqual(per_position_acceptance([2, 1, 0], 2), [2 / 3, 1 / 3])


class TarTests(unittest.TestCase):
    def test_tar_monotonicity(self) -> None:
        lower = solve_tar(1.2, 4)
        higher = solve_tar(2.4, 4)
        self.assertLess(lower, higher)


class CandidateTests(unittest.TestCase):
    def test_registry_and_user_candidates_are_deduplicated(self) -> None:
        candidates = build_candidate_list("llama", ["meta-llama/Llama-3.2-1B-Instruct"])
        self.assertEqual(candidates.count("meta-llama/Llama-3.2-1B-Instruct"), 1)

    def test_default_candidate_list_excludes_speculators(self) -> None:
        candidates = build_candidate_list("llama")
        self.assertFalse(any("eagle" in model.lower() for model in candidates))

    def test_candidate_list_includes_opt_in_speculators(self) -> None:
        candidates = build_candidate_list("llama", include_speculators=True)
        self.assertIn("yuhuili/EAGLE3-LLaMA3.1-Instruct-8B", candidates)

    def test_filter_candidates_rejects_incompatible(self) -> None:
        backend = FakeBackend()
        selection = filter_candidates(
            backend,
            backend.get_model_profile("target-llama", "cuda"),
            ["bad-tokenizer", "meta-llama/Llama-3.2-1B-Instruct"],
            "cuda",
            gamma=8,
        )
        self.assertEqual([candidate.model_id for candidate in selection.candidates], ["meta-llama/Llama-3.2-1B-Instruct"])
        self.assertEqual(selection.rejected[0]["model_id"], "bad-tokenizer")

    def test_filter_candidates_handles_profile_load_failure(self) -> None:
        backend = FakeBackend()
        selection = filter_candidates(
            backend,
            backend.get_model_profile("target-llama", "cuda"),
            ["missing-model", "meta-llama/Llama-3.2-1B-Instruct"],
            "cuda",
            gamma=8,
        )
        self.assertEqual([candidate.model_id for candidate in selection.candidates], ["meta-llama/Llama-3.2-1B-Instruct"])
        self.assertEqual(selection.rejected[0]["model_id"], "missing-model")
        self.assertEqual(selection.rejected[0]["rejection_kind"], "profile_load_error")

    def test_filter_candidates_rejects_specialized_speculators(self) -> None:
        backend = FakeBackend()
        selection = filter_candidates(
            backend,
            backend.get_model_profile("target-llama", "cuda"),
            ["yuhuili/EAGLE3-LLaMA3.1-Instruct-8B"],
            "cuda",
            gamma=8,
        )
        self.assertEqual(selection.candidates, [])
        self.assertEqual(selection.rejected[0]["rejection_kind"], "unsupported_speculator")

    def test_compatibility_check(self) -> None:
        target = ModelProfile("target", "llama", "LlamaForCausalLM", "LlamaTokenizerFast", 8_000, vocab_size=1000)
        draft = ModelProfile("draft", "llama", "LlamaForCausalLM", "LlamaTokenizerFast", 2_000, vocab_size=1000)
        result = check_compatibility(target, draft, DeviceProfile("gpu", 32.0), gamma=4)
        self.assertTrue(result.compatible)


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_pair(self) -> None:
        backend = FakeBackend()
        prompts = [{"prompt_id": "p0", "bundle": "chat", "prompt": "hello"}]
        results = benchmark_pair(
            backend,
            "target-llama",
            "meta-llama/Llama-3.2-1B-Instruct",
            prompts,
            [1, 2],
            "cuda",
        )
        self.assertGreater(results[2].predicted_speedup, 1.0)
        self.assertEqual(results[1].acceptance, 1.0)


class ScoringTests(unittest.TestCase):
    def test_choose_gamma(self) -> None:
        gamma = choose_recommended_gamma({
            1: {"predicted_speedup": 1.1},
            2: {"predicted_speedup": 1.3},
            4: {"predicted_speedup": 1.2},
        })
        self.assertEqual(gamma, 2)

    def test_score_candidate(self) -> None:
        candidate = score_candidate(
            "draft",
            target_parameters=8_000,
            draft_parameters=1_000,
            compatibility_confidence=0.95,
            estimated_vram_gb=8.0,
            device_memory_gb=24.0,
            gamma_metrics={
                1: {"predicted_speedup": 1.05, "acceptance": 0.7, "tar": 0.5, "speculative_round_latency": 0.2, "draft_latency_per_token": 0.03},
                2: {"predicted_speedup": 1.25, "acceptance": 0.72, "tar": 0.55, "speculative_round_latency": 0.24, "draft_latency_per_token": 0.026},
            },
        )
        self.assertEqual(candidate.category, "Recommended")
        self.assertEqual(categorize(0.2, 0.8), "Not Recommended")


class RecommendationIntegrationTests(unittest.TestCase):
    def test_recommendation_payload_and_artifacts(self) -> None:
        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as tmp_dir:
            payload = recommend_drafts(
                "target-llama",
                device="cuda",
                prompt_paths=[str(Path(tmp_dir) / "prompts.jsonl")] if False else None,
                output_dir=tmp_dir,
                backend=backend,
            )
            self.assertEqual(payload["recommendations"][0]["category"], "Recommended")
            self.assertTrue(Path(payload["artifacts"]["metrics_json"]).exists())
            resilient_payload = recommend_drafts(
                "target-llama",
                device="cuda",
                draft_candidates=["missing-model"],
                output_dir=tmp_dir,
                backend=backend,
            )
            self.assertTrue(any(item["model_id"] == "missing-model" for item in resilient_payload["rejected_candidates"]))

    def test_cli_benchmark_and_report(self) -> None:
        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as tmp_dir:
            exit_code = main(
                [
                    "benchmark",
                    "--target",
                    "target-llama",
                    "--draft",
                    "meta-llama/Llama-3.2-1B-Instruct",
                    "--device",
                    "cuda",
                    "--output-dir",
                    tmp_dir,
                ],
                backend=backend,
            )
            self.assertEqual(exit_code, 0)
            artifacts = regenerate_report(Path(tmp_dir))
            self.assertIn("benchmark_csv", artifacts)

    def test_parser_has_expected_commands(self) -> None:
        parser = build_parser()
        self.assertIsNotNone(parser)
        parsed = parser.parse_args(["recommend", "--target", "target-llama", "--include-speculators"])
        self.assertTrue(parsed.include_speculators)


if __name__ == "__main__":
    unittest.main()
