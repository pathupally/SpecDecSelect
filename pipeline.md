# SpecDecSelect Pipeline

This document explains the end-to-end pipeline for draft-model selection and benchmarking.

## 1) Inputs

- Target model: `--target` (required for `recommend` and `benchmark`)
- Draft model(s):
  - `recommend`: dense candidate list from `--draft-candidates` or `data/candidate_registry.yaml`
  - `recommend --include-speculators`: additionally merges candidates from `data/speculator_registry.yaml`
  - `benchmark`: single `--draft`
- Prompt bundles:
  - Default: `chat`, `code`, `math` JSONL files from `specdecselect/data/prompts/`
  - Optional override via `--prompts`
- Gamma values:
  - Default: `1 2 4 6 8`
  - Optional override via `--gamma`

## 2) Device Resolution (CUDA / MPS / CPU)

All runtime calls resolve device selection through backend logic:

- `--device auto` (default):
  1. Use `cuda` if available
  2. Else use `mps` if available
  3. Else use `cpu`
- `--device mps`: requires PyTorch MPS availability (`torch.backends.mps.is_available()`)
- `--device cuda`: requires CUDA availability

For Apple Silicon, use:

```bash
specdecselect recommend --target Qwen/Qwen2.5-1.5B-Instruct --device mps
```

Or leave device as auto:

```bash
specdecselect recommend --target Qwen/Qwen2.5-1.5B-Instruct
```

## 3) Recommend Pipeline

Command:

```bash
specdecselect recommend --target <target-model> [--device auto|mps|cuda|cpu]
```

Opt-in specialized catalogs:

```bash
specdecselect recommend --target <target-model> --include-speculators
```

Execution flow:

1. Load prompts from configured bundles.
2. Load target model profile (family, architecture, tokenizer class, parameter estimate).
3. Build candidate draft set from dense registry and user overrides.
4. If `--include-speculators` is set, merge specialized speculator registry entries.
5. Filter candidates for basic compatibility.
6. For each remaining candidate and each gamma:
   - Run greedy draft token generation.
   - Run target verification generation.
   - Compute accepted prefix length and acceptance metrics.
   - Measure latency components.
7. Score each candidate using acceptance/TAR/speedup/fit signals.
8. Rank and keep top `--top-k` entries.
9. Persist artifacts under `results/<timestamp>/`.

Specialized checkpoint handling:

- EAGLE/MLP-style speculator checkpoints are surfaced in candidate discovery (when enabled), but are rejected with explicit reason metadata under the current HF causal-LM benchmark implementation.

Outputs:

- Console ranked recommendations
- `summary.md`
- `recommendations.csv`
- `metrics.json`
- plots from report generation

## 4) Benchmark Pipeline

Command:

```bash
specdecselect benchmark --target <target-model> --draft <draft-model> [--device auto|mps|cuda|cpu]
```

Execution flow:

1. Load prompts and gamma values.
2. For each prompt and gamma:
   - Generate draft tokens from draft model.
   - Generate verification tokens from target model.
   - Compute prefix acceptance and latency metrics.
3. Aggregate prompt-level metrics into gamma-level summary metrics.
4. Persist run bundle to `results/<timestamp>/`.

Outputs:

- Console benchmark table
- `benchmark.txt`
- `benchmark.csv`
- `metrics.json`
- plots from report generation

## 5) Report Regeneration Pipeline

Command:

```bash
specdecselect report results/<run_id>
```

Execution flow:

1. Read `metrics.json` from prior run.
2. Rebuild markdown/text/csv artifacts and plots.
3. Save regenerated artifacts in the same run directory.

## 6) Artifact Layout

Typical run directory:

```text
results/<timestamp>/
  metrics.json
  summary.md                 # recommend mode
  recommendations.csv        # recommend mode
  benchmark.txt              # benchmark mode
  benchmark.csv              # benchmark mode
  plots/*.png
```

## 7) MPS Notes

- MPS timing is synchronized around generation to improve latency measurement stability.
- MPS uses `float16` model dtype in this backend path.
- If `mps` is requested on unsupported hardware/software, the CLI raises a clear runtime error.
- If you want automatic fallback across environments, keep `--device auto`.
