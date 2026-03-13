# SpecDecSelect Critique (Inference-Focused)

## Executive Verdict

This is a **promising v1 foundation** for local, relative draft-model screening, and the overall pipeline is coherent.

However, there are several high-impact issues that limit decision quality for real speculative decoding deployment:

1. metrics are computed from multiple separate generation passes per sample (high noise + heavy overhead),
2. compatibility/memory logic is currently too brittle for heterogeneous model ecosystems,
3. docs and artifacts have a few mismatches that can mislead users,
4. benchmarking is a proxy (explicitly) but could better approximate real SD throughput.

Net: **good logical skeleton, not yet a reliable production selector without refinements below**.

---

## High-Priority Findings

### 1) Timing methodology multiplies generation calls and injects measurement noise
- File: `specdecselect/benchmark.py:73-79, 93-97`
- Why it matters:
  - Each prompt/gamma pair calls generation multiple times (`draft_tokens`, `verify_tokens`, `baseline_latency`, `draft_latency`, `verification_latency`), so timing and acceptance are from different runs.
  - This adds warm-cache/allocator/scheduler noise and dramatically increases benchmark runtime.
- Improvement:
  - Make one draft pass and one verify pass per prompt/gamma, returning tokens + latency together.
  - Compute baseline in a dedicated pass stage with warmup and repeated samples (e.g., N=5 median).
  - Store per-run raw timing traces in `metrics.json` for confidence intervals.

### 2) Device memory profile is hardcoded for MPS/CPU, distorting fit checks
- File: `specdecselect/models.py:234-236`
- Why it matters:
  - `32.0 GB` fallback can incorrectly reject viable candidates or accept impossible ones.
  - This directly affects candidate filtering/ranking.
- Improvement:
  - Add explicit `--device-memory-gb` override.
  - Attempt runtime memory discovery when possible, otherwise mark confidence lower instead of assuming fixed 32 GB.

### 3) Compatibility checks are overly strict and will false-reject valid pairs
- File: `specdecselect/models.py:93-101`
- Why it matters:
  - Exact tokenizer class and architecture string equality can reject functionally compatible models (same tokenizer/vocab semantics, slight class naming differences).
- Improvement:
  - Split into hard vs soft compatibility gates:
    - Hard: tokenizer vocab/id mapping compatibility, context length, memory fit.
    - Soft: architecture family/class mismatch reduces confidence but not automatic rejection.
  - Surface incompatibility reason severity in output.

### 4) Registry behavior blocks user-supplied candidates for unknown families
- File: `specdecselect/candidates.py:23-33`
- Why it matters:
  - If target family is missing in registry, `build_candidate_list` errors before honoring `--draft-candidates` only mode.
- Improvement:
  - If user explicitly passes candidates, allow bypassing registry requirement.
  - Warn instead of hard-fail when registry family is absent.

---

## Medium-Priority Findings

### 5) Reported artifact layout does not match implementation
- Docs: `pipeline.md:123`
- Code: `specdecselect/report.py:77-88, 110-117`
- Why it matters:
  - Docs say `plots/*.png`, but code writes PNGs at run root (`results/<id>/*.png`).
- Improvement:
  - Either write plots into `run_dir/plots/` or update docs.

### 6) `recommend` and scoring are reasonable but not robustly calibrated
- File: `specdecselect/scoring.py:56-62`
- Why it matters:
  - Weighted linear score is fine for v1, but coefficients are uncalibrated and can over-prefer optimistic speedup proxies.
- Improvement:
  - Calibrate weights on held-out benchmark sets.
  - Add uncertainty penalties (high prompt variance, low sample count).
  - Report both raw metric rank and composite rank.

### 7) Gamma input lacks validation guardrails
- File: `specdecselect/cli.py:27, 32` and downstream benchmark/model calls
- Why it matters:
  - `--gamma` accepts any int, including `<=0`, which can produce undefined behavior.
- Improvement:
  - Validate gamma integers are positive and unique; reject invalid values early.

### 8) README install flow is slightly confusing
- File: `README.md` (Installation section)
- Why it matters:
  - `cd specdecselect` then `cd ..` may confuse users in fresh clone flows.
- Improvement:
  - Keep a single clear working-directory path and exact package/install command.

---

## Strategic Improvements (Inference Quality)

1. Add benchmark protocol controls:
- warmup iterations,
- measured iterations,
- median + p90 latency,
- fixed seeds and prompt order randomization.

2. Better proxy fidelity to speculative decoding:
- measure accept/reject prefix under identical prompt state in a single round abstraction,
- optionally simulate verification cost with configurable target forward-pass batching model.

3. Expand acceptance diagnostics:
- per-bundle acceptance/speedup tables,
- prompt-level outlier report,
- confidence intervals for predicted speedup.

4. Improve observability and reproducibility:
- capture hardware/software metadata (`torch`, `transformers`, CUDA/MPS, GPU name, dtype),
- write run config lockfile alongside metrics,
- include total runtime cost and token counts.

5. Add regression tests for edge logic:
- unknown family + user candidates,
- invalid gamma rejection,
- compatibility soft/hard gate behavior,
- artifact path contract (`plots/` vs root).

---

## Logical Foundation Assessment

Yes, the architecture **makes sense logically** for a v1:
- clear separation (`models`, `benchmark`, `scoring`, `report`, `cli`),
- deterministic greedy acceptance proxy,
- candidate filtering before expensive benchmarking,
- persisted artifacts enabling report regeneration.

The primary gap is not conceptual structure; it is **measurement fidelity and calibration**. Once timing methodology and compatibility/memory checks are tightened, this can become a strong practical selector.
