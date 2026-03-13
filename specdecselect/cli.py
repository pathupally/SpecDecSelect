from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from specdecselect.benchmark import benchmark_pair
from specdecselect.models import HFBackend
from specdecselect.recommend import recommend_drafts
from specdecselect.report import regenerate_report, render_benchmark_text
from specdecselect.utils import DEFAULT_GAMMAS, builtin_prompt_paths, ensure_dir, load_prompts, repo_root, utc_timestamp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="specdecselect", description="Recommend draft models for speculative decoding.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    recommend_parser = subparsers.add_parser("recommend", help="Rank draft candidates for a target model.")
    recommend_parser.add_argument("--target", required=True)
    recommend_parser.add_argument("--draft-candidates", nargs="*")
    recommend_parser.add_argument(
        "--include-speculators",
        action="store_true",
        help="Include specialized speculator checkpoints (EAGLE/MLP style) in candidate discovery.",
    )
    recommend_parser.add_argument("--device", default="auto")
    recommend_parser.add_argument("--prompts", nargs="*")
    recommend_parser.add_argument("--top-k", type=int, default=5)
    recommend_parser.add_argument("--output-json")
    recommend_parser.add_argument("--output-dir")
    recommend_parser.add_argument("--gamma", nargs="*", type=int, default=list(DEFAULT_GAMMAS))

    benchmark_parser = subparsers.add_parser("benchmark", help="Benchmark a single target/draft pair.")
    benchmark_parser.add_argument("--target", required=True)
    benchmark_parser.add_argument("--draft", required=True)
    benchmark_parser.add_argument("--gamma", nargs="*", type=int, default=list(DEFAULT_GAMMAS))
    benchmark_parser.add_argument("--device", default="auto")
    benchmark_parser.add_argument("--prompts", nargs="*")
    benchmark_parser.add_argument("--output-json")
    benchmark_parser.add_argument("--output-dir")

    report_parser = subparsers.add_parser("report", help="Regenerate reports for a prior run.")
    report_parser.add_argument("run_dir")
    report_parser.add_argument("--output-json")
    return parser


def _prompt_paths(args: list[str] | None) -> list[Path]:
    if args:
        return [Path(path) for path in args]
    return builtin_prompt_paths()


def _benchmark_payload(args: argparse.Namespace, backend: Any | None = None) -> dict[str, Any]:
    backend = backend or HFBackend()
    resolved_device = backend.resolve_device(args.device) if hasattr(backend, "resolve_device") else args.device
    prompts = load_prompts(_prompt_paths(args.prompts))
    results = benchmark_pair(backend, args.target, args.draft, prompts, args.gamma, resolved_device)
    run_dir = ensure_dir(Path(args.output_dir) if args.output_dir else repo_root() / "results" / utc_timestamp())
    payload = {
        "mode": "benchmark",
        "device": resolved_device,
        "target_model": args.target,
        "draft_model": args.draft,
        "gammas": args.gamma,
        "prompt_bundles": sorted({prompt["bundle"] for prompt in prompts}),
        "results": {str(gamma): result.to_dict() for gamma, result in results.items()},
        "artifacts": {},
    }
    from specdecselect.report import write_run_bundle

    payload["artifacts"] = write_run_bundle(run_dir, payload, "benchmark")
    return payload


def _write_output_json(path: str | None, payload: dict[str, Any]) -> None:
    if path:
        Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _render_recommend_text(payload: dict[str, Any]) -> str:
    lines = ["Recommended Draft Models", ""]
    for index, candidate in enumerate(payload["recommendations"], start=1):
        lines.append(f"{index}. {candidate['model_id']}")
        lines.append(f"   predicted speedup: {candidate['predicted_speedup']:.2f}x")
        lines.append(f"   acceptance: {candidate['acceptance']:.2f}")
        lines.append(f"   TAR: {candidate['tar']:.2f}")
        lines.append(f"   recommended gamma: {candidate['gamma']}")
        if candidate["warnings"]:
            lines.append(f"   warning: {', '.join(candidate['warnings'])}")
        lines.append("")
    return "\n".join(lines).strip()


def main(argv: list[str] | None = None, *, backend: Any | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "recommend":
        payload = recommend_drafts(
            args.target,
            draft_candidates=args.draft_candidates,
            include_speculators=args.include_speculators,
            device=args.device,
            prompt_paths=args.prompts,
            top_k=args.top_k,
            gammas=args.gamma,
            output_dir=args.output_dir,
            backend=backend,
        )
        _write_output_json(args.output_json, payload)
        print(_render_recommend_text(payload))
        return 0

    if args.command == "benchmark":
        payload = _benchmark_payload(args, backend=backend)
        _write_output_json(args.output_json, payload)
        print(render_benchmark_text(payload))
        return 0

    payload = {"mode": "report", "run_dir": args.run_dir, "artifacts": regenerate_report(Path(args.run_dir))}
    _write_output_json(args.output_json, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
