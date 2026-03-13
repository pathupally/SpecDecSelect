from __future__ import annotations

from pathlib import Path
from typing import Any

from specdecselect.plotting import (
    plot_acceptance_vs_latency,
    plot_draft_cost_vs_acceptance,
    plot_speedup_vs_candidate,
    plot_tar_vs_gamma,
)
from specdecselect.utils import ensure_dir, read_json, render_table, write_csv_rows, write_text


def render_recommendation_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Recommended Draft Models",
        "",
        f"Target: `{payload['target']['model_id']}`",
        f"Device: `{payload['device']}`",
        "",
    ]
    for index, candidate in enumerate(payload["recommendations"], start=1):
        lines.append(f"{index}. `{candidate['model_id']}`")
        lines.append(f"   predicted speedup: {candidate['predicted_speedup']:.2f}x")
        lines.append(f"   acceptance: {candidate['acceptance']:.2f}")
        lines.append(f"   TAR: {candidate['tar']:.2f}")
        lines.append(f"   recommended gamma: {candidate['gamma']}")
        if candidate["warnings"]:
            lines.append(f"   warning: {', '.join(candidate['warnings'])}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def render_benchmark_text(payload: dict[str, Any]) -> str:
    headers = ["Gamma", "Acceptance", "TAR", "Speedup", "Round Latency"]
    rows = []
    for gamma in sorted(payload["gammas"]):
        metrics = payload["results"][str(gamma)] if str(gamma) in payload["results"] else payload["results"][gamma]
        rows.append(
            [
                str(gamma),
                f"{metrics['acceptance']:.3f}",
                f"{metrics['iid_tar']:.3f}",
                f"{metrics['predicted_speedup']:.3f}",
                f"{metrics['speculative_round_latency']:.4f}s",
            ]
        )
    return render_table(headers, rows)


def write_run_bundle(run_dir: Path, payload: dict[str, Any], mode: str) -> dict[str, str]:
    ensure_dir(run_dir)
    raw_json = run_dir / "metrics.json"
    artifacts: dict[str, str] = {"metrics_json": str(raw_json)}
    plot_warnings: list[str] = []
    if mode == "recommend":
        markdown_path = run_dir / "summary.md"
        write_text(markdown_path, render_recommendation_markdown(payload))
        csv_rows = [
            {
                "model_id": candidate["model_id"],
                "predicted_speedup": candidate["predicted_speedup"],
                "acceptance": candidate["acceptance"],
                "tar": candidate["tar"],
                "gamma": candidate["gamma"],
                "category": candidate["category"],
                "warnings": "; ".join(candidate["warnings"]),
            }
            for candidate in payload["recommendations"]
        ]
        csv_path = run_dir / "recommendations.csv"
        write_csv_rows(csv_path, csv_rows)
        artifacts.update({"summary_markdown": str(markdown_path), "recommendations_csv": str(csv_path)})
        if payload["recommendations"]:
            try:
                plot_speedup_vs_candidate(run_dir / "speedup_vs_candidate.png", payload["recommendations"])
                plot_acceptance_vs_latency(run_dir / "acceptance_vs_latency.png", payload["recommendations"])
                plot_draft_cost_vs_acceptance(run_dir / "draft_cost_vs_acceptance.png", payload["recommendations"])
                first = payload["recommendations"][0]
                plot_tar_vs_gamma(run_dir / "tar_vs_gamma.png", first["gamma_metrics"])
                artifacts.update(
                    {
                        "speedup_plot": str(run_dir / "speedup_vs_candidate.png"),
                        "acceptance_latency_plot": str(run_dir / "acceptance_vs_latency.png"),
                        "draft_cost_plot": str(run_dir / "draft_cost_vs_acceptance.png"),
                        "tar_plot": str(run_dir / "tar_vs_gamma.png"),
                    }
                )
            except RuntimeError as exc:
                plot_warnings.append(str(exc))
    else:
        text_path = run_dir / "benchmark.txt"
        write_text(text_path, render_benchmark_text(payload))
        csv_rows = []
        for gamma in sorted(payload["gammas"]):
            metrics = payload["results"][str(gamma)] if str(gamma) in payload["results"] else payload["results"][gamma]
            csv_rows.append(
                {
                    "gamma": gamma,
                    "acceptance": metrics["acceptance"],
                    "tar": metrics["iid_tar"],
                    "predicted_speedup": metrics["predicted_speedup"],
                    "speculative_round_latency": metrics["speculative_round_latency"],
                }
            )
        csv_path = run_dir / "benchmark.csv"
        write_csv_rows(csv_path, csv_rows)
        try:
            plot_tar_vs_gamma(run_dir / "tar_vs_gamma.png", {
                int(gamma): {
                    "tar": payload["results"][str(gamma)]["iid_tar"] if str(gamma) in payload["results"] else payload["results"][gamma]["iid_tar"]
                }
                for gamma in payload["gammas"]
            })
            artifacts["tar_plot"] = str(run_dir / "tar_vs_gamma.png")
        except RuntimeError as exc:
            plot_warnings.append(str(exc))
        artifacts.update(
            {
                "benchmark_text": str(text_path),
                "benchmark_csv": str(csv_path),
            }
        )
    if plot_warnings:
        artifacts["plot_warnings"] = "; ".join(plot_warnings)
    from specdecselect.utils import write_json

    payload["artifacts"] = artifacts
    write_json(raw_json, payload)
    return artifacts


def regenerate_report(run_dir: Path) -> dict[str, str]:
    payload = read_json(run_dir / "metrics.json")
    mode = payload["mode"]
    return write_run_bundle(run_dir, payload, mode)
