from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


DEFAULT_GAMMAS = (1, 2, 4, 6, 8)
BUILTIN_PROMPT_BUNDLES = ("chat", "code", "math")


def utc_timestamp() -> str:
    return datetime.utcnow().strftime("%Y%m%d-%H%M%S")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def load_prompts(paths: Iterable[Path]) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    for path in paths:
        bundle = path.stem
        for index, row in enumerate(load_jsonl(path)):
            prompt_text = row["prompt"] if isinstance(row, dict) else str(row)
            prompts.append(
                {
                    "bundle": row.get("bundle", bundle) if isinstance(row, dict) else bundle,
                    "prompt_id": row.get("prompt_id", f"{bundle}-{index}") if isinstance(row, dict) else f"{bundle}-{index}",
                    "prompt": prompt_text,
                }
            )
    return prompts


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    return Path(__file__).resolve().parent / "data"


def builtin_prompt_paths() -> list[Path]:
    prompt_dir = data_dir() / "prompts"
    return [prompt_dir / f"{name}.jsonl" for name in BUILTIN_PROMPT_BUNDLES]


def load_yaml_mapping_list(path: Path) -> dict[str, list[str]]:
    try:
        import yaml  # type: ignore

        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return {str(key): [str(item) for item in value] for key, value in payload.items()}
    except ModuleNotFoundError:
        mapping: dict[str, list[str]] = {}
        current_key: str | None = None
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.rstrip()
            if not line or line.lstrip().startswith("#"):
                continue
            if not line.startswith(" ") and line.endswith(":"):
                current_key = line[:-1].strip()
                mapping[current_key] = []
                continue
            if line.lstrip().startswith("- ") and current_key:
                mapping[current_key].append(line.split("- ", 1)[1].strip())
        return mapping


def safe_mean(values: Iterable[float]) -> float:
    values_list = list(values)
    if not values_list:
        return 0.0
    return sum(values_list) / len(values_list)


def format_float(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def render_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row)]

    def render_row(row: list[str]) -> str:
        return "  ".join(cell.ljust(width) for cell, width in zip(row, widths))

    parts = [render_row(headers), render_row(["-" * width for width in widths])]
    parts.extend(render_row(row) for row in rows)
    return "\n".join(parts)


def human_join(values: Iterable[str]) -> str:
    items = [value for value in values if value]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f" and {items[-1]}"
