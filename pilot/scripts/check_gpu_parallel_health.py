"""Quick health check for the 6B/7B parallel runs.

Prints answer/forecast validity counts and the active 4-bit device settings.
A healthy run has zero error rows; forecasts may be fewer than answers while a
run is still in progress, but every forecast row must have a non-null forecast.

Usage from pilot/:
    PYTHONPATH=src python scripts/check_gpu_parallel_health.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def count(path: Path, key: str) -> tuple[int, int, int]:
    rows = read_jsonl(path)
    errors = sum(bool(row.get("error")) for row in rows)
    valid = sum(row.get(key) is not None and not row.get("error") for row in rows)
    return len(rows), valid, errors


def main() -> None:
    run_dirs = sorted(
        p for p in (ROOT / "results").glob("gpu_fast_[67]b_*") if "backup" not in p.name
    )

    print(f"{'run':<28} {'ans':>10} {'fore':>10} {'device_map':>12} {'tokens':>7}")
    print("-" * 72)
    problems: list[str] = []

    for run_dir in run_dirs:
        a_total, a_valid, a_err = count(run_dir / "answers.jsonl", "answer")
        f_total, f_valid, f_err = count(run_dir / "forecasts.jsonl", "forecast")

        cfg_path = ROOT / "configs" / f"{run_dir.name}.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        hf = cfg.get("backend", {}).get("hf", {})
        device_map = str(hf.get("device_map", "?"))
        tokens = str(cfg.get("team", {}).get("max_new_tokens", "?"))

        print(
            f"{run_dir.name:<28} "
            f"{f'{a_valid}/{a_total} e{a_err}':>10} "
            f"{f'{f_valid}/{f_total} e{f_err}':>10} "
            f"{device_map:>12} {tokens:>7}"
        )

        if a_err or f_err:
            problems.append(
                f"{run_dir.name}: {a_err} answer error(s), {f_err} forecast error(s)"
            )
        is_7b = run_dir.name.startswith("gpu_fast_7b")
        if is_7b and device_map != "cuda:0":
            problems.append(f"{run_dir.name}: 7B device_map is {device_map!r}, expected 'cuda:0'")
        expected_tokens = "128" if is_7b else "256"
        if tokens not in {expected_tokens, "?"}:
            problems.append(
                f"{run_dir.name}: max_new_tokens={tokens}, expected {expected_tokens} "
                "(7B uses salvage parser; 6B needs the longer budget)"
            )

    if problems:
        print("\nWARN:")
        for item in problems:
            print(f"  - {item}")
    else:
        print("\nOK: no error rows; 7B pinned to cuda:0; token budgets 7B=128, 6B=256.")


if __name__ == "__main__":
    main()
