"""Health check for the Qwen3 8B/4B runs.

Prints answer/forecast validity and the model/cells/token settings for every
results/qwen3_* directory. Zero error rows is the success criterion.

Usage from pilot/:
    python scripts/check_qwen3_health.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def counts(path: Path, key: str) -> tuple[int, int]:
    rows = read_jsonl(path)
    valid = sum(row.get(key) is not None and not row.get("error") for row in rows)
    errors = sum(bool(row.get("error")) for row in rows)
    return valid, errors


def main() -> None:
    runs = sorted(p for p in (ROOT / "results").glob("qwen3_*") if p.is_dir())
    print(f"{'run':<28} {'answers':>12} {'forecasts':>12} {'model':<24} {'cells':>4} {'tok':>4}")
    print("-" * 88)

    problems: list[str] = []
    for run in runs:
        a_valid, a_err = counts(run / "answers.jsonl", "answer")
        f_valid, f_err = counts(run / "forecasts.jsonl", "forecast")

        cfg = yaml.safe_load((ROOT / "configs" / f"{run.name}.yaml").read_text(encoding="utf-8"))
        model = cfg["team"]["models"][0]
        cells = len(cfg["cells"])
        tokens = cfg["team"]["max_new_tokens"]

        print(
            f"{run.name:<28} {f'{a_valid} e{a_err}':>12} {f'{f_valid} e{f_err}':>12} "
            f"{model:<24} {cells:>4} {tokens:>4}"
        )
        if a_err or f_err:
            problems.append(f"{run.name}: {a_err} answer / {f_err} forecast error(s)")

    if problems:
        print("\nWARN:")
        for item in problems:
            print(f"  - {item}")
    else:
        print("\nOK: no error rows in any qwen3_* run.")


if __name__ == "__main__":
    main()
