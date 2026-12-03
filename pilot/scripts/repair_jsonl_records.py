"""Repair truncated JSON answer/forecast records in a run directory.

Some local-model outputs were cut off mid-rationale. The patched parser can
salvage the answer, confidence, distribution and forecast from those raw
strings. This script re-applies that parser to existing error rows, drops rows
that cannot be recovered (empty raw output), and keeps a timestamped backup.

Usage from pilot/:
    PYTHONPATH=src python scripts/repair_jsonl_records.py --all-fast
    PYTHONPATH=src python scripts/repair_jsonl_records.py --dir results/gpu_fast_6b_medqa
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bts_audit.prompts import parse_answer, parse_forecast  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def repair_run(run_dir: Path) -> None:
    cases = {row["case_id"]: row for row in read_jsonl(run_dir / "cases.jsonl")}
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for name in ("answers", "forecasts"):
        path = run_dir / f"{name}.jsonl"
        rows = read_jsonl(path)
        if not rows:
            continue

        backup = path.with_name(f"{path.stem}.jsonl.bak_repair_{stamp}")
        shutil.copy2(path, backup)

        kept: list[dict[str, Any]] = []
        recovered = 0
        dropped = 0

        for row in rows:
            if not row.get("error"):
                kept.append(row)
                continue

            raw = row.get("raw") or ""
            options = cases.get(row.get("case_id"), {}).get("options") or []
            if not raw.strip() or not options:
                dropped += 1
                continue

            if name == "answers":
                parsed = parse_answer(raw, options)
                if parsed.answer is None or parsed.error:
                    dropped += 1
                    continue
                row["answer"] = parsed.answer
                row["answer_text"] = options[parsed.answer]
                row["confidence"] = parsed.confidence
                row["distribution"] = parsed.distribution
                row["rationale"] = parsed.rationale
                row["evidence"] = parsed.evidence
                row["error"] = None
                recovered += 1
            else:
                vec, error = parse_forecast(raw, options)
                if vec is None or error:
                    dropped += 1
                    continue
                row["forecast"] = vec
                row["error"] = None
                recovered += 1

            kept.append(row)

        write_jsonl(path, kept)
        print(
            f"{run_dir.name}/{name}: before={len(rows)} kept={len(kept)} "
            f"recovered={recovered} dropped={dropped} backup={backup.name}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", action="append", default=[], help="Run directory to repair.")
    parser.add_argument("--all-fast", action="store_true", help="Repair all results/gpu_fast_* runs.")
    args = parser.parse_args()

    runs = [Path(p).resolve() for p in args.dir]
    if args.all_fast:
        runs.extend(sorted((ROOT / "results").glob("gpu_fast_*")))

    seen: set[Path] = set()
    for run in runs:
        if run in seen or not run.is_dir():
            continue
        seen.add(run)
        repair_run(run)


if __name__ == "__main__":
    main()
