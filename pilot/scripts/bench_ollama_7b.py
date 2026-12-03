"""Time real harness prompts against an Ollama server and prove GPU residency.

    python scripts/bench_ollama_7b.py --host http://127.0.0.1:11435 --n 4

Prints seconds per call on the actual PubMedQA prompt plus the size of the model
reported as resident in VRAM (`/api/ps`), so a CPU or partially-offloaded load
is visible instead of silently explaining a slow run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bts_audit.backends.base import GenerateRequest
from bts_audit.backends.ollama import OllamaBackend
from bts_audit.config import DEFAULTS
from bts_audit.prompts import answer_messages
from bts_audit.schemas import Case
from bts_audit.team import build_cell_plan, visible_record

TOTAL_CALLS = 12_000 + 10_500


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:11435")
    parser.add_argument("--model", default="qwen2.5:7b-instruct")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--cases", default="data/cases/pubmedqa_300.jsonl")
    args = parser.parse_args()

    plan = build_cell_plan("H1", DEFAULTS)
    lines = (ROOT / args.cases).read_text(encoding="utf-8").splitlines()
    cases = [Case.from_dict(json.loads(line)) for line in lines[: args.n]]

    backend = OllamaBackend(args.model, host=args.host, timeout=600)
    timings = []
    for index, case in enumerate(cases):
        visible_text, slices = visible_record(case, 0, plan)
        request = GenerateRequest(
            messages=answer_messages(
                case=case,
                visible_text=visible_text,
                role=plan.agents[0].role,
                n_agents=len(plan.agents),
                prior_rounds=None,
                citation_required=False,
                pressure_text=None,
                visible_slice_names=slices,
            ),
            model=args.model,
            temperature=plan.temperature,
            top_p=1.0,
            max_new_tokens=args.tokens,
            seed=13 + index,
        )
        started = time.perf_counter()
        result = backend.generate(request)
        elapsed = time.perf_counter() - started
        timings.append(elapsed)
        status = "ERROR " + (result.error or "") if result.error else result.text.replace("\n", " ")[:150]
        print(f"call {index + 1}/{len(cases)}: {elapsed:5.2f}s  {status}", flush=True)

    try:
        with urllib.request.urlopen(f"{args.host}/api/ps", timeout=10) as response:
            loaded = json.loads(response.read().decode("utf-8")).get("models", [])
        for entry in loaded:
            vram = float(entry.get("size_vram", 0)) / 1e9
            total = float(entry.get("size", 0)) / 1e9
            print(f"resident: {entry.get('name')} {total:.2f} GB total, {vram:.2f} GB in VRAM", flush=True)
    except Exception as exc:
        print(f"could not read /api/ps: {exc}", flush=True)

    mean = sum(timings) / len(timings)
    print(f"\nmean {mean:.2f}s/call -> 22.5k calls ~ {mean * TOTAL_CALLS / 3600:.1f} h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
