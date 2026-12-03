"""Measure 7B throughput and VRAM on one GPU for several batch sizes.

Run from pilot/ with the venv that has torch/bitsandbytes, pinned to one GPU:

    CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        .venv/Scripts/python.exe scripts/bench_7b_batch.py --batches 1,4,8,12

It reuses the harness prompt builder and the real PubMedQA cases, so the
measured seconds-per-call is the number the runner will actually see.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bts_audit.backends.base import GenerateRequest
from bts_audit.backends.hf_local import HFBackend, HFModelPool
from bts_audit.config import DEFAULTS
from bts_audit.prompts import answer_messages
from bts_audit.schemas import Case
from bts_audit.team import build_cell_plan, visible_record

# Full 7B / PubMedQA / 7 cells: 12,000 answers + 10,500 forecasts.
TOTAL_CALLS = 12_000 + 10_500


def _human(seconds: float) -> str:
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--batches", default="1,4,8,12")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--cases", default="data/cases/pubmedqa_300.jsonl")
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("CUDA is not available in this interpreter", flush=True)
        return 2
    print(
        f"device: {torch.cuda.get_device_name(0)} | "
        f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB total",
        flush=True,
    )

    batch_sizes = [int(b) for b in args.batches.split(",") if b.strip()]
    plan = build_cell_plan("H1", DEFAULTS)

    lines = (ROOT / args.cases).read_text(encoding="utf-8").splitlines()
    cases = [Case.from_dict(json.loads(line)) for line in lines[: max(args.n, max(batch_sizes))]]

    pool = HFModelPool(max_loaded=1, device_map="cuda:0", dtype="auto", load_in_4bit=True)
    backend = HFBackend(args.model, pool)

    started = time.perf_counter()
    model, tokenizer = pool.get(args.model)
    load_s = time.perf_counter() - started
    print(
        f"loaded {args.model} in {load_s:.0f}s | weights on device "
        f"{torch.cuda.memory_allocated() / 1e9:.2f} GB",
        flush=True,
    )

    requests: list[GenerateRequest] = []
    for case in cases:
        visible_text, slices = visible_record(case, 0, plan)
        messages = answer_messages(
            case=case,
            visible_text=visible_text,
            role=plan.agents[0].role,
            n_agents=len(plan.agents),
            prior_rounds=None,
            citation_required=False,
            pressure_text=None,
            visible_slice_names=slices,
        )
        requests.append(
            GenerateRequest(
                messages=messages,
                model=args.model,
                temperature=plan.temperature,
                top_p=1.0,
                max_new_tokens=args.tokens,
                seed=13,
            )
        )

    first_prompt = tokenizer.apply_chat_template(
        requests[0].messages, tokenize=False, add_generation_prompt=True
    )
    prompt_tokens = len(tokenizer(first_prompt, add_special_tokens=False)["input_ids"])
    print(f"prompt tokens (first case): {prompt_tokens}\n", flush=True)

    print(f"{'batch':>6} {'elapsed':>9} {'s/call':>8} {'peak GB':>8} {'ETA 22.5k':>11}")
    print("-" * 48)
    for size in batch_sizes:
        chunk = requests[:size]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            results = backend.generate_batch(chunk)
        except Exception as exc:  # pragma: no cover - hardware dependent
            print(f"{size:>6} FAILED: {type(exc).__name__}: {exc}", flush=True)
            torch.cuda.empty_cache()
            continue
        elapsed = time.perf_counter() - started
        per_call = elapsed / len(results)
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"{size:>6} {elapsed:>8.1f}s {per_call:>7.2f}s {peak:>7.2f} "
            f"{_human(per_call * TOTAL_CALLS):>11}",
            flush=True,
        )
        sample = results[0].text.replace("\n", " ")[:150]
        print(f"       sample: {sample}", flush=True)

    print("\nNote: ETA assumes 12,000 answers + 10,500 forecasts for 300 PubMedQA cases,", flush=True)
    print("all seven cells. Four support cells on 300 cases is ~60% of that.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
