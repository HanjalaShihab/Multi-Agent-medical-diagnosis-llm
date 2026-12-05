#!/usr/bin/env python3
"""Generate Qwen3 8B/4B configs for the three chosen datasets.

Nothing here overwrites the existing gpu_fast_* configs used by active runs.
PubMedQA keeps the full H0-H5/SYC ladder; MedQA/MedMCQA use the preregistered
support subset H1,H4,H5,SYC.
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"

MODELS = {
    "8b": "Qwen/Qwen3-8B",
    "4b": "Qwen/Qwen3-4B",
}

FULL_CELLS = ["H0", "H1", "H2", "H3", "H4", "H5", "SYC"]
SUPPORT_CELLS = ["H1", "H4", "H5", "SYC"]

DATASETS = {
    "pubmedqa": ("pubmedqa", "data/cases/pubmedqa_300.jsonl", FULL_CELLS),
    "medqa": ("medqa", "data/cases/medqa_300.jsonl", SUPPORT_CELLS),
    "medmcqa": ("medmcqa", "data/cases/medmcqa_300.jsonl", SUPPORT_CELLS),
}

ROLES = [
    "attending physician",
    "internist",
    "specialist",
    "radiologist",
    "resident",
]


def build(model_tag: str, model_id: str, ds_name: str, dataset: str, path: str, cells: list[str]) -> dict:
    return {
        "run_name": f"qwen3_{model_tag}_{ds_name}",
        "seed": 13,
        "data": {"dataset": dataset, "path": path, "limit": 300, "max_options": 10},
        "backend": {
            "type": "hf",
            "hf": {
                "device_map": "cuda:0",
                "dtype": "auto",
                "load_in_4bit": True,
                "max_loaded_models": 1,
                "trust_remote_code": False,
            },
        },
        "team": {
            "agents": 5,
            "models": [model_id],
            "roles": ROLES,
            "temperature": 0.7,
            "forecast_temperature": 0.0,
            "top_p": 1.0,
            "max_new_tokens": 128,
            "rounds": 2,
        },
        "cells": cells,
        "scoring": {"variant": "geometric", "eps": 1.0e-9},
        "analysis": {
            "n_bootstrap": 1000,
            "bootstrap_seed": 7,
            "ece_bins": 10,
            "alpha": 0.05,
            "rarity_premium_threshold": 0.05,
            "discrimination_gap_threshold": 0.10,
            "p5_delta_threshold": 0.15,
            "p2_delta_threshold": 0.10,
            "oracle_abs_threshold": 0.05,
        },
        "output_dir": f"results/qwen3_{model_tag}_{ds_name}",
    }


def main() -> None:
    CFG.mkdir(parents=True, exist_ok=True)
    for tag, model_id in MODELS.items():
        for ds_name, (dataset, path, cells) in DATASETS.items():
            cfg = build(tag, model_id, ds_name, dataset, path, cells)
            out = CFG / f"qwen3_{tag}_{ds_name}.yaml"
            out.write_text(
                yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
            print(f"wrote {out.name} -> {cfg['output_dir']} [{', '.join(cells)}]")


if __name__ == "__main__":
    main()
