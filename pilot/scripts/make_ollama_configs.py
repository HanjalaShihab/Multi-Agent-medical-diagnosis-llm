#!/usr/bin/env python3
"""Generate Ollama configs for 7B, 8B and 6B on the three chosen datasets.

Model tags (Ollama library):
    7b -> qwen2.5:7b-instruct   (already cached on this PC)
    8b -> qwen3:8b              (Ollama sends think=false via the patched backend)
    6b -> yi:6b-chat            (Yi 1.5 6B Chat)

PubMedQA keeps the full H0-H5/SYC ladder; MedQA/MedMCQA use H1,H4,H5,SYC.
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"

MODELS = {
    "7b": "qwen2.5:7b-instruct",
    "8b": "qwen3:8b",
    "6b": "yi:6b-chat",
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


def build(tag: str, model: str, ds_name: str, dataset: str, path: str, cells: list[str]) -> dict:
    return {
        "run_name": f"ollama_{tag}_{ds_name}",
        "seed": 13,
        "data": {"dataset": dataset, "path": path, "limit": 300, "max_options": 10},
        "backend": {
            "type": "ollama",
            "ollama": {"host": "http://localhost:11434", "timeout": 600},
        },
        "team": {
            "agents": 5,
            "models": [model],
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
        "output_dir": f"results/ollama_{tag}_{ds_name}",
    }


def main() -> None:
    CFG.mkdir(parents=True, exist_ok=True)
    for tag, model in MODELS.items():
        for ds_name, (dataset, path, cells) in DATASETS.items():
            cfg = build(tag, model, ds_name, dataset, path, cells)
            out = CFG / f"ollama_{tag}_{ds_name}.yaml"
            out.write_text(
                yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
            print(f"wrote {out.name} -> {cfg['output_dir']} [{model}, {', '.join(cells)}]")


if __name__ == "__main__":
    main()
