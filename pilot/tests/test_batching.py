"""Batched generation must produce the same records as sequential generation."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bts_audit.config import DEFAULTS
from bts_audit.runner import ExperimentRunner
from bts_audit.schemas import Case


def _cases(n: int = 6) -> list[Case]:
    return [
        Case(
            case_id=f"c{i}",
            question="Which option is the most likely answer?",
            options=["alpha", "beta", "gamma"],
            answer=i % 3,
            evidence_slices={"history": f"history {i}", "labs": f"labs {i}"},
        )
        for i in range(n)
    ]


class BatchingTest(unittest.TestCase):
    def _run(self, batch: int) -> tuple[list[dict], list[dict]]:
        cfg = copy.deepcopy(DEFAULTS)
        cfg["backend"]["type"] = "mock"
        cfg["backend"]["hf"]["batch_size"] = batch
        cfg["team"]["models"] = ["mock-a", "mock-b"]
        cfg["team"]["agents"] = 3
        cfg["team"]["max_new_tokens"] = 64
        cfg["cells"] = ["H1", "H4"]

        out = Path(tempfile.mkdtemp())
        runner = ExperimentRunner(cfg, _cases(), out)
        runner.run(cells=cfg["cells"], resume=False)

        def rows(name: str) -> list[dict]:
            path = out / name
            if not path.exists():
                return []
            return [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        return rows("answers.jsonl"), rows("forecasts.jsonl")

    @staticmethod
    def _key(row: dict) -> tuple:
        return (row["cell"], row["case_id"], row["round"], row["agent_id"])

    def test_batch_matches_sequential(self) -> None:
        seq_answers, seq_forecasts = self._run(1)
        bat_answers, bat_forecasts = self._run(4)

        self.assertGreater(len(seq_answers), 0)
        self.assertGreater(len(seq_forecasts), 0)
        self.assertEqual(len(seq_answers), len(bat_answers))
        self.assertEqual(len(seq_forecasts), len(bat_forecasts))

        seq_map = {self._key(r): (r["answer"], tuple(r["distribution"] or [])) for r in seq_answers}
        bat_map = {self._key(r): (r["answer"], tuple(r["distribution"] or [])) for r in bat_answers}
        self.assertEqual(seq_map, bat_map)

        seq_f = {self._key(r): tuple(r["forecast"] or []) for r in seq_forecasts}
        bat_f = {self._key(r): tuple(r["forecast"] or []) for r in bat_forecasts}
        self.assertEqual(seq_f, bat_f)
        self.assertTrue(all(not r["error"] for r in bat_answers))
        self.assertTrue(all(not r["error"] for r in bat_forecasts))


if __name__ == "__main__":
    unittest.main()
