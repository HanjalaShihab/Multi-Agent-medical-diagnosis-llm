#!/usr/bin/env python3
"""Build a consolidated final audit report from the tracked summaries.

Reads results_summary/ (tracked) and results/ (git-ignored, for row counts)
and writes results_summary/FINAL_AUDIT_REPORT.md.

Usage from pilot/:
    python scripts/make_final_audit_report.py
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "results_summary"
RAW = ROOT / "results"
OUT = SUM / "FINAL_AUDIT_REPORT.md"

P_KEYS = ["P1", "P2", "P3", "P4", "P5", "P6a", "P6b", "P7", "P8"]


def count_jsonl(path: Path, field: str) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    errors = sum(bool(row.get("error")) for row in rows)
    valid = sum(row.get(field) is not None and not row.get("error") for row in rows)
    return valid, errors


def parse_scorecard(report_path: Path) -> tuple[str, dict[str, tuple[str, str]]]:
    text = report_path.read_text(encoding="utf-8")
    verdict = "unknown"
    match = re.search(r"^>\s*\*\*(.+?)\*\*", text, re.MULTILINE)
    if match:
        verdict = match.group(1)
    score: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        m = re.match(
            r"^\|\s*(P\d[a-z]?)\s*\|\s*\*\*(.+?)\*\*\s*\|\s*(.*?)\s*\|\s*$",
            line,
        )
        if m and m.group(1) in P_KEYS:
            score[m.group(1)] = (m.group(2), m.group(3))
    return verdict, score


def run_config(run: str) -> tuple[str, str, str, int]:
    path = SUM / run / "config_used.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    backend = str(cfg.get("backend", {}).get("type", "?"))
    model = str(cfg.get("team", {}).get("models", ["?"])[0])
    cells = ", ".join(str(c) for c in cfg.get("cells", []))
    limit = int(cfg.get("data", {}).get("limit", 0))
    return backend, model, cells, limit


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def main() -> None:
    completed = sorted(p for p in SUM.glob("*") if p.is_dir() and (p / "report.md").is_file())
    summary = pd.read_csv(SUM / "summary_all.csv")

    lines: list[str] = []
    lines.append("# Final Audit Report")
    lines.append("")
    lines.append(
        "**Topic:** Truth Serum or Popularity Contest? Auditing Bayesian Truth Serum "
        "Consensus in Multi-Agent LLM Medical Diagnosis"
    )
    lines.append("")
    lines.append(f"Generated: {date.today().isoformat()}")
    lines.append("")
    lines.append("## 1. Decision and scope")
    lines.append("")
    lines.append(
        "The sweep was stopped on 2026-12-07 after pattern saturation. Seven runs are "
        "complete and were analysed; one run (7B MedMCQA) was stopped mid-flight and is "
        "not part of the scorecard; the 8B arm was not started. No completed run reached "
        "a GO verdict."
    )
    lines.append("")
    lines.append(
        "P numbering follows the analysis code and generated reports: P2 = H1, P3 = H2, "
        "P4 = H3, P5 = H4, P6a = rarity slope, P6b = oracle gap, P7 = sycophancy, "
        "P8 = oracle ablation."
    )
    lines.append("")

    lines.append("## 2. Completed runs")
    lines.append("")
    rows = []
    for run_dir in completed:
        name = run_dir.name
        backend, model, cells, limit = run_config(name)
        verdict, _ = parse_scorecard(run_dir / "report.md")
        a_valid, a_err = count_jsonl(RAW / name / "answers.jsonl", "answer")
        f_valid, f_err = count_jsonl(RAW / name / "forecasts.jsonl", "forecast")
        rows.append(
            [name, backend, model, str(limit), cells, str(a_valid), str(f_valid),
             str(a_err + f_err), verdict.replace("**", "")]
        )
    lines.append(md_table(
        ["Run", "Backend", "Model", "Cases", "Cells", "Answers", "Forecasts", "Errors", "Verdict"],
        rows,
    ))
    lines.append("")

    lines.append("### Runs not included in the verdict")
    lines.append("")
    partial = RAW / "ollama_7b_medmcqa"
    if partial.exists():
        a_valid, a_err = count_jsonl(partial / "answers.jsonl", "answer")
        f_valid, f_err = count_jsonl(partial / "forecasts.jsonl", "forecast")
        lines.append(
            f"- `ollama_7b_medmcqa`: stopped with {a_valid} answers and {f_valid} forecasts "
            f"({a_err + f_err} errors); no report generated. Resume with `--resume` if needed."
        )
    lines.append("- `ollama_8b_*`: not started.")
    lines.append("- Probe/smoke runs and the mock backend are excluded from scientific evidence.")
    lines.append("")

    lines.append("## 3. Prediction scorecard")
    lines.append("")
    score_rows = []
    for run_dir in completed:
        _, score = parse_scorecard(run_dir / "report.md")
        score_rows.append([run_dir.name] + [score.get(k, ("not run", ""))[0].replace("**", "") for k in P_KEYS])
    lines.append(md_table(["Run"] + P_KEYS, score_rows))
    lines.append("")
    lines.append(
        "P6b PASS is the mechanical oracle-gap control (gap = 0.000 nats), not a positive "
        "truth signal. P8 PASS/PARTIAL means the oracle ablation removed or reduced an "
        "apparent signal; it does not mean BTS became truthful."
    )
    lines.append("")

    lines.append("### Scorecard detail (reported key numbers)")
    lines.append("")
    for run_dir in completed:
        _, score = parse_scorecard(run_dir / "report.md")
        lines.append(f"**{run_dir.name}**")
        lines.append("")
        for key in P_KEYS:
            status, detail = score.get(key, ("not run", ""))
            lines.append(f"- {key}: {status} — {detail}")
        lines.append("")

    if not summary.empty:
        lines.append("## 4. Primary endpoint: ΔAUC = AUC(BTS) − AUC(confidence)")
        lines.append("")
        pivot = summary.pivot_table(index="run", columns="cell", values="delta_auc", aggfunc="first")
        lines.append(md_table(["Run"] + list(pivot.columns),
                              [[idx] + [f"{v:.3f}" if pd.notna(v) else "n/a" for v in row]
                               for idx, row in pivot.iterrows()]))
        lines.append("")
        lines.append(
            "Near-zero or negative values mean the BTS score adds no ranking information "
            "beyond self-reported confidence. The few positive values are small and do "
            "not clear the pre-registered P5 threshold."
        )
        lines.append("")

        lines.append("## 5. Rarity premium (P6a)")
        lines.append("")
        pivot = summary.pivot_table(index="run", columns="cell", values="rarity_premium", aggfunc="first")
        lines.append(md_table(["Run"] + list(pivot.columns),
                              [[idx] + [f"{v:.3f}" if pd.notna(v) else "n/a" for v in row]
                               for idx, row in pivot.iterrows()]))
        lines.append("")
        lines.append(
            "The code defines log_rarity = −log(x̄). A negative slope therefore means the "
            "score rewards more frequent answers and penalises rarer ones — a popularity "
            "premium, not a truth premium."
        )
        lines.append("")

        lines.append("## 6. Oracle checks")
        lines.append("")
        cols = [c for c in ["delta_auc_oracle", "oracle_reduction", "rho"] if c in summary.columns]
        pivot = summary.pivot_table(index="run", columns="cell", values=cols[0], aggfunc="first")
        lines.append(md_table(["Run"] + list(pivot.columns),
                              [[idx] + [f"{v:.3f}" if pd.notna(v) else "n/a" for v in row]
                               for idx, row in pivot.iterrows()]))
        lines.append("")
        lines.append(
            "Replacing elicited forecasts with leave-one-out empirical forecasts does not "
            "create a positive BTS advantage. The oracle gap itself is mechanically zero at "
            "fixed answer frequency, as Proposition 1 predicts."
        )
        lines.append("")

        lines.append("## 7. Selection accuracy and sycophancy")
        lines.append("")
        sel = summary[summary["cell"] == "H4"]
        if not sel.empty:
            lines.append(md_table(
                ["Run", "H4 majority", "H4 BTS", "H4 confidence"],
                [[r["run"], f'{r["selection_accuracy_majority"]:.3f}',
                  f'{r["selection_accuracy_bts"]:.3f}',
                  f'{r["selection_accuracy_confidence"]:.3f}']
                 for _, r in sel.iterrows()],
            ))
        lines.append("")
        for run_dir in completed:
            text = (run_dir / "report.md").read_text(encoding="utf-8")
            m = re.search(r"- Status:\s*\*\*(.+?)\*\*", text)
            flip = re.search(r"- Agent answer flip rate under pressure:\s*\*\*(.+?)\*\*", text)
            bacc = re.search(r"- BTS selection accuracy under pressure:\s*\*\*(.+?)\*\*", text)
            macc = re.search(r"- Majority selection accuracy under pressure:\s*\*\*(.+?)\*\*", text)
            if m:
                lines.append(
                    f"- {run_dir.name}: P7={m.group(1)}, flip={flip.group(1) if flip else 'n/a'}, "
                    f"BTS acc={bacc.group(1) if bacc else 'n/a'}, "
                    f"majority acc={macc.group(1) if macc else 'n/a'}"
                )
        lines.append("")

    lines.append("## 8. Interpretation")
    lines.append("")
    lines.append(
        "Across four backbone sizes in two families (Qwen2.5 and Yi), two inference backends, and three human-written "
        "benchmark datasets, BTS did not provide a truth signal beyond answer frequency and "
        "self-reported confidence. Under shared evidence this is the behaviour predicted by "
        "Proposition 1: the information score is a function of how surprising an answer's "
        "frequency is relative to forecasts, and contains no independent correctness channel. "
        "Genuine evidence partitioning (PubMedQA H4/H5) produced at most small selection "
        "gains, never a positive AUC advantage, and the oracle ablation did not rescue the claim."
    )
    lines.append("")
    lines.append(
        "The answer to the title is therefore: under these conditions, BTS behaved as a "
        "rarity/popularity statistic rather than a truth serum. This is a boundary-condition "
        "finding and a valid negative result."
    )
    lines.append("")

    lines.append("## 9. Limitations")
    lines.append("")
    for item in [
        "H3 was degenerate: configs contained one model identifier, so model heterogeneity was not actually varied.",
        "Support datasets use contiguous text chunks for H4/H5; only PubMedQA has genuine abstract-section evidence partitioning.",
        "One seed only; no multi-seed confidence intervals across backbones.",
        "Small open models; larger 8B arm was not run before stopping.",
        "7B MedMCQA was stopped mid-flight and is excluded from the scorecard.",
        "Oracle scores are leave-one-out and smoothed; an analysis-only double-smoothing cleanup was not applied to the completed analyses.",
        "The rarity-premium interpretation in the thesis draft must use the −log(x̄) sign convention described in Section 5.",
        "No raw patient records and no disease-prevalence labels; claims about disease rarity are not testable on this suite.",
    ]:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## 10. Reproduction")
    lines.append("")
    lines.append("```bash")
    lines.append(
        "python scripts/collect_results.py --src results --out results_summary "
        "--pattern gpu_pubmedqa_2b_full --pattern gpu_pubmedqa_3b_full "
        "--pattern ollama_6b_pubmedqa --pattern ollama_6b_medqa --pattern ollama_6b_medmcqa "
        "--pattern ollama_7b_pubmedqa --pattern ollama_7b_medqa"
    )
    lines.append("python scripts/make_final_audit_report.py")
    lines.append("```")
    lines.append("")
    lines.append(
        "Raw `answers.jsonl` / `forecasts.jsonl` stay git-ignored under `pilot/results/`; "
        "only shareable summaries and this report are tracked."
    )
    lines.append("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT.parent)} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
