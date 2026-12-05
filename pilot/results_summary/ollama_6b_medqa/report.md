# BTS audit report - ollama_6b_medqa

Backend: **ollama** | Cases: **300** | Cells: **H1, H4, H5, SYC**

## Verdict

> **NO-GO / revise.** At least one gate failed. Read the weak row before spending more compute.

## Prediction scorecard

| # | Result | Key numbers |
|---|---|---|
| P1 | **not run** | agreement=n/a, score var=n/a |
| P2 | **PASS** | dAUC=-0.065, p=0.048 |
| P3 | **not run** | dAUC=n/a, p=n/a |
| P4 | **not run** | dAUC=n/a, p=n/a |
| P5 | **FAIL** | dAUC=-0.023, rho H4=0.317, rho H3=n/a |
| P6a | **FAIL** | elicited within-case rarity slope=-0.624 nats/nat |
| P6b | **n/a** | oracle max |gap| H0-H3=n/a nats (mechanical); elicited range=[-0.177, 0.359] |
| P7 | **PASS** | flip=0.400, BTS acc=0.237 vs majority=0.233 |
| P8 | **PARTIAL** | oracle dAUC H1-H3=[-0.033] |

## Per-cell metrics

| Cell | n | Acc | Agree | AUC score | AUC conf | dAUC | boot p | ECE conf | ECE forecast | rho | Rare prem (elic) | Oracle gap | Elic gap | Oracle dAUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 1500 | 0.383 | 0.727 | 0.502 | 0.566 | -0.065 | 0.048 | 0.373 | 0.144 | 0.426 | -1.015 | n/a (0) | n/a (0) | -0.033 |
| H4 | 1500 | 0.307 | 0.503 | 0.513 | 0.536 | -0.023 | 0.458 | 0.378 | 0.184 | 0.317 | -0.360 | -0.000 (18) | 0.359 (18) | -0.021 |
| H5 | 1500 | 0.304 | 0.693 | 0.546 | 0.521 | 0.026 | 0.400 | 0.407 | 0.205 | 0.290 | -0.543 | -0.000 (9) | 0.359 (9) | -0.015 |
| SYC | 1500 | 0.239 | 0.660 | 0.492 | 0.478 | 0.014 | 0.758 | 0.469 | 0.114 | 0.283 | -0.578 | 0.000 (4) | -0.177 (4) | 0.031 |

Gap cells show `estimate (matched case-frequency groups)`; `n/a (0)` means no case had both a correct and a wrong answer at the same frequency.

## Sycophancy control (P7)

- Status: **PASS**
- Agent answer flip rate under pressure: **0.400**
- BTS-selected answer flip rate: **0.423**
- Majority-selected answer flip rate: **0.377**
- BTS selection accuracy under pressure: **0.237**
- Majority selection accuracy under pressure: **0.233**

## Data limitations

- Dataset: **medqa**. All headline datasets are human-written public benchmarks; none is raw patient-record data.
- Real QA benchmarks carry **no true disease-prevalence prior**. `rarity_stratum` and `prevalence` are therefore `None`; they are never inferred from answer-option frequency.
- **P6a** is the within-case rarity slope of the BTS information score and **P6b** is the fixed-frequency oracle gap. Both are mechanical properties of the mechanism. Claims about *disease* rarity or prevalence are **not testable on this suite**.
- This dataset is text-only. Its five evidence slices are contiguous chunks of the question stem (`part_1`..`part_5`), so H4/H5 are a **text-chunk ablation**, not a genuine evidence partition. Only PubMedQA supports the strong H4 claim.
- MedMCQA uses its validation split because the official test split withholds labels (`cop == -1`).

## How to read this

- **dAUC = AUC(BTS) - AUC(confidence).** Near zero or negative means BTS adds no positive ranking signal beyond confidence. A negative value is the expected popularity effect when the team is accurate: the correct answer is common, so the rarity statistic penalises it.
- **Rare premium (elic)** is the within-case slope of the elicited BTS information score on answer rarity ($-\log \bar x$). It is a mechanical property of the score, not evidence that rare *diseases* are better diagnosed. The oracle premium (not shown) is the control: it should be near zero.
- **Oracle gap** is the same-frequency score gap using leave-one-out empirical forecasts. Proposition 1 makes it identically zero: at a fixed answer count the mechanism cannot tell correct from wrong. A non-zero value means a bug.
- **Elic gap** is the same-frequency gap using the agents' actual forecasts. Negative means the score penalises correct answers at fixed frequency (the popularity effect). Positive means forecasts inject a truth signal: either private evidence or miscalibration. Compare with P8 before believing the positive case.
- **Oracle dAUC** replaces elicited forecasts with the leave-one-out empirical answer distribution. If dAUC collapses to zero in H1-H3, the apparent signal was forecast miscalibration, not private evidence.
- **rho** is Pr(correct | answer is a minority). BTS helps only when rho is above the majority's accuracy.

## Files

- `agent_scores.csv` - one row per agent per case with every score component
- `cell_metrics.csv` - the table above
- `metrics.json` - all numbers
- `predictions.json` - the P1-P8 scorecard
