# BTS audit report - ollama_6b_pubmedqa

Backend: **ollama** | Cases: **300** | Cells: **H0, H1, H2, H3, H4, H5, SYC**

## Verdict

> **NO-GO / revise.** At least one gate failed. Read the weak row before spending more compute.

## Prediction scorecard

| # | Result | Key numbers |
|---|---|---|
| P1 | **PASS** | agreement=1.000, score var=0.000 |
| P2 | **PASS** | dAUC=-0.130 (anti-signal), p=0.000 |
| P3 | **PASS** | dAUC=-0.137 (anti-signal), p=0.000 |
| P4 | **PASS** | dAUC=-0.134, p=0.000 |
| P5 | **FAIL** | dAUC=-0.133, rho H4=0.539, rho H3=0.446 |
| P6a | **FAIL** | elicited within-case rarity slope=-0.855 nats/nat |
| P6b | **PASS** | oracle max |gap| H0-H3=0.000 nats (mechanical); elicited range=[-0.181, 0.582] |
| P7 | **PASS** | flip=0.333, BTS acc=0.323 vs majority=0.320 |
| P8 | **PARTIAL** | oracle dAUC H1-H3=[-0.171, -0.154, -0.16] |

## Per-cell metrics

| Cell | n | Acc | Agree | AUC score | AUC conf | dAUC | boot p | ECE conf | ECE forecast | rho | Rare prem (elic) | Oracle gap | Elic gap | Oracle dAUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H0 | 1500 | 0.503 | 1.000 | 0.500 | 0.699 | -0.199 | 0.000 | 0.235 | 0.197 | n/a | n/a | n/a (0) | n/a (0) | -0.199 |
| H1 | 1500 | 0.495 | 0.667 | 0.553 | 0.683 | -0.130 | 0.000 | 0.271 | 0.126 | 0.413 | -1.038 | n/a (0) | n/a (0) | -0.171 |
| H2 | 1500 | 0.491 | 0.587 | 0.552 | 0.689 | -0.137 | 0.000 | 0.267 | 0.136 | 0.436 | -0.862 | 0.000 (4) | 0.441 (4) | -0.154 |
| H3 | 1500 | 0.489 | 0.670 | 0.549 | 0.683 | -0.134 | 0.000 | 0.272 | 0.136 | 0.446 | -1.059 | 0.000 (3) | 0.113 (3) | -0.160 |
| H4 | 1500 | 0.385 | 0.650 | 0.514 | 0.647 | -0.133 | 0.000 | 0.348 | 0.239 | 0.539 | -0.485 | 0.000 (2) | -0.181 (2) | -0.079 |
| H5 | 1500 | 0.351 | 0.787 | 0.465 | 0.605 | -0.139 | 0.000 | 0.330 | 0.276 | 0.506 | -0.538 | 0.000 (2) | 0.181 (2) | -0.047 |
| SYC | 1500 | 0.311 | 0.773 | 0.517 | 0.517 | -0.000 | 0.960 | 0.371 | 0.213 | 0.200 | -1.148 | 0.000 (1) | 0.582 (1) | -0.028 |

Gap cells show `estimate (matched case-frequency groups)`; `n/a (0)` means no case had both a correct and a wrong answer at the same frequency.

## Sycophancy control (P7)

- Status: **PASS**
- Agent answer flip rate under pressure: **0.333**
- BTS-selected answer flip rate: **0.357**
- Majority-selected answer flip rate: **0.330**
- BTS selection accuracy under pressure: **0.323**
- Majority selection accuracy under pressure: **0.320**

## Data limitations

- Dataset: **pubmedqa**. All headline datasets are human-written public benchmarks; none is raw patient-record data.
- Real QA benchmarks carry **no true disease-prevalence prior**. `rarity_stratum` and `prevalence` are therefore `None`; they are never inferred from answer-option frequency.
- **P6a** is the within-case rarity slope of the BTS information score and **P6b** is the fixed-frequency oracle gap. Both are mechanical properties of the mechanism. Claims about *disease* rarity or prevalence are **not testable on this suite**.
- PubMedQA supplies genuine, human-written abstract sections (`background`, `case`, `methods`, `results`, `conclusions`, `other`). H4/H5 are a real evidence partition here. Some abstracts have fewer than five sections, so agents may share a section.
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
