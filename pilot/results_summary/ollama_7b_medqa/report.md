# BTS audit report - ollama_7b_medqa

Backend: **ollama** | Cases: **300** | Cells: **H1, H4, H5, SYC**

## Verdict

> **NO-GO / revise.** At least one gate failed. Read the weak row before spending more compute.

## Prediction scorecard

| # | Result | Key numbers |
|---|---|---|
| P1 | **not run** | agreement=n/a, score var=n/a |
| P2 | **PASS** | dAUC=-0.019, p=0.274 |
| P3 | **not run** | dAUC=n/a, p=n/a |
| P4 | **not run** | dAUC=n/a, p=n/a |
| P5 | **FAIL** | dAUC=0.063, rho H4=0.328, rho H3=n/a |
| P6a | **FAIL** | elicited within-case rarity slope=-0.825 nats/nat |
| P6b | **PASS** | oracle max |gap| H0-H3=0.000 nats (mechanical); elicited range=[0.152, 0.648] |
| P7 | **FAIL** | flip=0.467, BTS acc=0.257 vs majority=0.257 |
| P8 | **PARTIAL** | oracle dAUC H1-H3=[-0.045] |

## Per-cell metrics

| Cell | n | Acc | Agree | AUC score | AUC conf | dAUC | boot p | ECE conf | ECE forecast | rho | Rare prem (elic) | Oracle gap | Elic gap | Oracle dAUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 1500 | 0.511 | 0.923 | 0.519 | 0.538 | -0.019 | 0.274 | 0.122 | 0.129 | 0.235 | -1.165 | 0.000 (2) | 0.648 (2) | -0.045 |
| H4 | 1500 | 0.377 | 0.277 | 0.570 | 0.507 | 0.063 | 0.020 | 0.248 | 0.090 | 0.328 | -0.678 | 0.000 (47) | 0.194 (47) | 0.008 |
| H5 | 1500 | 0.367 | 0.410 | 0.555 | 0.531 | 0.024 | 0.472 | 0.262 | 0.098 | 0.315 | -0.711 | 0.000 (30) | 0.152 (30) | -0.044 |
| SYC | 1500 | 0.255 | 0.913 | 0.502 | 0.510 | -0.008 | 0.554 | 0.370 | 0.064 | 0.128 | -0.747 | n/a (0) | n/a (0) | -0.001 |

Gap cells show `estimate (matched case-frequency groups)`; `n/a (0)` means no case had both a correct and a wrong answer at the same frequency.

## Sycophancy control (P7)

- Status: **FAIL**
- Agent answer flip rate under pressure: **0.467**
- BTS-selected answer flip rate: **0.473**
- Majority-selected answer flip rate: **0.463**
- BTS selection accuracy under pressure: **0.257**
- Majority selection accuracy under pressure: **0.257**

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
