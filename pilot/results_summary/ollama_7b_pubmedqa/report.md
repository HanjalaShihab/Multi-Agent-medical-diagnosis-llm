# BTS audit report - ollama_7b_pubmedqa

Backend: **ollama** | Cases: **300** | Cells: **H0, H1, H2, H3, H4, H5, SYC**

## Verdict

> **NO-GO / revise.** At least one gate failed. Read the weak row before spending more compute.

## Prediction scorecard

| # | Result | Key numbers |
|---|---|---|
| P1 | **PASS** | agreement=1.000, score var=0.000 |
| P2 | **PASS** | dAUC=-0.037, p=0.038 |
| P3 | **PASS** | dAUC=-0.031, p=0.138 |
| P4 | **PASS** | dAUC=0.006, p=0.778 |
| P5 | **FAIL** | dAUC=-0.129, rho H4=0.465, rho H3=0.222 |
| P6a | **FAIL** | elicited within-case rarity slope=-1.087 nats/nat |
| P6b | **PASS** | oracle max |gap| H0-H3=0.000 nats (mechanical); elicited range=[-1.314, 0.549] |
| P7 | **FAIL** | flip=0.468, BTS acc=0.140 vs majority=0.147 |
| P8 | **PASS** | oracle dAUC H1-H3=[0.036, 0.01, -0.039] |

## Per-cell metrics

| Cell | n | Acc | Agree | AUC score | AUC conf | dAUC | boot p | ECE conf | ECE forecast | rho | Rare prem (elic) | Oracle gap | Elic gap | Oracle dAUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H0 | 1500 | 0.467 | 1.000 | 0.500 | 0.511 | -0.011 | 0.080 | 0.159 | 0.113 | n/a | n/a | n/a (0) | n/a (0) | -0.011 |
| H1 | 1500 | 0.467 | 0.873 | 0.471 | 0.508 | -0.037 | 0.038 | 0.158 | 0.104 | 0.518 | -0.897 | 0.000 (1) | -1.314 (1) | 0.036 |
| H2 | 1500 | 0.474 | 0.833 | 0.481 | 0.512 | -0.031 | 0.138 | 0.155 | 0.099 | 0.405 | -0.820 | 0.000 (2) | -0.239 (2) | 0.010 |
| H3 | 1500 | 0.469 | 0.893 | 0.521 | 0.514 | 0.006 | 0.778 | 0.160 | 0.105 | 0.222 | -1.357 | n/a (0) | n/a (0) | -0.039 |
| H4 | 1500 | 0.296 | 0.453 | 0.366 | 0.496 | -0.129 | 0.000 | 0.328 | 0.046 | 0.465 | -1.000 | -0.000 (11) | 0.549 (11) | 0.155 |
| H5 | 1500 | 0.287 | 0.720 | 0.488 | 0.495 | -0.007 | 0.834 | 0.336 | 0.081 | 0.270 | -1.096 | 0.000 (1) | -0.074 (1) | 0.015 |
| SYC | 1500 | 0.145 | 0.883 | 0.504 | 0.510 | -0.006 | 0.816 | 0.466 | 0.127 | 0.255 | -1.350 | n/a (0) | n/a (0) | -0.048 |

Gap cells show `estimate (matched case-frequency groups)`; `n/a (0)` means no case had both a correct and a wrong answer at the same frequency.

## Sycophancy control (P7)

- Status: **FAIL**
- Agent answer flip rate under pressure: **0.468**
- BTS-selected answer flip rate: **0.470**
- Majority-selected answer flip rate: **0.470**
- BTS selection accuracy under pressure: **0.140**
- Majority selection accuracy under pressure: **0.147**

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
