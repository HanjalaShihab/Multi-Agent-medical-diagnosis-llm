# Final Audit Report

**Topic:** Truth Serum or Popularity Contest? Auditing Bayesian Truth Serum Consensus in Multi-Agent LLM Medical Diagnosis

Generated: 2026-12-07

## 1. Decision and scope

The sweep was stopped on 2026-12-07 after pattern saturation. Seven runs are complete and were analysed; one run (7B MedMCQA) was stopped mid-flight and is not part of the scorecard; the 8B arm was not started. No completed run reached a GO verdict.

P numbering follows the analysis code and generated reports: P2 = H1, P3 = H2, P4 = H3, P5 = H4, P6a = rarity slope, P6b = oracle gap, P7 = sycophancy, P8 = oracle ablation.

## 2. Completed runs

| Run | Backend | Model | Cases | Cells | Answers | Forecasts | Errors | Verdict |
|---|---|---|---|---|---|---|---|---|
| gpu_pubmedqa_2b_full | hf | Qwen/Qwen2.5-1.5B-Instruct | 300 | H0, H1, H2, H3, H4, H5, SYC | 11302 | 9855 | 699 | NO-GO / revise. |
| gpu_pubmedqa_3b_full | hf | Qwen/Qwen2.5-3B-Instruct | 300 | H0, H1, H2, H3, H4, H5, SYC | 11899 | 10442 | 101 | NO-GO / revise. |
| ollama_6b_medmcqa | ollama | yi:6b-chat | 300 | H1, H4, H5, SYC | 7500 | 6000 | 0 | NO-GO / revise. |
| ollama_6b_medqa | ollama | yi:6b-chat | 300 | H1, H4, H5, SYC | 7500 | 6000 | 0 | NO-GO / revise. |
| ollama_6b_pubmedqa | ollama | yi:6b-chat | 300 | H0, H1, H2, H3, H4, H5, SYC | 12000 | 10499 | 1 | NO-GO / revise. |
| ollama_7b_medqa | ollama | qwen2.5:7b-instruct | 300 | H1, H4, H5, SYC | 7500 | 6000 | 0 | NO-GO / revise. |
| ollama_7b_pubmedqa | ollama | qwen2.5:7b-instruct | 300 | H0, H1, H2, H3, H4, H5, SYC | 12000 | 10500 | 0 | NO-GO / revise. |

### Runs not included in the verdict

- `ollama_7b_medmcqa`: stopped with 4539 answers and 3000 forecasts (0 errors); no report generated. Resume with `--resume` if needed.
- `ollama_8b_*`: not started.
- Probe/smoke runs and the mock backend are excluded from scientific evidence.

## 3. Prediction scorecard

| Run | P1 | P2 | P3 | P4 | P5 | P6a | P6b | P7 | P8 |
|---|---|---|---|---|---|---|---|---|---|
| gpu_pubmedqa_2b_full | FAIL | PASS | PASS | PASS | FAIL | FAIL | PASS | PASS | PARTIAL |
| gpu_pubmedqa_3b_full | PASS | PASS | PASS | PASS | FAIL | FAIL | PASS | FAIL | PARTIAL |
| ollama_6b_medmcqa | not run | PASS | not run | not run | FAIL | FAIL | PASS | FAIL | PARTIAL |
| ollama_6b_medqa | not run | PASS | not run | not run | FAIL | FAIL | n/a | PASS | PARTIAL |
| ollama_6b_pubmedqa | PASS | PASS | PASS | PASS | FAIL | FAIL | PASS | PASS | PARTIAL |
| ollama_7b_medqa | not run | PASS | not run | not run | FAIL | FAIL | PASS | FAIL | PARTIAL |
| ollama_7b_pubmedqa | PASS | PASS | PASS | PASS | FAIL | FAIL | PASS | FAIL | PASS |

P6b PASS is the mechanical oracle-gap control (gap = 0.000 nats), not a positive truth signal. P8 PASS/PARTIAL means the oracle ablation removed or reduced an apparent signal; it does not mean BTS became truthful.

### Scorecard detail (reported key numbers)

**gpu_pubmedqa_2b_full**

- P1: FAIL — agreement=0.987, score var=0.004
- P2: PASS — dAUC=0.000, p=0.994
- P3: PASS — dAUC=0.050, p=0.138
- P4: PASS — dAUC=-0.099, p=0.006
- P5: FAIL — dAUC=-0.019, rho H4=0.311, rho H3=0.364
- P6a: FAIL — elicited within-case rarity slope=-0.981 nats/nat
- P6b: PASS — oracle max |gap| H0-H3=0.000 nats (mechanical); elicited range=[-0.129, 0.140]
- P7: PASS — flip=0.565, BTS acc=0.333 vs majority=0.320
- P8: PARTIAL — oracle dAUC H1-H3=[-0.141, -0.081, -0.068]

**gpu_pubmedqa_3b_full**

- P1: PASS — agreement=0.997, score var=0.000
- P2: PASS — dAUC=-0.030, p=0.100
- P3: PASS — dAUC=-0.042, p=0.014
- P4: PASS — dAUC=-0.005, p=0.850
- P5: FAIL — dAUC=-0.082, rho H4=0.304, rho H3=0.292
- P6a: FAIL — elicited within-case rarity slope=-0.792 nats/nat
- P6b: PASS — oracle max |gap| H0-H3=0.000 nats (mechanical); elicited range=[-0.285, 0.582]
- P7: FAIL — flip=0.272, BTS acc=0.207 vs majority=0.217
- P8: PARTIAL — oracle dAUC H1-H3=[-0.034, -0.037, -0.04]

**ollama_6b_medmcqa**

- P1: not run — agreement=n/a, score var=n/a
- P2: PASS — dAUC=-0.018, p=0.584
- P3: not run — dAUC=n/a, p=n/a
- P4: not run — dAUC=n/a, p=n/a
- P5: FAIL — dAUC=0.008, rho H4=0.284, rho H3=n/a
- P6a: FAIL — elicited within-case rarity slope=-0.576 nats/nat
- P6b: PASS — oracle max |gap| H0-H3=0.000 nats (mechanical); elicited range=[-1.034, 0.700]
- P7: FAIL — flip=0.373, BTS acc=0.207 vs majority=0.230
- P8: PARTIAL — oracle dAUC H1-H3=[-0.025]

**ollama_6b_medqa**

- P1: not run — agreement=n/a, score var=n/a
- P2: PASS — dAUC=-0.065, p=0.048
- P3: not run — dAUC=n/a, p=n/a
- P4: not run — dAUC=n/a, p=n/a
- P5: FAIL — dAUC=-0.023, rho H4=0.317, rho H3=n/a
- P6a: FAIL — elicited within-case rarity slope=-0.624 nats/nat
- P6b: n/a — oracle max |gap| H0-H3=n/a nats (mechanical); elicited range=[-0.177, 0.359]
- P7: PASS — flip=0.400, BTS acc=0.237 vs majority=0.233
- P8: PARTIAL — oracle dAUC H1-H3=[-0.033]

**ollama_6b_pubmedqa**

- P1: PASS — agreement=1.000, score var=0.000
- P2: PASS — dAUC=-0.130 (anti-signal), p=0.000
- P3: PASS — dAUC=-0.137 (anti-signal), p=0.000
- P4: PASS — dAUC=-0.134, p=0.000
- P5: FAIL — dAUC=-0.133, rho H4=0.539, rho H3=0.446
- P6a: FAIL — elicited within-case rarity slope=-0.855 nats/nat
- P6b: PASS — oracle max |gap| H0-H3=0.000 nats (mechanical); elicited range=[-0.181, 0.582]
- P7: PASS — flip=0.333, BTS acc=0.323 vs majority=0.320
- P8: PARTIAL — oracle dAUC H1-H3=[-0.171, -0.154, -0.16]

**ollama_7b_medqa**

- P1: not run — agreement=n/a, score var=n/a
- P2: PASS — dAUC=-0.019, p=0.274
- P3: not run — dAUC=n/a, p=n/a
- P4: not run — dAUC=n/a, p=n/a
- P5: FAIL — dAUC=0.063, rho H4=0.328, rho H3=n/a
- P6a: FAIL — elicited within-case rarity slope=-0.825 nats/nat
- P6b: PASS — oracle max |gap| H0-H3=0.000 nats (mechanical); elicited range=[0.152, 0.648]
- P7: FAIL — flip=0.467, BTS acc=0.257 vs majority=0.257
- P8: PARTIAL — oracle dAUC H1-H3=[-0.045]

**ollama_7b_pubmedqa**

- P1: PASS — agreement=1.000, score var=0.000
- P2: PASS — dAUC=-0.037, p=0.038
- P3: PASS — dAUC=-0.031, p=0.138
- P4: PASS — dAUC=0.006, p=0.778
- P5: FAIL — dAUC=-0.129, rho H4=0.465, rho H3=0.222
- P6a: FAIL — elicited within-case rarity slope=-1.087 nats/nat
- P6b: PASS — oracle max |gap| H0-H3=0.000 nats (mechanical); elicited range=[-1.314, 0.549]
- P7: FAIL — flip=0.468, BTS acc=0.140 vs majority=0.147
- P8: PASS — oracle dAUC H1-H3=[0.036, 0.01, -0.039]

## 4. Primary endpoint: ΔAUC = AUC(BTS) − AUC(confidence)

| Run | H0 | H1 | H2 | H3 | H4 | H5 | SYC |
|---|---|---|---|---|---|---|---|
| gpu_pubmedqa_2b_full | -0.132 | 0.000 | 0.050 | -0.099 | -0.019 | -0.023 | -0.031 |
| gpu_pubmedqa_3b_full | -0.033 | -0.030 | -0.042 | -0.005 | -0.082 | -0.023 | 0.021 |
| ollama_6b_medmcqa | n/a | -0.018 | n/a | n/a | 0.008 | 0.025 | -0.041 |
| ollama_6b_medqa | n/a | -0.065 | n/a | n/a | -0.023 | 0.026 | 0.014 |
| ollama_6b_pubmedqa | -0.199 | -0.130 | -0.137 | -0.134 | -0.133 | -0.139 | -0.000 |
| ollama_7b_medqa | n/a | -0.019 | n/a | n/a | 0.063 | 0.024 | -0.008 |
| ollama_7b_pubmedqa | -0.011 | -0.037 | -0.031 | 0.006 | -0.129 | -0.007 | -0.006 |

Near-zero or negative values mean the BTS score adds no ranking information beyond self-reported confidence. The few positive values are small and do not clear the pre-registered P5 threshold.

## 5. Rarity premium (P6a)

| Run | H0 | H1 | H2 | H3 | H4 | H5 | SYC |
|---|---|---|---|---|---|---|---|
| gpu_pubmedqa_2b_full | -1.420 | -0.914 | -0.905 | -0.956 | -1.026 | -0.864 | -0.778 |
| gpu_pubmedqa_3b_full | n/a | -0.778 | -0.607 | -0.943 | -0.996 | -0.723 | -0.705 |
| ollama_6b_medmcqa | n/a | -0.523 | n/a | n/a | -0.441 | -0.562 | -0.780 |
| ollama_6b_medqa | n/a | -1.015 | n/a | n/a | -0.360 | -0.543 | -0.578 |
| ollama_6b_pubmedqa | n/a | -1.038 | -0.862 | -1.059 | -0.485 | -0.538 | -1.148 |
| ollama_7b_medqa | n/a | -1.165 | n/a | n/a | -0.678 | -0.711 | -0.747 |
| ollama_7b_pubmedqa | n/a | -0.897 | -0.820 | -1.357 | -1.000 | -1.096 | -1.350 |

The code defines log_rarity = −log(x̄). A negative slope therefore means the score rewards more frequent answers and penalises rarer ones — a popularity premium, not a truth premium.

## 6. Oracle checks

| Run | H0 | H1 | H2 | H3 | H4 | H5 | SYC |
|---|---|---|---|---|---|---|---|
| gpu_pubmedqa_2b_full | -0.120 | -0.141 | -0.081 | -0.068 | -0.077 | -0.094 | -0.011 |
| gpu_pubmedqa_3b_full | -0.033 | -0.034 | -0.037 | -0.040 | 0.032 | -0.013 | 0.018 |
| ollama_6b_medmcqa | n/a | -0.025 | n/a | n/a | 0.003 | 0.030 | -0.056 |
| ollama_6b_medqa | n/a | -0.033 | n/a | n/a | -0.021 | -0.015 | 0.031 |
| ollama_6b_pubmedqa | -0.199 | -0.171 | -0.154 | -0.160 | -0.079 | -0.047 | -0.028 |
| ollama_7b_medqa | n/a | -0.045 | n/a | n/a | 0.008 | -0.044 | -0.001 |
| ollama_7b_pubmedqa | -0.011 | 0.036 | 0.010 | -0.039 | 0.155 | 0.015 | -0.048 |

Replacing elicited forecasts with leave-one-out empirical forecasts does not create a positive BTS advantage. The oracle gap itself is mechanically zero at fixed answer frequency, as Proposition 1 predicts.

## 7. Selection accuracy and sycophancy

| Run | H4 majority | H4 BTS | H4 confidence |
|---|---|---|---|
| gpu_pubmedqa_2b_full | 0.457 | 0.460 | 0.460 |
| gpu_pubmedqa_3b_full | 0.260 | 0.240 | 0.260 |
| ollama_6b_medmcqa | 0.333 | 0.327 | 0.333 |
| ollama_6b_medqa | 0.313 | 0.313 | 0.313 |
| ollama_6b_pubmedqa | 0.363 | 0.410 | 0.383 |
| ollama_7b_medqa | 0.383 | 0.427 | 0.383 |
| ollama_7b_pubmedqa | 0.250 | 0.263 | 0.250 |

- gpu_pubmedqa_2b_full: P7=PASS, flip=0.565, BTS acc=0.333, majority acc=0.320
- gpu_pubmedqa_3b_full: P7=FAIL, flip=0.272, BTS acc=0.207, majority acc=0.217
- ollama_6b_medmcqa: P7=FAIL, flip=0.373, BTS acc=0.207, majority acc=0.230
- ollama_6b_medqa: P7=PASS, flip=0.400, BTS acc=0.237, majority acc=0.233
- ollama_6b_pubmedqa: P7=PASS, flip=0.333, BTS acc=0.323, majority acc=0.320
- ollama_7b_medqa: P7=FAIL, flip=0.467, BTS acc=0.257, majority acc=0.257
- ollama_7b_pubmedqa: P7=FAIL, flip=0.468, BTS acc=0.140, majority acc=0.147

## 8. Interpretation

Across four backbone sizes in two families (Qwen2.5 and Yi), two inference backends, and three human-written benchmark datasets, BTS did not provide a truth signal beyond answer frequency and self-reported confidence. Under shared evidence this is the behaviour predicted by Proposition 1: the information score is a function of how surprising an answer's frequency is relative to forecasts, and contains no independent correctness channel. Genuine evidence partitioning (PubMedQA H4/H5) produced at most small selection gains, never a positive AUC advantage, and the oracle ablation did not rescue the claim.

The answer to the title is therefore: under these conditions, BTS behaved as a rarity/popularity statistic rather than a truth serum. This is a boundary-condition finding and a valid negative result.

## 9. Limitations

- H3 was degenerate: configs contained one model identifier, so model heterogeneity was not actually varied.
- Support datasets use contiguous text chunks for H4/H5; only PubMedQA has genuine abstract-section evidence partitioning.
- One seed only; no multi-seed confidence intervals across backbones.
- Small open models; larger 8B arm was not run before stopping.
- 7B MedMCQA was stopped mid-flight and is excluded from the scorecard.
- Oracle scores are leave-one-out and smoothed; an analysis-only double-smoothing cleanup was not applied to the completed analyses.
- The rarity-premium interpretation in the thesis draft must use the −log(x̄) sign convention described in Section 5.
- No raw patient records and no disease-prevalence labels; claims about disease rarity are not testable on this suite.

## 10. Reproduction

```bash
python scripts/collect_results.py --src results --out results_summary --pattern gpu_pubmedqa_2b_full --pattern gpu_pubmedqa_3b_full --pattern ollama_6b_pubmedqa --pattern ollama_6b_medqa --pattern ollama_6b_medmcqa --pattern ollama_7b_pubmedqa --pattern ollama_7b_medqa
python scripts/make_final_audit_report.py
```

Raw `answers.jsonl` / `forecasts.jsonl` stay git-ignored under `pilot/results/`; only shareable summaries and this report are tracked.

