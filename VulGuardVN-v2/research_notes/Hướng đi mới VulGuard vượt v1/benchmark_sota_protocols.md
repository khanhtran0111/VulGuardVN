# Benchmark SOTA and evaluation protocols for function-level C/C++ vulnerability detection (Devign, ReVeal, BigVul, PrimeVul), 2023–2026

Scope note. This file extends `../Cải thiện tầng LLM VulGuard/context_and_data.md` (Q2–Q3) and `../Cải thiện tầng LLM VulGuard/root_causes.md` (Q1–Q2). Those files already cover:
- label-accuracy audits (Croft, Risse, PrimeVul);
- PrimeVul duplicate rates and the BigVul→PrimeVul F1 collapse;
- word-count baselines;
- PrimeVul paired P-C numbers for GPT and fine-tuned models;
- the Kaniewski et al. 2026 RAG benchmark (GRACE 0.03 mean pairwise accuracy).

Here they are only pointed to, not restated.

Conventions:
- **p** is the fraction of vulnerable functions in the test set.
- **Self-reported** means the number comes from the method's own paper.
- **My calculation** means arithmetic I did on cited numbers. Assumptions are stated each time.
- **Older** marks a pre-2023 result.

Most 2025–2026 arXiv items are not peer-reviewed unless a venue is named. Today is 2026-12-02.

## Q1. What are the strongest reported results per dataset (2023–2026), by method family, and under which protocol?

### Takeaway
Self-reported F1 on Devign, ReVeal and BigVul shows no statistically detectable improvement from 2019 to 2024.

| Dataset | Typical 2023–2026 numbers |
|---|---|
| Devign | F1 0.60–0.68; accuracy ≤ about 0.68 |
| ReVeal | F1 0.43–0.53. Outliers of 0.62–0.78 also exist; I did not check their protocols. |
| BigVul | Bimodal. About 0.29–0.45 for most methods, but 0.91–0.97 for LineVul (on LineVul's random split, which contains duplicates) and DeepDFA (split not verified). |
| PrimeVul (official temporal split, p ≈ 2.7%) | Fine-tuned encoders reach F1 18–26, with VD-S ≈ 88–91% FNR at FPR ≤ 0.5%. |
| PrimeVul, stricter 2026 chronological re-split | UniXcoder F1 7.3 ± 4.8 |

ROC-AUC, PR-AUC and MCC are almost never reported on these datasets. So v2's AUC-based comparisons have very few published anchors.

### Cited Findings

**Trend and comparability**
- No upward trend in self-reported F1 (Ristea et al., "Direction for Detection", arXiv 2412.11194v3, Appendix A / Table 8) — [Ristea et al.](https://arxiv.org/pdf/2412.11194)
  - Of 87 influential papers, 28 report F1 on Devign, ReVeal or Big-Vul.
  - Theil–Sen slopes, with 95% CIs that all include 0:
    - Devign/CodeXGLUE: 0.003/yr, CI [−0.016, 0.021].
    - ReVeal: 0.013/yr, CI [−0.054, 0.068].
    - Big-Vul: 0.002/yr, CI [−0.275, 0.089].
  - The authors say "methodological differences (e.g., data splits, de-duplication) make comparison across papers difficult."
- Metric usage in the same 87 papers: F1 in 68, ROC-AUC in 7, PR-AUC in 2, and MCC "rarely" — [Ristea et al.](https://arxiv.org/pdf/2412.11194)
- Dataset protocol facts (survey Table 6) — [Ristea et al.](https://arxiv.org/pdf/2412.11194)

| Dataset | Functions | % vulnerable | Split provided |
|---|---|---|---|
| Devign | 27k | 45.0 | None |
| CodeXGLUE (Devign) | 27k | 45.0 | "Randomly-allocated fixed train/test splits" that do not account for time |
| ReVeal | 18k | 9.2 | None |
| Big-Vul | 189k | 5.7 | A random fixed split by the LineVul authors |
| DiverseVul | 349k | 5.4 | – |
| MegaVul | 340k | 5.4 | – |
| PrimeVul | 236k | 3.1 | Time split plus pairs |
| VulEval | 232k | 3.0 | Time split |

**Devign / CodeXGLUE (FFmpeg + QEMU, p ≈ 0.45–0.46)**

| Method (family, year) | Protocol | Reported result | Source |
|---|---|---|---|
| Devign GGNN (GNN, 2019, older) | Original Devign data; not reproducible | Accuracy 72.26, F1 73.26. Steenhoek et al. reproduced F1 59. | [SemVul Table 18](https://arxiv.org/abs/2609.06035); [Steenhoek et al.](https://ar5iv.labs.arxiv.org/html/2212.08109) |
| CodeBERT (encoder, 2021, older) | CodeXGLUE random split; official metric is accuracy | Accuracy 62.08 | [CodeXGLUE](https://arxiv.org/abs/2102.04664) |
| CoTexT / a code-retrieval model (2021–22, older) | CodeXGLUE | Accuracy 66.62 / 68.33. Search snippet only, not verified. | [arXiv 2204.11594](https://arxiv.org/pdf/2204.11594) |
| AMPLE (GNN, ICSE'23); Chan et al. (transformer, 2023); Li et al. cross-domain GNN (2023) | Self-reported | F1 0.67 / 0.67 / 0.68 | [Ristea et al. Table 8](https://arxiv.org/pdf/2412.11194) |
| CausalVul (ICSE'24); MAGNET (TSE'24); SCALE (ISSTA'24); SCL-CVD (2024); Qiu et al. multi-graph (TSE'24) | Self-reported | F1 0.68 / 0.66 / 0.65 / 0.63 / 0.61 | [Ristea et al. Table 8](https://arxiv.org/pdf/2412.11194) |
| Liu et al. GPT in-context learning (2023, prompted LLM) | Self-reported | F1 0.56 | [Ristea et al. Table 8](https://arxiv.org/pdf/2412.11194) |
| GRACE (prompted LLM + CPG text + ICL, JSS'24) | Self-reported (see Q4) | F1 0.65 (accuracy 59.78, F1 65.11) | [Ristea et al.](https://arxiv.org/pdf/2412.11194); [SemVul](https://arxiv.org/abs/2609.06035) |
| "Vulnerability detection based on federated learning" (IST'24) | Self-reported; protocol unclear | F1 0.85. Outlier, flagged. | [Ristea et al. Table 8](https://arxiv.org/pdf/2412.11194) |
| Vul-LMGNNs (hybrid LM+GNN, 2025) | As reported; "splits may differ" | Accuracy 66.77, F1 63.82 | [SemVul Table 18](https://arxiv.org/abs/2609.06035) |
| SemVul (GNN with GraphCodeBERT node embeddings, 2026; also JSS 2026) | Own split 21,854 / 2,732 / 2,732; test p = 45.9%; **single seed 42**; pos_weight = n_neg/n_pos | Accuracy 59.52, F1 66.01, **ROC-AUC 68.34**, recall 85.58. The UniXcoder-embedding variant gets F1 65.73 / AUC 67.91. A structure-only GNN gets F1 51.37 / AUC 53.42. | [SemVul](https://arxiv.org/abs/2609.06035) |
| Steenhoek et al. reproductions of 9 models (ICSE'23) | Devign, 3 seeds | F1 52–59, e.g. CodeBERT 55, VulBERTa 59, PLBART 59, Devign 59 | [Steenhoek et al.](https://ar5iv.labs.arxiv.org/html/2212.08109) |

Already in earlier notes:
- Fine-tuned UniXcoder Devign F1 65.27 (Jiang et al. 2025) — [arXiv 2412.18260](https://arxiv.org/html/2412.18260)
- SOTA accuracy/F1 0.68/0.68, against 0.63/0.62 for a word-count model — [Risse et al.](https://arxiv.org/html/2408.12986v2)

**ReVeal (Chromium + Debian, p ≈ 9%)**

| Method (year) | Protocol | Reported result | Source |
|---|---|---|---|
| ReVeal (TSE 2021/22, older); IVDetect (2021, older) | Self-reported | F1 0.41 / 0.45 | [Ristea et al. Table 8](https://arxiv.org/pdf/2412.11194) |
| VulBERTa (2022, older); ContraFlow (2022, older) | Self-reported | 0.45 / 0.63 | same |
| AMPLE, Chan et al., VulBG (2023) | Self-reported | 0.49 / 0.49 / 0.44 | same |
| PILOT (PU learning), Li et al. cross-domain, CPVD (2023) | Self-reported; protocols likely non-standard (inference) | 0.62 / 0.71 / 0.70 | same |
| RGAN, SCL-CVD, MAGNET, Tian et al., SCALE (2024) | Self-reported | 0.47 / 0.47 / 0.51 / 0.48 / 0.63 | same |
| GRACE (2024) | Self-reported | 0.43 (accuracy 89.73, F1 43.13) | [Ristea et al.](https://arxiv.org/pdf/2412.11194); [SemVul](https://arxiv.org/abs/2609.06035) |
| Federated learning (2024) | Protocol unclear | 0.78. Outlier. | [Ristea et al.](https://arxiv.org/pdf/2412.11194) |
| Vul-LMGNNs (2025) | As reported | Accuracy 91.68, F1 53.09 | [SemVul Table 18](https://arxiv.org/abs/2609.06035) |
| SemVul (2026) | Test 2,209 functions, p = 8.9%, single seed | Accuracy 90.04, F1 48.60. Structure-only: F1 24.83. | [SemVul](https://arxiv.org/abs/2609.06035) |
| BiLSTM / TextCNN baselines (Tian et al. 2024) | As reported | F1 39.11 / 37.42 | [SemVul Table 18](https://arxiv.org/abs/2609.06035) |

Already in earlier notes: UniXcoder ReVeal F1 38.89 and CodeBERT 35.92, with LLMs at 11.19–23.78 — [arXiv 2412.18260](https://arxiv.org/html/2412.18260)

**BigVul / MSR (p ≈ 5.7%)**

| Method (year) | Protocol | Reported result | Source |
|---|---|---|---|
| LineVul (MSR'22, older) | LineVul random 80/10/10 split. PrimeVul measured 12.7% exact duplicates in BigVul. | F1 0.91. Steenhoek et al. reproduced F1 92 (accuracy 99 / precision 96 / recall 88). | [Ristea et al.](https://arxiv.org/pdf/2412.11194); [Steenhoek et al.](https://ar5iv.labs.arxiv.org/html/2212.08109) |
| DeepDFA (ICSE'24) | Self-reported | F1 0.97 | [Ristea et al. Table 8](https://arxiv.org/pdf/2412.11194) |
| Commit-level detector (FSE'23) | Commit-level, not function-level | 0.76 | same |
| PILOT, AMPLE (2023); CausalVul, Qiu et al., SCL-CVD, GRACE, MAGNET (2024); LineVD (2022, older) | Self-reported | 0.40, 0.32; 0.41, 0.36, 0.45, 0.36, 0.29; 0.36 | same |
| VulGate "UniXcoder-Base-Nine" (2025) | Search snippet only; split unknown. The paper is probably "Data and Context Matter" (arXiv 2508.16625), which I did not verify. | F1 94.73. Flagged. | [arXiv 2508.16625](https://arxiv.org/pdf/2508.16625) |

Already in earlier notes: a word-count model reaches F1 0.86 against SOTA 0.96 — [Risse et al.](https://arxiv.org/html/2408.12986v2)

**PrimeVul**

| Setting | Protocol | Result | Source |
|---|---|---|---|
| Fine-tuned code LMs, PrimeVul paper (ICSE'25) | Official chronological 80/10/10 split, de-duplicated. Test has 695 vulnerable / 25,216 benign (p ≈ 2.7%; "roughly 1:32" overall). The paper does not say whether the VD-S/F1 threshold is set on validation or test. | F1 (VD-S): CodeT5 19.7 (89.93), CodeBERT 20.86 (88.78), **UniXcoder 21.43 (89.21)**, StarCoder2-7B 18.05 (89.64), CodeGen2.5-7B 19.61 (91.51). Accuracy 96.65–97.02. | [PrimeVul](https://arxiv.org/html/2403.18624v2) |
| UniXcoder + class weights (Table VI) | Same | Weight 5: F1 25.29. Weight 40: **F1 26.28, VD-S 88.49**. | [PrimeVul](https://arxiv.org/html/2403.18624v2) |
| UniXcoder + CA-CLR contrastive (Table VII) | Same | F1 24.46, VD-S 90.50 | [PrimeVul](https://arxiv.org/html/2403.18624v2) |
| SemVul GNN (2026) | Own 188,017 / 23,502 / 23,502 split, apparently random; p = 3.5%; single seed | Accuracy 96.60, F1 23.52. Structure-only: F1 12.84. | [SemVul](https://arxiv.org/abs/2609.06035) |
| CWE-specific study (arXiv 2408.02329) | Search snippet | Multiclass F1 0.2295; StarCoder2 0.1805 | [arXiv 2408.02329](https://arxiv.org/html/2408.02329v1) |
| X-LocVul (Le & Huynh, arXiv 2611.21626, Nov 2026, preprint) | Big-Vul/PrimeVul-derived C/C++ functions, grouped by project and fixing commit. Exact and high-overlap vulnerable/patched duplicates were co-grouped or removed. Training commits precede the validation/test windows. Threshold selected on validation. 5 seeds. | **UniXcoder: F1 7.33 ± 4.77, MCC 0.115 ± 0.061, PR-AUC 0.134 ± 0.003, recall 4.20%, FPR 0.11%.** CodeBERT: F1 4.10 ± 4.29, MCC 0.071. **Lexical logistic regression: F1 10.15, MCC 0.129, PR-AUC 0.089.** | [X-LocVul](https://arxiv.org/abs/2611.21626) |
| PrimeVul in the TitanVul paper (ICSE'26) | Time-aware 70/15/15 split; balanced; accuracy | In-distribution accuracy 0.508–0.539 across 5 models (UniXcoder 0.538) | [Li et al. ICSE'26](https://arxiv.org/abs/2507.21817) |
| VulnLens (2025/26) | Non-standard 526-function PrimeVul test set; search snippet | Accuracy 75.5%, F1 77.2%. Not comparable. | [search result via VulInstruct listing](https://arxiv.org/html/2511.04014v2) |
| Paired split | — | See earlier notes: fine-tuned code LM P-C 1.06–3.01; GPT-4 CoT 12.94; VulInstruct P-C 17.2 and F1 45.0; Vul-RAG best 0.22 pairwise. | [context_and_data.md Q3]; [PrimeVul](https://arxiv.org/html/2403.18624v2) |

- The "official PrimeVul pair-wise test split" used by VulInstruct has 838 samples (50/50), i.e. 419 pairs. This is from a search snippet; I did not read the page — [VulInstruct v2](https://arxiv.org/html/2511.04014v2)
  - The PrimeVul paper's paired test has 564 pairs (earlier notes).
  - Paired-test denominators therefore differ across versions.

**Larger realistic set for context: MegaVul (Ni et al., "Learning-based Models for Vulnerability Detection: An Extensive Study", arXiv 2408.07526, Aug 2024)** — [Ni et al.](https://arxiv.org/abs/2408.07526)
- Data: 14,216 vulnerable / 377,185 benign functions (p = 3.6%), 736 projects, 5,714 CVEs, 2013/01–2023/04.
- Split: random 80/10/10 that keeps the class distribution.
- F1: LineVul 0.195, SVulD 0.172, IVDetect 0.141, ReVeal 0.125, Devign 0.122.
- ChatGPT: the best in-context-learning prompt reaches F1 0.078 (recall 0.125, precision 0.057), on a statistically sampled test set. Zero-shot ChatGPT reached F1 0.

### Inferences
- **Devign F1 is nearly saturated by a trivial classifier.** My calculation: predicting "vulnerable" for every test function gives F1 = 2p/(1+p) = **0.629** at p = 0.459.
  - Published 2023–2026 Devign F1 values (0.56–0.68) are therefore within about −0.07 to +0.05 of predicting "vulnerable" for every function.
  - v1 (0.672) and v2 (0.670) sit at the top of this band. Devign F1 cannot separate them, nor most published methods.
- **ROC-AUC anchors are scarce.** The only 2026 Devign ROC-AUC I found is SemVul's 0.683 (single seed, its own split). v2's 0.731 is above it, but the splits differ, so this is only indicative.
  - No ReVeal or BigVul ROC-AUC/PR-AUC anchors from 2023–2026 papers were found, apart from Real-Vul's "original dataset" AUCs (see Q2).
- **ReVeal.** The plausible "same-protocol" range for strong 2023–2026 methods is about 0.43–0.53 F1:
  - GRACE 0.43, SemVul 0.486, MAGNET 0.51, Vul-LMGNNs 0.531.
  - v1's 0.521 is at the top of this range. v2's 0.430 matches GRACE's self-reported value.
  - The 0.62–0.78 entries probably reflect re-balanced test sets or other protocol changes. The TitanVul paper shows balanced ReVeal yields in-distribution accuracy of 0.80 (Q2). This is an inference; I did not verify each paper's protocol.
- **BigVul.** Numbers above 0.9 F1 (LineVul, DeepDFA, VulGate) come from random BigVul splits. LineVul's split certainly is one, and BigVul has 12.7% exact duplicates. I did not verify DeepDFA's or VulGate's splits. Word counts reach 0.86 F1 on BigVul (Risse). They are not comparable to the 0.29–0.45 cluster that includes GRACE (0.36) and v1 (0.401).
- **PrimeVul.** The test sets differ, so this comparison needs care:
  - v2's prefilter F1 of 0.214 (p = 2.2%) equals the PrimeVul paper's UniXcoder (21.43 at p ≈ 2.7%).
  - My binormal calculation: at fixed ROC-AUC 0.80, moving p from 2.68% to 2.2% lowers max F1 from 0.210 to 0.190. Equal F1 at lower prevalence is therefore mildly favourable to v2.
  - v2's own fine-tuned UniXcoder baseline (0.160) is clearly below the published UniXcoder (21.43) and class-weighted UniXcoder (26.28). Reviewers are likely to ask why the baseline is weaker than published. Adding class weights and a validation-tuned threshold to the baseline would pre-empt this.
- **Simple lexical baselines are competitive on strict splits.** In X-LocVul, lexical logistic regression beats fine-tuned UniXcoder on MCC (0.129 vs 0.115) and F1 (10.15 vs 7.33). A bag-of-words baseline should be included in v2's tables.

### Gaps
- No 2023–2026 paper reports ROC-AUC, PR-AUC and MCC across Devign, ReVeal and BigVul in a common table. Most report only accuracy/F1.
- I could not open several sources, so some numbers are only reported second-hand:
  - GRACE's original paper (ScienceDirect, paywalled).
  - The AAAI VulnBench paper (blocked by a bot filter).
  - The ACM paper doi 10.1145/3770075 (403).
- No current CodeXGLUE defect-detection leaderboard snapshot was available (the hyper.ai page rendered empty). Accuracy values above 68% for 2024–2026 could not be verified.
- The protocols behind the outliers (federated learning 0.85 on Devign / 0.78 on ReVeal; Li et al. 0.71; CPVD 0.70) were not checked.

## Q2. How much do deduplication, leakage removal, temporal splits and realistic class ratios lower scores?

### Takeaway
The large drops come from **project/time disjointness, realistic negatives and prevalence, and cleaner labels or out-of-distribution testing**, not from exact-duplicate removal alone.

| Factor | Magnitude |
|---|---|
| Exact-duplicate removal | Small: Devign MCC −14% relative; BigVul about 0 (earlier notes) |
| Cross-project vs mixed-project split | −0.11 F1 on average, up to −0.32 |
| Unseen projects (DiverseVul) | About 0.48 → 0.12 F1 |
| Whole-codebase negatives + time split + p ≈ 2% (Real-Vul) | F1 −21 to −91 points; ROC-AUC −17 to −27 points |
| Independent manually verified test (BenchVul) | Accuracy 0.70 → 0.49 for a BigVul-trained model |
| Threshold transfer under a time shift | F1 can fall to 0 while ROC-AUC stays at 0.78 |

These effects come from different studies and are confounded, so they should not be added together.

### Cited Findings
- Already in earlier notes:
  - Croft et al.: removing duplicates lowers Devign MCC from 0.284 to 0.244, while BigVul is unchanged (0.830 → 0.829).
  - PrimeVul: BigVul-trained models collapse on PrimeVul (UniXcoder F1 65.46 → 1.94).
  - Label-accuracy audits.
  - Sources: [root_causes.md Q1], [Croft et al.](https://arxiv.org/pdf/2301.05456), [PrimeVul](https://arxiv.org/html/2403.18624v2)
- **Combined effect in PrimeVul.** Five code LMs trained and tested on BigVul score F1 62.9–68.3 (earlier notes). Trained and tested on PrimeVul, they score **18.05–21.43** — [PrimeVul](https://arxiv.org/html/2403.18624v2)
  - The PrimeVul split combines de-duplication, chronological ordering, a 1:32 ratio and better labels. The paper **does not** isolate random vs temporal splits on PrimeVul.
- **Real-Vul (Chakraborty, Arumugam, Alfadel, Nagappan, McIntosh; IEEE TSE 2024; ICSE 2025 journal-first)** — [Real-Vul](https://arxiv.org/html/2407.03093v1)
  - Construction:
    - The 10 BigVul projects with the most vulnerabilities.
    - Negatives are all functions from repository snapshots taken after the last training fix ("uncertain" functions), not just functions touched by fix commits.
    - Time-based split: the first 80% of vulnerable functions by fix date go to training (4,418), the last 20% to test (1,110).
    - MD5-based label-consistency de-duplication.
    - 270,919 samples with 5,528 vulnerable (≈2%, my calculation).
  - Internal inconsistency: the text also says 1,682,713 uncertain functions. The Ristea survey lists Real-Vul as 1,688k functions with 0.3% vulnerable.
  - Original dataset → Real-Vul test, as precision / recall / F1 / AUC (%):

| Model | Original dataset | Real-Vul test |
|---|---|---|
| LineVul | 96 / 84 / 90 / 85 | 1 / 90 / 2 / 58 |
| DeepWukong | 87 / 98 / 93 / 88 | 1 / 87 / 2 / 62 |
| ReVeal | 29 / 59 / 38 / 78 | 10 / 80 / 17 / 61 |
| IVDetect | 39 / 63 / 24 / 83 | 2 / 84 / 2 / 59 |

  - The IVDetect original row is internally inconsistent (P 39 and R 63 imply F1 ≈ 48). No threshold is stated anywhere in the paper.
  - Training directly on the imbalanced Real-Vul gives 99% accuracy but P/R/F1 = 0 and AUC = 50%.
  - Balanced training: LineVul reaches F1 20, AUC 51.4.
  - Dead-code augmentation: LineVul reaches precision 37, recall 65, F1 46, AUC 81.8 (+30.4 AUC).
- **Cross-project vs mixed-project (Steenhoek et al., ICSE 2023)** — [Steenhoek et al.](https://ar5iv.labs.arxiv.org/html/2212.08109)
  - Mixed-project splits beat cross-project splits for every model: average F1 difference 0.11, largest 0.32.
  - LineVul's cross-project results "varied widely across the 5 folds".
- **Unseen projects (DiverseVul, Chen et al., RAID 2023).** The best F1 on 95 unseen projects is 11.94 (CodeBERT trained on previous data plus DiverseVul); CodeT5-small gets 9.39 — [DiverseVul](https://arxiv.org/abs/2304.00409). These numbers come from a search-result reading of the table, not a full fetch.
  - SOTA on the standard DiverseVul split is F1 0.48, per Risse et al. (earlier notes) — [Risse et al.](https://arxiv.org/html/2408.12986v2)
- **In-distribution vs independent manually verified test (Li et al., "Out of Distribution, Out of Luck", ICSE 2026)** — [Li et al. ICSE'26](https://arxiv.org/abs/2507.21817)
  - Protocol: time-aware 70/15/15 splits; balanced; 3 seeds; accuracy.
  - Qwen2.5-Coder-1.5B, in-distribution → BenchVul real-world:
    - BigVul: 0.703(11) → 0.493(11), at random-guess level. On the C/C++-only BenchVul subset: 0.703 → 0.517.
    - TitanVul: 0.590(3) → **0.881(26)**.
    - CVEfixes: 0.518 → 0.837.
    - CleanVul: 0.569 → 0.790.
  - ReVeal and Real-Vul, balanced by down-sampling benign functions: Llama-3.2-3B gets in-distribution accuracy 0.800(22) on ReVeal, and all models exceed 0.960 on Real-Vul. All drop to "near the random-guessing baseline" on BenchVul.
  - The authors' explanation: these datasets pair vulnerable code with unrelated benign code rather than its fix, so models learn "vulnerability-like code".
- **Cross-project transfer at a fixed threshold (X-LocVul, 2026).** UniXcoder is trained on the PrimeVul-derived split and applied to disjoint BigVul projects at the PrimeVul-selected threshold — [X-LocVul](https://arxiv.org/abs/2611.21626)
  - Ranking holds up: ROC-AUC 0.8965 ± 0.0138, PR-AUC 0.4720 ± 0.0346.
  - Decisions do not: F1 0.0043 ± 0.0031.
- **Re-testing published detectors (Wang et al., "It Only Gets Worse", arXiv 2507.09529, Jul 2025).** Reported F1 vs re-tested F1 on a mixed real-world set (≈12% vulnerable, my calculation) — [Wang et al.](https://arxiv.org/html/2507.09529v1)
  - SySeVR 0.92 → 0.38; DeepWukong 0.90 → 0.47; LineVul 0.91 → 0.54.
  - PDBERT 0.59 → 0.56; PILOT 0.55 → 0.54.
  - "Reported" values partly come from the original papers' own datasets, so the comparison is not like-for-like.
- **Cross-dataset and post-cutoff tests (Lu & Lagaisse, "From Lab to Reality", arXiv 2512.10485, Dec 2025)** — [Lu & Lagaisse](https://arxiv.org/html/2512.10485v1)
  - LineVul: in-dataset F1 94.52 (Juliet) falls to 38.77 cross-dataset (ICVul).
  - ReVeal trained on BigVul and tested on Devign: F1 0.5% (precision 50%, recall 0.25%).
  - VentiVul, 20 Linux-kernel CVEs from May 2025:
    - GPT-5 reaches whole-file F1 of only 4.9.
    - ReVeal flagged all 25 vulnerable functions but distinguished 0 of 25 vulnerable/patched pairs. GPT-5 distinguished 6 pairs.
- **Random vs time split.** "Randomly splitting datasets ... allow[s] models to 'time travel', which inflates reported results. When a time-based split is used instead of a random split, model performance is shown to decrease." — [Ristea et al.](https://arxiv.org/pdf/2412.11194)
  - Java only, search snippet: JavaVulBench (arXiv 2607.02825) reports UniXcoder F1 0.446 on a random split vs 0.298 project-disjoint (−0.148), and GraphCodeBERT 0.343 → 0.256 — [JavaVulBench](https://arxiv.org/pdf/2607.02825)
- **Class ratio and imbalance handling**
  - PrimeVul: class weights raise UniXcoder F1 from 21.43 to 26.28, while VD-S barely moves (89.21 → 88.49) — [PrimeVul](https://arxiv.org/html/2403.18624v2)
  - Norton (MSc thesis, Otago, Jul 2026; the "VulnBench" framework: 7 models × 12 datasets) — [Norton 2026](https://ourarchive.otago.ac.nz/esploro/outputs/graduate/It-turns-out-that-ML-based-Vulnerability/9926892244801891)
    - Class-balanced focal loss plus F1-based checkpoint selection gives "up to +0.235 F1 on severely imbalanced datasets", with a negligible effect on balanced data.
  - Ristea et al.: re-balancing, by under-sampling or SMOTE, "was shown to have a positive effect on F1" in ablations — [Ristea et al.](https://arxiv.org/pdf/2412.11194)

### Inferences
- Devign has only 0.6% exact duplicates (earlier notes), so de-duplication alone should barely change Devign scores. On ReVeal, if v1's split was not de-duplicated or grouped by project/commit, part of the v1→v2 F1 drop (0.521 → 0.430) could be leakage. Q3 gives a second candidate, threshold choice, which is just as plausible. Neither can be confirmed without re-running v1 on v2's splits.
- In-distribution rankings can invert out of distribution: BigVul is best in-distribution and worst out of distribution, and TitanVul is the reverse. A method that "beats v1" on Devign or ReVeal in-distribution may not be better in reality. An out-of-distribution test (BenchVul C/C++ subset, PrimeVul paired, or a post-2025 CVE set) would make a "better than v1" claim much harder to dismiss.
- Ranking quality (ROC-AUC/PR-AUC) transfers across time and projects far better than a fixed threshold (X-LocVul; Real-Vul's AUC 58–62 vs F1 2). Threshold-free metrics should be v2's primary evidence under temporal splits, with F1 reported at a validation-chosen threshold as secondary.
- To be credible, "leakage-free" in v2's paper should specify:
  - exact vs near-duplicate removal;
  - grouping by project or commit;
  - time ordering;
  - whether vulnerable/patched twins are kept in the same split.

  PrimeVul's and X-LocVul's protocols are concrete templates.

### Gaps
- No C/C++ study isolates de-duplication, temporal ordering and prevalence one at a time on the same model and dataset. The magnitudes above come from different setups.
- No ReVeal-specific de-duplication or temporal-split effect size was found.
- The DiverseVul unseen-project numbers come from search-result summaries of the paper's table, not a full read.

## Q3. How do papers choose the F1 operating point, how much can the threshold change F1, and which reporting practices are recommended?

### Takeaway
How the threshold was chosen is usually not stated. Common practice is the default 0.5/argmax, a loss reweighting that silently shifts the operating point, or, less often, F1-maximisation on a validation set. I found no paper that admits tuning the threshold on test data, but many omit the detail. That includes PrimeVul's own VD-S threshold, Real-Vul, Steenhoek et al. and "It Only Gets Worse".

The effect is large:
- Tuning the threshold on validation instead of using 0.5 adds **+0.148 F1 on average**.
- Class weighting adds about +5 F1 on PrimeVul.
- A validation threshold transferred across time can give **F1 = 0 at ROC-AUC 0.78**.

The current recommendations are:
- PR-AUC and Recall@FPR across a range of FPR;
- VD-S (FNR at FPR ≤ 0.5%);
- MCC;
- paired accuracy (P-C/P-V/P-B/P-R);
- multiple seeds with bootstrap CIs;
- realistic imbalanced, time-split test sets.

### Cited Findings
- **PrimeVul**: VD-S = "FNR @ (FPR ≤ r)", with r = 0.5%. The paper does not say whether the threshold is fixed on validation or test — [PrimeVul](https://arxiv.org/html/2403.18624v2)
- **Validation-tuned thresholds**: LineVD (MSR 2022, older) "first find[s] the best threshold for the F1-score using the validation set" (search snippet) — [LineVD](https://arxiv.org/pdf/2203.05181)
- **VulnBench (Norton thesis, 2026)**: choosing the threshold on validation instead of 0.5 "improves F1 in 96.7% of experiments", average absolute gain **+0.148** for BCE-trained models. Pre-trained transformers beat GNNs on all 12 datasets by +0.070 F1 on average — [Norton 2026](https://ourarchive.otago.ac.nz/esploro/outputs/graduate/It-turns-out-that-ML-based-Vulnerability/9926892244801891)
  - The associated AAAI paper (search snippet only; the page was bot-blocked) is described as follows:
    - It notes that 0.5 thresholds "are frequently suboptimal" for imbalanced vulnerability data and that systematic threshold optimisation "remains rare".
    - It selects the F1-maximising threshold on validation.
    - It offers GHOST, a bootstrap method that picks the threshold with the highest median Cohen's kappa, as an alternative.
    - Source: [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/42369)
- **Threshold transfer failure (X-LocVul, 2026)**. The threshold was selected on validation, and the stress test uses a chronological, de-duplicated split at 3.43% prevalence. Five-seed mean — [X-LocVul](https://arxiv.org/abs/2611.21626):
  - ROC-AUC 0.7821, PR-AUC 0.1097;
  - precision, recall and F1 all 0.000; MCC −0.0018; mean FPR 0.000195.
  - The authors recommend versioning "the calibration data, threshold, target prevalence, expected false-positive budget" with the model.
  - Primary metrics: MCC, vulnerable-class F1, PR-AUC, recall, FPR. Secondary: ROC-AUC, Brier score, ECE. CIs: hierarchical bootstrap and paired percentile bootstrap with 100,000 resamples.
- **Operating-point shift vs real improvement**: in PrimeVul, class weights raise F1 from 21.43 to 26.28, while VD-S goes from 89.21 to 88.49. The F1 gain comes almost entirely from moving along the curve — [PrimeVul](https://arxiv.org/html/2403.18624v2)
- **SemVul** uses pos_weight = n_neg/n_pos (single seed). It argues that because "AUC follows the same ordering", its gains are "not an artifact of the decision threshold" — [SemVul](https://arxiv.org/abs/2609.06035)
- **Biased predictors and F1.**
  - Under GRACE, Llama-3.2-3B and Llama-3.1-8B reach **F1 0.67 with pairwise accuracy 0.01 and 0.00**, "almost always predicting vulnerable" — [Kaniewski et al.](https://arxiv.org/html/2609.37669)
  - Kaniewski et al. also require ≥95% of pairs to parse correctly, use 3 runs, and report no CIs or significance tests.
  - On balanced data, an always-vulnerable model gets recall 1.0, precision 0.5 and an "inflated F1-score of 0.667"; the TitanVul authors therefore report accuracy — [Li et al. ICSE'26](https://arxiv.org/abs/2507.21817)
- **Not stated / not analysed**:
  - Real-Vul gives no classification threshold — [Real-Vul](https://arxiv.org/html/2407.03093v1)
  - Steenhoek et al. give no threshold analysis — [Steenhoek et al.](https://ar5iv.labs.arxiv.org/html/2212.08109)
  - "It Only Gets Worse" gives no threshold discussion and no variance, despite five runs — [Wang et al.](https://arxiv.org/html/2507.09529v1)
- **Survey checklist (Ristea et al.)** — [Ristea et al.](https://arxiv.org/pdf/2412.11194)
  - "Evaluate on realistic imbalanced test sets with time-based splits."
  - "Report PR-AUC and Recall@FPR across a range of FPR; keep F1 only for continuity; accuracy alone is invalid under realistic imbalance, and ROC-AUC is misleading because of its FPR dependence."
  - "Report paired accuracy"; provide confusion matrices.
  - Publish seeds, dataset versions and exact model versions. LLM prompts count as model parameters.
  - F1 "provides information at a specific threshold", whereas PR-AUC is threshold-independent. Recall@FPR is proposed as more actionable than F1.

### Inferences
- **Trivial F1 floors (my calculation, F1 of predicting "vulnerable" for every function = 2p/(1+p))**:

| Setting | p | All-vulnerable F1 |
|---|---|---|
| Devign | 0.459 | 0.629 |
| ReVeal | 0.089–0.092 | 0.163–0.168 |
| BigVul | 0.057 | 0.108 |
| PrimeVul (v2) | 0.022 | 0.043 |
| PrimeVul (official) | 0.0268 | 0.052 |
| Any balanced paired set | 0.50 | 0.667 |

  Every reported F1 should be read against these floors.
- **How far the threshold can move F1 (my calculation; equal-variance binormal score model).** The calculation assumes the two classes' scores are normal with equal variance, so ROC-AUC fixes the separation. Real score distributions deviate, so treat these as orders of magnitude.

| Setting | ROC-AUC | Max F1 (oracle threshold) | F1 range, predicted-positive rate 0.5×–2× p | Max MCC | PR-AUC |
|---|---|---|---|---|---|
| Devign p = 0.459 | 0.70 | 0.660 | 0.46–0.66 | 0.29 | 0.66 |
| Devign p = 0.459 | 0.73 | 0.675 | 0.49–0.68 | 0.33 | 0.69 |
| ReVeal p = 0.092 | 0.82 | 0.406 | 0.34–0.41 | 0.34 | 0.38 |
| ReVeal p = 0.092 | 0.83 | 0.421 | 0.35–0.42 | 0.36 | 0.40 |
| BigVul p = 0.057 | 0.84 | 0.363 | 0.31–0.36 | 0.32 | 0.33 |
| PrimeVul p = 0.022 | 0.75 | 0.142 | 0.11–0.14 | 0.13 | 0.08 |
| PrimeVul p = 0.022 | 0.80 | 0.190 | 0.16–0.19 | 0.18 | 0.12 |

  - Within a reasonable band of thresholds, F1 moves by about 5–7 points on ReVeal and 3–4 points on PrimeVul.
  - Thresholds outside that band, e.g. a default 0.5 on a model trained with imbalanced data, can cost 0.1–0.2 F1, as the +0.148 VulnBench average suggests.
- **On Devign, F1 rewards predicting "vulnerable", not discrimination.** I solved the reported accuracy and F1 for recall and FPR at p = 0.459 (my calculation):

| Method | Accuracy | F1 | Recall | FPR | Share labelled vulnerable |
|---|---|---|---|---|---|
| GRACE | 59.78 | 65.11 | 0.82 | 0.59 | ≈69% |
| SemVul | 59.52 | 66.01 | 0.86 | 0.63 | ≈73% |
| Vul-LMGNNs | 66.77 | 63.82 | 0.64 | 0.31 | ≈46% |

  - SemVul's recovered recall matches its reported 85.58%, which validates the back-calculation.
  - Vul-LMGNNs, which has the more balanced operating point and higher accuracy, has the **lower** F1.
  - Devign F1 rankings therefore partly measure how strongly a model leans toward "vulnerable".
- **v1 vs v2 on ReVeal.**
  - v1 reports F1 0.521 with PR-AUC 0.423. v2 reports F1 0.430 with a **higher** PR-AUC of 0.463 (and ROC-AUC 0.817 vs 0.829).
  - So v2 ranks at least as well as v1, yet reports a lower F1. The F1 gap is more consistent with differences in threshold choice or split than with worse ranking.
  - v1's F1 also exceeds the binormal maximum at its AUC (about 0.42), so v1's score distribution is far from binormal; this does not prove test-set threshold tuning.
  - Whether v1's threshold was tuned on test data is not established (it is not in the task context). Settling it requires checking v1's code, or reporting v2's oracle max-F1, clearly labelled, next to its validation-threshold F1.
- **Minimum fair protocol for v2 (synthesis of the sources above):**
  - The threshold is chosen on validation only, and its value is reported.
  - F1 and MCC are reported at that threshold.
  - Threshold-free ROC-AUC and PR-AUC are reported.
  - Recall@FPR at 0.5%, 1% and 5% is reported (VD-S = 1 − Recall@0.5% FPR).
  - PrimeVul paired P-C / P-V / P-B / P-R are reported.
  - Results cover ≥5 seeds or repetitions, as mean ± SD with bootstrap CIs.
  - All baselines are re-run on identical splits.
  - All-vulnerable and lexical (bag-of-words logistic regression) baselines are included.

### Gaps
- I found no study that directly measures the inflation from tuning the threshold on the test set in vulnerability detection. The +0.148 figure compares validation tuning with default 0.5, not test tuning.
- No ReVeal-specific published curve of F1 against threshold was found. The F1 ranges above are model-based estimates, not empirical.
- Whether PrimeVul's VD-S threshold is set on validation or test is unstated in the paper. Implementations may differ.

## Q4. What did GRACE and other LLM in-context-learning / RAG pipelines report on Devign/ReVeal/BigVul, and are those numbers reproduced or contested?

### Takeaway
GRACE (Lu et al., JSS 212, 2024) claims "at least 28.65%" F1 over six baselines. Its self-reported F1 is **Devign 0.65, ReVeal 0.43, BigVul 0.36**: the survey compendium gives these, and SemVul quotes 65.11 and 43.13. A third-party table gives different values (63.3 / 49.2 / 46.2).

No independent reproduction on GRACE's original datasets exists:
- It is excluded from the 2026 RAG reproduction study because it relies on proprietary models.
- Re-implementations rank it below LoRA fine-tuning on DiverseVul.
- On PrimeVul pairs it is near zero pairwise accuracy (earlier notes).
- A 2026 pre-registered replication is planned, but no results were found.

Other prompted-LLM in-context-learning results on these datasets are weak: GPT ICL F1 0.56 on Devign, and ChatGPT ICL F1 0.078 on MegaVul.

### Cited Findings
- **GRACE's claims** — [ScienceDirect abstract](https://www.sciencedirect.com/science/article/abs/pii/S0164121224000748); [NTU group page](https://ntu-juking.github.io/publication/2024-JSS-01)
  - GRACE describes the code property graph in natural language and retrieves demonstrations by semantic, lexical and syntactic similarity.
  - Evaluated on Devign (FFmpeg+Qemu), ReVeal and Big-Vul.
  - Claims "at least 28.65%" F1 over 6 baselines.
- **Self-reported F1 (survey compendium)**: Devign 0.65, ReVeal 0.43, Big-Vul 0.36 (article [42] = GRACE) — [Ristea et al. Table 8](https://arxiv.org/pdf/2412.11194)
- **SemVul Table 18**, marked "results as reported in the original papers ... splits may differ": GRACE Devign accuracy 59.78 / F1 65.11; ReVeal accuracy 89.73 / F1 43.13 — [SemVul](https://arxiv.org/abs/2609.06035)
- **Conflicting third-party table**, search snippet only; the ACM page returned 403 — [ACM doi 10.1145/3770075](https://dl.acm.org/doi/10.1145/3770075)
  - "A Scalable Vulnerability Detection System with Multi-View Graph Representations" lists GRACE (recall / precision / F1):
    - Devign 73.0 / 55.8 / 63.3;
    - Big-Vul 58.3 / 38.3 / 46.2;
    - ReVeal 60.4 / 41.5 / 49.2.
  - It is unknown whether these were re-run.
- **CGP-Tuning re-implementation (arXiv 2501.04510)** — [CGP-Tuning](https://arxiv.org/html/2501.04510v2)
  - Protocol: DiverseVul, 70/15/15, with non-vulnerable samples under-sampled in every split (so a balanced test), macro F1. **GRACE's retrieval was removed** "to ensure a fair comparison".
  - Results (GRACE / zero-shot / LoRA / LoRA+CGP-Tuning F1):

| Backbone | GRACE | Zero-shot | LoRA | LoRA + CGP-Tuning |
|---|---|---|---|---|
| CodeLlama-7B | 0.5596 | 0.3535 | 0.5844 | 0.6678 |
| CodeGemma-7B | 0.3995 | 0.4410 | 0.5390 | 0.5621 |
| Qwen2.5-Coder-7B | 0.5103 | 0.4746 | 0.6756 | 0.6877 |

  - GRACE had the highest inference time.
- **Kaniewski et al. (arXiv 2609.37669, Sep 2026)** — [Kaniewski et al.](https://arxiv.org/html/2609.37669)
  - GRACE is **not** reproduced on its original data, because "evaluations rely exclusively on proprietary models".
  - On PrimeVul Paired with open models: best 0.17 ± 0.00 (QwQ-32B), top-5 average 0.13, model-intersection average 0.03.
  - Other systems they reproduced:
    - Vul-RAG: pairwise 0.26 on PairVul, matching its own paper.
    - Llama-VD: PrimeVul accuracy 0.67, matching its paper. The earlier notes describe its recall as "just above 1%", i.e. predicting almost everything benign. In this session's read, the "1.0–1.1%" figure looked like a reported-vs-reproduced *deviation* in recall, not the recall level. Re-check before citing.
    - LLM4Vuln: not reproducible after GPT-4.1 was replaced.
- **Pre-registered GRACE replication (OSF, 2026)**, search snippet only; the page did not render — [OSF hpwyc](https://osf.io/hpwyc/overview)
  - It plans a "diagnostic replication and ablation" of GRACE.
  - One hypothesis is that GRACE may not outperform zero-shot prompting on Devign.
  - No results were found.
- **Other in-context-learning results on these datasets**
  - Liu et al. 2023 (GPT + ICL): Devign F1 0.56 — [Ristea et al. Table 8](https://arxiv.org/pdf/2412.11194)
  - Ni et al. 2024, ChatGPT with 9 prompt designs on MegaVul (p = 3.6%, sampled test) — [Ni et al.](https://arxiv.org/abs/2408.07526)
    - Best: in-context learning with same-repository random demonstrations, F1 0.078.
    - Zero-shot: F1 0 (accuracy 0.977).
    - Fine-tuned LineVul: F1 0.195.

### Inferences
- The protocol behind GRACE's numbers is unverified: test-set sampling, the exact GPT model or version, and how labels were parsed. My back-calculation for Devign (Q3) implies GRACE labels about 69% of functions vulnerable, putting its F1 only about +0.02 above the all-vulnerable floor (0.629). This is the same "almost always vulnerable" failure Kaniewski et al. found on PrimeVul pairs. GRACE's Devign F1 is therefore weak evidence of discrimination.
- v1's reported numbers exceed GRACE's self-reported ones on all three datasets: Devign 0.672 vs 0.651, ReVeal 0.521 vs 0.431, BigVul 0.401 vs 0.36. Under the conflicting third-party values (0.633 / 0.492 / 0.462), v1 would trail GRACE on BigVul. Either way, "beats GRACE" is not a strong, publishable claim, because GRACE's protocol is unclear and its F1 reflects a "vulnerable" bias.
- On the same protocol and backbone, LoRA fine-tuning beats GRACE-style prompting by 0.02–0.17 F1 (CGP-Tuning table). This agrees with the earlier-notes conclusion (context_and_data Q1) that reasoning or fine-tuning, not prompt-side context, is the main lever.

### Gaps
- GRACE's full-text tables could not be accessed (paywall), so I could not resolve:
  - the test-set sampling;
  - the model used (e.g., gpt-3.5-turbo);
  - whether retrieval came from the training split only;
  - the 63.3/49.2/46.2 vs 65.1/43.1/36 conflict.
- I found no independent re-run of GRACE on Devign, ReVeal or BigVul. The OSF replication has no posted results.
- No 2025–2026 paper reports a prompted-LLM ROC-AUC on Devign or ReVeal.

## Q5. Between strong baselines on the same protocol, how large are typical differences and seed-to-seed variance, and what improvement over a de-duplicated fine-tuned UniXcoder baseline would convince reviewers?

### Takeaway
On the same protocol, strong baselines usually differ by **1–4 F1 points**: about 3.4 among five fine-tuned code LMs on PrimeVul, and 7 among nine very different architectures on Devign. **Seed-to-seed SD is of the same size**: an average SD of 2.9 F1 on Devign, about 4.8 F1 for UniXcoder on a strict PrimeVul-derived split, and 34.9% of test predictions flip between seeds.

Threshold-free metrics are far more stable: UniXcoder PR-AUC SD is 0.003 on that PrimeVul-derived split.

A convincing gain therefore needs:
- several seeds with CIs;
- the margin shown on threshold-free and paired metrics, not just F1;
- a properly tuned UniXcoder baseline;
- consistency across datasets, including a realistic or out-of-distribution one.

### Cited Findings
- **Steenhoek et al. (ICSE 2023), Devign, 3 seeds** — [Steenhoek et al.](https://ar5iv.labs.arxiv.org/html/2212.08109)
  - Test-F1 SD per model: ReGVD 7.33, LineVul 3.46, VulBERTa-MLP 3.13, CodeBERT 2.78, ReVeal 2.73, VulBERTa-CNN 2.60, Devign 2.24, PLBART 1.03, Code2Vec 0.78. Average 2.9.
  - "For most models, we expect 95% of performance measurements to be within a range of 5.8% above or below the mean."
  - 34.9% of test data changed prediction across seeds (50% for ReVeal).
  - Only 7% of test examples were classified the same way by all 9 models.
  - Reproduced Devign F1 spans 52–59 across the 9 models.
- **X-LocVul (2026), 5 seeds, strict PrimeVul-derived split** — [X-LocVul](https://arxiv.org/abs/2611.21626)
  - UniXcoder SDs: F1 4.77 on a mean of 7.33; MCC 0.061 on 0.115; PR-AUC **0.003** on 0.134.
  - True-CWE vs shuffled-CWE conditioning: PR-AUC difference −0.0002, 95% CI [−0.0082, 0.0075]. Both CWE variants gained over single-task UniXcoder by the same amount, so the gain is not attributable to the CWE content.
  - Hard-example mining raised F1 to 13.37 ± 3.23, but FPR rose about twelve-fold and "seed variance is much larger".
- **Li et al. (ICSE 2026), 3 seeds** — [Li et al. ICSE'26](https://arxiv.org/abs/2507.21817)
  - In-distribution SDs are usually 0.002–0.02 accuracy, e.g. 0.703(11).
  - Out-of-distribution SDs reach 0.089–0.124, e.g. GraphCodeBERT TitanVul→Real 0.741(89), CodeBERT CleanVul→Synth 0.650(124).
  - Five architectures trained on the same dataset differ by 0.01–0.09 in-distribution accuracy (my reading of Table 2): BigVul 0.615–0.703, TitanVul 0.500–0.590, CVEfixes 0.509–0.518.
- **PrimeVul**: five fine-tuned code LMs span F1 18.05–21.43 and VD-S 88.78–91.51 on the same protocol — [PrimeVul](https://arxiv.org/html/2403.18624v2)
- **SemVul (2026)** — [SemVul](https://arxiv.org/abs/2609.06035)
  - Runs with "random seeds ... fixed at 42", i.e. a single run.
  - Claims SOTA margins of +0.45 F1 (Draper) and +3.33 F1 (ReVeal vs VulBERTa) against numbers copied from papers with possibly different splits.
- **Kaniewski et al.** use 3 runs for the best configuration per system, report "low standard deviations", and give no CIs or significance tests — [Kaniewski et al.](https://arxiv.org/html/2609.37669)
- **Norton (VulnBench thesis)**: transformers beat GNNs by +0.070 F1 on average across 12 datasets under a single harness — [Norton 2026](https://ourarchive.otago.ac.nz/esploro/outputs/graduate/It-turns-out-that-ML-based-Vulnerability/9926892244801891)
- **Ristea et al.** recommend publishing seeds, checkpoints and full replication packages. They note that self-reported progress cannot be confirmed partly because of "poor replicability" — [Ristea et al.](https://arxiv.org/pdf/2412.11194)

### Inferences
- The ±5.8 band is probably absolute F1 points, i.e. about 2 × the 2.9 average SD. On that reading, a Devign F1 gain under about 3 points (1 SD) is noise, and about 6 points (2 SD) is needed before an unpaired comparison looks clearly separated.
- Because F1 is near its trivial floor on Devign (Q3), Devign F1 is a poor place to claim improvement. ROC-AUC or MCC with a paired test is better:
  - a paired bootstrap on test items, or DeLong for AUC;
  - a Wilcoxon signed-rank test across ≥5 seeds or repetitions.

  These tests are standard practice, but none of the sources above prescribe them for this field except X-LocVul's bootstrap.
- No published SD for Devign or ReVeal ROC-AUC was found. On the X-LocVul evidence (PR-AUC SD 0.003 vs F1 SD 4.8), ranking metrics are 1–2 orders of magnitude more stable relative to their means. v2's +0.03 Devign ROC-AUC over v1 (0.731 vs 0.699) could therefore be meaningful if it holds across v2's 5 repetitions on a common split. It is not yet a fair comparison, because the splits differ.
- **What would convince reviewers against a de-duplicated fine-tuned UniXcoder baseline (inference):**
  1. Use a baseline at least as strong as published. On PrimeVul, UniXcoder should reach about 21 F1 at default settings, or about 26 with class weights.
  2. Report ≥5 seeds as mean ± SD with bootstrap CIs, plus a paired test.
  3. Show a gain larger than the baseline's seed SD on PR-AUC or Recall@FPR (VD-S), not only on F1.
  4. Show the gain on at least one realistic temporal dataset (PrimeVul) and one paired or out-of-distribution test (PrimeVul paired P-C, BenchVul C/C++).
  5. Include negative controls in the ablations, e.g. shuffled features or bag-of-words, to show the gain is not lexical (X-LocVul and Risse et al. show lexical models are competitive).

  v2's current PrimeVul margin (prefilter 0.214 vs UniXcoder 0.160, +5.4 F1) is about 1 SD on the X-LocVul scale. It is against a baseline weaker than the published UniXcoder, and it needs CIs before it is publishable.

### Gaps
- No published seed SD for ROC-AUC or PR-AUC on Devign or ReVeal was found.
- No 2023–2026 vulnerability-detection paper was found that prescribes a specific significance test, apart from X-LocVul's bootstrap CIs. The survey asks only for seeds and replication packages.
- The size of improvement reviewers actually demand at ICSE, FSE or similar venues is not documented in any source. The criteria above are inferred.

## Q6. Are there newer C/C++ function-level benchmarks (2024–2026) with better labels where progress is more trustworthy, and what are their headline numbers?

### Takeaway
Yes. The trustworthy direction is: verified labels, vulnerable/patched pairs, temporal or post-cutoff tests, and out-of-distribution evaluation. On these benchmarks headline numbers are low, which is a sign the evaluation is harder to game:

| Benchmark | Headline numbers |
|---|---|
| PrimeVul | F1 about 20–26 unpaired; P-C below the 22.7% random baseline for most systems |
| SecVulEval | Best statement-level F1 with correct reasoning: 23.83% |
| TitanVul → BenchVul | 0.88 out-of-distribution accuracy (BenchVul built by the same group) |
| CleanVul | About 58% accuracy transfer to PrimeVul |
| MegaVul | Best F1 0.195 under a random split |
| Real-Vul | Best F1 17 before augmentation |

### Cited Findings
- **PrimeVul (ICSE 2025).** Label accuracy is 86–92%, the split is chronological and there is a paired subset. Headline numbers are in Q1; pairwise results are in the earlier notes — [PrimeVul](https://arxiv.org/html/2403.18624v2)
- **TitanVul + BenchVul (Li et al., ICSE 2026, github.com/yikun-li/TitanVul-BenchVul)** — [Li et al. ICSE'26](https://arxiv.org/abs/2507.21817)
  - BenchVul: manually curated and balanced; MITRE Top-25 CWEs; 50 vulnerable functions and their fixes per CWE (over 1,000 verified functions); 92% correctness after manual review. Where real-world data was scarce, synthetic samples were added ("Synth" portion).
  - TitanVul: 38,548 functions aggregated from 7 public sources, with intra- and inter-dataset de-duplication plus multi-agent LLM verification.
  - Headline results:
    - Qwen2.5-Coder-1.5B trained on TitanVul: 0.881(26) on BenchVul-Real and 0.785(7) on BenchVul-Synth, against 0.493 when trained on BigVul.
    - UniXcoder trained on TitanVul: 0.849(21) Real.
    - Adding their synthesized data raises real-world accuracy to 0.932 (+5.8%).
- **CleanVul (Li et al., arXiv 2411.17274)**: 90.6% correctness and about 58% accuracy transfer to PrimeVul (earlier notes). The Ristea survey lists it as 16k functions with 50% vulnerable — [Ristea et al.](https://arxiv.org/pdf/2412.11194)
- **MegaVul (MSR 2024)** — [Ni et al.](https://arxiv.org/abs/2408.07526); [Ristea et al.](https://arxiv.org/pdf/2412.11194)
  - The version used by Ni et al.: 736 projects, 5,714 CVEs, 14,216 vulnerable / 377,185 benign C/C++ functions. Best fine-tuned F1 is 0.195 (LineVul) under a random split.
  - The survey lists 340k functions with 5.4% vulnerable (C/C++ and Java).
- **Real-Vul (TSE 2024)**: time-based split with whole-codebase negatives. Best F1 is 17 (ReVeal) before augmentation and 46 (LineVul) after dead-code augmentation — [Real-Vul](https://arxiv.org/html/2407.03093v1)
- **SecVulEval (arXiv 2505.19828, May 2025)** — [SecVulEval](https://arxiv.org/abs/2505.19828v1)
  - 25,440 functions, 5,867 CVEs, C/C++, 1999–2024, with statement-level labels.
  - Best model: Claude-3.7-Sonnet at 23.83% F1 for detecting vulnerable statements with correct reasoning. GPT-4.1 is close behind.
- **VulEval (2024)**: 232k functions, 3.0% vulnerable, time split, repository-level dependencies. **ReposVul (2024)**: 262k functions, repository-level — [Ristea et al.](https://arxiv.org/pdf/2412.11194)
  - Headline numbers for either were not captured here. Earlier notes have LLMxCPG on ReposVul: F1 0.610.
- **VentiVul (Dec 2025)**: 20 Linux-kernel CVEs from May 2025, after model training cutoffs; 25 pairs plus 835 unrelated functions. GPT-5 distinguished 6 of 25 pairs; DL models distinguished 0–3 — [Lu & Lagaisse](https://arxiv.org/html/2512.10485v1)
- **Conflicting out-of-distribution evidence**, search snippet only: "Data and Context Matter" (arXiv 2508.16625) reports UniXcoder F1 0.688 trained on CleanVul vs 0.687 trained on BigVul, on BenchVul C/C++ — [arXiv 2508.16625](https://arxiv.org/pdf/2508.16625). This conflicts with Li et al.'s near-random BigVul→BenchVul result; the two used different metrics and protocols.
- CORRECT (2,000 pairs, 98% label accuracy) and PairVul/Vul-RAG are in the earlier notes (context_and_data Q1/Q4).

### Inferences
- For a publishable v2, combine:
  - **PrimeVul**, temporal unpaired plus paired, as the community standard;
  - an **independent, verified out-of-distribution test**, e.g. the BenchVul C/C++ subset, or a post-cutoff CVE set such as VentiVul.

  Devign and ReVeal results can stay only for continuity with v1. Training on a cleaner set (TitanVul or CleanVul) may matter more than architecture, given the inverted in-distribution vs out-of-distribution rankings.
- **Caution on self-favouring benchmarks.** TitanVul, CleanVul and BenchVul come from overlapping author groups (Li, Lo et al., SMU). The finding that TitanVul and CleanVul generalise best was measured on their own BenchVul, and the 2508.16625 snippet conflicts with it. Treat their headline 0.88 as promising but unreplicated.
- **Low numbers are expected on these benchmarks:**
  - PrimeVul P-C is about 0.1–0.2, against a random baseline of 0.227;
  - SecVulEval statement-level F1 is ≤ 0.24.

  A modest absolute gain there, e.g. +3–5 P-C points with CIs, is likely to be more persuasive than the same gain on Devign F1 (inference).

### Gaps
- Headline numbers for ReposVul, VulEval, JitVul and SV-TrustEval-C (arXiv 2505.20630) were not captured.
- No independent replication of TitanVul/BenchVul results was found.
- The exact BenchVul C/C++ subset size and its CWE coverage were not extracted.
- MegaVul's own paper was not read directly. Its numbers come via Ni et al. Ni et al.'s Table 3 accuracy values are not fully consistent with the precision and recall it reports at 3.6% prevalence (my check: LineVul's precision 0.117 and recall 0.593 imply accuracy ≈ 0.82, not the reported 0.962). Treat its accuracy column with caution.
