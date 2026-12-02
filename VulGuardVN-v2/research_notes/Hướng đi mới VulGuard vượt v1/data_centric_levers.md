# Data-centric levers for function-level C/C++ vulnerability detection (2022–2026)

Scope note:
- This note covers training-data interventions for Devign, ReVeal, BigVul and PrimeVul:
  - more or cleaner data, and cross-dataset transfer;
  - label-noise handling;
  - augmentation;
  - class-imbalance handling;
  - offline LLM roles: cleaning, generating or explaining training data.
- It complements `research_notes/Cải thiện tầng LLM VulGuard/context_and_data.md`. That note's Q2 already establishes the following, which are referenced here but not repeated:
  - PrimeVul's manual label-accuracy table: CodeXGLUE/Devign 24%, BigVul 25%, DiverseVul 60%, PrimeVul 86–92%;
  - Croft et al. ICSE 2023 (20–71% inaccurate labels);
  - CleanVul/VulSifter;
  - Croft et al. MSR 2022 (+8.9% AUC);
  - Gong & Massacci 2025.
- Sources:
  - Every number comes from a source fetched or searched in this session.
  - "(search snippet)" marks a source read only through a search-result summary, not opened in full.
  - Cost estimates for gpt-oss-20b are my calculations from listed prices, not published measurements.
- **Update 2026-12-02:** the project dropped the paid API. Every LLM role in this note now runs on **Qwen3.5-4B Q4_K_M on a local llama.cpp server** (Quadro P2000 4 GB). Costs are P2000 GPU hours, measured where stated (Q6); the gpt-oss-20b price figures are kept only as the superseded plan.

## Q1. Does training, pre-training or intermediate training on larger corpora raise Devign/ReVeal scores? What do transfer and data-scaling studies show, and what leakage risks arise when corpora are merged?

### Takeaway
More data gives small in-distribution gains:
- Adding DiverseVul to the merged "Previous" corpus (30.5k → 41.4k vulnerable functions) raised F1 by about 2.4 points on average for 7 of 11 models. The other 4 were flat or worse.
- More data lifts unseen-project F1 only from a very low base, roughly 6 to 12.
- Model size barely matters: 60M ≈ 220M ≈ 7B parameters.
- Training on BigVul and testing on Devign or PrimeVul collapses to F1 ≈ 0–2.

Direct "intermediate-train on a big corpus, then fine-tune on Devign/ReVeal" evidence is thin. The closest result (VulStyle, DSN 2026) has two weaknesses:
- It gains +4.1 F1 on Devign and +2.5 on ReVeal over UniXcoder, but confounds pre-training with extra stylometry features.
- It does not control test leakage.

Merging corpora leaks into Devign. CodeXGLUE/Devign shares 688 exact functions with DiverseVul and 373 with BigVul, and 41–51% of the shared functions have opposite labels.

### Cited Findings
**DiverseVul (Chen et al., RAID 2023): data volume vs model size** — [ar5iv](https://ar5iv.labs.arxiv.org/html/2304.00409); [RAID PDF](https://surrealyz.github.io/files/pubs/raid23-diversevul.pdf)

Dataset sizes:

| Set | Vulnerable functions | "Functions" column of Table 3 | Notes |
|---|---|---|---|
| DiverseVul | 18,945 | 330,492 | 797 projects, 150 CWEs (155 in Table 3), 7,514 commits. The abstract gives 330,492 as the *non-vulnerable* count, so this column may exclude vulnerable functions. |
| "Previous" (Devign + ReVeal + BigVul + CrossVul + CVEfixes, deduplicated) | 30,532 | 343,400 | |
| Previous + DiverseVul | 41,377 | 523,956 | |

F1 on the merged test set (Table 4):

| Model | Trained on CVEFixes | Trained on Previous | Trained on Previous + DiverseVul |
|---|---|---|---|
| ReVeal (GNN) | 12.81 | 25.49 | 29.76 |
| CodeBERT | 11.67 | 36.39 | 37.85 |
| GraphCodeBERT | 10.89 | 34.43 | 36.79 |
| RoBERTa | 8.50 | 35.37 | 34.98 |
| PolyCoder | 10.81 | 33.49 | 31.96 |
| CodeT5 Small (60M) | 16.29 | 45.68 | 45.10 |
| CodeT5 Base (220M) | 14.79 | 46.20 | 45.69 |
| NatGen (220M) | 11.83 | 46.94 | 47.15 |

- Adding DiverseVul helps 7 of 11 models. Across those 7, the mean gain is +2.4 F1 by my average of Table 4. The authors say gains from more data "may have stagnated".
- Model size: CodeT5 Small "performs very similar to" the 220M models.
- Unseen projects:
  - F1 falls from 49% on seen projects to 9.4% on unseen ones.
  - Adding DiverseVul raises unseen-project F1 for most models, but from a low base: CodeBERT 6.17 → 11.94, GraphCodeBERT 2.21 → 9.25, PolyCoder 4.07 → 11.39, NatGen 9.72 → 9.30.
- Leakage control: functions were de-duplicated by MD5 "and we do not normalize the code before deduplication". The authors note this "could be improved", e.g. by normalizing whitespace.
- DiverseVul includes the Devign projects (FFmpeg 134 commits, QEMU 205 commits) and Linux. About 4% of its labels came from whitespace-only changes.

**PrimeVul (Ding et al., ICSE 2025): cleaner in-distribution training vs BigVul transfer** — [arXiv](https://arxiv.org/html/2403.18624v2)

| Model | Train BigVul → test PrimeVul (F1) | Train PrimeVul → test PrimeVul (F1) |
|---|---|---|
| UniXcoder | 1.94 | 21.43 |
| CodeGen2.5-7B | 1.91 | 19.61 |
| StarCoder2 | 3.09 | 18.05 |

- CodeT5 (60M) reaches F1 19.7 on PrimeVul, about the same as the 7B models.

**From Lab to Reality (arXiv 2512.10485v2): cross-dataset F1 matrix** — [arXiv](https://arxiv.org/html/2512.10485v2)

Vulnerable ratios: Devign 46%, BigVul 6%, ICVul 41%, Juliet 37%.

| Test set | Detector | Trained on Devign | Trained on ICVul | Trained on Juliet | Trained on BigVul |
|---|---|---|---|---|---|
| Devign | ReVeal | 63.82 | 53.61 | 57.01 | 0.50 |
| Devign | LineVul | 60.12 | 58.31 | 53.95 | 1.90 |

- BigVul-trained models collapse on every other test set. LineVul scores 91 F1 within BigVul.
- The authors: "Datasets like BigVul contain severe mislabeling, leading to inflated recall but poor generalization." Also: "Models trained on Devign and ICVul show relatively better transferability".
- De-duplication was done only within each dataset, not across datasets.

**VulStyle (DSN 2026, arXiv 2604.26313): MLM pre-training on vulnerability corpora, then fine-tuning** — [arXiv](https://arxiv.org/html/2604.26313v1)
- Pre-training corpus: 4.9M functions, including unlabeled DiverseVul (330,492) and Big-Vul (217,007).
- F1:

| Dataset | VulStyle | UniXcoder | CodeBERT |
|---|---|---|---|
| Devign | 62.25 | 58.19 | 56.86 |
| ReVeal | 45.27 | 42.79 | 42.33 |
| DiverseVul | 31.20 | 31.82 | 28.58 |

- There is no ablation without pre-training, and the stylometry/AST features are part of the model.
- The paper does not say whether Devign/ReVeal test functions were removed from the pre-training corpus.
- Pre-training cost: 2 days on 1×A100-80GB (536,317 steps, batch 64).

**TitanVul / BenchVul (Li et al., ICSE 2026)** — [arXiv](https://arxiv.org/abs/2507.21817v4)
- TitanVul: 38,548 functions from seven public sources, de-duplicated and validated by a multi-agent LLM pipeline.
- Trained on BigVul: highest in-distribution accuracy (0.703), but 0.493 on the real-world part of BenchVul.
- Trained on TitanVul: in-distribution 0.590, but 0.881 on BenchVul real-world, rising to 0.932 with RVG-synthesized data.
- BenchVul is a balanced Top-25-CWE test set, not Devign/ReVeal.

**VulGate (Safdar et al., arXiv 2508.16625 v2; journal version in IJIS 2026): a merged corpus that claims cross-dataset generalization** — [arXiv PDF](https://arxiv.org/pdf/2508.16625); [Springer](https://link.springer.com/article/10.1007/s10207-026-01282-6)
- The corpus unifies Devign, BigVul, ReVeal, VDISC, D2A, CVEfixes, CrossVul, DiverseVul, PrimeVul and MegaVul into 236,663 functions with a balanced split (117,432 vulnerable).
- It reports UniXcoder F1 89.14% on a "PrimeVul" test set of 7,422 vulnerable and 7,164 non-vulnerable functions that have "no overlap" with its splits. The paper does not say how overlap was matched. By comparison, UniXcoder scores 21.43 F1 on PrimeVul's official imbalanced chronological test.

**Cross-benchmark overlap and label conflicts (Iavich et al., *Symmetry* 2026, 18(11):1768)** — [MDPI](https://www.mdpi.com/2073-8994/18/11/1768)
- Matching rule: MD5 after whitespace normalization, plus a relaxed token-level match that strips comments and renames identifiers.

| Pair | Shared functions (exact) | Label conflict (exact) | Shared (relaxed) | Label conflict (relaxed) |
|---|---|---|---|---|
| BigVul ∩ DiverseVul | 75,019 | 0.68% | 66,065 | 0.73% |
| CodeXGLUE (Devign) ∩ DiverseVul | 688 | 41.28% (284 functions) | 773 | 37.65% |
| CodeXGLUE (Devign) ∩ BigVul | 373 | 51.21% (191 functions) | 440 | 43.86% |

- 1,083 training functions of one benchmark appear in another's test set (BigVul train → DiverseVul test 572; reverse 459).
- The counts are lower bounds. ReVeal and PrimeVul were not audited.
- The paper cites Croft et al.: removing cross-set duplicates cut measured performance by up to 82%. This is a secondary citation.

**Other leakage and noise mechanics**
- VulScribeR removed PrimeVul samples overlapping Devign by SHA-256 hash. — [arXiv](https://arxiv.org/html/2408.04125v4)
- Truncation hides pair differences: 1,473 of 5,480 PrimeVul pairs (27%) look identical after truncation to 512 tokens despite opposite labels. Slicing to 512 tokens improved code SLMs by 4% on average. — [RevisitVD, arXiv 2507.16887](https://arxiv.org/html/2507.16887)

### Inferences
- **Trivial F1 floors.** My calculation: an all-positive classifier scores F1 = 2p/(1+p).
  - Devign (p ≈ 0.46): F1 ≈ 0.63. v2's Devign F1 of 0.670 is only about 0.04 above this floor, so AUC is the meaningful Devign target.
  - ReVeal (p ≈ 0.10): floor ≈ 0.18. PrimeVul (p = 0.022): floor ≈ 0.043.
- **Expected gain from intermediate training.** Supervised intermediate training of the fine-tuned UniXcoder view on PrimeVul-train or DiverseVul, then Devign/ReVeal fine-tuning, would likely give +0 to +0.03 AUC.
  - The upper bound comes from the confounded VulStyle result and DiverseVul's +2.4 F1 on a mixed test.
  - A null result is likely: 4 of 11 DiverseVul models did not improve, and the CodeT5 models gained nothing.
- **Which corpus to transfer from.** BigVul is the worst source (transfer F1 ≈ 0–2). DiverseVul and PrimeVul are better. TitanVul and ICVul show that cleaner, smaller corpora transfer better than bigger, noisier ones.
- **Leakage control needed before any merge.** Hashing alone is insufficient: it misses pre-/post-patch siblings and same-commit functions.
  1. Drop every training function whose normalized hash matches a Devign/ReVeal validation or test function. Normalize by stripping whitespace and comments, and run a second pass with identifiers abstracted.
  2. Drop every function from the same commit or CVE as a test function.
  3. For Devign, exclude FFmpeg/QEMU commits from DiverseVul/BigVul. For ReVeal, exclude Chromium/Debian-derived functions from BigVul.
  4. Report removal counts.

  Without step 1 the merge both leaks and injects contradictory labels, since 41–51% of overlapping Devign functions are labeled the other way.
- **VulGate as a warning.** Its 89% F1 "on PrimeVul" is most plausibly inflated by two things. First, its training corpus contains PrimeVul itself plus the earlier datasets PrimeVul was built from (PrimeVul "combines four VD datasets" per [RevisitVD](https://arxiv.org/html/2507.16887)), and the overlap-removal method is unspecified. Same-commit siblings and near-duplicates therefore likely remain. Second, its test set is balanced. Its numbers should not be compared with PrimeVul's official F1 of about 0.21.

### Gaps
- I found no controlled study that isolates "supervised intermediate training on DiverseVul/MegaVul/PrimeVul/CleanVul, then fine-tuning on Devign/ReVeal" under the same recipe with cross-corpus de-duplication.
- ReVeal–BigVul overlap was not quantified by any source found, although both draw on Chromium.
- I found no measured transfer from MegaVul, ReposVul or CVEfixes to Devign/ReVeal.
- I found no data-scaling curve (score vs. number of training functions) for Devign/ReVeal beyond DiverseVul's three data points.

## Q2. Label noise: how noisy are Devign/ReVeal/BigVul, and does noise-robust training or LLM-based cleaning of the training labels improve scores on the still-noisy test sets?

### Takeaway
Noise estimates depend heavily on the audit criterion:
- Devign: 24–80% of vulnerable labels are correct, depending on the audit.
- BigVul: about 25–40%.
- DiverseVul: about 55–65%.
- PrimeVul: about 92% confirmed.
- I found no audit of ReVeal.

For noise-robust training, the evidence on these benchmarks is thin:
- Pre-trained models are already robust, and noisy-label learning methods add only marginal gains.
- The best positive result is VulDeNoise: +5–10% F1 on BigVul from a non-LLM cross-view outlier filter. I could read it only through a search summary.
- The closest test of "clean the training labels, keep the test labels" is negative. VulValidate scored the models on the BigVul test functions whose labels it did not change. There, training on corrected labels lowered F1 for 4 of 5 detectors.

LLM cleaning that fits the budget only exists in commit-context form (CleanVul, mono). Executable-evidence auditing costs about $1.67 per function.

### Cited Findings
**Noise-rate estimates not in the earlier note**

| Dataset | Estimate | Source |
|---|---|---|
| Devign | 47% of vulnerable-labeled functions actually vulnerable | Risse et al. ISSTA 2025 (search snippet) |
| BigVul | 39% actually vulnerable | Risse et al. ISSTA 2025 (search snippet) |
| DiverseVul | 65% actually vulnerable | Risse et al. ISSTA 2025 (search snippet) |
| Devign | 20% of 70 vulnerable-labeled samples mislabeled | Croft et al. ICSE 2023, as cited by the ICSE 2024 noisy-label study |
| DiverseVul | 60% accurate; 36% for the union of CVEFixes, BigVul and CrossVul | DiverseVul |

- Risse et al. also explain the cause: BigVul assumes every function modified by a fix commit is vulnerable, and Devign's commits were selected by keyword filtering of commit messages. — [ISSTA 2025 PDF](https://mboehme.github.io/paper/ISSTA25-topscore.pdf)
- Sources for the Devign 20% figure: [Wang et al., ICSE 2024](https://arxiv.org/pdf/2307.08990); for DiverseVul: [DiverseVul](https://ar5iv.labs.arxiv.org/html/2304.00409).

**VulValidate (Zhang & Chen, arXiv 2610.05103, Oct 2026)** — [arXiv](https://arxiv.org/html/2610.05103)
- Method: LLM agents (Claude Opus 5.0 via Claude Code) rebuild the vulnerable and fixed revisions, run triggering inputs, and compare behavior.

| Dataset | Vulnerable-labeled audited | Confirmed | Corrected | Undecided |
|---|---|---|---|---|
| BigVul | 10,900 | 40.48% | 43.39% | 13.58% |
| PrimeVul | 6,004 | 92.22% | 1.45% | 6.23% |
| DiverseVul | 18,945 | 55.74% | 10.57% | 32.34% |

- 2,707 of 25,807 unique function bodies (10.49%) carry conflicting labels.
- A blinded review supported 272 of 281 sampled corrections (96.8%).

**mono (Gao et al., arXiv 2506.03651, preprint)** — [arXiv](https://arxiv.org/abs/2506.03651)
- An LLM multi-agent framework on MegaVul that "can correct 31.0% of labeling errors".
- It finds 16.7% of CVEs contain undecidable patches.
- It reports a 15% detection improvement, but the abstract does not name models or test sets.

**Cross-benchmark contradictions**
- 41.28% and 51.21% of the functions CodeXGLUE shares with DiverseVul and BigVul carry opposite labels.
- Rescoring with the other benchmark's labels shifts accuracy by up to about 2 points.
- [Symmetry 2026](https://www.mdpi.com/2073-8994/18/11/1768)

**Noisy-label learning (Wang et al., ICSE 2024): figures beyond the earlier note's summary** — [arXiv PDF](https://arxiv.org/pdf/2307.08990)
- Synthetic noise on Java250:
  - With 50% random noise, NLL methods improve small trained-from-scratch models such as LSTM by about 20% accuracy.
  - Large pre-trained models get "only marginal improvements" because they are "already robust against label noises".
- Real Devign noise: the study measured only *detection* of noisy samples, on the 60 training samples of Croft's human-verified subset.

| Model | Confident Learning (detection F1) | Loss-based baseline (detection F1) |
|---|---|---|
| CodeBERT | 80.00 | 75.00 |
| GraphCodeBERT | 73.68 | 78.26 |
| UniXcoder | 75.00 | 76.92 |

- TracIn did worse than the loss-based baseline.
- No Devign test-set improvement from NLL training is reported.

**VulValidate retraining (single runs)** — [arXiv](https://arxiv.org/html/2610.05103)
- Scoring original-trained models against corrected labels lowered F1 by 0.040–0.274 on BigVul and 0.053–0.089 on DiverseVul.
- Retraining on corrected labels raised F1/MCC for 4 of 5 detectors per dataset on the *corrected* test. Examples: CodeT5 on BigVul 0.6098 → 0.7047; DeepDFA on DiverseVul 0.1314 → 0.2217.
- On the common test view that excludes corrected instances, results differ:
  - BigVul: corrected training *lowered* F1 for CodeT5, LineVul, Devign and ReVeal. It raised F1 only for DeepDFA (0.6966 → 0.7139).
  - DiverseVul: corrected training kept higher F1/MCC for 4 detectors.
- Cost: "about 20 minutes of agent time per instance (USD 60,000 in total)". That is about $1.67 per instance, by my division over 35,849 instances.

**VulDeNoise (ACM, DOI 10.1145/3787972) — search snippet; the full text returned HTTP 403** — [DOI](https://doi.org/10.1145/3787972)
- Method: cross-view training losses plus outlier detection.
- Training on Big-Vul denoised by VulDeNoise "consistently enhances the F1-score of these four detectors by 5–10%".
- It reportedly outperforms Confident Learning, Differential Training and "a Large Language Model (LLM)-based auditing approach".
- Not verified: test-set protocol, venue year and absolute numbers.

**LLM verification of labels from code alone**
- In "Generate or Refactor" (arXiv 2512.08493), GPT-5.1 Thinking was asked to verify the original SVEN labels. It found "0% for most CWEs". The authors suggest either the code is too complex for the LLM or the label quality is questionable.
- PrimeVul's audit rates SVEN at 94% accurate (earlier note).
- [arXiv PDF](https://arxiv.org/pdf/2512.08493)

### Inferences
- **Cleaning training labels alone is unlikely to raise scores on the noisy Devign/ReVeal tests.** The test labels come from the same noisy process (keyword-selected commits, "touched by a fix" labeling). A model that unlearns that process moves away from the test labeling. VulValidate's BigVul result on unchanged test instances is the closest evidence, and it points down.
  - Expected change on Devign/ReVeal: about −0.01 to +0.01 AUC.
  - Any real benefit would show on PrimeVul (92% confirmed) or on a cleaned test subset.
  - Report both, VulValidate-style: original labels, plus a subset with verified labels.
- **gpt-oss-20b relabeling from the function alone is not viable.** v2's own pilots found its verdicts carry no signal on Devign/ReVeal, and even GPT-5.1 Thinking could not confirm clean SVEN labels.
  - The only plausible LLM cleaning role is commit-context relevance scoring in the CleanVul style. The model sees the diff, the commit message and the CVE description, and answers whether this changed function is part of the fix. That is an easier task than detection.
  - Devign carries commit IDs for FFmpeg/QEMU, and BigVul's MSR_data_cleaned.csv carries commit and CVE fields, so this is feasible.
  - Cost: about $0.2–1.5 per 1,000 functions, since diffs lengthen prompts (Q6).
- **The cheapest cleaning lever is non-LLM and already half-built in v2.** The 4-view prefilter produces cross-fitted out-of-fold scores, which is the input VulDeNoise-style cross-view outlier detection and cleanlab's Confident Learning need.
  - Flag training samples whose label disagrees with all views' out-of-fold predictions, then down-weight them rather than drop them.
  - Cost: zero API spend and one extra training cycle.
  - Expected gain on the noisy tests: ≈0 to +0.01 AUC. The ICSE 2024 result says pre-trained views are already robust, but the from-scratch CNN views are the ones NLL helps most.
- **Risk.** On Devign, "noisy" positives may carry the same project and commit cues that the noisy test labels reward. Removing them can lower test scores even when the true label quality rises.

### Gaps
- No label audit of ReVeal was found.
- No 2022–2026 paper was found that applies co-teaching, small-loss selection or label smoothing to Devign/ReVeal and reports test-set effects.
- VulDeNoise could not be read in full: the ACM DL returned 403, and no arXiv version was found.
- mono's detection-gain details (models, test sets, absolute vs relative) were not available on the abstract page.
- I found no per-function API cost for CleanVul/VulSifter-style scoring.

## Q3. Augmentation: do semantic-preserving transformations raise in-distribution F1 or only robustness, and what do LLM-generated synthetic samples give?

### Takeaway
Semantic-preserving transformations used at training time mainly buy robustness to the same transformations. They recover about two-thirds of the lost accuracy and do not generalize to unseen transformations. The one claim of large in-distribution gains (up to +23.6% F1, SecureComm 2024) does not name its datasets on its abstract page.

LLM-generated vulnerable samples (VulScribeR) have mixed results:
- Detectors trained on Devign and tested on ReVeal or BigVul gain 2–8 F1 points over no augmentation, and beat VulGen and VGX.
- On PrimeVul they only match random oversampling, and give nothing to the token-based LineVul (NoAug 23.06; 22.42–23.22 with LLM augmentation).
- 10–28% of generated samples are not truly vulnerable.

### Cited Findings
**Semantic-preserving transformations**
- Risse & Böhme, USENIX Security 2024 (search snippet):
  - Testing on transformed code lowers accuracy/F1.
  - Training with the same transformations "restores 69.0% (CodeXGLUE) and 66.2% (VulDeePecker) of the lost accuracy/f1-score".
  - Models still overfit to features the transformations introduce.
  - [USENIX PDF](https://www.usenix.org/system/files/usenixsecurity24-risse.pdf); [arXiv](https://arxiv.org/pdf/2306.17193)
- Qi et al., SecureComm 2024 (arXiv 2410.00249): fine-tuning CodeBERT, GraphCodeBERT, UniXcoder and PDBERT on data augmented with "natural semantic-preserving program transformation" gives "up to 10.1% increase in accuracy and 23.6% increase in F1". The abstract page does not name the datasets or transformations. — [arXiv](https://arxiv.org/abs/2410.00249)
- RevisitVD (arXiv 2507.16887, on PrimeVul):
  - UniXcoder dropped only 0.1% on average under four control-flow transformations.
  - Conditional-branch negation was the worst transformation (15.8% average drop across PLMs).
  - Identifier abstraction (VAR0/PARAM0 via Joern) lowered balanced accuracy by only about 1%.
  - [arXiv](https://arxiv.org/html/2507.16887)
- CausalVul (Rahman et al., ICSE 2024, search snippet):
  - Method: perturbations expose spurious features (variable names, API names), then do-calculus causal learning suppresses them.
  - Backbones: CodeBERT, GraphCodeBERT, UniXcoder.
  - Gains of 6% on Big-Vul and 7% on Devign over SOTA, plus better robustness and out-of-distribution generalization.
  - [arXiv](https://arxiv.org/abs/2310.07958v4); [ICSE 2024](https://conf.researchr.org/details/icse-2024/icse-2024-research-track/170/Towards-Causal-Deep-Learning-for-Vulnerability-Detection)
- "The Semantic Trap" (arXiv 2601.22655, search snippet): fine-tuned LLMs show "consistent degradation in recall and F1-score under minor semantic-preserving transformations". — [arXiv](https://arxiv.org/html/2601.22655v2)
- Generate or Refactor (Ouchebara & Dupont, arXiv 2512.08493 v2, Feb 2026) — [arXiv PDF](https://arxiv.org/pdf/2512.08493)
  - Setup: Qwen2.5-Coder-32B augments SVEN; a CodeBERT classifier is trained on the result.
  - Macro F1: original 0.62, generation 0.64, refactoring 0.65, both combined 0.67.
  - The test set has only 83 functions.
  - Refactoring took 58.51 s per sample and grew the data by 581%.

**LLM-generated vulnerable samples: VulScribeR (Daneshvar et al., arXiv 2408.04125 v4, Aug 2025; a TOSEM PDF is hosted on the senior author's site)** — [arXiv](https://arxiv.org/html/2408.04125v4); [PDF](https://chapering.github.io/pubs/tosem25shayan.pdf)
- Generators and cost:
  - GPT-3.5-turbo: "about $1.88" and 3.4 hours per 1,000 samples.
  - CodeQwen1.5-7B: about 9 GPU-hours on two RTX 3090s.
  - GPT-4o-mini was used for the PrimeVul experiment.
- Setup:
  - Training data: Devign plus generated vulnerable samples.
  - Tests: ReVeal and BigVul. These are cross-dataset tests "to ensure there is no information leakage".
  - Retrieval used BigVul-train vulnerable samples.

F1 at 5K samples (GPT-3.5), ReVeal test set:

| Detector | NoAug | ROS | VulGen | VGX | Injection | Extension |
|---|---|---|---|---|---|---|
| Devign model | 17.30 | 19.93 | 17.70 | 18.58 | 21.46 | 21.35 |
| ReVeal model | 21.54 | 22.72 | 20.90 | 19.84 | 24.66 | 22.80 |
| LineVul | 8.39 | 13.77 | 10.08 | 11.47 | 16.10 | 14.97 |

Scaling to 15K samples:
- ReVeal test, Injection F1: Devign model 25.63, ReVeal model 26.22, LineVul 19.21. ROS at 15K: 20.71, 20.96, 11.56.
- BigVul test, Injection F1: 18.59 / 18.55 / 16.94, against at most 12.93 for every baseline.

F1 on PrimeVul at 5K samples (GPT-4o-mini):

| Detector | NoAug | ROS | Injection | Extension | VulGen | VGX |
|---|---|---|---|---|---|---|
| Devign model | 8.55 | 13.04 | 13.31 | 13.33 | 9.11 | 10.15 |
| ReVeal model | 12.62 | 13.07 | 13.51 | 14.11 | 9.72 | 9.82 |
| LineVul | 23.06 | 22.89 | 22.42 | 23.22 | 22.99 | 23.06 |

- Quality checks:
  - A Joern parser filter removes 2–13% of generated samples.
  - Manual check (50 per strategy): 72% (Mutation), 82% (Injection) and 90% (Extension) were correctly implemented and truly vulnerable.
- Scale and caveats:
  - The 781 experiments took about 2,000 GPU-hours (about 2.6 GPU-hours each, my division).
  - DLVD hyperparameters were not tuned.
  - The PrimeVul split is not clearly described.
- Other LLM-synthesized data: RVG raised TitanVul's real-world out-of-distribution accuracy on BenchVul from 0.881 to 0.932 (+5.8%). — [arXiv](https://arxiv.org/abs/2507.21817v4)

### Inferences
- **Renaming robustness is a free lever.** v2's prefilter is renaming-sensitive (mean shift 0.57). Two zero-API options:
  - Train-time consistent renaming of locals and parameters.
  - Identifier abstraction applied at both train and test time in the token and skeleton views.

  Abstraction removes the sensitivity by construction. Expected in-distribution AUC change is −0.01 to +0.01 (Risse; RevisitVD's −1% with abstraction). On Devign's random split, project-specific identifiers may be a test-consistent cue, so a small loss is possible. A gain is more plausible on PrimeVul's temporal split (CausalVul's direction). Frame this as a robustness claim, not a score claim.
- **LLM-generated vulnerable samples are low priority for v2.** No study has measured in-distribution ReVeal (train ReVeal, test ReVeal) with de-duplicated splits. VulScribeR's gains are cross-dataset with low absolute F1 (17–26). On PrimeVul they equal random oversampling (ROS), and they give nothing to the token-based detector, the one most similar to v2's views.
  - If tried, the honest baseline is ROS with the same number of added positives.
  - Generate or refactor negatives too, so "LLM-written style" does not become a label shortcut. The Qi et al. abstract-level finding and the Generate-or-Refactor hybrid result both favor augmenting both classes.
  - Expected: ≈0 on PrimeVul and ≤ +0.02 F1 on ReVeal.
- **VulGen/VGX baselines may not be independent.** VulScribeR's author list (Daneshvar, Nong, Yang, Wang, Cai) appears to overlap the VulGen/VGX group. That is my recollection, not re-verified this session. The comparison is not independent, and no independent replication was found.

### Gaps
- Qi et al. (SecureComm 2024): datasets, transformations, and in-distribution vs transformed test sets were not verified.
- No study measured augmentation gains for a ReVeal-trained, ReVeal-tested detector under de-duplication with repeated runs.
- No study tests renaming augmentation specifically on a CNN or token model like v2's views.
- No VulScribeR cost figure for GPT-4o-mini was captured.

## Q4. LLM-as-teacher: do distilled rationales, explanations, CWE labels or soft labels improve small detectors?

### Takeaway
There is evidence for three roles, none replicated on v2's setup:
1. **LLM-written code descriptions as extra detector input.**
   - SCALE: UniXcoder ReVeal F1 56.04 → 63.59, Devign 59.96 → 65.11.
   - VulnLens: +7.3 F1 on a PrimeVul-derived 10-CWE set.
   - Both appear to need LLM text at inference as well.
2. **Label-conditioned reasoning distillation into small decoders (R2Vul).**
   - +1.5 to +3.3 F1 over label-only classification for 0.5–7B students on NVD-derived C data.
   - Plain SFT on the rationales was *worse* than a classification head.
3. **Explanation multitask fine-tuning of 7–13B LLMs (VulLLM, LLMVulExp).**
   - LLMVulExp scores PrimeVul F1 39.8 vs LineVul 33.5, on a random split.
   - Heavy compute, and no detection-only ablation.

I found no study of LLM soft labels distilled into CodeBERT/UniXcoder for vulnerability detection.

### Cited Findings
**SCALE (Wen et al., ISSTA 2024)** — [arXiv HTML](https://arxiv.org/html/2403.19096v1); [ISSTA](https://2024.issta.org/details/issta-2024-papers/20/SCALE-Constructing-Structured-Natural-Language-Comment-Trees-for-Software-Vulnerabil)
- Method: gpt-3.5-turbo-0301 writes comments for each code snippet. These are inserted as nodes into Tree-sitter ASTs (a "structured comment tree"), which a pre-trained encoder then consumes.

F1 (Table 3/4):

| Dataset | Backbone | Without SCALE | With SCALE |
|---|---|---|---|
| FFmpeg+Qemu (Devign) | UniXcoder | 59.96 | 65.11 |
| FFmpeg+Qemu (Devign) | CodeBERT | 54.07 | 64.94 |
| ReVeal | UniXcoder | 56.04 | 63.59 (Table 4); SCALE row 62.85 (Table 3) |
| ReVeal | CodeBERT | 49.10 | 56.41 |
| SVulD | UniXcoder | 24.99 | 26.94 |
| SVulD | best baseline (SVulD) | 31.16 | 32.33 |

- The paper's own percentage gains do not match these raw values.
- There is no "without comments" ablation.
- ReVeal results "fluctuate with batch size".
- No API cost or call count is reported. The paper does not state whether test functions get comments, but the comment tree is the model input.

**VulnLens (Trad et al., arXiv 2610.37797, Oct 2026)** — [arXiv](https://arxiv.org/abs/2610.37797)
- Method: a label-blind LLM "Explainer" describes each function from seven fixed perspectives (data flow, memory access, lifetime, arithmetic, control flow, shared state, external resources). A supervised detector cross-attends over code and explanations.
- Results:
  - On a 526-function PrimeVul-derived test set (10 CWEs): 75.5% accuracy, 77.2% F1.
  - Matched explanations improve F1 by 7.3 points over a separately trained code-only detector.
  - SecVulEval transfer: 66.4% accuracy, 65.8% F1.
- The Explainer LLM and its cost are not named on the abstract page.

**R2Vul (Weyssow et al., arXiv 2504.04699 v2)** — [arXiv](https://arxiv.org/html/2504.04699v2)
- Teacher: Qwen2.5-Coder-32B-Instruct. Given the true label, it writes a valid rationale; with the label swapped, it writes a flawed one. The student learns to prefer the valid one (RLAIF/ORPO-style).
- Data: 18,000 samples across five languages (7,800 raw C pairs from NVD).

C-language F1:

| Model | Label-only classification head | SFT on valid rationales | R2Vul |
|---|---|---|---|
| CodeBERT | 70.00 | — | — |
| 0.5B | 73.45 | 71.42 | 74.94 |
| 1.5B | 73.89 | 70.73 | 77.05 |
| 7B | 73.85 | 71.87 | 77.20 |
| Teacher (Qwen2.5-32B, CoT) | — | — | 56.20 |

- On the Python test set at 1:1 class balance, R2Vul produces 27.74% false positives vs 35.48% for SFT.
- Hardware: 1×H100.
- No Devign/ReVeal/PrimeVul evaluation.

**LLMVulExp (arXiv 2406.09701 v4)** — [arXiv](https://arxiv.org/html/2406.09701v4)
- Setup:
  - Teachers: GPT-3.5 and DeepSeek-V3, given ground-truth CWE, location and commit context. They wrote 40,491 (SeVC), 9,161 (DiverseVul) and 4,041 (PrimeVul) explanations.
  - Student: CodeLlama-13B with LoRA, on 2×A100-80GB.
  - Splits: SHA-256 de-duplication, then a random 80/10/10 split with train balanced to 1:1.
- Results:
  - PrimeVul binary: F1 39.8 (P 29.5, R 61.1) vs LineVul 33.5.
  - DiverseVul binary: F1 98.8, with *every* model at precision 100.0, which suggests a test-set anomaly.
- No detection-only ablation.

**VulLLM (Du et al., Findings of ACL 2024)**
- Method: auxiliary localization and GPT-4-generated vulnerability-interpretation tasks.
- It claims to beat seven SOTA models on six datasets for effectiveness, generalization and robustness. — [ACL Anthology](https://aclanthology.org/2024.findings-acl.625); [arXiv](https://arxiv.org/abs/2406.03718)
- A 2025 study reports VulLLM's accuracy "drops significantly on out-of-distribution" data. — [arXiv 2512.20062](https://arxiv.org/pdf/2512.20062) (search snippet)

**FineSec (arXiv 2510.06645)** — [arXiv](https://arxiv.org/html/2510.06645v1)
- Method: a GPT-4o teacher produces CWE labels, minimal snippets and rationales, which are distilled into 1–8B Llama, Qwen and Mistral students.
- Accuracy only: "around 50%" before vs "around 60%" after, on Juliet and CVEfixes.
- No baseline trained on undistilled data; no cost reported.

**Classical knowledge distillation for code (non-LLM teachers)**
- Defect detection gains most from distillation: +2.5–4.8% accuracy for larger students with a UniXcoder teacher. — [arXiv 2508.15423](https://arxiv.org/html/2508.15423) (search snippet)
- Distilled CodeBERT students disagree with their teachers on 32–38% of metamorphic test cases for vulnerability prediction. — [arXiv 2511.05476](https://arxiv.org/pdf/2511.05476) (search snippet)

### Inferences
- **Which roles suit the project's LLM (Qwen3.5-4B Q4_K_M, local, since 2026-12-02).** The v2 pilots showed gpt-oss-20b cannot detect vulnerabilities on Devign/ReVeal, and there is no reason to expect a 4B model to do better. The LLM can still serve in roles that do not need detection skill:
  - neutral, label-blind descriptions of code behavior (SCALE, VulnLens);
  - rationales conditioned on a known label (R2Vul).

  R2Vul shows this works: its 32B teacher scored only 56.20 F1 on its own, yet the distilled students reached about 77.
- **Cheapest experiment that fits v2: a fifth, "described" view.**
  - Generate a label-blind description with the local Qwen3.5-4B (VulnLens's seven perspectives) for every function in train, validation and test.
  - Fine-tune UniXcoder on code plus description, cross-fitted like the existing UniXcoder view, and stack it.
  - Expected gain, heavily discounted: +0 to +0.05 F1 / +0 to +0.03 AUC on ReVeal.
  - Why discount: SCALE's baselines come from random, non-de-duplicated splits. Its UniXcoder ReVeal F1 is 56.04, against v2's leakage-free 0.430, so part of the gain may not survive. Devign gains are capped by label noise.
  - Cost: $0, but about 8.2 s of P2000 time per function (Q6), i.e. ~112 h for Devign + ReVeal. This is a feature generator called at inference, not a verifier.
- **Encoder students can't do "distilling step-by-step" directly**, because they cannot generate text. Options for an encoder:
  - an auxiliary CWE head trained on LLM-assigned CWEs;
  - a loss that regresses to the LLM description embedding.

  I found no vulnerability-detection evidence for either. The R2Vul route needs a decoder student that is *fine-tuned* (LoRA on Qwen2.5-Coder-0.5B/1.5B fits a 16 GB Kaggle GPU). v2's failed Qwen view was frozen.
- **Pitfall: rationalizing noisy labels.** Devign's vulnerable labels are 24–47% correct by the strict audits, so label-conditioned rationales would teach the student to justify wrong labels. Restrict rationale distillation to PrimeVul (92% confirmed) or CleanVul.

### Gaps
- No study of LLM soft-label distillation for vulnerability detection with CodeBERT/UniXcoder students was found.
- SCALE has not been independently replicated, and it never states that comments are generated for test functions.
- R2Vul, VulnLens and FineSec were not evaluated on Devign/ReVeal or on PrimeVul's official chronological split.
- None of these teacher papers reports API cost or token counts.

## Q5. Class imbalance: effects of resampling, focal or cost-sensitive losses and threshold moving at ~10% (ReVeal) and ~2–3% (PrimeVul) positives

### Takeaway
At ReVeal-like rates (~10% positives), random oversampling of the raw training data is the most consistent F1 winner. It often raises AUC too: LineVul on ReVeal went from F1 0.299 / AUC 0.775 to 0.472 / 0.811. Other techniques trade metrics, and none wins everywhere:
- focal loss raises precision but can collapse recall;
- class-balanced and mean-false-error losses raise recall.

At PrimeVul-like rates, class weights raise F1 a few points (UniXcoder 21.43 → 26.28 at weight 40) while VD-S and pairwise accuracy stay flat.

Threshold moving on a validation set is the largest cheap F1 lever when the baseline uses 0.5: +0.148 F1 on average across 7 models × 12 datasets. It can hurt under validation/test shift, which matters for PrimeVul's temporal split.

### Cited Findings
**Yang, Wang, Li & Wang, ICSE 2023, "Does data sampling improve deep learning-based vulnerability detection? Yeas! and Nays!"** — [PDF](https://shaoweiwang2010.github.io/papers/ICSE_2023_Sampling_Vulnerablity.pdf)
- Reported ratios: ReVeal 1:9.9, BigVul 1:16.3, Devign 1:1.2. The table's ReVeal count column is internally inconsistent.
- Detectors: Devign, ReVeal, IVDetect, LineVul (single random splits).

Selected results (Table V):

| Detector / dataset | NoSampling | Random oversampling (raw data) | Random undersampling (raw data) | SMOTE (latent space) |
|---|---|---|---|---|
| LineVul / ReVeal | F1 0.299, AUC 0.775 | F1 0.472, AUC 0.811 | F1 0.41, AUC 0.841 | F1 0.355 |
| LineVul / BigVul | F1 0.005 | F1 0.406 | F1 0.266 | — |
| ReVeal model / ReVeal | F1 0.159 | F1 0.292 | F1 0.273 | — |
| IVDetect / ReVeal | F1 ≈ 0 | F1 0.46 | — | — |
| ReVeal model / Devign (balanced) | F1 0.46 | F1 0.497 | F1 0.519 | — |

- Authors' findings:
  - "Oversampling outperforms undersampling, and sampling on raw data outperforms sampling on latent space."
  - Random oversampling on raw data "performs the best", including against SMOTE and OSS.
  - OSS "does not help".
  - Random undersampling is best for recall.
  - Random oversampling also improved LIME "hit" rates on real vulnerable statements, but "at least 33%" of cases still do not reason from them.

**Guo, Hu, Tang & Le Traon, "An Empirical Study of the Imbalance Issue in Software Vulnerability Detection" (ESORICS 2023; arXiv 2602.12038)** — [arXiv](https://arxiv.org/html/2602.12038v1)
- Setup: CodeBERT and GraphCodeBERT on nine datasets.
  - Devign variants: 42.6–51% vulnerable.
  - Lin2018 projects: 0.33–11.6% vulnerable.
- Selected CodeBERT F1 results:

| Dataset (vulnerable share) | Baseline | Best technique |
|---|---|---|
| Devign-QEMU (42.6%) | 49.46 | class-balanced loss 63.92 |
| Lin2018-FFmpeg (3.7%) | 52.17 | random oversampling 59.26 |
| LibTIFF (11.6%) | 53.33 | thresholding 61.54 |
| Asterisk (0.33%) | 57.14 | random oversampling 70.59 (random undersampling 0.00) |

- Focal loss can collapse recall: on Devign-FFmpeg it raised precision from 56.92 to 88.24 but dropped F1 to 7.67.
- Findings:
  - No technique is best on every metric.
  - Random undersampling is worst.
  - "Thresholding can degrade models because of distribution shift between validation and test sets."

**PrimeVul class weights and contrastive learning (UniXcoder)** — [arXiv](https://arxiv.org/html/2403.18624v2)

| Setting | F1 | VD-S (lower is better) | P-C (pair correct) |
|---|---|---|---|
| Weight 1 (baseline) | 21.43 | 89.21 | 1.60 |
| Weight 5 | 25.29 | 90.65 | 1.77 |
| Weight 20 | 24.26 | 88.92 | 0.89 |
| Weight 40 | 26.28 | 88.49 | 1.42 |
| + CA-CLR (contrastive) | 24.46 | 90.50 | 2.30 |

- The authors conclude that class weights "do not fundamentally improve code LMs' performance on PrimeVul", because FNR oscillates around 90%.

**DiverseVul class weights** — [ar5iv](https://ar5iv.labs.arxiv.org/html/2304.00409)

| Model | Random-split F1, no weights → class weights | Unseen-project F1, no weights → class weights |
|---|---|---|
| CodeT5 Small | 45.10 → 48.28 | 9.39 → 17.21 |
| CodeBERT | 37.85 → 41.72 | 11.94 → 14.74 |

- A weighted soft-F1 loss and a project-balanced sampler both hurt the random-split score.

**RevisitVD (PrimeVul-based)** — [arXiv](https://arxiv.org/html/2507.16887)
- Imbalanced training gives TNR >99% but recall <10%.
- Undersampled 1:1 training gives recall 75.3% and TNR 73.5%.
- The authors note that "the F1 score tends to favor models trained on highly imbalanced data".

**Threshold moving**
- Norton, MSc thesis, Otago 2026 (VulnBench: 7 models × 12 datasets) — [Otago](https://ourarchive.otago.ac.nz/esploro/outputs/graduate/It-turns-out-that-ML-based-Vulnerability/9926892244801891)
  - Choosing the threshold on a validation set instead of 0.5 improved F1 in 96.7% of experiments, by +0.148 on average for BCE-trained models.
  - Class-balanced focal loss with F1-based checkpoint selection gave up to +0.235 F1 on severely imbalanced data, and a negligible effect on balanced data.
- 45-task general study, not vulnerability-specific (search snippet): the benefit of threshold tuning follows an inverted U against imbalance ratio. It is marginally harmful at mild imbalance and declines beyond about 1:100, because validation folds have too few positives. — [arXiv 2608.16147](https://arxiv.org/pdf/2608.16147)
- AAAI paper (search snippet, not opened): up to 54% F1 from threshold optimization on mostly C/C++ datasets; it uses GHOST, a bootstrap-median threshold choice, to avoid overfitting. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/42369/46330)
- R2Vul calibration example (Python test set): at 1:1, τ = 0.73 lowered FPR from 28% to 20%. At 1:10, the same 20% FPR needed τ = 0.96 with recall 66.03. — [arXiv](https://arxiv.org/html/2504.04699v2)

### Inferences
- **Most published imbalance gains are against a 0.5 threshold.** The Yang and Guo baselines are F1 0.005–0.30. If v2's stacker already tunes its threshold on cross-fitted out-of-fold predictions, most of that F1 gain is already captured. That needs checking in the code.
- **The remaining lever is ranking quality.** The Yang et al. AUC changes (LineVul on ReVeal: 0.775 → 0.811–0.841) suggest that resampling can improve the fine-tuned transformer's ranking itself, not just its cutoff. This is a cheap test on v2's fine-tuned UniXcoder view.
  - Expected: +0 to +0.03 AUC on ReVeal and +0.01 to +0.05 F1 on PrimeVul (from class weights).
  - PrimeVul's paired metrics will not move.
- **Implementation notes.** For neural views, prefer class weights or per-epoch re-drawn oversampling over static duplication. Static duplication repeats ReVeal positives ~9× and PrimeVul positives ~30–40×, which encourages memorization. For the stacker, use class weights.
- **Thresholds on the temporal split.** Choose PrimeVul thresholds on its chronological dev set (699 positives per PrimeVul). Expect some degradation under temporal shift (Guo et al.). Report PR-AUC alongside F1/MCC, which are very threshold-sensitive at 2.2% positives.

### Gaps
- No source reports MCC effects of these techniques on ReVeal or PrimeVul.
- The Yang et al. results are single runs on non-de-duplicated, random-split ReVeal/BigVul, and have not been replicated on leakage-free splits.
- No vulnerability-detection study of logit adjustment, LDAM or PR-AUC-optimized losses was found.
- The Norton thesis does not name its twelve datasets on the abstract page.

## Q6. Per-lever summary: expected size of gain, datasets where shown, compute and API cost, pitfalls

### Takeaway
Since 2026-12-02 every LLM-based data step runs on the local Qwen3.5-4B Q4_K_M, so money no longer binds (the superseded gpt-oss-20b plan was $0.1–0.9 per 1,000 functions per pass). The binding constraints are:
- **Signal.** Published gains are mostly on random, non-de-duplicated splits or cross-dataset setups.
- **P2000 GPU time for the LLM.** About 8.2 s per function for a ~150-token label-blind description (measured), so ~2.3 h per 1,000 functions, ~62 h for all of Devign and ~21 days for the full PrimeVul. The LLM server fills the 4 GB card, so description runs cannot share it with UniXcoder or prefilter training.
- **Kaggle GPU time.** v2's 5-repeat cross-fitted protocol makes every retrain of the UniXcoder view expensive.

The levers with the best evidence-to-cost ratio need no LLM at all:
- class weights or oversampling with threshold checks;
- pair-aware PrimeVul training;
- identifier abstraction for robustness;
- cross-view noise down-weighting.

The best-evidenced LLM-offline lever is a label-blind "described code" view (SCALE/VulnLens). LLM-generated vulnerable samples and LLM relabeling have the weakest expected payoff on Devign/ReVeal.

### Cited Findings
- gpt-oss-20b prices on OpenRouter (standard variant, per 1M tokens; superseded plan, kept for reference):
  - Input: $0.017 (Darkbloom) to $0.182 (Prime Intellect).
  - Output: $0.085 (Darkbloom) to $0.36 (Groq).
  - Amazon Bedrock: $0.07 input / $0.15 output.
  - No separate reasoning-token price is stated.
  - [OpenRouter](https://openrouter.ai/openai/gpt-oss-20b)
- Other listings (search snippets): $0.03 / $0.13 or $0.03 / $0.11 per 1M; a `:batch` variant at $0.05 / $0.20; sources conflict. — [OpenRouter pricing](https://openrouter.ai/openai/gpt-oss-20b/pricing); [batch](https://openrouter.ai/openai/gpt-oss-20b:batch)
- Published reference costs:

| Item | Cost | Source |
|---|---|---|
| VulScribeR, GPT-3.5-turbo | about $1.88 and 3.4 hours per 1,000 generated samples | [VulScribeR](https://arxiv.org/html/2408.04125v4) |
| VulScribeR experiments | 781 experiments ≈ 2,000 GPU-hours | [VulScribeR](https://arxiv.org/html/2408.04125v4) |
| VulValidate | about 20 minutes of agent time per instance, USD 60,000 total for 35,849 instances | [VulValidate](https://arxiv.org/html/2610.05103) |
| VulStyle pre-training | 2 days on 1×A100-80GB | [VulStyle](https://arxiv.org/html/2604.26313v1) |
| LLMVulExp training | 2×A100-80GB | [LLMVulExp](https://arxiv.org/html/2406.09701v4) |
| R2Vul training | 1×H100 | [R2Vul](https://arxiv.org/html/2504.04699v2) |

- Dataset sizes for budgeting:

| Dataset | Size | Source |
|---|---|---|
| Devign/CodeXGLUE | 21,854 / 2,732 / 2,732 train/valid/test = 27,318 functions | [Wang et al. ICSE 2024](https://arxiv.org/pdf/2307.08990) |
| PrimeVul train | 5,574 vulnerable / 178,853 benign; 4,354 train pairs | [PrimeVul](https://arxiv.org/html/2403.18624v2) |
| BigVul vulnerable-labeled | 10,900 functions | [VulValidate](https://arxiv.org/html/2610.05103) |

### Inferences
**Local cost model (measured 2026-12-02 on the P2000; replaces the API model below).**
- Server: llama.cpp, Qwen3.5-4B Q4_K_M, 4 slots, thinking off. Prompt reading runs at about 130 tokens/s per slot and generation at about 3.4 tokens/s per slot (~15–18 tokens/s in aggregate).
- Label-blind description (~150 output tokens): 8.2 s per function at 4 slots, measured on 16 Devign functions. Qwen3.5-2B took 5.3 s and Qwen3-Coder-30B-A3B 26.3 s on the same functions.
- Long outputs dominate: a 500–1,500-token rationale costs roughly 0.5–1.5 min per function, so the 8,708 PrimeVul pair functions need on the order of 70–220 h, and BigVul's 10,900 positives with diff context about as much. Subsample or shorten outputs before planning such runs.

**API cost model (superseded 2026-12-02; my assumptions, not measured).**
- Per call: input 1,000–2,000 tokens (code, instructions, and a diff for relabeling); output 500–1,500 tokens, including gpt-oss reasoning, assumed to be billed as output.
- Per 1,000 functions:
  - Cheap routing ($0.03 in / $0.14 out): about **$0.10–0.27**.
  - Expensive routing ($0.18 in / $0.36 out): about **$0.36–0.90**.
- Examples:
  - All 27,318 Devign functions: $3–25.
  - PrimeVul paired train (8,708 functions; × 2 calls for valid + flawed rationales): $2–16.
  - BigVul's 10,900 positives with diff context: $1–10.
  - 15k VulScribeR-style generations (longer prompts with retrieved examples): $2–20.
  - The full PrimeVul (about 235k functions) would cost $25–210, so subsample its benign training functions.
- Pin cheap providers via OpenRouter provider routing and cap max output tokens. Pilot 200 functions first to measure real tokens per call, since gpt-oss reasoning length varies.

**Compute model (rough estimates; the factor-of-2 uncertainty is my own guess).**
- A 125M encoder at 512 tokens should train at roughly 10–20 samples/s on one T4.
  - About 1 hour per 3 epochs on ~20k functions.
  - About 5–9 hours per epoch on DiverseVul's ~350k functions.
- v2's protocol (K cross-fit folds × 5 repetitions) multiplies every UniXcoder retrain. One variant on ReVeal could take around 20–25 GPU-hours, close to a full week of Kaggle quota.
- Test levers first on the cheap prefilter views or with 1–2 repetitions, then confirm with the full protocol.

**Lever table** (the expected-gain figures are my estimates from the cited evidence):

| # | Lever | Best evidence (dataset: effect) | Expected effect on v2 | LLM cost (local Qwen3.5-4B) | Compute | Main pitfalls |
|---|---|---|---|---|---|---|
| 1 | Class weights / per-epoch ROS on fine-tuned views; check threshold tuning | PrimeVul UniXcoder F1 21.43 → 26.28; LineVul ReVeal F1 0.299 → 0.472, AUC 0.775 → 0.811; DiverseVul CodeT5-S 45.10 → 48.28 | ReVeal +0 to +0.03 AUC; PrimeVul +0.01 to +0.05 F1; Devign ≈0 | $0 | 1 retrain cycle per view | Gains vs a 0.5 threshold may already be captured; VD-S and P-C flat; temporal threshold shift; ROS memorization |
| 2 | Pair-aware PrimeVul training (patched siblings as hard negatives, CA-CLR-style; slice around changed lines) | PrimeVul CA-CLR F1 21.43 → 24.46, P-C 1.60 → 2.30; slicing +4% on average (RevisitVD) | PrimeVul +0.01 to +0.03 F1; ≈0 on Devign/ReVeal (no pairs) | $0 | Moderate | 27% of pairs identical after 512-token truncation; tiny pairwise gains |
| 3 | Identifier abstraction or renaming augmentation in token/skeleton views | Risse: 66–69% of the same-transform drop recovered; RevisitVD: abstraction ≈ −1% balanced accuracy; CausalVul +6–7% (Devign/BigVul) | In-distribution AUC −0.01 to +0.01; large cut in the 0.57 renaming shift; possible PrimeVul gain | $0 | Cheap (CNN views) | No robustness to unseen transforms; Devign names may be a test-consistent cue |
| 4 | Cross-view noise down-weighting (VulDeNoise / cleanlab on OOF scores) | VulDeNoise +5–10% F1 on BigVul (snippet); NLL marginal for PTMs; VulValidate negative on unchanged test instances | −0.01 to +0.01 AUC on noisy tests; possible PrimeVul gain | $0 | Uses existing OOF scores | Drops hard true positives; noisy tests reward the noisy labeling process |
| 5 | Label-blind LLM descriptions as a 5th stacked view (SCALE/VulnLens) | SCALE: UniXcoder ReVeal 56.04 → 63.59, Devign 59.96 → 65.11; VulnLens +7.3 F1 (PrimeVul-derived) | +0 to +0.05 F1 / +0 to +0.03 AUC on ReVeal (discounted for leakage-free splits) | $0; ~2.3 P2000-hours per 1k functions; Devign + ReVeal ≈ 112 h | One more cross-fitted UniXcoder view | Needs the LLM at inference; descriptions must not mention vulnerabilities; unreplicated |
| 6 | Intermediate training on PrimeVul/DiverseVul (+CleanVul), then fine-tune | DiverseVul +2.4 F1 average (mixed test); VulStyle +2.5 to +4.1 F1 (confounded); BigVul → Devign F1 0.5–1.9 | Devign/ReVeal +0 to +0.03 AUC; high null risk | $0 | ~5–9 T4-hours per DiverseVul epoch + fine-tunes | Leakage: 688/373 exact Devign overlaps with 41–51% label conflict; same-commit siblings; FFmpeg/QEMU/Chromium overlap |
| 7 | Label-conditioned rationale distillation into a LoRA-tuned 0.5–1.5B decoder (R2Vul) | +1.5 to +3.3 F1 over classification head (NVD C data); SFT on rationales worse than classification head | Unknown on Devign/ReVeal; maybe +0.01 to +0.03 F1 on PrimeVul as a new view | $0; ~70–220 P2000-hours for the PrimeVul pair functions (long rationales) | Hours on Kaggle 16 GB with LoRA | Rationalizing noisy labels; preference-training complexity; v2's frozen 0.5B view already failed |
| 8 | LLM-generated vulnerable samples (VulScribeR-style) | Cross-dataset ReVeal test +3 to +8 F1 vs no augmentation; PrimeVul ≈ ROS; LineVul +0 on PrimeVul | ≈0 on PrimeVul; ≤ +0.02 F1 on ReVeal | $0; days of P2000 time for 5–15k generations | Retrain every view | 10–28% not truly vulnerable; LLM-style shortcut; retrieval-store leakage |
| 9 | Commit-context LLM relabeling of training positives (CleanVul-style) | CleanVul (earlier note); mono "+15%" (unspecified) | ≈0 on noisy Devign/ReVeal tests; useful mainly to clean corpora before lever 6 | $0; ~0.5–1.5 min per function with diff context | Retrain | Function-only gpt-oss-20b judgments carry no signal; needs diff + message + CVE |
| 10 | Executable-evidence relabeling (VulValidate) | BigVul 43.39% of vulnerable labels corrected | Not affordable | ≈$1.67 per function | — | Out of budget |

### Gaps
- No source reports tokens per function for Devign/ReVeal under gpt-oss-20b, so the per-1,000-function costs rest on my assumptions. Superseded: the local description cost was measured (8.2 s per function), but rationale-length outputs have not been timed locally yet.
- OpenRouter prices differ by provider and over time (relevant only to the superseded API plan).
- The Kaggle throughput estimates are not from a cited benchmark.
- No source compares several of these levers head-to-head on the same leakage-free Devign/ReVeal splits. The expected-gain column is extrapolated from heterogeneous studies and should be treated as a prior, not a prediction.
