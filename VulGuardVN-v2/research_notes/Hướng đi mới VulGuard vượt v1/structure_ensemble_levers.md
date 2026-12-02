# Model- and representation-level levers beyond a stacked multi-view + fine-tuned UniXcoder detector (C/C++, function level, 2020-2026)

Scope note. These notes cover:
- graph and dataflow models;
- handling long functions;
- reducing reliance on lexical shortcuts;
- paired and contrastive training;
- heterogeneous ensembles;
- context beyond the function.

Prompted LLMs are out of scope. The companion note `Cải thiện tầng LLM VulGuard/fusion_calibration_cascades.md` (Q2/Q4) already covers EnStack, Sun et al. 2025 (LLM ensembles), the PLMGH headline, and the Fisher-guided/FusionVul fusion numbers. Those items are only cross-referenced here.

Unless a finding says "abstract only", I took the numbers from the papers' full text (arXiv PDFs converted with pdftotext on 2026-12-02).

Protocol tags:
- **[CXG]**: CodeXGLUE Devign split (random, no near-duplicate removal).
- **[LV-BigVul]**: the random 80/10/10 Big-Vul split published with LineVul.
- **[RS]**: a random split made by the paper itself.
- **[PV]**: PrimeVul (deduplicated, chronological split).
- **[paired]**: test pairs of a vulnerable function and its patched version.

The PrimeVul authors report that the older datasets (Big-Vul, Devign and others) have "poor data quality, low label accuracy, and high duplication rates" ([PrimeVul, ICSE 2025](https://arxiv.org/abs/2403.18624)). Any [LV-BigVul] or [RS] number is therefore optimistic.

---

## Q1. Graph and dataflow models (Devign GGNN, ReVeal, IVDetect, ReGVD, AMPLE, MAGNET, DeepDFA, LineVD, GraphCodeBERT, 2024-2026 hybrids): gains over fine-tuned transformers, combinations, replications

### Takeaway
Standalone GNNs only beat fine-tuned transformers in their own papers, against weak transformer baselines. Under independent or realistic protocols they trail:
- On PrimeVul, the Devign and ReVeal GNNs reach at most 17.8% F1, against 20.7-21.4% for fine-tuned UniXcoder.

The only graph-plus-transformer combination with a statistically tested gain over a strong fine-tuned UniXcoder is **DeepDFA+UniXcoder**, trained jointly:
- +1.35 F1 on [LV-BigVul] (95.11 → 96.46).
- +3.55 F1 mixed-project and +1.35 F1 cross-project.
- These gains are small, measured on a leaky and nearly saturated benchmark, and not independently replicated.
- The same dataflow embedding made LineVul and UniXcoder detect 9 of 17 real DbgBench bugs, where the transformers alone detected none.

Structure-aware pretraining (PDBERT) has mixed independent replication:
- One study finds it the best 125M model by 3.2-4.7 balanced-accuracy points.
- Another finds it 1.2 F1 points below UniXcoder on PrimeVul.

### Cited Findings
**DeepDFA (Steenhoek, Gao, Le; ICSE 2024)**
- **Design.** The GNN runs over the CFG and simulates reaching-definitions dataflow. Node features are an "abstract dataflow embedding" of API, datatype, literal and operator. It "does not use any text-/token-level information such as variable and function names". The paper's replication package is on figshare ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)); a GitHub repo is at [ISU-PAAL/DeepDFA](https://github.com/ISU-PAAL/DeepDFA).
- **How the combination works.** In "DeepDFA+LLM" the DeepDFA graph embedding is concatenated with the transformer's last-layer embedding and both are trained jointly. It is not post-hoc stacking ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)).
- **Main results** on Big-Vul, 80/10/10 published split [LV-BigVul], F1 as mean over 3 seeds ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)):

  | Model | F1 |
  |---|---|
  | CodeBERT | 21.04 |
  | CodeT5 | 45.61 |
  | LineVul | 93.23 |
  | UniXcoder | 95.11 |
  | DeepDFA | 68.26 |
  | DeepDFA+CodeT5 | 81.39 |
  | DeepDFA+LineVul | 96.40 |
  | DeepDFA+UniXcoder | 96.46 (P 97.82, R 95.14) |

  - McNemar test, UniXcoder vs DeepDFA+UniXcoder: χ² = 25.0, p = 5.35e-4.
  - Gains over the transformer alone: +1.35 F1 for UniXcoder, +3.17 for LineVul, +35.78 for CodeT5.
- **Cross-project generalization** (Big-Vul, 10k held-out examples from unseen projects, 5 project selections), mixed-project vs cross-project F1 ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)):

  | Model | Mixed F1 | Cross F1 | Drop |
  |---|---|---|---|
  | LineVul | 84.03 | 71.37 | −12.66 |
  | UniXcoder | 86.30 | 76.72 | −9.58 |
  | DeepDFA | 70.49 | 68.58 | −1.91 |
  | DeepDFA+UniXcoder | 89.85 | 78.07 | −11.77 |
- **DbgBench** (17 buggy and 5 patched real programs) ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)):
  - LineVul and UniXcoder each detected 0/17 bugs and called every program non-vulnerable.
  - DeepDFA detected 8.7/17; DeepDFA+LineVul and DeepDFA+UniXcoder detected 9.0/17.
- **Cost** on an RTX 3090 24 GB ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)):
  - DeepDFA trains in 9 min. Its inference costs 40.27M MACs vs 48.32B for UniXcoder, and 4.6 ms on GPU.
  - DeepDFA+UniXcoder trains in 13h22m vs 11h16m for UniXcoder alone, on Big-Vul with about 150k training functions.
  - DeepDFA has 0.3% of UniXcoder's parameter count.
- **Data efficiency.** With 0.1% of Big-Vul (151 examples, 11 vulnerable), DeepDFA scores 55.24 F1 vs 4.36 for UniXcoder ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)).
- **Preprocessing.** Joern v1.1.1072. 8 examples that Joern could not process were excluded from the DbgBench evaluation ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)).
- **Failed reproductions.** The DeepDFA authors "could not reproduce LineVD and ContraFlow on Big-Vul for function-level vulnerability detection" ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)).
- **No independent check found.** A search for DeepDFA on PrimeVul, Devign or ReVeal by other groups returned nothing. The ISSTA 2025 "Top Score" paper cites DeepDFA's 96.46 F1 as Big-Vul state of the art, not as a replication ([arXiv 2408.12986](https://arxiv.org/abs/2408.12986)).

**Replication study: Steenhoek, Rahman, Jiles, Le (ICSE 2023)**
- 9 models reproduced on Devign and MSR/Big-Vul, 3 seeds each ([arXiv 2212.08109](https://arxiv.org/abs/2212.08109)).
- Reported vs reproduced numbers:
  - Devign GGNN: accuracy 59 → 56.
  - ReVeal: accuracy 63 → 53.
  - ReGVD: accuracy 63 → 62, F1 52.
  - CodeBERT: accuracy 62 → 64.
  - LineVul: F1 91 → 92.
- **Seed variability** on Devign ([arXiv 2212.08109](https://arxiv.org/abs/2212.08109)):
  - On average 34.9% of test predictions change between seeds.
  - The test-F1 standard deviation averages 2.9 and reaches 7.33 for ReGVD.
  - ReVeal changes its output on 50% of test examples.
  - "Unstable" inputs carry more errors (47% incorrect vs 19% for stable inputs).
- **Agreement between models** on Devign test data ([arXiv 2212.08109](https://arxiv.org/abs/2212.08109)):
  - All 9 models agree on 7%.
  - The 3 GNNs agree on 20%.
  - The top-3 transformers agree on 34%.
  - The 5 transformers agree on 22%.
- **Data size** ([arXiv 2212.08109](https://arxiv.org/abs/2212.08109)):
  - Going from 10% to 100% of the training data gave "no difference" in F1 on the balanced set and +0.16 on the imbalanced set.
  - Models "start performing well using around 1k vulnerable examples".
- **What makes an example hard** ([arXiv 2212.08109](https://arxiv.org/abs/2212.08109)):
  - In a logistic-regression difficulty model, the coefficients for **call, length and pointers sit near 0**, meaning these features "did not have a large effect".
  - Control-flow features (for, goto, if, jump, switch, while) varied across models.
  - Qualitatively, the models "have difficulty capturing long range semantic dependencies".

**AMPLE (Wen et al., ICSE 2023)**
- Graph simplification, an edge-aware GCN, and a kernel-scaled representation. Nodes are initialized with word2vec. Random 8:1:1 split [RS] ([arXiv 2302.04675](https://arxiv.org/abs/2302.04675); code [AMPLE001/AMPLE](https://github.com/AMPLE001/AMPLE)).
- F1 results ([arXiv 2302.04675](https://arxiv.org/abs/2302.04675)):

  | Dataset | AMPLE | LineVul (AMPLE's run) | Devign GGNN | ReVeal GNN |
  |---|---|---|---|---|
  | FFmpeg+Qemu | 66.94 | 56.54 | 57.95 | 62.19 |
  | ReVeal | 48.48 | 44.79 | 33.91 | 41.62 |
  | Fan et al. / Big-Vul | 32.11 | — | — | — |

- AMPLE's LineVul baseline on FFmpeg+Qemu (56.54 F1) is lower than fine-tuned transformer numbers on the same data reported elsewhere ([CausalVul](https://arxiv.org/abs/2310.07958), [Vul-LMGNNs](https://arxiv.org/abs/2404.14719)):
  - UniXcoder F1 0.64 [CXG] (CausalVul).
  - CodeT5-base F1 60.48 (Vul-LMGNNs).

**MAGNET (Wen et al., TSE 2024)**
- Meta-path heterogeneous graph with hierarchical attention.
- F1 gains over the best baseline of +6.32%, +21.50% and +25.40% on FFmpeg+Qemu, ReVeal and Fan et al. These are relative gains, abstract only; I did not check which baselines were used ([arXiv 2212.14274](https://arxiv.org/abs/2212.14274); code [xmwenxincheng/MAGNET](https://github.com/xmwenxincheng/MAGNET)).

**Older GNNs reproduced by others, Big-Vul F1** ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)):

| Model | F1 | Note |
|---|---|---|
| ReGVD | 19.15 | |
| Devign GGNN | 26.85 | |
| ReVeal | 32.94 | |
| IVDetect | 23 | copied from the IVDetect paper |

AMPLE's reproduction of IVDetect on FFmpeg+Qemu gives F1 54.84 ([arXiv 2302.04675](https://arxiv.org/abs/2302.04675)).

**PDBERT (Liu et al., ICSE 2024): pretraining that predicts control and data dependencies**
- PDBERT is initialized from CodeBERT, uses MLM plus control-dependency (CDP) and data-dependency (DDP) prediction, and keeps a 512-token limit ([arXiv 2402.00657](https://arxiv.org/abs/2402.00657)).
- Results from its own Table 4 ([arXiv 2402.00657](https://arxiv.org/abs/2402.00657)):

  | Model | ReVeal F1 [RS 70/10/20] | Big-Vul F1 [RS 80/10/10] | Devign accuracy [CXG] |
  |---|---|---|---|
  | CodeBERT | 44.27 | 54.48 | 62.08 |
  | GraphCodeBERT | 45.03 | 54.06 | 64.02 |
  | PDBERT | 48.38 | 59.41 | 67.61 |

  UniXcoder is not in the table.
- **Independent check 1, positive** ([RevisitVD, AsiaCCS 2026](https://arxiv.org/abs/2507.16887)). Setup: a reconstructed, PrimeVul-based dataset with a time-ordered split, plus a self-collected OOD set.
  - With balanced training, PDBERT has the best balanced accuracy among the five 125-220M models, 3.2-4.7 points above the others.
  - With imbalanced training, F1 on the reconstructed test set is 23.69 for PDBERT vs 11.48 for UniXcoder.
- **Independent check 2, negative** ([arXiv 2509.19117](https://arxiv.org/abs/2509.19117)). On [PV], PDBERT scores F1 19.50 ± 1.17 vs 20.69 ± 1.43 for UniXcoder, and AUPRC 13.38 vs 13.32.

**GraphCodeBERT (dataflow-aware pretraining) vs CodeBERT**
- Devign accuracy [CXG]: 64.02 vs 62.08 in the PDBERT paper ([arXiv 2402.00657](https://arxiv.org/abs/2402.00657)), and 62.85 vs 62.08 in the ContraBERT paper ([arXiv 2301.09072](https://arxiv.org/abs/2301.09072)).
- Big-Vul F1: 54.06 vs 54.48 ([arXiv 2402.00657](https://arxiv.org/abs/2402.00657)).
- ReVeal F1: 45.03 vs 44.27 ([arXiv 2402.00657](https://arxiv.org/abs/2402.00657)).

**Hybrids from 2024-2026**
- **Vul-LMGNNs** (Information Fusion 2025) ([arXiv 2404.14719](https://arxiv.org/abs/2404.14719)):
  - Design: a gated GNN over Joern-style CPGs with code-LM node initialization, online distillation, and late fusion with the LM by linear interpolation.
  - Results with the CodeT5-base variant:

    | Dataset | CodeT5-base (acc / F1) | Vul-LMGNNs (acc / F1) |
    |---|---|---|
    | Devign | 65.92 / 60.48 | 67.27 / 63.44 |
    | ReVeal | 90.94 / 44.56 | 91.68 / 53.09 |

  - The text I extracted says only that all models used identical dataset splits. It does not describe deduplication.
  - The GitHub link given in the paper (github.com/Vul-LMGNN/vul-LMGNN) returned HTTP 404 on 2026-12-02.
- **PLMGH** (headline already in the fusion note). New details ([arXiv 2604.25599](https://arxiv.org/abs/2604.25599)):
  - It uses *frozen* PLM features on AST graphs, so it says nothing about fine-tuned UniXcoder.
  - On Devign, hybrids and frozen PLMs reach "similar macro-F1 after tuning the decision threshold". AUPRC is where hybrids improve.
- **Abstract-only, numbers not extracted:**
  - DCVD (2026): two branches, one for control-dependency features and one for semantic features, joined by contrastive alignment and cross-attention, with function- and line-level supervision ([arXiv 2605.11015](https://arxiv.org/abs/2605.11015)).
  - VulGNN (2026): "almost on par with LLMs" while being 100x smaller ([arXiv 2603.29216](https://arxiv.org/abs/2603.29216)).

**Realistic-data reality checks**
- **PrimeVul [PV]** ([arXiv 2509.19117](https://arxiv.org/abs/2509.19117), whose ACM reference names the 48th ICSE, i.e. ICSE 2026):
  - Fine-tuned UniXcoder: F1 20.69, AUPRC 13.32.
  - Classifier on 23 syntactic code metrics: F1 20.32, AUPRC 13.80.
  - Devign and ReVeal GNNs: at most 17.8% F1 (±3.85).
  - SAST tools: at most 14.2%.
  - Random guessing: about 4.4%.
- **PrimeVul paper** ([arXiv 2403.18624](https://arxiv.org/abs/2403.18624)):
  - UniXcoder trained and tested on PrimeVul: F1 21.43, P-C 1.60%.
  - UniXcoder trained and tested on the paper's own Big-Vul setting: F1 65.46. Compare 95.11 for UniXcoder on [LV-BigVul] in the DeepDFA paper. Same model and dataset family, yet a roughly 30-point gap from differences in data processing and splits.
- **Real-Vul (TSE 2024)**, abstract only. Evaluated DeepWukong, LineVul, ReVeal and IVDetect on whole codebases ([arXiv 2407.03093](https://arxiv.org/abs/2407.03093)):
  - Precision drops by up to 95 points and F1 by up to 91 points.
  - An augmentation technique improves performance "by up to 30%".

### Inferences
- **Expected size of a graph view's gain.** On deduplicated Devign/ReVeal, adding a dataflow-graph view to the fine-tuned UniXcoder will most likely give a small gain: around +1-3 F1, or on the order of +0.01 AUC. DeepDFA's +1.35 F1 sits on a benchmark whose headroom is only about 5 F1. The cross-project (+1.35) and DbgBench results suggest the gain is larger where lexical shortcuts stop working. That is the user's renaming weak spot.
- **Why DeepDFA fits the user's weak spots.** It needs no identifiers, so it should be insensitive to renaming by construction. It is a graph over CFG nodes with no 512-token cap, so it is length-agnostic. Joern CPGs already exist locally, so integration is cheap. Watch for differences between the user's Joern version and v1.1.1072.
- **Integration detail that matters.** The measured gains came from *joint* training with a concatenated embedding, not from LR stacking of separately trained views. A separately trained DeepDFA probability stacked by the existing LR meta-learner will probably gain less. A fairer test is a cross-fitted DeepDFA+UniXcoder view.
- **What not to do.** Do not replace the fine-tuned UniXcoder with any standalone GNN: Devign GGNN, ReVeal, IVDetect, ReGVD, AMPLE or MAGNET. Their wins rest on weak transformer baselines, and on PrimeVul GNNs trail UniXcoder.
- **PDBERT as a cheap trial.** It is the same 125M RoBERTa architecture with the same 512 limit, so it is a drop-in backbone swap or extra fine-tuned view. Replication is mixed: +3-5 balanced-accuracy points in one study, slightly below UniXcoder on PrimeVul F1 in another.
- **Noise floor.** Seed-level F1 variability is about 2.9 SD. Single-seed claims under about 3 F1 points are within noise. The user's 5-repetition protocol is the right scale for judging any of these levers.

### Gaps
- I found no independent replication of DeepDFA, or of DeepDFA+UniXcoder, on Devign, ReVeal or PrimeVul. The DeepDFA paper reports F1/precision/recall only, not ROC-AUC or PR-AUC.
- I found no paper reporting ROC-AUC for GNN+UniXcoder vs UniXcoder on deduplicated Devign/ReVeal.
- MAGNET, DCVD and VulGNN numbers are abstract-only.
- LineVD and IVDetect numbers were not independently retrieved. LineVD's function-level result could not be reproduced by the DeepDFA authors.

---

## Q2. Long functions: slicing, hierarchical or statement-level encoders, sliding windows. Is there evidence of gains beyond 512 tokens?

### Takeaway
The direct evidence is thin, mostly on leaky Big-Vul, and none of it is stratified by function length. It all points the same way:
- **Truncation destroys signal and even injects label noise.** After 512-token truncation, 27% of PrimeVul vulnerable/patched pairs look identical to the model.
- **Using UniXcoder's native 1024 positions helped a lot in one study:** +6 to +9.6 F1 on Big-Vul.
- **Dependency-based slicing to fit 512 tokens** gave about +4% on PrimeVul paired test sets in one study.
- **A hierarchical chunk → statement transformer (StagedVulBERT)** claims +6.58% F1 on a random Big-Vul split.

No study reports AUC by function length. The user's length-bucketed AUC is already more granular than the literature.

### Cited Findings
- **UniXcoder's position limit.** Both `microsoft/unixcoder-base` and `unixcoder-base-nine` have `max_position_embeddings: 1026` (RoBERTa reserves 2 positions), so about **1024 usable tokens** without any architectural change ([HF config](https://huggingface.co/microsoft/unixcoder-base/raw/main/config.json)).
- **512 vs 1024 tokens** (VulGate, arXiv 2025), on the Big-Vul benchmark; the split for this table is not stated and Big-Vul leakage caveats apply ([arXiv 2508.16625](https://arxiv.org/abs/2508.16625)):

  | Model | 512 tokens F1 | 1024 tokens F1 |
  |---|---|---|
  | UniXcoder-Base | 84.68 (P 84.32, R 85.04) | 94.23 (P 97.28, R 91.37) |
  | UniXcoder-Base-Nine | 88.8 | 94.73 |

  - The 1024-token UniXcoder variants were fully fine-tuned; "all experiments were conducted on NVIDIA RTX 2080". The paper reports a batch size of 30 per GPU, and mentions mixed precision and quantization "where supported".
  - Caution: the 512-token baseline here (84.68) is far below UniXcoder on [LV-BigVul] in the DeepDFA paper (95.11). Splits and preprocessing differ.
- **Truncation creates label noise on PrimeVul** ([RevisitVD, AsiaCCS 2026](https://arxiv.org/abs/2507.16887)): "By analyzing 5,480 patch pairs in PrimeVul, we find that 1,473 pairs (27%) have this issue." The issue is that after truncation, the visible vulnerable and patched versions are identical but carry opposite labels.
- **Slicing to fit 512 tokens** ([RevisitVD](https://arxiv.org/abs/2507.16887)):
  - Method: SySeVR-inspired anchor lines (API calls, array use, pointer use, arithmetic). Bidirectional data- and control-dependence slicing with tree-climber. Slicing stops at the 512-token limit.
  - Result: fine-tuning CodeBERT, GraphCodeBERT, UniXcoder, PDBERT and CodeT5 on the sliced PrimeVul paired training set gave an "average performance improvement of 4%" on the paired test set. Per-model values are in a figure only.
- **Hierarchical encoder: StagedVulBERT (TSE 2024)** ([arXiv 2410.05766](https://arxiv.org/abs/2410.05766)):
  - CodeBERT-HLS splits the token sequence into 512-token segments, encodes each with a token transformer, pools tokens into statement vectors ("Token2Statement"), then runs a statement-level transformer. It supports maximum lengths of 512, 1024 or 2048 and adds a Masked Statement Prediction pretraining task.
  - Big-Vul, random 80/10/10 [RS]: F1 92.26, which the paper calls "a 6.58% improvement over the best-performing methods".
  - The best open-LLM baseline in the same paper, DeepSeek-Coder, scored 73.9 F1.
  - I found no public code link.
- **SparseCoder (2023 preprint), abstract only.** Sparse attention with learned token pruning handles inputs at least 2x longer than CodeBERT, RoBERTa or CodeT5. It is 4x faster, with less than 1% performance loss vs plain sparse attention. The abstract reports efficiency and sequence-length results, not VD-specific accuracy gains over full-attention models ([arXiv 2310.07109](https://arxiv.org/abs/2310.07109)).
- **CPG slicing plus an LLM classifier: LLMxCPG (USENIX Security 2025)** ([arXiv 2507.16585](https://arxiv.org/abs/2507.16585); code [qcri/llmxcpg](https://github.com/qcri/llmxcpg)):
  - Joern-based slices shrink code by 67.84-90.93% "while preserving vulnerability-relevant context".
  - It reports "15-40% improvements in F1-score" over baselines and robustness to syntactic modifications.
  - This is an LLM-sized pipeline, not a 125M encoder.
- **Withdrawn, do not use.** FocusVul ("context extraction... improving classification performance by 164.04%") was withdrawn by its author "due to fundamental errors in the methodology" ([arXiv 2505.17460](https://arxiv.org/abs/2505.17460)).
- **Length had little effect in Steenhoek et al.** In their difficulty model over 9 models on Devign, the length coefficient was near 0 ([arXiv 2212.08109](https://arxiv.org/abs/2212.08109)).
- **Length is itself a shortcut.** Fine-tuned LMs' PrimeVul predictions are correlated with, and causally shifted by, syntactic code metrics, including counts of lines and loops ([arXiv 2509.19117](https://arxiv.org/abs/2509.19117)).
- **PDBERT degrades only slightly with length.** Its dependency-prediction F1 declines a little with function size: control 99.91 → 99.23, data 97.59 → 94.31, from ≤10 LOC to >30 LOC ([arXiv 2402.00657](https://arxiv.org/abs/2402.00657)).

### Inferences
- **Cheapest, best-supported lever: re-fine-tune the cross-fitted UniXcoder view at 1024 tokens.**
  - It needs no architectural change.
  - It directly covers the 321-1024-token range, where the user's view AUC is 0.70, and part of the >512 bucket, where it is 0.63.
  - My compute estimate, not measured in any source: a 125M model at 1024 tokens costs roughly 2-3x the time and activation memory of 512 tokens. On a Kaggle T4 or P100 (16 GB) it should fit with fp16, gradient checkpointing, batch size 4-8 and gradient accumulation; VulGate did it on an RTX 2080.
  - Expected gain on deduplicated Devign is unknown. The +6 to +10 Big-Vul F1 is probably inflated by leakage and a weak 512 baseline.
- **Second lever: a Joern slice view for functions over 512 or 1024 tokens.** Slice around sink or anchor statements (SySeVR-style), fill up to the token limit, and use it only for long functions, either length-gated or as a separate stacked view. RevisitVD's ~+4% on PrimeVul pairs is the only evidence on a deduplicated dataset.
- **Third lever: chunk-and-pool or a hierarchical statement encoder.** Options are sliding windows with max or attention pooling, or StagedVulBERT-style token → statement encoding. These are experimental: there is no length-stratified VD evidence and StagedVulBERT's code is not public.
- **Fourth lever: a length-agnostic graph view such as DeepDFA (Q1).** It bypasses truncation entirely.
- **Diagnostic to separate causes.** Because length is also a spurious cue and long functions carry more label noise (27% of truncated PrimeVul pairs collide), part of the AUC drop with length may come from label ambiguity rather than missing tokens. Re-score the >512 bucket with the 1024-token model. If AUC stays near 0.63, truncation is not the main cause.

### Gaps
- No paper reports ROC-AUC stratified by function length on Devign, ReVeal or PrimeVul, with or without long-context handling.
- The 512 → 1024 gain has not been replicated on a deduplicated dataset.
- RevisitVD's "4%" is an average from a figure, and the metric is probably balanced accuracy.
- I found no specific VD paper evaluating sliding-window aggregation for *function-level* detection. The papers I found use sliding windows only for line-level localization.

---

## Q3. Reducing reliance on spurious lexical features (identifier normalization, causal learning, adversarial or contrastive training): in-distribution gains or only robustness?

### Takeaway
Fine-tuned encoders depend heavily on identifiers and API tokens:
- Replacing variable names with names that are frequent in the opposite class drops UniXcoder F1 0.63 → 0.52 on Devign and 0.38 → 0.18 on Big-Vul.
- Random renaming barely moves it.

The levers sort as follows:
- **Causal learning (CausalVul)** is the only method that reports in-distribution gains along with robustness: +2-5 F1 points on Devign [CXG] and +2-3 on Big-Vul. It is a single paper, the gains are F1 only, and the best of 6 settings is reported.
- **Augmentation with semantic-preserving transformations** mainly buys robustness to the *same* transformation family (Risse & Böhme).
- **Test-time identifier abstraction** costs about 1 balanced-accuracy point: FPR goes down, FNR goes up.
- **Contrastive pretraining on transformations (ContraBERT)** adds +0.5 to +2.1 accuracy on Devign.
- **Identifier-free dataflow (DeepDFA)** cuts the cross-project F1 drop from 9.6 to 1.9 points.

### Cited Findings
**CausalVul (Rahman et al., ICSE 2024)**
- Setup: Devign with the CodeXGLUE split [CXG]; Big-Vul with the LineVul partitions [LV-BigVul]; CodeBERT, GraphCodeBERT and UniXcoder; replication package on figshare ([arXiv 2310.07958](https://arxiv.org/abs/2310.07958)).
- **Variable-name perturbation (PerturbVar)**: replace names with the top-K most frequent names from the opposite class ([arXiv 2310.07958](https://arxiv.org/abs/2310.07958)):
  - UniXcoder Devign F1 0.63 → 0.52 (top-5) and Big-Vul 0.38 → 0.18.
  - Random renaming gives 0.63 on Devign (no change) and 0.36 on Big-Vul.
- **API-call dead code (PerturbAPI)** ([arXiv 2310.07958](https://arxiv.org/abs/2310.07958)):
  - Inserting dead code made of API calls drops UniXcoder Devign F1 0.63 → 0.34 and Big-Vul 0.38 → 0.11.
  - Random dead code gives 0.62 and 0.36.
- **In-distribution results (Table 5)**, F1 ([arXiv 2310.07958](https://arxiv.org/abs/2310.07958)):

  | Model | Devign: vanilla → best causal setting | Big-Vul: vanilla → best causal setting |
  |---|---|---|
  | UniXcoder | 0.64 → 0.68 | 0.39 → 0.41 |
  | CodeBERT | 0.61 → 0.66 | 0.38 → 0.41 |

  - Authors' summary: "2-5 percentage points" on Devign and 2-3 on Big-Vul.
  - The best value is picked among 6 settings: Var1, Var2, API1-3, Var+API.
- **Robustness and generalization** ([arXiv 2310.07958](https://arxiv.org/abs/2310.07958)):
  - Up to +62% (Devign) and +100% (Big-Vul) relative improvement on perturbed data.
  - In the cross-dataset generalization test, F1 stays in the 0.07-0.21 range.

**Risse & Böhme (USENIX Security 2024)**
- Setup: 11 semantic-preserving transformations; CodeXGLUE/Devign and the VulDeePecker dataset; UniXcoder, CoTexT, VulBERTa, PLBART, CodeBERT, GraphCodeBERT ([arXiv 2306.17193](https://arxiv.org/abs/2306.17193)).
- Results ([arXiv 2306.17193](https://arxiv.org/abs/2306.17193)):
  - Augmenting training with the *same* transformation as the test set restores 69.0% (accuracy) and 66.2% (F1) of the lost performance.
  - With a *different* transformation, the score drops on average by 0.032 accuracy (CodeXGLUE) and 0.059 F1 (VulDeePecker). That decrease is 30.2% and 77.5% larger than when training on unaugmented data, so the augmentation makes things worse.
  - On VulnPatchPairs (26.2k functions from CodeXGLUE/Devign, half of them patches), all 6 models were "worse than random".

**RevisitVD (AsiaCCS 2026)** ([arXiv 2507.16887](https://arxiv.org/abs/2507.16887))
- **Identifier abstraction at test time.** Joern replaces names with VAR0, PARAM0 and STRING0. FPR falls, FNR rises, and "the average balanced accuracy of PLMs drops by 1%".
- **Formatting mismatch.** Removing `\n` when it was present during training costs PDBERT about 6.9%.
- **Semantic-preserving transformations.** Negating a conditional branch costs about 15.8% on average.

**ALERT (ICSE 2022), abstract only** ([arXiv 2201.08698](https://arxiv.org/abs/2201.08698))
- Natural, renaming-style attacks succeed 53.62% of the time on CodeBERT and 76.95% on GraphCodeBERT for vulnerability prediction.
- Adversarial fine-tuning raised accuracy *on adversarial examples* by 87.59% and 92.32%. The abstract gives no effect on clean accuracy.

**ContraBERT (ICSE 2023): contrastive continued pretraining on 9 augmentation operators**
- Devign [CXG] accuracy ([arXiv 2301.09072](https://arxiv.org/abs/2301.09072)):

  | Base model | Baseline | ContraBERT | Contrastive-only variant |
  |---|---|---|---|
  | CodeBERT | 62.08 | 64.17 | 62.22 |
  | GraphCodeBERT | 62.85 | 63.32 | 58.82 |

**Semantic-preserving training augmentation (SecureComm 2024)**
- Seven natural rule-based transformations, for example splitting compound expressions ([arXiv 2410.00249](https://arxiv.org/abs/2410.00249)):
  - CodeBERT: +8.7% accuracy, +15.5% F1 (relative).
  - GraphCodeBERT: +10.1% accuracy, +23.6% F1 (relative).
  - Also tested on UniXcoder and PDBERT.
  - Beats SARD- and VGX-based augmentation by 14.0% accuracy and 51.1% F1.
- I did not verify the dataset or split.

**Identifier obfuscation with PLM-GNN hybrids (PLMGH)**
- Under identifier obfuscation on Devign, all model families drop. The F1 drop is "relatively uniform across hybrids and PLM-only baselines". Hybrids built on Qwen2.5-Coder-0.5B lose the least AUPRC ([arXiv 2604.25599](https://arxiv.org/abs/2604.25599)).

**Evidence that shortcuts are exploitable**
- **Word counts alone (Top Score, ISSTA 2025)** ([arXiv 2408.12986](https://arxiv.org/abs/2408.12986)). A gradient-boosting classifier on word counts:

  | Dataset | Word-count classifier | State of the art |
  |---|---|---|
  | Devign F1 | 0.62 | 0.68 |
  | Devign accuracy | 0.63 | 0.68 |
  | Big-Vul F1 | 0.86 | 0.96 |
  | DiverseVul F1 | 0.11 | 0.48 |

- **Code metrics on PrimeVul** ([arXiv 2509.19117](https://arxiv.org/abs/2509.19117)):
  - Concatenating 23 syntactic metrics to LM penultimate-layer embeddings changed F1 by **less than 0.14 points** (10 runs).
  - LM predictions shift in proportion when a metric's value is changed.

**Directing attention to bug semantics** ([arXiv 2311.04109](https://arxiv.org/abs/2311.04109))
- Annotating "potentially vulnerable statements" in the model input improved F1 in 11 of 16 settings (4 transformers × D2A, Devign, Big-Vul and ReVeal), by up to +9.57 F1.
- Alignment to those statements rose 36-232%.

**Fine-tuned decoder LLMs show the same failure** ([arXiv 2601.22655](https://arxiv.org/abs/2601.22655))
- They have high false-positive rates on vulnerable/patched pairs, degrade under semantic-preserving perturbations, and decide based on the textual gap between the two versions.
- Reasoning supervision reduces these symptoms but costs recall.

**Identifier-free structure**
- DeepDFA's cross-project F1 drop is −1.91, vs −9.58 for UniXcoder and −12.66 for LineVul (Q1) ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)).

### Inferences
- **Levers for the user's renaming sensitivity** (mean score shift 0.57), in order of cost:
  1. Train-time renaming augmentation that includes *frequency-adversarial* names (CausalVul's PerturbVar), not only random renaming. Random renaming is nearly harmless to these models, so augmenting with it teaches little. Expect a robustness gain and about 0 in-distribution change, per Risse & Böhme and RevisitVD.
  2. Canonical identifier abstraction (VAR_i / FUN_i) for the token-CNN and skeleton-CNN views. Expect about −1 point in-distribution (RevisitVD) but robustness by construction. Keep a raw-identifier UniXcoder view in the stack and let the meta-learner weight the views.
  3. CausalVul-style backdoor adjustment on the fine-tuned UniXcoder view: +2-5 F1 points claimed in-distribution, single paper.
  4. An identifier-free DeepDFA view (Q1).
- **Robustness vs in-distribution score.** These goals partly conflict, because identifiers carry real signal (FNR rises after abstraction). Most methods will show up on perturbed test sets rather than standard AUC. CausalVul's in-distribution claim is the exception and needs checking under the user's 5-repetition, deduplicated protocol.
- **A harder robustness test.** Frequency-adversarial renaming hurts far more than random renaming in CausalVul's tables. Reporting the score shift under it, alongside the current renaming test, would make the robustness evaluation more convincing.
- **Annotation as a signal.** Bug-semantics annotation (up to +9.57 F1) is a cheap way to inject Joern-derived signal into the fine-tuned view, for example by marking sink or pointer/array statements in the input.

### Gaps
- CausalVul has not been independently replicated. It reports F1 only, not AUC, and its best-of-6 selection may inflate the in-distribution gain.
- I found no study of the in-distribution ROC-AUC effect of identifier normalization *during training* for fine-tuned UniXcoder on deduplicated Devign/ReVeal.
- ALERT's clean-accuracy effect after adversarial fine-tuning was not retrieved (abstract only).
- I did not check the dataset/split behind the SecureComm 2024 augmentation gains.

---

## Q4. Paired and contrastive objectives on vulnerable/patched pairs: effects on standard and pairwise metrics

### Takeaway
On PrimeVul, the only controlled test, on UniXcoder, found that contrastive fine-tuning barely helps:
- Instance-level SimCSE-style contrastive learning (CLR): +0.30 F1.
- Class-aware contrastive learning (CA-CLR): +3.03 F1, with pairwise-correct predictions (P-C) rising from 1.60% to 2.30%. Random guessing scores 22.70%.
- Class weights: up to +4.85 F1, with false-negative rate at 0.5% FPR (VD-S) staying around 88-90%.

Elsewhere:
- **SVulD** (contrastive R-Drop training of UniXcoder on Big-Vul including fixed versions, random split) reports +23.5% relative F1 (0.272 → 0.336) and PR-AUC 0.233 → 0.270 over LineVul. Single paper.
- **LLM-generated counterfactual pairs** (VISION) report pairwise accuracy 4.5% → 95.8%, but only on the authors' own CWE-20 benchmark.

Pairwise metrics sit at the floor for every fine-tuned encoder. Function-level F1 mostly measures how often a model flags code, not whether it tells a vulnerability apart from its patch.

### Cited Findings
- **PrimeVul Table VII**, UniXcoder [PV] ([arXiv 2403.18624](https://arxiv.org/abs/2403.18624)):

  | Setting | F1 | P-C (%) | VD-S (%) |
  |---|---|---|---|
  | Classification only | 21.43 | 1.60 | 89.21 |
  | + CLR | 21.73 | 1.77 | 90.07 |
  | + CA-CLR | 24.46 | 2.30 | 90.50 |

  - CLR maximizes similarity between a sample and its dropout view and pushes apart random pairs. CA-CLR "will only minimize the similarity between samples with different labels".
  - Authors' verdict: "the performance change is still marginal".
- **PrimeVul Table VI, class weights** 1/5/20/30/40 (vulnerable:benign ratio is about 1:32) ([arXiv 2403.18624](https://arxiv.org/abs/2403.18624)):
  - F1: 21.43 / 25.29 / 24.26 / 24.49 / 26.28.
  - P-C: 1.60 / 1.77 / 0.89 / 2.13 / 1.42.
  - VD-S: 88.5-90.7.
  - Random-guess P-C is 22.70% (Table VIII).
- **SVulD (Ni et al., FSE 2023)** ([arXiv 2308.11237](https://arxiv.org/abs/2308.11237); code [vinci-grape/SVulD](https://github.com/vinci-grape/SVulD)):
  - Design: contrastive training of a UniXcoder semantic encoder. Positives are dropout views; R-Drop was the best of three pairing strategies (SimCL, SimDFE, R-Drop). Negatives are other functions in the batch.
  - Setup: Big-Vul including the fixed versions of vulnerable functions, random 80/10/10 split.

    | Method | F1 | PR-AUC |
    |---|---|---|
    | Devign GGNN | 0.200 | — |
    | ReVeal | 0.232 | — |
    | IVDetect | 0.231 | — |
    | LineVul | 0.272 | 0.233 |
    | SVulD | 0.336 | 0.270 |

  - Recall is lower than the Devign GGNN's (0.660).
  - Existing approaches wrongly flag 43.5-63.1% of the fixed functions as vulnerable.
- **VISION (AIES 2025)** ([arXiv 2508.18933](https://arxiv.org/abs/2508.18933); [AIES](https://ojs.aaai.org/index.php/AIES/article/view/36592)):
  - Design: an LLM generates counterfactuals (minimal edits, flipped label). A GNN is trained on the paired examples.
  - Results on CWE-20-CFA (27,556 real and counterfactual functions from the CWE-20 category):
    - Accuracy 51.8% → 97.8%.
    - Pairwise contrast accuracy 4.5% → 95.8%.
    - Worst-group accuracy 0.7% → 85.5%.
- **Standard training fails on pairs.** Models trained on standard data score below random on VulnPatchPairs ([arXiv 2306.17193](https://arxiv.org/abs/2306.17193)).
- **Protocol study (NeurIPS 2026 workshop)** ([arXiv 2609.32890](https://arxiv.org/abs/2609.32890)):
  - Function-level F1 tracks how often a model flags both functions in a pair (Spearman +0.86) and is nearly unrelated to pair correctness (+0.16).
  - On length-matched pairs, a *linear probe on hidden activations* ranks within pairs at 0.78, vs 0.64 for a tf-idf baseline and 0.5 for length. The generated verdict is near chance for 3 of 6 models.
- **Embedding-distance diagnostic (2026 preprint)** ([arXiv 2610.14296](https://arxiv.org/abs/2610.14296)):
  - On CodeBERT and Qwen2.5-Coder with paired data, false positives on patched code rise from 9.4% in the lowest-risk distance decile to 58.8% in the highest.
  - Whitened kNN distance flags out-of-distribution samples with AUROC 0.739.

### Inferences
- **Expected effect on Devign/ReVeal ROC-AUC.** Probably 0 to +3 F1, roughly +0.00 to +0.02 AUC. Class-aware contrastive learning beats instance-level SimCSE, which pushes apart same-class samples and works against classification.
- **For PrimeVul pairwise metrics.** The headroom is large: P-C is about 2% vs 22.7% for random guessing. A pair-aware loss is the natural next experiment, for example a margin ranking loss requiring score(vulnerable) > score(patched) within each pair, or training on counterfactual pairs. Its effect on an encoder is unmeasured.
- **Why unpaired AUC can miss pair signal.** The 0.78 linear-probe result suggests representations can contain pair-discriminative signal that function-level AUC hides. This fits the user's frozen Qwen2.5-Coder-0.5B view adding only +0.001 AUC: a frozen-embedding view might still help *paired* metrics. Reporting P-C/P-R on PrimeVul for each view would show this.
- **A cheap reliability feature.** The kNN distance of a test function to vulnerable training neighbours, measured in the fine-tuned UniXcoder's embedding space, can predict false positives on patched code. It is a candidate stacking feature or abstention signal.

### Gaps
- I found no study measuring a pairwise ranking loss for a UniXcoder-scale encoder with both standard AUC and P-C.
- SVulD and VISION are not replicated. VISION's test set contains counterfactuals produced by the same generation process as its training data, so it may overstate real-world pairwise gains.
- PrimeVul's contrastive results are single-seed as far as the table shows; no variance is reported.

---

## Q5. Heterogeneous ensembles and stacking (CodeBERT/GraphCodeBERT/UniXcoder/CodeT5+ and transformer+GNN): typical gains and how much diversity is needed

### Takeaway
Fine-tuned VD models disagree a lot:
- All 9 models agree on only 7% of Devign test examples, and the 5 transformers on 22%.
- 34.9% of predictions flip between random seeds.

Much of that disagreement is noise, though. Measured gains come from a view built on *different information*:
- DeepDFA's dataflow bitvectors added +1.35 to +3.55 F1 to UniXcoder even though DeepDFA alone was 27 F1 points weaker.
- Views that re-encode surface statistics add nothing: code metrics plus LM changed F1 by less than 0.14 points on PrimeVul, consistent with the user's own +0.001 AUC from frozen Qwen.

On PrimeVul, fine-tuned encoders from 125M to 7B all fall within about 4 F1 points of each other (17.1-21.4), which leaves little headroom for encoder-only ensembles. The fusion note's points still apply: stacking hurt F1 on imbalanced ReVeal in Sun et al. 2025, and boosting helped.

### Cited Findings
- **Diversity at the prediction level** ([arXiv 2212.08109](https://arxiv.org/abs/2212.08109)):
  - Agreement and seed-variability numbers are in Q1.
  - The authors conclude that low agreement means "a differential testing approach that compares across models as an oracle may have limited uses".
- **A weak-but-different view still helps** ([arXiv 2212.08108](https://arxiv.org/abs/2212.08108)):
  - DeepDFA alone: 68.26 F1. UniXcoder alone: 95.11 F1. Combined: 96.46, McNemar p = 5.35e-4.
  - The combination also improved cross-project F1 (+1.35) and DbgBench detection (0 → 9 of 17).
- **Late fusion of a GNN with an LM (Vul-LMGNNs)**, via linear interpolation plus online distillation ([arXiv 2404.14719](https://arxiv.org/abs/2404.14719)):
  - Devign: +1.35 accuracy and +2.96 F1 over CodeT5-base.
  - ReVeal: +8.53 F1.
  - Split details not stated beyond "identical" splits.
- **Overlapping information gives no gain.** Adding 23 code metrics to LM embeddings gave less than 0.14 F1 points, "substantially smaller than the variance observed between two independently trained instances of the same model" ([arXiv 2509.19117](https://arxiv.org/abs/2509.19117)).
- **Encoders cluster tightly on PrimeVul [PV]:**
  - PrimeVul paper, F1 ([arXiv 2403.18624](https://arxiv.org/abs/2403.18624)): CodeT5 19.7, CodeBERT 20.86, UniXcoder 21.43, StarCoder2-7B 18.05, CodeGen2.5-7B 19.61.
  - Code-metrics paper ([arXiv 2509.19117](https://arxiv.org/abs/2509.19117)):

    | Model | F1 | AUPRC |
    |---|---|---|
    | UniXcoder | 20.69 | 13.32 |
    | PDBERT | 19.50 | 13.38 |
    | CodeGen2.5 | 18.57 | 13.22 |
    | LineVul | 18.48 | 11.68 |
    | StarCoder2 | 17.09 | 12.46 |

- **Cross-references to the fusion note** (not repeated here): EnStack (about +3.5 accuracy on Draper VDISC), Sun et al. 2025 (stacking and bagging below baseline F1 on ReVeal; boosting +34.38% relative recall), PLMGH (hybrids improve AUPRC over frozen PLMs).

### Inferences
- **Rule of thumb from these results.** Add views whose *input* differs:
  - a dataflow or CFG graph;
  - Joern slices;
  - a 1024-token or chunked encoding of long functions;
  - pair- or causal-trained objectives.

  Another encoder over the same 512 tokens adds little. The user's stack already has frozen UniXcoder plus fine-tuned UniXcoder. Adding fine-tuned CodeBERT, GraphCodeBERT or CodeT5 views will most likely add no more than about +0.01 AUC; that is my inference from the tight PrimeVul clustering and the code-metrics result.
- **Seed averaging is the cheapest variance lever.** 34.9% of predictions flip between seeds, so averaging the fine-tuned UniXcoder view over 3-5 seeds inside each cross-fitting fold should help. Its cost is linear in GPU hours.
- **Joint training vs LR stacking.** If a DeepDFA view is added, try both: (a) separately trained and LR-stacked, which preserves cross-fitting, and (b) jointly trained DeepDFA+UniXcoder used as one cross-fitted view, which is how the measured gain was obtained.
- **Check before adding a view.** Use the conditional-signal diagnostics from the fusion note: AUC of the candidate within p_hat deciles, and P(candidate right | prefilter wrong).

### Gaps
- I found no paper measuring ROC-AUC gains from stacking *fine-tuned* heterogeneous encoders (CodeBERT, GraphCodeBERT, UniXcoder, CodeT5+) on deduplicated Devign, ReVeal or PrimeVul.
- No VD paper links a diversity measure (Q-statistic, double-fault) to ensemble gain.
- A 2026 ETASR study of majority voting over CodeBERT, GraphCodeBERT and CodeT5 on Devign appeared in search, but I did not read the full text, so its numbers are not reported here.

---

## Q6. Context beyond the function (callers/callees, file or repository features, commit/project metadata): measured gains for the classifier

### Takeaway
Function-level labels are often undecidable without context:
- More than 90% of sampled functions need context.
- Only 39-65% of functions labelled vulnerable truly contain a vulnerability.

Even so, *raw* caller/callee code does not help fine-tuned encoders:
- UniXcoder accuracy on balanced, paired PrimeVul fell 56.65% → 54.22% with raw context appended.
- VulEval found that **oracle** vulnerability-related dependencies improve fine-tuned models by +4.91% F1 on average. *Retrieved* dependencies help little and do not help under a time split.

Gains so far require context selection and summarization plus LLM reasoning (CPRVul, built on fine-tuned 7B/32B LLMs). I found no evidence that project or commit metadata features help a function-level classifier.

### Cited Findings
- **Top Score (ISSTA 2025)** ([arXiv 2408.12986](https://arxiv.org/abs/2408.12986)):
  - "the vulnerability of a function cannot be decided without further context for more than 90% of functions".
  - Of 100 sampled functions labelled vulnerable per dataset, only Devign 47%, Big-Vul 39% and DiverseVul 65% actually contain security vulnerabilities.
- **VulEval** (2024 preprint; 4,196 CVEs, 232,239 functions, 4,699 repositories; random and time splits) ([arXiv 2404.15596](https://arxiv.org/abs/2404.15596)):
  - "Upper" strategy (oracle vulnerability-related dependencies as input): fine-tuned methods improved in 5 of 6 cases. Excluding PILOT, the average gains were +7.43% precision, +3.38% recall, +4.91% F1 and +5.24% MCC.
  - With dependencies predicted by the best retriever, gains are not large, and the best time-split retriever "is not effective".
  - Fine-tuned methods degrade under the time split.
- **CPRVul (2026 preprint)**, balanced paired PrimeVul, TitanVul and CleanVul, accuracy as the main metric ([arXiv 2602.06751](https://arxiv.org/abs/2602.06751)):
  - Function body vs function plus raw callers, callees and globals:

    | Model | Dataset | Function body | + raw context |
    |---|---|---|---|
    | UniXcoder | PrimeVul | 56.65 | 54.22 |
    | UniXcoder | TitanVul | 63.68 | 62.87 |
    | UniXcoder | CleanVul | 58.24 | 55.22 |
    | CodeBERT | CleanVul | 55.67 | 52.47 |

  - F1 sometimes rose with raw context, but "accompanied by a decrease in accuracy, indicating a shift in prediction bias".
  - The full CPRVul pipeline (CPG context extraction, GPT-4.1 profiling and selection, reasoning traces, fine-tuned Qwen2.5-Coder 7B/32B) reaches 64.94-73.76% accuracy vs 56.65-63.68% for UniXcoder, and 67.78% on PrimeVul.
  - Ablation: "neither raw context nor processed context alone benefits strong code models".
- **Multi-function slices.** LLMxCPG targets vulnerabilities spanning multiple functions, using Joern slices and LLMs ([arXiv 2507.16585](https://arxiv.org/abs/2507.16585)).
- **Commit and project metadata.** The PrimeVul paper's discussion calls for "other contexts (such as interprocedural data...)" and notes that PrimeVul ties samples to commits ([arXiv 2403.18624](https://arxiv.org/abs/2403.18624)). I found no experiment that uses commit or project metadata as classifier features.

### Inferences
- **Raw context is a bad fit for a 125M encoder.** With a 512-1024-token window, appended raw context is likely harmful, and it competes for tokens with the function body, which is already the user's weak spot. If context is used, compress it to a few features or short summaries:
  - whether callees validate bounds or null, or free memory;
  - number of callers;
  - whether callers check the parameters;
  - Joern-derived taint reachability to a sink.

  Feed these as extra numeric features to the stack, or as a compact appended summary.
- **Metadata as features is risky.** Project identity (FFmpeg vs QEMU in Devign; Chromium vs Debian in ReVeal) is a likely spurious cue under random splits and could inflate in-distribution scores. Treat metadata features cautiously, and test them cross-project.

### Gaps
- I found no function-level study on Devign, ReVeal or PrimeVul that uses project-level or commit-message features in the classifier itself (not just-in-time commit classification).
- VulEval's positive result relies on oracle dependencies. Realistic retrieval gains are small or absent under the time split.
- The realistic context gains (CPRVul) rely on GPT-4.1-generated data and 7B/32B fine-tuning. Fine-tuning at that size does not fit the user's 16 GB GPUs without QLoRA-style compromises, and I found no reports at that budget.

---

## Q7. Per-lever summary: expected gain, datasets and protocol, 16 GB compute, code availability

### Takeaway
The levers best matched to the two weak spots, ranked by evidence quality divided by cost:
1. **Re-fine-tune UniXcoder at 1024 tokens** (long functions). Native 1026 positions; one study shows +6 to +10 F1 on Big-Vul. Cheapest.
2. **Joern-based dependency slices for long functions** (long functions; about +4% on PrimeVul pairs).
3. **DeepDFA as an identifier-free, length-agnostic graph view**, ideally trained jointly with UniXcoder (both weak spots; +1.35 to +3.55 F1 on Big-Vul, plus large out-of-distribution and DbgBench gains). Code is public and training is cheap.
4. **Frequency-adversarial renaming augmentation or CausalVul** (renaming; +2-5 F1 in-distribution in one paper, mainly robustness).

These levers are weak or unproven for gains on ranking metrics:
- encoder-only ensembles;
- instance-level contrastive learning;
- class weights;
- raw context;
- code-metric features;
- standalone GNNs.

Every lever is either single-paper or replicated only on leaky benchmarks. None reports ROC-AUC on deduplicated Devign or ReVeal.

### Cited Findings
| Lever | Best evidence (dataset, protocol) | Gain vs fine-tuned transformer, same protocol | Replicated? | Weak spot targeted | 16 GB feasibility (cost) | Code |
|---|---|---|---|---|---|---|
| UniXcoder at 1024 tokens | Big-Vul, split not stated ([VulGate](https://arxiv.org/abs/2508.16625)) | F1 84.68 → 94.23 (Base); 88.8 → 94.73 (Base-Nine) | No | Long | Yes: full fine-tune on an RTX 2080 per the paper; native 1026 positions ([HF config](https://huggingface.co/microsoft/unixcoder-base/raw/main/config.json)) | Standard HF |
| Dependency slicing to 512 | PrimeVul paired [PV] ([RevisitVD](https://arxiv.org/abs/2507.16887)) | About +4% average over 5 PLMs | No | Long | Yes; slicing preprocessing (tree-climber; Joern possible) | Not verified |
| Hierarchical chunk → statement encoder | Big-Vul [RS 80/10/10] ([StagedVulBERT](https://arxiv.org/abs/2410.05766)) | F1 92.26, +6.58% vs best | No | Long | Probably (two CodeBERT-size stacks) | Not found |
| DeepDFA, joint with UniXcoder | [LV-BigVul]; Big-Vul cross-project; DbgBench ([DeepDFA](https://arxiv.org/abs/2212.08108)) | +1.35 F1 (UniXcoder); +3.17 (LineVul); +3.55 mixed / +1.35 cross-project; DbgBench 0 → 9 of 17 | No (authors only) | Long + renaming | DeepDFA alone 9 min, 40M MACs; joint 13h22m on a 3090 for about 150k functions | [GitHub](https://github.com/ISU-PAAL/DeepDFA) |
| Standalone GNN (AMPLE, MAGNET) | FFmpeg+Qemu, ReVeal [RS 8:1:1] ([AMPLE](https://arxiv.org/abs/2302.04675), [MAGNET](https://arxiv.org/abs/2212.14274)) | AMPLE vs LineVul F1: +10.4 (66.94 vs 56.54), +3.7 (48.48 vs 44.79); weak baseline | No; GNNs at most 17.8 F1 on PrimeVul ([2509.19117](https://arxiv.org/abs/2509.19117)) | — | Small models | [AMPLE](https://github.com/AMPLE001/AMPLE), [MAGNET](https://github.com/xmwenxincheng/MAGNET) |
| PDBERT backbone | ReVeal/Big-Vul [RS], Devign [CXG] ([PDBERT](https://arxiv.org/abs/2402.00657)) | vs the strongest re-run baseline: +3.35 F1 ReVeal and +3.59 accuracy Devign (vs GraphCodeBERT); +4.93 F1 Big-Vul (vs CodeBERT) | Mixed: +3.2-4.7 balanced accuracy ([RevisitVD](https://arxiv.org/abs/2507.16887)); −1.2 F1 vs UniXcoder on PrimeVul ([2509.19117](https://arxiv.org/abs/2509.19117)) | (dependencies) | Yes (125M, 512 tokens) | Checkpoint used by two other groups; repo not verified |
| CausalVul | Devign [CXG], Big-Vul [LV-BigVul] ([CausalVul](https://arxiv.org/abs/2310.07958)) | +2-5 F1 points Devign, +2-3 Big-Vul (best of 6 settings); robustness up to +62% / +100% relative | No | Renaming / API | Yes; wraps an existing encoder (extra training passes) | figshare |
| Same-family transformation augmentation | CodeXGLUE, VulDeePecker ([Risse & Böhme](https://arxiv.org/abs/2306.17193)); unverified dataset ([SecureComm](https://arxiv.org/abs/2410.00249)) | Restores 66-69% of perturbation loss, no transfer across transformation families; claimed +8.7-10.1% relative accuracy in-distribution | Partly (robustness consistent; in-distribution claim single) | Renaming | Yes (more training data) | — |
| Identifier abstraction (VAR_i) | Reconstructed PrimeVul ([RevisitVD](https://arxiv.org/abs/2507.16887)) | About −1 balanced-accuracy point (test-time only); lower FPR, higher FNR | No | Renaming | Trivial (Joern) | — |
| Contrastive continued pretraining (ContraBERT) | Devign [CXG] ([ContraBERT](https://arxiv.org/abs/2301.09072)) | +2.09 accuracy (CodeBERT), +0.47 (GraphCodeBERT) | No | Renaming | Continued pretraining is costly; checkpoints not verified | Not verified |
| Contrastive fine-tuning (CLR / CA-CLR) | PrimeVul [PV] ([PrimeVul](https://arxiv.org/abs/2403.18624)) | +0.30 / +3.03 F1; P-C +0.17 / +0.70 points | No | Pairs | Yes | — |
| SVulD (R-Drop contrastive, UniXcoder) | Big-Vul with fixed versions [RS 80/10/10] ([SVulD](https://arxiv.org/abs/2308.11237)) | F1 0.272 → 0.336; PR-AUC 0.233 → 0.270 vs LineVul | No | Pairs / lexical look-alikes | Yes | [GitHub](https://github.com/vinci-grape/SVulD) |
| Counterfactual pairs (VISION) | CWE-20-CFA, own benchmark ([VISION](https://arxiv.org/abs/2508.18933)) | Pairwise accuracy 4.5 → 95.8 | No | Pairs / lexical | GNN is cheap; LLM generation cost | Not verified |
| Bug-semantics input annotation | D2A, Devign, Big-Vul, ReVeal ([2311.04109](https://arxiv.org/abs/2311.04109)) | Up to +9.57 F1; positive in 11 of 16 settings | No | Lexical (attention to vulnerable statements) | Yes | figshare |
| Class weights | PrimeVul [PV] ([PrimeVul](https://arxiv.org/abs/2403.18624)) | Up to +4.85 F1; VD-S about 88-90%; P-C flat | No | — | Trivial | — |
| Raw inter-procedural context | Paired PrimeVul, TitanVul, CleanVul ([CPRVul](https://arxiv.org/abs/2602.06751)); VulEval ([2404.15596](https://arxiv.org/abs/2404.15596)) | Raw context: −0.5 to −3.2 accuracy points (CodeBERT and UniXcoder); +4.91% F1 with *oracle* dependencies only | Consistent across 2 papers | Context | Raw context costs tokens | VulEval data |
| Code-metric features + LM | PrimeVul [PV] ([2509.19117](https://arxiv.org/abs/2509.19117)) | < 0.14 F1 points | — | — | Trivial | — |
| Encoder-only heterogeneous ensemble | PrimeVul encoders within about 4 F1 points ([PrimeVul](https://arxiv.org/abs/2403.18624); [2509.19117](https://arxiv.org/abs/2509.19117)); fusion note for EnStack and Sun et al. | No deduplicated AUC evidence | — | — | 1x fine-tune cost per extra view | — |

### Inferences
- **A Kaggle budget plan.** This is my estimate; none of it comes from sources. Assume about 30 GPU-hours a week on Kaggle and UniXcoder fine-tuning on Devign (about 22k training functions) taking a few GPU-hours per run at 512 tokens on a T4.
  - A 1024-token run will take roughly 2-3x that.
  - Fully cross-fitting the view (5 folds × 5 repetitions) at 1024 tokens is the main cost.
  - Prototype on 1 repetition first, report AUC per length bucket, and run the full protocol only if the >512 bucket improves.
  - DeepDFA training is negligible. Joern preprocessing is CPU-bound, and the user already has CPGs.
- **Order of experiments**, chosen to isolate each lever's contribution to the two weak spots:
  1. UniXcoder-1024 view, reported per length bucket.
  2. Length-gated slice view.
  3. DeepDFA view, LR-stacked, then jointly trained with UniXcoder.
  4. Frequency-adversarial renaming augmentation for the token and skeleton CNN views, or CausalVul on the UniXcoder view, measured with both the renaming score-shift test and AUC.
  5. Optionally, for PrimeVul, a pair-aware ranking loss evaluated with P-C.
- **Expected sizes of gain.** Realistic gains on deduplicated data are probably about +0.01-0.03 AUC per lever. Papers whose large gains rest on random Big-Vul splits (F1 > 90) should not be taken as estimates for the user's protocol.

### Gaps
- No lever in this table has a ROC-AUC result on deduplicated Devign or ReVeal under repeated runs. All size estimates for the user's protocol are extrapolations.
- I could not verify code availability for RevisitVD's slicer, StagedVulBERT, VISION or the ContraBERT checkpoints. The Vul-LMGNNs repository link returned 404 on 2026-12-02.
- Compute figures for Kaggle T4/P100 are my estimates. The papers report only RTX 3090 timings (DeepDFA) and RTX 2080 feasibility (VulGate).
