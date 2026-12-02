# Fine-tuned code LLMs as the primary C/C++ function-level vulnerability detector (2024-2026): gains over encoders, formulations, long functions and 16 GB recipes

Scope note: this extends `research_notes/Cải thiện tầng LLM VulGuard/finetuned_llm_methods.md`. That note already covers VulLLM, MSIVD, R2Vul, ReVD, VulnLLM-R, VULPO, GRPO-VD, the PrimeVul baseline table and the "Right Verdict, Right Reason?" study, so their numbers are not repeated here except where a new source verifies or contradicts them. "Same split" means the paper trained and tested the LLM and the encoder on identical data. Numbers are the authors' own unless stated. "Encoder" means CodeBERT/UniXcoder/CodeT5-class models (about 125-220M parameters).

## Q1. How do fine-tuned code LLMs compare with fine-tuned UniXcoder/CodeBERT/CodeT5 on the same split (Devign, ReVeal, BigVul, PrimeVul), including deduplicated, realistic and paired splits?

### Takeaway
With the function body as the only input, LoRA/QLoRA-tuned 7B-34B decoders do not reliably beat a fine-tuned UniXcoder. Independent same-split studies put them 4-15 F1 points below UniXcoder on Devign/ReVeal random splits. On PrimeVul (time split) they land within about ±2 F1 and ±0.02 ROC-AUC of UniXcoder, which itself barely beats code-metric, TF-IDF and even length-only baselines. The only clear same-split win on a realistic paired split was +6.05 accuracy points for a 7B on paired PrimeVul. That model also received inter-procedural context and GPT-4.1 rationales, which Devign/ReVeal cannot supply.

### Cited Findings

#### Devign and ReVeal, same split (Jiang et al., arXiv 2412.18260 v2, Jan 2025)
- **Setup**
  - Split: random 8:1:1 per subset. "Short" means <512 Llama-3 tokens and "long" means 512-1,024; functions over 1,024 tokens were excluded.
  - LLM tuning: LoRA r=16, α=32, on q/k/v/o, lr 1e-4, 5 epochs, on one L20 48 GB.
  - F1 below; encoders could not be run on long samples because of their 512-token limit.

  [Jiang et al.](https://arxiv.org/html/2412.18260v2)

  | Model | Devign short F1 | Devign long F1 | ReVeal short F1 | ReVeal long F1 |
  |---|---|---|---|---|
  | UniXcoder (126M) | 65.27 | n/a | 38.89 | n/a |
  | CodeBERT | 54.39 | n/a | 35.92 | n/a |
  | Llama-2-7B | 47.86 | 51.90 | 11.27 | 36.36 |
  | CodeLlama-7B | 56.64 | 45.22 | 11.19 | 39.02 |
  | Llama-3-8B | 54.99 | 58.71 | 23.78 | 25.00 |
  | Llama-3.1-8B | 61.49 | 56.02 | 20.24 | 17.24 |
  | Devign (GNN) | 60.49 | 58.46 | 17.05 | 5.71 |
- **Authors' conclusions:** CodeBERT and UniXcoder generally beat the LLMs on short samples, mainly through higher recall. LLMs had lower FPR and could handle the long samples the encoders could not run on. — [Jiang et al.](https://arxiv.org/html/2412.18260v2)
- **Unexplained anomaly:** on BigVul short samples the LLMs scored F1 81.48-87.00 while UniXcoder scored 11.76 (accuracy 95.80). This conflicts with UniXcoder reaching about 0.94 F1 on BigVul elsewhere. — [Jiang et al.](https://arxiv.org/html/2412.18260v2); contradicted by [Ouchebara & Dupont](https://arxiv.org/pdf/2512.09006)

#### Devign and ReVeal, 7B-15B QLoRA classifiers (Sun et al., arXiv 2509.12629, Sep 2025)
- **Setup:** a classification head on the LLM hidden state, QLoRA r=8, α=32, up to 10 epochs with the best validation checkpoint kept, random 8:1:1 split, 4×A100-40GB. — [Sun et al.](https://arxiv.org/pdf/2509.12629)

  | Model | Devign Acc / F1 | ReVeal Acc / F1 |
  |---|---|---|
  | CodeLlama-7B | 59.98 / 60.57 | 88.96 / 35.14 |
  | DeepSeek-Coder-6.7B | 59.46 / 60.45 | 89.93 / 33.62 |
  | CodeQwen1.5-7B | 58.27 / 59.77 | 88.57 / 34.01 |
  | CodeLlama-13B | 60.05 / 61.09 | 88.57 / 35.00 |
  | StarCoder2-15B | 60.55 / 60.91 | 88.57 / 35.19 |
- The paper has no encoder baseline. The authors describe these models as "averaging around 60.8%" F1 on Devign. — [Sun et al.](https://arxiv.org/pdf/2509.12629)

#### PrimeVul (time split), function-only input
- **Weissberg et al. (ICSE 2026).** Evaluated on a stratified 2,000-sample subset of the PrimeVul test split, 10 runs, all models fine-tuned for 10 epochs. — [Weissberg et al.](https://arxiv.org/pdf/2509.19117)

  | Model | F1 | AUPRC |
  |---|---|---|
  | UniXcoder | 20.69 ± 1.43 | 13.32 |
  | PDBERT | 19.50 | 13.38 |
  | CodeGen2.5-7B | 18.57 ± 0.54 | 13.22 |
  | LineVul | 18.48 | 11.68 |
  | StarCoder2-7B | 17.09 ± 0.41 | 12.46 |
  | 23 syntactic code metrics (AutoML, 6.78M params) | 20.32 ± 0.59 | 13.80 |
  | GPT-4o | 5.31 | – |
  | Random | 4.42 | – |

- **Li et al., "Revisiting Pre-trained Language Models for VD" (arXiv 2507.16887 v3, AsiaCCS '26).** — [Li et al.](https://arxiv.org/html/2507.16887v3)
  - Data: PrimeVul reconstructed with CWE-grouped, date-sorted 8:1:1 splits, plus a post-cutoff self-collected test set of 25,536 functions (646 vulnerable, commits Oct 2023-Oct 2024).
  - Tuning: encoders fully fine-tuned; 9 LLMs with LoRA r=64, α=16 on all linear layers, lr 2e-5, 10 epochs, batch 32.
  - Balanced accuracy / F1 on the self-collected set:

    | Model | Balanced acc | F1 |
    |---|---|---|
    | PDBERT | 71.27 | 14.18 |
    | DeepSeek-Coder-33B | 70.48 | 12.03 |
    | CodeLlama-7B | 69.51 | 11.63 |
    | DeepSeek-Coder-6.7B | 68.99 | 11.02 |
    | UniXcoder | 68.61 | 11.87 |
    | CodeLlama-13B | 68.36 | 11.89 |
    | CodeBERT | 67.02 | 12.77 |
    | CodeLlama-34B | 65.67 | 11.09 |
    | WizardCoder-15B | 65.45 | 10.74 |
- PDBERT (125M, pre-trained on program-analysis tasks) "significantly outperform[s]" most PLMs pre-trained or fine-tuned on large code corpora, such as CodeLlama. Scaling is inconsistent: CodeLlama shows a recall "breakdown". Fine-tuned models beat prompted ones by about 14% overall. — [Li et al.](https://arxiv.org/html/2507.16887v3)
- Under semantic-preserving transformations UniXcoder dropped only 0.1% on average; conditional-branch negation caused the largest average drop across PLMs (15.8%). — [Li et al.](https://arxiv.org/html/2507.16887v3)
- **Ouchebara & Dupont (arXiv 2512.09006, Dec 2025).** — [Ouchebara & Dupont](https://arxiv.org/pdf/2512.09006)
  - Setup: Llama-3.1-8B with QLoRA on the original PrimeVul split, balanced by random undersampling; single split, no confidence intervals.
  - ROC-AUC: UniXcoder (full fine-tuning) 0.842, CodeBERT 0.836, Llama-3.1-8B base with a classification head 0.820. Adding test-time fine-tuning on 6 retrieved neighbours ("double fine-tuning") brought it to 0.842.
  - Average F1: UniXcoder 0.770 vs 0.740 (Llama head) and 0.770 (double).
- **Bian et al., CFVul (arXiv 2611.24489, Nov 2026), PrimeVul test set, overall ROC-AUC / F1.** — [Bian et al.](https://arxiv.org/pdf/2611.24489)

  | Model | ROC-AUC | F1 |
  |---|---|---|
  | Length only (no code) | 0.813 | 0.206 |
  | TF-IDF + logistic regression | 0.848 | 0.266 |
  | CodeBERT | 0.836 | 0.225 |
  | UniXcoder | 0.826 | 0.229 |
  | GraphCodeBERT | 0.834 | 0.223 |
  | CodeT5 | 0.837 | 0.226 |
  | SVulD (UniXcoder, contrastive on fix pairs) | 0.850-0.851 | 0.255-0.258 |

#### Paired, balanced PrimeVul with extra context (CPRVUL, arXiv 2602.06751, Feb 2026)
- **Data:** balanced paired data restricted to target functions ≤1,024 tokens: PrimeVul 5,508 samples, TitanVul 13,038, CleanVul 4,348. — [CPRVUL](https://arxiv.org/pdf/2602.06751)
- **Model and training:** Qwen2.5-Coder-7B/32B, LoRA r=256, α=512 on all linear layers, 5 epochs, on H100s. — [CPRVUL](https://arxiv.org/pdf/2602.06751)
  - Training rationales were generated by GPT-4.1 from the code, CVE description, CWE, commit message and fix diff.
  - At inference the model sees the target function plus ranked callers, callees and globals.
- **PrimeVul results (Acc / F1):** — [CPRVUL](https://arxiv.org/pdf/2602.06751)

  | Model | Acc / F1 |
  |---|---|
  | UniXcoder | 56.65 / 61.55 |
  | CodeBERT | 53.21 / 55.62 |
  | GPT-4.1 (zero-shot) | 51.90 / 63.39 |
  | CPRVUL-7B | 62.70 / 67.19 |
  | CPRVUL-32B | 67.78 / 67.93 |
  | LLMxCPG (re-run by the CPRVUL authors) | 50.36 / 41.87 |

#### Paired data without context ("The Semantic Trap", arXiv 2601.22655, Jan 2026)
- **Setup:** five 7-8B LLMs (Qwen3-8B, Qwen2.5-Coder-7B, Llama-3.1-8B, DeepSeek-LLM-7B, DeepSeek-Coder-6.7B) with LoRA r=8, α=32, 3 epochs. Training data merged DiverseVul + PrimeVul + CVEfixes (C/C++) with a 9:1 split. — [Semantic Trap](https://arxiv.org/html/2601.22655v1)
- **Trained and tested on vulnerable-vs-patched pairs (V2P):** accuracy 54.07-58.79, F1 60.00-67.61. — [Semantic Trap](https://arxiv.org/html/2601.22655v1)
- **Trained on vulnerable vs random normal functions (V2N):** F1 80.62-83.66 on V2N, but FPR 86.97-94.10 when tested on V2P. — [Semantic Trap](https://arxiv.org/html/2601.22655v1)
- The paper has no encoder baseline. The authors conclude that fine-tuned LLMs learn "functional patterns" rather than root causes. — [Semantic Trap](https://arxiv.org/html/2601.22655v1)

#### BigVul (random split, saturated)
- **Safdar et al. (arXiv 2508.16625), RTX 2080.** UniXcoder-Base 84.68 F1 at 512 tokens → 94.23 at 1,024; CodeBERT 91; CodeGPT-2 (1,024) 90.45; CodeLlama-7B with LoRA (1,024) 79.73. — [Safdar et al.](https://arxiv.org/pdf/2508.16625)
- **Ouchebara & Dupont, balanced BigVul ROC-AUC:** CodeBERT 0.981, UniXcoder 0.984, Llama-3.1-8B head 0.991, double fine-tuning 0.997. — [Ouchebara & Dupont](https://arxiv.org/pdf/2512.09006)

#### Java reference (Shestov et al., arXiv 2401.17010 v5)
- WizardCoder (13B+) with LoRA r=8, α=32, against ContraBERT (ROC-AUC / F1): — [Shestov et al.](https://arxiv.org/html/2401.17010v5)
  - Balanced set (1,334 functions): 0.69 / 0.71 vs 0.66 / 0.68.
  - Imbalanced set (22,945 functions, 1:34): 0.86 / 0.27 vs 0.85 / 0.22.

### Inferences
- **Expected gap for function-only fine-tuned LLMs vs fine-tuned UniXcoder on comparable splits:**

  | Dataset | Gap vs UniXcoder | Basis |
  |---|---|---|
  | Devign | F1 −8.6 to −3.8 | Jiang |
  | Devign | about −5 F1 | Sun's 59.8-61.1 F1 vs UniXcoder's 65-66 elsewhere |
  | ReVeal | about −15 F1 | Jiang |
  | PrimeVul | F1 −2 to −3.6 | Weissberg |
  | PrimeVul | ROC-AUC −0.022 to 0 | Ouchebara |
  | Java | ROC-AUC +0.01 to +0.03 | Shestov |

- VulLLM's +1.8 and +5.6 Devign F1 (earlier note) is the outlier, and it used GPT-4 rationales and multi-task data.
- Net: swapping UniXcoder for a 7B classifier is expected to move ROC-AUC by about −0.02 to +0.02. That is far below the +0.05-0.10 that would clearly lift v2 above v1.
- **PrimeVul AUC is a weak yardstick.** In Bian et al., length alone reaches 0.813 ROC-AUC and TF-IDF+LR reaches 0.848 (F1 0.266).
  - The user's v2 PrimeVul ROC-AUC 0.862 / F1 0.214 sits in the same band, though on a different split, so the numbers are not directly comparable.
  - A heavier LLM view is unlikely to move PrimeVul AUC by more than about 0.01-0.02.
- **All positive results on realistic splits add information beyond the function body:** callers, callees and globals, plus teacher rationales built from CVE text and the fix diff. Devign/ReVeal lack this unless the repositories are re-mined, so CPRVUL's +6 points should not be expected there.
- The 7-15B Devign F1 band (59.8-61.5 in Sun and Jiang) is below the user's v2 Devign F1 0.670, which was measured on a deduplicated split with a different protocol.

### Gaps
- No paper reports ROC-AUC or PR-AUC for a fine-tuned LLM on Devign or ReVeal. All Devign/ReVeal LLM numbers found are F1 or accuracy on random splits.
- No same-split C/C++ comparison was found for:
  - Qwen2.5-Coder-0.5B/1.5B with a classification head vs UniXcoder;
  - CodeGemma, Phi or Qwen3 classification heads on these datasets.
- The BigVul anomaly in Jiang et al. (LLMs 81-87 F1 vs encoders 12-16 F1) is unexplained.

## Q2. Classification head vs generative yes/no vs reasoning-trained detectors: ranking quality, calibration and F1 (including PrimeVul paired)

### Takeaway
Where the same backbone was tuned both ways, the classification objective beat generative tuning:
- PrimeVul (balanced): average F1 0.740 with Llama-3.1-8B plus a head vs 0.570 with generative QLoRA.
- Java: ROC-AUC 0.86 with a binary-classification loss vs 0.75 with next-token prediction.

Reasoning pipelines (rejection-sampled CoT SFT → DPO/ORPO → GRPO) are the only methods that improved pair-level metrics on curated paired data, taking Qwen3-4B P-Pass@1 from 7.45 to 21.08. They remain near the ~25% null, report no AUC or calibration, and their function-level F1 mostly tracks how often they flag code (Spearman +0.86).

### Cited Findings

#### Head vs generative, same backbone
- **Ouchebara & Dupont (Llama-3.1-8B, QLoRA), accuracy / average F1.** — [Ouchebara & Dupont](https://arxiv.org/pdf/2512.09006)

  | Variant | PrimeVul | BigVul |
  |---|---|---|
  | Instruct, generative fine-tune | 0.573 / 0.570 | 0.900 / 0.900 |
  | Base + classification head (FFNN, one sigmoid output) | 0.740 / 0.740 | 0.949 / 0.950 |
  | Instruct, zero-shot | 0.510 / 0.410 | – |

  The zero-shot model was biased toward predicting "vulnerable".
- **Shestov et al., imbalanced Java set.** WizardCoder trained with next-token prediction reached ROC-AUC 0.75, vs 0.86 with binary classification (CodeBERT 0.85). Their classification loss uses the label-token probability with cross-entropy and excludes the next-token loss. — [Shestov et al.](https://arxiv.org/html/2401.17010v5)
- **Sun et al.** chose a classification head on the hidden state because prompting yields unstable predictions and many false positives. — [Sun et al.](https://arxiv.org/pdf/2509.12629)

#### Reasoning-trained detectors: SFT vs DPO/ORPO vs GRPO ("From SFT to RL", arXiv 2602.14012, Feb 2026)
This is a companion to VULPO (earlier note) on the same benchmark.

- **Data:** paired vulnerable/patched functions enriched with inter-procedural context. — [From SFT to RL](https://arxiv.org/html/2602.14012)
  - Split 8:1:1 by commit date: 15,594 / 1,968 / 1,970, covering 775 projects and 179 CWEs.
  - Mean input 2,242 tokens (function 729 + context 1,270); maximum 16,292.
- **Results (P-Pass@1 / P-Pass@8 / F1):** — [From SFT to RL](https://arxiv.org/html/2602.14012)

  | Model | P-Pass@1 | P-Pass@8 | F1 |
  |---|---|---|---|
  | Qwen3-4B (base) | 7.45 | 22.23 | 15.20 |
  | SFT | 14.95 | 34.62 | 28.26 |
  | DPO | 16.94 | 40.30 | 31.28 |
  | ORPO | 15.13 | 36.24 | 28.79 |
  | GRPO (OpenVul) | 21.08 | 47.01 | 38.25 |
  | DeepSeek-R1-0528 | 21.55 | 42.03 | 37.32 |

- **Design findings:** — [From SFT to RL](https://arxiv.org/html/2602.14012)
  - Rejection-sampled CoT beat "rationalization" (label-conditioned explanations) by 201.7% relative P-Pass@1. Rationalization induced hallucinated CVE IDs.
  - More SFT epochs helped DPO and ORPO. Too much SFT hurt GRPO: starting from 5 SFT epochs instead of 3 cost 9.1% relative.
  - Difficulty filtering hurt; paired scheduling of training data worked best.
  - Binary-detection and CWE rewards invite reward hacking; root-cause (reasoning) rewards were more reliable.
- **Metrics:** the paper reports only P-Pass@k and F1, with no AUC, accuracy or calibration. — [From SFT to RL](https://arxiv.org/html/2602.14012)

#### Cybersecurity mid-training (MiST, arXiv 2609.18496, 2026)
- PrimeVul paired-test P-C before any task-specific fine-tuning (direct / CoT prompt): — [MiST](https://arxiv.org/html/2609.18496)

  | Model | Direct | CoT |
  |---|---|---|
  | Qwen3-8B | 2.0 | 13.0 |
  | MiST-8B-SFT | 14.0 | 18.0 |
  | MiST-8B-DPO | 10.0 | 15.0 |
  | Qwen3-32B | 4.0 | 16.0 |
  | MiST-32B-SFT | 10.0 | 17.0 |

#### Protocol critique of paired benchmarks (arXiv 2609.32890, 2026)
- **F1 reflects flag rate.** Across 42 benchmark-model combinations, function-level F1 correlates with the both-flagged rate at Spearman +0.86, but only +0.16 with pair-correct. — [Flag-rate critique](https://arxiv.org/html/2609.32890)
  - Pair-correct ranges 0.06-0.25 while F1 ranges 0.36-0.68.
  - A null model flagging at p=0.5 gets pair-correct 0.25.
- **Most models are at the null.** For 37 of 68 models, the net score (pair-correct minus reversed) is within its interval of zero. — [Flag-rate critique](https://arxiv.org/html/2609.32890)
- **VulnLLM-R-7B:** pair-correct 0.07 with a deterministic parse and 0.12 with judge extraction; 27% of its outputs have no verdict line. The paper cites 21.1 from the literature for a GRPO-tuned 4B. — [Flag-rate critique](https://arxiv.org/html/2609.32890)
- **Probe vs verdict:** on length-matched pairs, a hidden-state linear probe scores 0.78 (median). For comparison: tf-idf 0.64, length 0.5, generated verdict 0.50-0.57, prompted logit 0.45-0.55. — [Flag-rate critique](https://arxiv.org/html/2609.32890)

#### Pair-aware training on encoders (CFVul, Bian et al.)
- **Fix reversal.** Fine-tuned encoders more often score the fixed version higher than the vulnerable one on PrimeVul pairs. PairRank (share of pairs where the vulnerable version scores higher) is below 50% for all of them: — [Bian et al.](https://arxiv.org/pdf/2611.24489)
  - CodeBERT 41.9%, UniXcoder 42.7%, GraphCodeBERT 45.6%, CodeT5 42.3%.
- **CFVul** combines sliding windows, a pairwise content loss and a length constraint. — [Bian et al.](https://arxiv.org/pdf/2611.24489)
  - It reaches PairRank 59.4% at a length-matched AUROC of 0.675 (CodeBERT 0.670).
  - Raising the pair-loss weight to 0.5 gives PairRank 64.3% but length-matched AUROC 0.600 and F1 0.154.

#### Calibration
- None of the new papers above report ECE or Brier score. R2Vul's likelihood-margin confidence (earlier note) remains the only documented calibration scheme. — [From SFT to RL](https://arxiv.org/html/2602.14012); [Ouchebara & Dupont](https://arxiv.org/pdf/2512.09006); [Sun et al.](https://arxiv.org/pdf/2509.12629)

#### VulnSage is not a training method
- VulnSage is a zero-shot evaluation framework with Baseline, CoT, Think and Think & Verify prompts, on 593 C/C++ vulnerabilities. Think & Verify cut ambiguous responses from 20.3% to 9.1%. — [VulnSage, arXiv 2503.17885](https://arxiv.org/abs/2503.17885v1)

### Inferences
- **Use a classification head.** For an AUC-driven stack, the right formulation is a single-logit classification head on a LoRA-tuned decoder, with probability via sigmoid. It gives a continuous, rankable score directly. Generative and reasoning outputs need logprob extraction, and their verdict-token scores were near chance on pairs.
- **Reasoning RL is unaffordable and untested on unpaired data.** GRPO on a 4B costs about 384 A100 GPU-hours (Q5). Its evidence comes from paired, context-enriched data with P-Pass metrics; nothing shows it raises AUC on unpaired Devign/ReVeal.
- **For paired PrimeVul, the cheapest documented lever is an encoder with a pairwise content loss (CFVul-style), not an LLM.** It trades a little AUC for much better pair ranking, so report both.
- **Do not compare detectors by F1 on paired sets.** Following the flag-rate critique, report pair-correct together with the four outcome rates.

### Gaps
- No study reports ROC-AUC, PR-AUC, ECE or Brier score for reasoning-trained detectors on any C/C++ benchmark.
- No head-vs-generative comparison exists on Devign or ReVeal.
- MiST's post-PrimeVul-SFT numbers appear only in a figure. A search snippet quoted P-C 16.4 for MiST-32B-DPO vs 5.2 for Qwen3-32B after PrimeVul SFT (21.3 vs 18.2 with CoT); this was not verified.

## Q3. Frozen LLM embeddings with linear probes vs fine-tuning: do larger frozen models or specific layers do better?

### Takeaway
Larger frozen models do not solve the categorical task. Eight frozen 6.7B-15B code LLMs reach only 0.634-0.657 vulnerable-vs-secure probe AUROC on paired C data after controlling for length. There is no gain from 7B to 15B and none from an MLP probe. Peaks occur at intermediate layers, and the signal collapses at the final layer. The same states encode a strong relative signal (87-88% of pairs ordered correctly), which helps rank paired versions but not classify unpaired Devign/ReVeal functions. The one study showing a scale trend (3B→14B) used tiny, balanced, per-CWE sets.

### Cited Findings

#### Melo et al. (arXiv 2610.27257, Oct 2026)
- **Models:** Qwen2.5-7B/14B-Instruct, Qwen2.5-Coder-7B-Instruct, CodeLlama-7B/13B-Instruct, StarCoder2-7B/15B, DeepSeek-Coder-6.7B-Instruct. — [Melo et al.](https://arxiv.org/pdf/2610.27257)
- **Data:** DeltaSecCommits (1,618 pairs), SVEN (423), PreciseBugs (4,101). — [Melo et al.](https://arxiv.org/pdf/2610.27257)
- **Probe:** L2 logistic regression on PCA-50 features, with pair-stratified cross-validation. — [Melo et al.](https://arxiv.org/pdf/2610.27257)
- **Peak AUROC with length regressed out (layer in brackets):** — [Melo et al.](https://arxiv.org/pdf/2610.27257)

  | Model | Peak AUROC | Layer |
  |---|---|---|
  | Qwen2.5-Coder-7B | 0.657 | L19 |
  | Qwen2.5-7B | 0.654 | L19 |
  | CodeLlama-13B | 0.646 | L11 |
  | Qwen2.5-14B | 0.646 | L27 |
  | CodeLlama-7B | 0.644 | L11 |
  | StarCoder2-7B | 0.644 | L7 |
  | DeepSeek-Coder-6.7B | 0.643 | L11 |
  | StarCoder2-15B | 0.641 | L7 |

  Only L3-L27 were sampled.
- **No probe or pooling variant helps.** Unpaired-classification peak AUROC is 0.634-0.648, and a 64-unit MLP probe gives 0.635-0.644. — [Melo et al.](https://arxiv.org/pdf/2610.27257)
- **Pair alignment.** About 87-88% of pairs are ordered correctly along a "vulnerability direction" across L3-L23. For the 28-layer Qwen2.5-7B, this drops to about 70% at the final layer (L27). — [Melo et al.](https://arxiv.org/pdf/2610.27257)
- **No scale effect:** mean alignment is 85.85% for 7B models vs 85.58% for 13-15B models. — [Melo et al.](https://arxiv.org/pdf/2610.27257)
- **Evaluation choices matter:** "Cross-validation methodology (pair-stratified vs. standard fold) contributes +0.055 for last-token, +0.016 for mean-token. Token aggregation strategy contributes +0.117." — [Melo et al.](https://arxiv.org/pdf/2610.27257)
- **Type is encoded far better than status.** Separating CWE types among vulnerable samples is easy (median pairwise AUROC 0.877). The models encode what the code does much better than whether it is safe. — [Melo et al.](https://arxiv.org/pdf/2610.27257)

#### Other probe evidence
- **Flag-rate critique:** a hidden-state probe scores 0.78 (median) at pair level on length-matched pairs, vs 0.50-0.57 for the generated verdict. It falls to a median of 0.55 on the 125 pairs where the patch removes code. — [Flag-rate critique](https://arxiv.org/html/2609.32890)
- **Contrasting evidence that scale helps (Mixture of Linear Corrections, arXiv 2507.09508):** last-token probes on Qwen2.5-Coder 3B/7B/14B over SVEN, with balanced sets of 50-150 examples per CWE and few-shot prompt context. — [Mixture of Linear Corrections](https://arxiv.org/html/2507.09508v1)

  | Variant | 3B | 7B | 14B |
  |---|---|---|---|
  | Linear probe, accuracy (F1) | 69 (0.63) | 79 (0.76) | 82 (0.85) |
  | Linear probe, no few-shot context, accuracy | 66 | 68 | 75 |
  | Prompting, accuracy | 51 | 49 | 40 |

  MLP probes did no better than linear ones.

#### What embeddings encode
- **LLM embeddings largely encode code metrics.** Linear regressors on the penultimate layer of fine-tuned PrimeVul models recover the number of AST nodes with R² 0.91 (UniXcoder), 0.86 (PDBERT) and 0.80 (CodeGen2.5-7B). Model predictions correlate with these metrics. — [Weissberg et al.](https://arxiv.org/pdf/2509.19117)
- **Intermediate-layer embeddings flag distribution shift (arXiv 2610.14296).** Using whitened CodeBERT and Qwen2.5-Coder embeddings with kNN distances: — [Diagnosing Generalization Boundaries](https://arxiv.org/abs/2610.14296)
  - Out-of-distribution samples are flagged with mean AUROC 0.739.
  - The false-positive rate on patched code rises from 9.4% to 58.8% across distance-risk deciles.

#### Fine-tuning helps only modestly
- A fine-tuned Llama-3.1-8B classifier reached PrimeVul AUC 0.820, vs 0.842 for UniXcoder (Q1). — [Ouchebara & Dupont](https://arxiv.org/pdf/2512.09006)

### Inferences
- **The user's +0.001 AUC from a frozen Qwen2.5-Coder-0.5B view matches this literature.** Scaling the frozen model to 1.5B-7B is not expected to change it much: Melo et al. find AUROC flat at about 0.65 from 7B to 15B. Not recommended.
- **The strong probe signal does not transfer to Devign/ReVeal.** It is pairwise and needs both versions of a function, but Devign/ReVeal test functions are unpaired.
- **A frozen-LLM view is partly redundant with the prefilter.** LLM embeddings largely recover code metrics, which overlap with the 24 numeric features already used.
- **If a frozen view is ever revisited, configuration matters more than size.** The published choices that move AUROC are mid-depth layers and mean pooling, plus pair-stratified CV to avoid 0.016-0.055 of inflation. The expected ceiling stays low.

### Gaps
- No frozen-probe study reports AUC on Devign/ReVeal with unpaired or project-level splits.
- No probe study covers Qwen2.5-Coder 0.5B-1.5B on C/C++.

## Q4. Long functions: context length, truncation and whether longer context or windowing helps

### Takeaway
Encoders are usually run at 512 tokens with prefix truncation; LLM studies use 1,024-2,048 tokens and usually drop longer functions. Truncation demonstrably hides fixes, and length itself is a strong shortcut feature. Direct evidence that longer context improves detection is thin and mixed:

| Change | Effect | Setting |
|---|---|---|
| 512 → 2,048 tokens | No change in ROC-AUC | Java |
| UniXcoder 512 → 1,024 tokens | +9.6 F1 | BigVul random split |
| Sliding windows | +0.017 length-matched AUROC, no F1 gain | PrimeVul |

UniXcoder already accepts 1,024 tokens, so the cheapest long-function test is UniXcoder at 1,024 before any LLM.

### Cited Findings

#### How long are the functions?
- **Jiang et al. (Llama-3 tokenizer):** — [Jiang et al.](https://arxiv.org/html/2412.18260v2)

  | Dataset | <512 tokens (vulnerable %) | 512-1,024 tokens (vulnerable %) |
  |---|---|---|
  | Devign | 19,221 (44.08%) | 4,529 (48.82%) |
  | ReVeal | 18,387 (6.90%) | 2,456 (18.57%) |
  | BigVul | 4.46% | 12.33% |
  | DiverseVul | 3.94% | 10.79% |

  Longer samples have higher vulnerability ratios in every dataset.
- **PrimeVul** contains functions exceeding 276,938 tokens. — [CPRVUL](https://arxiv.org/pdf/2602.06751)
- **PrimeVul training data, by length:** positive prevalence rises from 0.27% in the shortest length stratum to 9.38% in the longest, and in 81.1% of fix pairs the fixed version is longer. — [Bian et al.](https://arxiv.org/pdf/2611.24489)

#### Truncation harms
- **Fixes fall outside the prefix.** With a 510-token prefix, 79% of fixes in vulnerable training functions longer than 4,000 tokens lie entirely beyond the prefix. Fixes themselves are small: 97.9% of fix blocks are ≤128 tokens. — [Bian et al.](https://arxiv.org/pdf/2611.24489)
- **Truncation creates label noise.** Of 5,480 PrimeVul patch pairs, 1,473 (27%) have identical visible inputs after truncation but opposite labels. Slicing inputs to fit 512 tokens improved code SLMs by about 4% on average. — [Li et al.](https://arxiv.org/html/2507.16887v3)

#### Length shortcut
- **Length alone predicts well on PrimeVul:** a length-only predictor reaches ROC-AUC 0.813 (F1 0.206). — [Bian et al.](https://arxiv.org/pdf/2611.24489)
- **Fine-tuned CodeBERT leans on length.** Its vulnerability score correlates with length (ρ_L 0.85). The more a fix lengthens the function, the more often the pair is reversed: CodeBERT PairRank falls from 51% to 26% across increasing length-change groups. — [Bian et al.](https://arxiv.org/pdf/2611.24489)

#### Does more context help? (sources conflict)
- **Shestov et al. (Java):** WizardCoder test ROC-AUC was 0.69 at 512 tokens and 0.69 at 2,048 on the balanced set. — [Shestov et al.](https://arxiv.org/html/2401.17010v5)
- **Safdar et al. (BigVul, random split):** going from 512 to 1,024 tokens raised F1 from 84.68 to 94.23 (UniXcoder-Base) and from 88.8 to 94.73 (UniXcoder-Base-Nine). — [Safdar et al.](https://arxiv.org/pdf/2508.16625)
- **Bian et al. ablation (PrimeVul, CodeBERT):** sliding windows (W=128, stride 64) with BCE vs truncated CodeBERT. — [Bian et al.](https://arxiv.org/pdf/2611.24489)

  | Metric | Sliding windows + BCE | Truncated CodeBERT |
  |---|---|---|
  | Length-matched AUROC | 0.687 | 0.670 |
  | F1 | 0.219 | 0.225 |
  | PairRank | 38.8% | 41.9% |

  The PairRank gains came from the pairwise loss and length constraint, not from windowing alone.
- **Jiang et al.:** for Llama-3.1-8B, F1 tends to fall as length increases, but the effect is weaker than that of the positive ratio. — [Jiang et al.](https://arxiv.org/html/2412.18260v2)
- **Prompted (not fine-tuned) Java study:** longer context windows helped Mistral/Mixtral, hurt Llama-3-8B and did nothing for Gemma. — [Variable context windows, arXiv 2502.00064](https://arxiv.org/html/2502.00064v1)

#### Context limits and context reduction
- **UniXcoder's limit:** its maximum context window is 1,024 tokens. — [CPRVUL](https://arxiv.org/pdf/2602.06751); [Safdar et al.](https://arxiv.org/pdf/2508.16625)
- **LLMxCPG:** CPG-guided slicing reduces code size by 67.84-90.93% before a fine-tuned QwQ-32B classifies the slice. — [LLMxCPG](https://arxiv.org/html/2507.16585v1). CPRVUL's re-run of LLMxCPG on PrimeVul gives accuracy 50.36 and F1 41.87. — [CPRVUL](https://arxiv.org/pdf/2602.06751)
- **FocusVul (arXiv 2505.17460) is withdrawn.** It had claimed large gains from focusing on vulnerability-relevant regions; the author withdrew it for "fundamental errors in the methodology", so its results should not be used. — [FocusVul](https://arxiv.org/abs/2505.17460)

### Inferences
- **Coverage at 1,024 tokens:** assume Jiang's subsets come from the full 27,318 Devign and 22,734 ReVeal functions (their counts sum to 23,750 and 20,843).
  - Then about 13% of Devign and 8% of ReVeal exceed 1,024 Llama-3 tokens.
  - A 1,024-token decoder or UniXcoder at 1,024 would see about 87-92% of functions in full, and a 2,048 budget would cover most of the rest.
- **The v2 UniXcoder view's AUC decline with length (0.78 → 0.70 → 0.63) is the clearest target.** In order of cost:
  1. UniXcoder at max_length 1,024. Positions are already supported, and the extra compute is moderate.
  2. Overlapping windows (e.g., 512 with stride 256) for functions over 1,024 tokens, with max- or mean-pooled window logits.
  3. A decoder classification head at 1,024-2,048 tokens.
- **Measure gains within length bins.** Length is itself predictive and is already among the numeric features, so use per-bin AUC or a length-matched AUC to avoid crediting the shortcut twice.

### Gaps
- No study sweeps 512/1,024/2,048/4,096 tokens for a fine-tuned decoder classifier on Devign, ReVeal or PrimeVul.
- No hierarchical (chunk-encode plus aggregator) vulnerability detector with Devign/ReVeal results was found.
- The source of a "49.3% of vulnerable functions exceed 512 CodeT5 tokens" statistic, seen in a search summary, could not be located.

## Q5. Practical recipes and wall-clock on Kaggle T4/P100, and what fits a 4 GB Pascal GPU

### Takeaway
Published recipes cluster around:
- LoRA rank 8-64 on attention or all linear layers;
- learning rate 1e-4 (range 2e-5 to 3e-4) and 3-10 epochs;
- balanced or ≥30%-positive training data, with focal loss and class weights changing AUC only marginally.

The only measured consumer-GPU throughput for a comparable model is 500-628 tokens/s for Qwen2.5-1.5B LoRA/QLoRA in fp16 with gradient checkpointing (RTX 4060). Extrapolating, one Devign epoch at 1,024 tokens costs about:
- 4-5 T4-hours for a 1.5B classifier;
- about 1.5 hours for a 0.5B;
- 16-24 hours for a 7B with QLoRA.

Full cross-fitting with 5 repetitions is therefore affordable only at 0.5B. Kaggle P100 sessions no longer work with the current PyTorch build unless a legacy wheel is installed. RL with GRPO needs about 384 A100 GPU-hours.

### Cited Findings

#### Recipes in the literature

| Source | Model(s) | Adapter | LR / epochs / batch | Notes |
|---|---|---|---|---|
| Jiang et al. | Llama-2/3/3.1 7-8B | LoRA r=16, α=32, dropout 0.05, q/k/v/o | 1e-4, 5 epochs | F1 rose with rank 4→128; α ≈ 2× rank was best |
| Sun et al. | 6.7-15B | QLoRA r=8, α=32 | up to 10 epochs, best validation checkpoint | classification head |
| Li et al. | 6.7-34B | LoRA r=64, α=16, all linear | 2e-5, 10 epochs, batch 32 | encoders fully fine-tuned |
| Shestov et al. | WizardCoder 13B+ | LoRA r=8, α=32 | 1e-4, cosine, best at epoch 19 of 50 | packing ~120 functions per 2,048-token sequence |
| CPRVUL | Qwen2.5-Coder 7B/32B | LoRA r=256, α=512, all linear | 5 epochs | H100 |
| Semantic Trap | 7-8B | LoRA r=8, α=32 | 3 epochs | ms-swift |
| Ouchebara & Dupont | Llama-3.1-8B | QLoRA + FFNN head | not extracted | undersampled to 1:1 |

Sources: [Jiang et al.](https://arxiv.org/html/2412.18260v2); [Sun et al.](https://arxiv.org/pdf/2509.12629); [Li et al.](https://arxiv.org/html/2507.16887v3); [Shestov et al.](https://arxiv.org/html/2401.17010v5); [CPRVUL](https://arxiv.org/pdf/2602.06751); [Semantic Trap](https://arxiv.org/html/2601.22655v1); [Ouchebara & Dupont](https://arxiv.org/pdf/2512.09006)

#### Class imbalance
- **Imbalanced training kills recall.** It gave code SLMs TNR above 99% but recall below 10%; balanced training improved balanced accuracy. — [Li et al.](https://arxiv.org/html/2507.16887v3)
- **Aim for ≥30% positives.** F1 and recall improved noticeably once the vulnerable share reached 30% (CodeBERT and Llama-3.1-8B on Draper/DiverseVul). — [Jiang et al.](https://arxiv.org/html/2412.18260v2)
- **Focal loss and weights help only marginally (imbalanced Java set, 1:34).** The authors call the gains marginal. — [Shestov et al.](https://arxiv.org/html/2401.17010v5)
  - Focal loss with γ=1 raised validation AUC from 0.858 to 0.873.
  - Sample weight 3 plus γ=1 gave test AUC 0.877 vs 0.858.
- **Use summed loss when packing.** Summing (not averaging) the per-function loss was essential: validation AUC 0.72 vs 0.57. — [Shestov et al.](https://arxiv.org/html/2401.17010v5)

#### Throughput and memory anchors
- **Packing:** raised WizardCoder training from 1,500 to 20,000 samples/hour (13×). — [Shestov et al.](https://arxiv.org/html/2401.17010v5)
- **RTX 4060 (8 GB), Qwen2.5-1.5B-Instruct** with bitsandbytes LoRA/QLoRA, gradient checkpointing and the HF Trainer: — [RTX 4060 study, arXiv 2509.12229](https://arxiv.org/pdf/2509.12229)

  | Batch × tokens | Precision / optimizer | Tokens/s | Peak VRAM |
  |---|---|---|---|
  | 1 × 512 | fp16 / AdamW | 500.3 | 6.2 GB |
  | 2 × 2,048 | fp16 / paged AdamW-8bit | 628.1 | 8.06 GB |
  | 2 × 1,024 | bf16 / paged AdamW-8bit | 360.2 | 7.95 GB |
- **Gemma-2-9B QDoRA (4-bit, Unsloth/TRL) on one T4:** 120 steps in 2,047.6 s with 9.56 GB peak reserved; batch size and sequence length are not stated. — [HF model card](https://huggingface.co/NotASI/Gemma-2-9B-Alpaca-QDoRA-step120)
- **GPU peak specs:**
  - T4: 65 TFLOPS mixed-precision FP16/FP32 on Tensor Cores, 8.1 TFLOPS FP32. — [NVIDIA T4 datasheet](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf)
  - P100 PCIe: 18.7 TFLOPS FP16, 9.3 TFLOPS FP32, no Tensor Cores. — [getdeploying](https://getdeploying.com/gpus/nvidia-p100-vs-nvidia-t4); [sysrqmts](https://sysrqmts.com/gpus/compare/nvidia-tesla-p100-pcie-16-gb-vs-nvidia-tesla-t4)

#### Compute reported by the papers
- **From SFT to RL:** SFT plus DPO/ORPO on Qwen3-4B took about 16 A100-80GB GPU-hours. GRPO took about 384 GPU-hours on 8 GPUs, plus about 8 for a vLLM server, with max sequence 32,768. — [From SFT to RL](https://arxiv.org/html/2602.14012)
- **OpenVul README** (all A100-80GB): — [OpenVul](https://github.com/gmh5225/OpenVul)
  - SFT and DPO/ORPO each on 4 GPUs for under a day.
  - GRPO on 8 GPUs for 3-5 days, plus a 4-GPU judge and a 2-GPU vLLM server.
- **Hardware in other papers:** 4×A100-40GB (Sun), one L20-48GB (Jiang), multiple A100-80GB (Li), H100s (CPRVUL). None reports a T4 or P100 run. — [Sun et al.](https://arxiv.org/pdf/2509.12629); [Jiang et al.](https://arxiv.org/html/2412.18260v2); [Li et al.](https://arxiv.org/html/2507.16887v3); [CPRVUL](https://arxiv.org/pdf/2602.06751)

#### Precision constraints
- **T4 lacks native bf16,** so fp16 is the usual choice. — [HF forum](https://discuss.huggingface.co/t/qlora-model-isnt-training/169337)
- **bf16-pretrained models often overflow under fp16,** producing inf/NaN. — [HF forum](https://discuss.huggingface.co/t/longt5-fine-tunning/22650/3). For example, Gemma-3-12B rewards became NaN after switching to fp16. — [HF forum](https://discuss.huggingface.co/t/reward-becomes-nan-when-switching-from-full-precision-to-fp16-for-gemma3-12b-it/148911)
- **A working pattern:** one Qwen2.5-0.5B T4 project trains with fp16 working weights against fp32 master weights. — [HF model card](https://huggingface.co/ChrisMcCormick/qwen-arithmetic-t4)

#### Software support for Pascal
- **PyTorch builds:**
  - Maxwell and Pascal were removed from the CUDA 12.8/12.9 wheels. — [PyTorch dev-discuss](https://dev-discuss.pytorch.org/t/cuda-toolkit-version-and-architecture-support-update-maxwell-and-pascal-architecture-support-removed-in-cuda-12-8-and-12-9-builds/3128)
  - The CUDA 12.6 build is kept as the legacy build for Maxwell, Pascal and Volta. — [PyTorch 2.12 notice](https://dev-discuss.pytorch.org/t/introducing-cuda-13-2-and-deprecating-cuda-12-8-release-2-12/3337)
  - CUDA 12.6 wheels stop being published from PyTorch 2.15. — [PyTorch notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)
- **Kaggle:**
  - Kaggle's image upgraded PyTorch for sm_120 GPUs, and "now it no longer works on P100s / cuda sm_60". — [Kaggle docker-python PR #1544](https://github.com/Kaggle/docker-python/pull/1544)
  - A March 2026 issue shows the installed build supporting compute capability 7.0-12.0 only. — [Kaggle issue #1546 (mirror)](https://www.goodfirstissue.org/Kaggle/docker-python/issues/1546)
- **bitsandbytes:** NF4/FP4 needs compute capability ≥6.0, which includes Pascal; LLM.int8 needs ≥7.5. — [bitsandbytes docs](https://huggingface.co/docs/bitsandbytes/en/installation)
- **Unsloth:** needs compute capability ≥7.0, which includes T4. GTX 1070/1080 (Pascal) "works, but is slow". — [Unsloth requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements)

### Inferences

#### Wall-clock estimates
These are extrapolations; verify with a 10-minute benchmark before planning.

Assumptions:
- **Throughput:** one T4 matches the RTX 4060's measured 500-650 tokens/s for a 1.5B LoRA/QLoRA model with gradient checkpointing, scaling inversely with parameter count. That gives 0.5B ≈ 1,200-1,800 and 7B QLoRA ≈ 100-150 tokens/s. 2×T4 with DDP gives about 1.7-1.9×.
- **Tokens per function at a 1,024 cap:** about 430 (Devign) and 330 (ReVeal), derived from Jiang's length counts with an assumed mean of about 200-220 tokens for short functions. PrimeVul is set at about 450, unverified.
- **Training-set sizes:** about 20k (Devign), 18k (ReVeal) and 175k (PrimeVul).

| Training set (tokens/epoch) | 0.5B, 1×T4 | 1.5B, 1×T4 | 1.5B, 2×T4 | 7B QLoRA, 1×T4 |
|---|---|---|---|---|
| Devign 20k (~8.6M) | 1.3-2.0 h | 3.7-5.3 h | 1.9-3.1 h | 16-24 h |
| ReVeal 18k (~5.9M) | 0.9-1.4 h | 2.5-3.7 h | 1.3-2.2 h | 11-16.5 h |
| PrimeVul full 175k (~79M) | 12-18 h | 34-49 h | 18-29 h | 146-219 h |
| PrimeVul, all positives + 25k negatives (~13.5M) | 2.1-3.1 h | 5.8-8.3 h | 3.0-4.9 h | 25-38 h |

- **Scoring cost:** forward-only scoring costs roughly a third of the training compute per token (LoRA training with checkpointing ≈ 6N FLOPs per token vs 2N for a forward pass).

#### Fit with the v2 protocol
One cross-fitted repetition (5 folds × 80% of the data × 1 epoch) costs about 4 epoch-equivalents.

| Model | Per repetition, 2×T4 | What fits a 30 GPU-hour week |
|---|---|---|
| 0.5B | about 2.8-4.7 h (Devign) + 2.0-3.3 h (ReVeal) | 5 repetitions on both datasets in roughly 1-1.5 weekly quotas |
| 1.5B | about 8-12.5 h (Devign) + 5-9 h (ReVeal) | 1 repetition (or 3 folds) |
| 7B | cross-fitting not possible within the quota | at most a single non-cross-fitted run as an upper-bound probe |

PrimeVul needs negative subsampling at any size above 0.5B.

#### Suggested 16 GB recipe (fits a T4)
- **Model:** Qwen2.5-Coder-0.5B or 1.5B (base) with `AutoModelForSequenceClassification` (last-token pooling, one logit).
- **LoRA:** r=16-32, α=2r, all linear layers, dropout 0.05.
- **Precision:** keep the score head and norm layers in fp32 (`modules_to_save=["score"]`); fp16 autocast with GradScaler.
- **Optimization:** lr 1e-4 (head 1e-3), 5% warmup, 1-2 epochs, effective batch 32 via gradient accumulation.
- **Memory and batching:** gradient checkpointing; max length 1,024 (2,048 for a long-function variant); length-grouped batching.
- **Imbalance and selection:** BCE with pos_weight or ≥30% positive sampling; select models by validation AUC.
- **Quantization:** 0.5B and 1.5B fit without 4-bit quantization; reserve QLoRA for 7B and above.

#### Fallbacks and other hardware
- **fp16 NaNs:** if they appear on Qwen2.5 (unconfirmed for this family), the 0.5B can be trained in fp32 on T4, at a fraction of fp16 Tensor-Core speed (8.1 vs 65 TFLOPS peak).
- **P100:** usable only after installing a legacy CUDA 12.6 (or older) PyTorch wheel. With no Tensor Cores it will be slower than a T4 for fp16 training. Prefer 2×T4.
- **Local Quadro P2000 (Pascal, 4-5 GB, fp32):**
  - Suitable for unit tests, data pipelines, tokenization statistics, and inference or feature extraction with models of 0.5B or less.
  - LoRA training a 0.5B in fp32 at 512 tokens, batch 1, with checkpointing may fit in memory but is too slow for full runs.
  - It needs a PyTorch wheel that still ships sm_60/61 kernels: CUDA 12.6 legacy builds up to 2.14, or older.

### Gaps
- No measured T4 or P100 throughput for a code-LLM classifier was found; the table extrapolates from a single RTX 4060 measurement.
- No source confirms or rules out fp16 overflow specifically for Qwen2.5-Coder.
- No paper reports wall-clock time for fine-tuning an LLM on Devign or ReVeal.

## Q6. Does adding a fine-tuned LLM score to an encoder-based stack add AUC (complementary errors)? Which public checkpoints exist, under what licenses, and with what leakage risks?

### Takeaway
Evidence for complementary errors is mixed and mostly negative for this setting:
- Different fine-tuned LLMs, and different epochs of one LLM, get different samples right. Stacking five 7-15B LLMs added +2.1 F1 on balanced Devign, and boosting added +3.1.
- On imbalanced ReVeal, standard stacking lowered F1; only boosting helped, through recall.
- On PrimeVul, adding 23 code metrics to LLM or encoder embeddings changed F1 by less than 0.14 points, i.e., the information overlaps.
- No paper fuses a fine-tuned LLM score with an encoder stack on Devign/ReVeal and reports AUC.

Public C/C++ vulnerability checkpoints exist: VulnLLM-R-7B, OpenVul-Qwen3-4B (SFT/DPO/ORPO/GRPO) and third-party DiverseVul fine-tunes. All are generative detectors trained on PrimeVul- or DiverseVul-family data. That creates a real leakage risk for PrimeVul test sets, and plausibly for ReVeal and Devign. Their verdict-level pair performance is also near chance.

### Cited Findings

#### Complementarity and ensembling
- **Sun et al.:** Venn diagrams show that each LLM, and each training epoch of one LLM, captures a unique subset of correctly predicted samples. — [Sun et al.](https://arxiv.org/pdf/2509.12629)

  | Dataset | Best single-model F1 | Stacking F1 | Boosting F1 (best) | DGS F1 |
  |---|---|---|---|---|
  | Devign | 61.09 (CodeLlama-13B) | 63.22 (kNN meta-model) | 64.23 (StarCoder2-15B) | – |
  | ReVeal | 33.62-35.19 (range over models) | 32.71 (kNN), 20.36 (LR), 26.62 (RF), 27.69 (SVM) | 40.25 (StarCoder2-15B) | 36.27 |

  DGS is the authors' dynamic gated stacking, which adds code features to the meta-model.
- Sun et al. report: "on imbalanced datasets, all ensemble methods except Boosting fail to show improvement". — [Sun et al.](https://arxiv.org/pdf/2509.12629)
- **Weissberg et al.:** concatenating 23 syntactic code metrics with the penultimate-layer embeddings of fine-tuned UniXcoder, PDBERT, LineVul, CodeGen2.5 and StarCoder2, then retraining the heads, changed average F1 by less than 0.14 points. That is smaller than seed variance. The authors conclude the information "overlaps rather than being complementary". — [Weissberg et al.](https://arxiv.org/pdf/2509.19117)
- **Bian et al.:** on PrimeVul, TF-IDF + LR reaches ROC-AUC 0.848, matching or beating fine-tuned encoders (0.826-0.837); length alone reaches 0.813. — [Bian et al.](https://arxiv.org/pdf/2611.24489)

#### Public checkpoints (beyond VulnLLM-R-7B, Apache-2.0, in the earlier note)
- **OpenVul-Qwen3-4B:**
  - Checkpoints: SFT (epochs 1/3/5), DPO, ORPO and GRPO, in the Leopo1d Hugging Face collection.
  - License: the repository badge says Apache-2.0; model and data licenses are not stated separately.
  - Data: the RL data is "partitioned chronologically by commit date"; ground truth includes CWE, CVE description, commit message and diff.

  [OpenVul](https://github.com/gmh5225/OpenVul)
- **OpenVul-Qwen3-4B-GRPO** is listed as a 4B, 32K-context C/C++ model that analyses inter-procedural context (globals, callees). — [Featherless listing](https://featherless.ai/models/Leopo1d/OpenVul-Qwen3-4B-GRPO)
- **OpenVul's training benchmark** is built from high-label-accuracy function-level datasets (the PrimeVul family), with paired versions and inter-procedural context. — [From SFT to RL](https://arxiv.org/html/2602.14012)
- **Third-party Hugging Face fine-tunes** of Qwen2.5-Coder-7B/14B-Instruct "on DiverseVul" exist; their licenses and evaluations were not verified. — [HF 7B](https://huggingface.co/cattadidntwakeup/vuln-detect-cod5-agent2-qwen-7b); [HF 14B](https://huggingface.co/cattadidntwakeup/vuln-detect-cod1-agent2-qwen-14b)
- **R2Vul:** no Hugging Face model card was found; the replication package is referenced from the paper (GitHub martin-wey/R2Vul). — [R2Vul](https://arxiv.org/html/2504.04699v2)
- **VulnLLM-R-7B under a strict parse:** pair-correct 0.07, and 27% of its outputs lack a verdict line. — [Flag-rate critique](https://arxiv.org/html/2609.32890)

#### Leakage context
- **PrimeVul** merges BigVul, CrossVul, CVEfixes and DiverseVul. — [Weissberg et al.](https://arxiv.org/pdf/2509.19117)
- **Other dataset sources:** — [Sun et al.](https://arxiv.org/pdf/2509.12629)
  - ReVeal: Chromium and Debian/Linux.
  - Devign: Linux kernel, QEMU, Wireshark and FFmpeg.
  - BigVul: 348 projects.
- **Duplicates inflate Devign results:** removing cross-set duplicates lowered reported Devign performance in a data-quality study. — [Croft et al.](https://arxiv.org/pdf/2301.05456)
- **Avoiding pre-training contamination:** Li et al. built a post-cutoff test set (commits Oct 2023-Oct 2024) specifically for this purpose. — [Li et al.](https://arxiv.org/html/2507.16887v3)

### Inferences
- **A fine-tuned 0.5B-1.5B classifier is worth trying only as a stacked view.** It must be cross-fitted exactly like the UniXcoder view and judged by out-of-fold AUC gain, overall and per length bin.
- **Expected gain from the literature:**

  | Dataset | Expected AUC gain | Reasoning |
  |---|---|---|
  | Devign | about 0 to +0.02 | balanced; Sun-type complementarity |
  | ReVeal | about 0, or negative | stacking hurt in Sun unless the meta-learner handles imbalance |
  | PrimeVul | about 0 | Weissberg and Bian |

  Its best chance is the stratum above 512 tokens, where the current UniXcoder view is weakest.
- **Treat any public checkpoint as untrusted for PrimeVul:**
  - Before scoring, hash-match the user's PrimeVul test functions against the checkpoint's training data where available, after normalising whitespace and comments.
  - For ReVeal (Chromium/Linux) and Devign (FFmpeg/QEMU), assume possible overlap with BigVul, DiverseVul or PrimeVul-derived training data.
  - OpenVul and VULPO models also expect inter-procedural context that Devign/ReVeal lack.
- **Public reasoning checkpoints are low priority as a stack feature,** given their near-chance verdict-level results and the overlap between LLM signals and code metrics.

### Gaps
- No paper fuses a fine-tuned LLM probability with an encoder-based stack on Devign/ReVeal and reports AUC or a significance test.
- No source found quantifies function-level overlap between Devign/ReVeal and PrimeVul/DiverseVul.
- The OpenVul model and data licenses and the Hugging Face model cards were not read directly; only the repository README and a mirror listing were checked.
