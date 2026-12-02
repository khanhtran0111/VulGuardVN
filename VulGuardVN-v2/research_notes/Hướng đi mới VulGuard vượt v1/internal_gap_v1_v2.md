# Internal evidence on v1 vs v2: evaluation protocols, the ReVeal gap, and where v2's headroom lies

Scope: local repository only (code, committed outputs, v2 artifacts, v1 paper PDF), as of 2026-12-02. Numbers marked "computed" were
produced by read-only helper scripts kept next to this note
([`scripts/a1_v1_stats.py`](scripts/a1_v1_stats.py) … [`scripts/a5_twin.py`](scripts/a5_twin.py),
run with `VulGuardVN-v2/.venv/bin/python`, sklearn 1.9.1; they read gitignored v2 artifacts under `v2/artifacts/` and only print).
Each bullet names the input artifact and the computation so it can be redone. "rep" = one of v2's 5 prefilter repetitions on the single fixed v2 test split; v2 per-rep
metrics are averaged over reps 1–5 unless stated. Threshold "θ_B" = v2's `f1B` operating point (max F1 on calibration set B).

## Q1. How were v1's and v2's splits built, and is "v2 beats/trails v1" a like-for-like comparison?

### Takeaway
No. v1 and v2 differ in data version (Big-Vul), de-duplication (v1: none; v2: comment/whitespace-insensitive dedup with
conflicting-label groups dropped), number of realized test partitions (v1: 25 partitions from 5 split seeds × 5 repetitions; v2:
one partition × 5 model reps) and in what the headline F1 measures (v1: final decisions, 87–93% made by the Qwen-7B verifier on
ReVeal/Big-Vul; v2: effectively prefilter-only because the guard sets the LLM budget to 0). 79% of v1's released Devign test
functions sit in v2's train split, so neither system can be scored on the other's test set; on the 258 Devign functions that are in
both test sets the two systems are indistinguishable (F1 0.618 vs 0.622). Exact-duplicate leakage does not explain v1's numbers,
but both protocols share a large near-duplicate ("twin") artifact (see Q6).

### Cited Findings
**v1 split construction (code, paper, README)**
- Devign/Big-Vul: `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)` → first fold = test; inner `StratifiedGroupKFold(n_splits=9, random_state=seed+1)` → val; rest train (target 8:1:1); groups = `code_hash`; seed from `GRACE_SPLIT_SEED` (default 42) — [v1 02_create_splits.py lines 18–42](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/baseline/baseline2/02_create_splits.py); paper §IV-B — [v1 paper](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/1571309665.pdf).
- `code_hash = sha256(normalize_code(code))`, where `normalize_code` only converts CRLF/tabs, strips trailing spaces, collapses ≥3 newlines and strips; comments and intra-line whitespace are not normalized — [v1 common.py lines 152–161](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/baseline/baseline2/common.py); [v1 datasets.py lines 100–123](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/baseline/baseline2/datasets.py).
- v1 has no dedup or conflicting-label removal step: duplicates are only forced into the same split by the grouping — [02_create_splits.py lines 24–42, 84–102](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/baseline/baseline2/02_create_splits.py). The paper states the grouping "prevents duplicated or trivially reformatted functions from crossing split boundaries" (§IV-B) — [v1 paper](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/1571309665.pdf).
- ReVeal: official split if train/val/test files exist, else source split hints, else the grouped random procedure — [02_create_splits.py lines 105–179](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/baseline/baseline2/02_create_splits.py). Source = Hugging Face `claudios/ReVeal` parquet; Big-Vul = HF `bstee615/bigvul` — [grace-improve-reveal.ipynb JSON lines 74–75](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/grace-improve-reveal.ipynb); [top README lines 168–170](/home/khanhtg/Documents/VulGuardVN/README.md).
- The local copy of that HF ReVeal data (also v2's input) has train 18,187 (1,800 vulnerable), validation 2,273 (210), test 2,274 (230 = 10.11%) — computed from [data/reveal/*.parquet](/home/khanhtg/Documents/VulGuardVN/data/reveal/). v1's ReVeal summary reports `samples: 2274` — [reveal_results_summary.json field `samples`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/reveal_results_summary.json), and the paper says ReVeal "uses the same released split" (Table I, footnote a) — [v1 paper](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/1571309665.pdf).
- Big-Vul: v1 used the "HF 217k" version; v2 uses `MSR_data_cleaned.csv` (188,636 rows → test 18,398 after dedup) — [v2 README line 274](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/README.md). v1 Big-Vul test = 21,709 records — [bigvul_results_summary.json `samples`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/bigvul_results_summary.json). v2 has no Big-Vul results yet (`v2/artifacts/bigvul/` is 12 KB; no Big-Vul rows in [tables.md](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/tables.md)).
- The paper's dataset sizes (Devign 22,361; Big-Vul 179,299; ReVeal 18,169) are quoted "per the dataset statistics reported in the original GRACE study" (§IV-A) — [v1 paper](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/1571309665.pdf); they are not the sizes of the files v1 ran on (Devign `function.json` has 27,318 rows; HF ReVeal 22,734 rows — computed).
- Multi-seed protocol: seeds {1, 7, 21, 42, 100} × 5 repetitions; each seed is also the split seed, so Devign/Big-Vul test partitions differ across seeds — [top README line 160](/home/khanhtg/Documents/VulGuardVN/README.md); paper §IV-D — [v1 paper](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/1571309665.pdf).
- Metric unit: v1 accuracy/P/R/F1 use final pipeline decisions; ROC-AUC/PR-AUC use calibrated prefilter probabilities — [top README line 42](/home/khanhtg/Documents/VulGuardVN/README.md); paper §IV-F.

**v2 split construction**
- `split_seed: 42`, `conflict_policy: drop`, `max_code_chars: 60000`; Devign `random_group` 0.8/0.1/0.1; ReVeal `official` (HF parquet) — [datasets.yaml lines 3–6, 31–47](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/configs/datasets.yaml).
- Dedup key = SHA-1 of code with comments and all whitespace removed — [v2/common.py lines 58–63](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/common.py); conflicting-label hash groups dropped, one representative per hash kept — [splits.py lines 16–31](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/data/splits.py); stratified random assignment after dedup (lines 48–61); for official splits, cross-split twins removed with test winning (lines 77–89).
- Devign v2: train 21,682 / valid 2,710 / test 2,710, all 45.57% vulnerable; dedup input 27,292, 91 conflicting hashes, 8 duplicates removed, 26 too long — [data_card.md lines 24–37](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/data_card.md).
- ReVeal v2: train 17,613 (1,512 vulnerable, 8.58%), valid 2,258 (203, 8.99%), test 2,268 (227, 10.01%); 219 conflicting hashes in train, 4 in valid, 2 in test; cross-split removed: train 129, valid 7; leakage check 0 — [data_card.md lines 39–52](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/data_card.md). So v2 trains on 288 fewer ReVeal positives than the raw HF train (1,800 → 1,512; computed from the two sources above).
- v2 valid is split into A-pool and B (conformal/threshold set): Devign B 1,355 (617 vulnerable), ReVeal B 1,129 (101 vulnerable) — [data_card.md lines 32–33, 47–48](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/data_card.md).
- "Zero leakage" in v2 refers to this comment/whitespace-insensitive hash — [v2 README line 35](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/README.md); [data_card.md line 5](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/data_card.md).
- The v2 plan explicitly does not rerun v1 ("Không chạy lại v1"; v1 used Qwen, so not directly comparable) and lists baselines "không có v1" — [VulGuard_v2_implementation_plan.md lines 7, 20, 343](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/VulGuard_v2_implementation_plan.md).

**Test-set composition**
- v1 released Devign test: 2,726 records, 1,264 vulnerable (46.37%); all-positive F1 on it 0.6336 — computed from [grace_hybrid_predictions_devign.csv `ground_truth`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/grace_hybrid_predictions_devign.csv) (TP 1,196 + FN 68 also in [devign_results_summary.json `metrics`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/devign_results_summary.json)). v2 Devign test 45.57%, all-positive (B0) F1 0.6261 — [tables.md line 8](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/tables.md).
- ReVeal: v1 test (HF test) 10.11% vulnerable → all-positive F1 0.1837 (computed); v2 10.01% → B0 F1 0.1820 — [tables.md line 28](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/tables.md). v2's ReVeal test is the HF test minus 6 records (2 too long, 4 in 2 conflicting-label groups) — [data_card.md line 50](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/data_card.md).

**Overlap / leakage checks (computed, `a3_overlap.py`)**
- Record ids map 1:1 (v1 `devign-N`, v2 `devign_{N:05d}`, both = row index in `function.json`) — [v1 datasets.py lines 141–157](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/baseline/baseline2/datasets.py); [v2 data/loaders.py `load_devign`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/data/loaders.py). Of v1's 2,726 Devign test records: 2,159 are in v2 train, 301 in v2 valid, 258 in v2 test, 8 were dropped by v2 dedup. Exact-code match to v2 train: 2,159; comment/whitespace-insensitive match: 2,161; labels agree on all 2,718 records present in v2 — computed from the v1 CSV, `function.json` and [devign/records.parquet](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/devign/records.parquet).
- Paired comparison on the 258 records in both test sets (107 vulnerable): v1 F1 0.618 (P 0.469, R 0.907; TP 97, FP 110, FN 10), v1 calibrated-score AUC 0.684; v2 at θ_B F1 0.622 (5-rep mean, range 0.608–0.629), AUC 0.688; all-positive F1 0.586 — computed from v1 CSV and [devign/prefilter/prefilter_scores.parquet `p_hat_beta`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/devign/prefilter/prefilter_scores.parquet) + [operating_points.json `f1B.theta`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/devign/decision/operating_points.json).
- Re-running v1's split code (seed 42/43) locally does not reproduce the released partition (282 of 2,731 test ids overlap; sizes 21,854/2,733/2,731 vs released test 2,726). On this v1-style split: 0 exact-hash twins across train/test (by construction); 7 of 2,731 test records have a comment/whitespace-insensitive twin in train, 6 of them with the opposite label; Devign has 99 such twin groups in total, 91 with conflicting labels — computed (`a3_overlap.py`).
- ReVeal HF split as used by v1: 59 test records have a comment/whitespace-insensitive twin in HF train (56 exact after v1 normalization); 29 of the 59 are vulnerable; in all 59 cases the train twin carries the opposite label. HF train itself has 219 twin groups, all 219 label-conflicting — computed from `data/reveal/*.parquet`.

### Inferences
- "Beating v1" is not like-for-like on any dataset: different realized partitions (Devign/Big-Vul), different Big-Vul file, different training data after dedup (ReVeal), and a different decision stage. On Devign the most comparable quantity — lift over the all-positive baseline on each system's own test set — is +0.039 for v1 (0.6723 − 0.6336) vs +0.044 for v2 (0.6697 − 0.6261), and the only paired check (n = 258) shows no difference.
- Exact-duplicate leakage cannot inflate v1: cross-split exact twins are rare in Devign and, in ReVeal, always carry the opposite label (they would hurt a memorizing model). The ReVeal test sets of v1 and v2 are ~99.7% identical (if v1 used the HF test as stated), so test composition cannot explain the ReVeal gap.
- v2's "zero leakage" covers exact (comment/whitespace-insensitive) duplicates only; near-twins remain (Q6).

### Gaps
- v1's exact Devign/Big-Vul partitions cannot be regenerated locally (split code not reproducible with sklearn 1.9.1 / unknown input order); the HF 217k Big-Vul file is not in `data/`; record-level ReVeal/Big-Vul outputs of v1 were never committed — [top README line 59](/home/khanhtg/Documents/VulGuardVN/README.md). A paired v1–v2 comparison on ReVeal is therefore impossible from the repo even though the test sets nearly coincide.

## Q2. How was v1's operating point chosen, why is recall exactly 0.5000 on ReVeal and Big-Vul, was anything tuned on test, and what do the per-seed rows show?

### Takeaway
v1 chooses τ_low for 0.995 validation recall and τ_high for max validation F1 (≥ 0.20); nothing in the code targets a final recall of 0.5, so ReVeal/Big-Vul recall ≈ 0.50 is an emergent property of the Qwen verifier deciding 87–93% of functions. I found no test-set tuning in the code, but the ReVeal/Big-Vul run configurations were never recorded. The released ReVeal metrics are arithmetically impossible as positive-class metrics on a 2,274-record test set, and the per-seed CSV contains variations the documented protocol cannot produce.

### Cited Findings
- τ_low = `choose_low_threshold(calibrated, labels, TARGET_RECALL)` with `GRACE_TARGET_RECALL` default 0.995; τ_high = `choose_best_f1_threshold(..., minimum=max(τ_low, 0.20))`; `"threshold_selection_split": "validation"` — [05_calibrate_budget_controller.py lines 22, 29, 233–251, 280](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/baseline/baseline2/05_calibrate_budget_controller.py). The ReVeal notebook config sets `TARGET_RECALL = 0.995`, `HIGH_RISK_THRESHOLD_STRATEGY = 'f1'` — [grace-improve-reveal.ipynb config cell](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/grace-improve-reveal.ipynb). Paper: thresholds chosen on validation; the calibrator is selected in-sample on the same validation split, which also drives early stopping (§III-C) — [v1 paper](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/1571309665.pdf).
- Routing: p ≤ τ_low → direct negative; p ≥ τ_high → direct positive (δ_high = 1); otherwise LLM (Algorithm 1) — [v1 paper](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/1571309665.pdf). Devign released run: τ_low 0.130435, τ_high 0.266667, isotonic, `call_llm_for_high: false`; 2,280 high / 348 inspect / 98 skip — [devign_results_summary.json `run_signature`, `routing`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/devign_results_summary.json).
- ReVeal: inspect 1,976, high 235, skip 63; decision sources llm 1,976 / prefilter 298; `run_signature: null`; "converted_from: reveal.txt … not recomputed from record-level predictions" — [reveal_results_summary.json lines 24–48](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/reveal_results_summary.json). Big-Vul: inspect 20,226 / high 1,142 / skip 341; `run_signature: null` — [bigvul_results_summary.json](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/bigvul_results_summary.json); [top README line 28](/home/khanhtg/Documents/VulGuardVN/README.md).
- Test predictions are only produced at inference (`predict_feature_store(DATASET_NAME, "test", …)`), and no test-split threshold selection appears in the searched scripts/notebooks — [full_pipeline.ipynb](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/full_pipeline.ipynb) (inference cell); [05_calibrate_budget_controller.py](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/baseline/baseline2/05_calibrate_budget_controller.py).
- Per-seed rows (25 per dataset; mean ± SD, ddof = 1) — computed from [runseed_metrics.csv lines 2–76](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/runseed_metrics.csv):
  - ReVeal (lines 52–76): F1 0.5221 ± 0.0052 (0.5115–0.5319); P 0.5448 ± 0.0123; R 0.5017 ± 0.0144 (0.4787–0.5281); prefilter ROC-AUC 0.8293 ± 0.0044; PR-AUC 0.4225 ± 0.0055; LLM call ratio 0.8668 ± 0.0074 (0.8524–0.8803); test size 2,274.1 ± 1.9 (2,271–2,278).
  - Big-Vul (lines 27–51): F1 0.4011 ± 0.0028 (0.3967–0.4092); P 0.3350 ± 0.0044; R 0.5000 ± 0.0079 (0.4864–0.5174); ROC-AUC 0.8421 ± 0.0029; PR-AUC 0.3890 ± 0.0055; LLM 0.9318 ± 0.0090 (0.915–0.9449); test 21,711.9 ± 30.2 (21,658–21,778).
  - Devign (lines 2–26): F1 0.6667 ± 0.0053; R 0.9210 ± 0.0235; ROC-AUC 0.6985 ± 0.0049; LLM 0.1637 ± 0.0326. SD of the five seed means: Devign 0.0041, Big-Vul 0.0020, ReVeal 0.0037. All match paper Table I and §IV-D.
- Anomalies in the CSV (computed): test size varies between repetitions of the same seed (ReVeal seed 42: 2,273/2,274/2,274/2,274/2,275 at lines 55, 60, 65, 70, 75; Devign seed 42: 2,726/2,730/2,726/2,727/2,728; Big-Vul seed 42: 21,702–21,736), although the split code is deterministic for a fixed seed ([02_create_splits.py lines 24–42](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/baseline/baseline2/02_create_splits.py)) and ReVeal is said to keep the released split. Devign `prefilter_pr_auc` is exactly 0.653 in six rows (lines 15, 16, 20, 21, 25, 26) whose test sizes all differ.
- ReVeal summary arithmetic (computed): n = 2,274, accuracy 0.8491644678979772 = 1,931/2,274, recall 0.5, precision 0.5447053675612601. No integer confusion matrix satisfies all three, and the precision is not k/d for any denominator d ≤ 2,274. With the HF test's 230 positives, recall 0.5 ⇒ TP = 115 ⇒ 211.1 predicted positives — fewer than the 235 high-band functions that are predicted positive without the LLM. Keeping n, accuracy, recall and 230 positives fixed gives TP 115, FP 228, P = 0.335, F1 = 0.401 — [reveal_results_summary.json `metrics`, `routing`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/reveal_results_summary.json). (Devign's summary is integer-consistent: P = 1,196/2,294.)
- The Big-Vul summary (P 0.335, R 0.5) and the CSV row for the same run (Big-Vul, rep 1, seed 42: P 0.3342, R 0.5022, F1 0.4013, line 30) disagree slightly — [bigvul_results_summary.json](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/bigvul_results_summary.json); [runseed_metrics.csv line 30](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/runseed_metrics.csv).

### Inferences
- Recall ≈ 0.50 on ReVeal/Big-Vul is not a tuned target but the outcome of LLM verdicts on 87–93% of functions; the near-exact 0.5000 mean on Big-Vul looks coincidental. There is no evidence of test tuning, but it cannot be excluded for ReVeal/Big-Vul because their configs and record-level outputs are missing.
- The ReVeal headline (P 0.545, R 0.500, F1 0.521) cannot be exactly right. Assuming the test set is the 230-positive HF test split (consistent with "samples 2,274" and the paper's footnote), the internally consistent reading from accuracy + recall is P ≈ 0.335, F1 ≈ 0.401, which would be below v2's 0.430. This needs v1's raw `reveal.txt` or a rerun before it can be stated as fact.
- Because same-seed repetitions changed test size, `runseed_metrics.csv` cannot be treated as 25 runs of the documented deterministic protocol; it is not independently auditable.

### Gaps
- `reveal.txt` and `bigvul.txt` (the sources of the summaries) and any ReVeal/Big-Vul predictions or run signatures are absent; the multi-seed notebooks for ReVeal/Big-Vul are 3-cell dry-run stubs without outputs — [reveal_multiseed.ipynb](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/revision_experiments/E01_multiseed/reveal_multiseed.ipynb).

## Q3. Ranking quality vs threshold choice vs test composition (ReVeal and Devign)

### Takeaway
On ReVeal, a test-tuned threshold lifts v2 only from 0.429 to 0.443, and at v1's operating point (R = 0.5) v2's precision is 0.389 against v1's claimed 0.545. Positive rates differ by 0.1 point. The ReVeal gap is therefore a ranking gap (or a reporting artifact), not a threshold or test-composition gap, and v1's own prefilter ranked worse than v2's (PR-AUC 0.423 vs 0.463). On Devign, v2 sits at its ranking ceiling (0.670 vs oracle 0.676), and v1's 0.672 is a "flag ~84%" point whose margin over the trivial baseline is no larger than v2's.

### Cited Findings
All v2 numbers are computed (`a2_v2_thresholds.py`) from [reveal/prefilter/prefilter_scores.parquet](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/reveal/prefilter/prefilter_scores.parquet) and [devign/prefilter/prefilter_scores.parquet](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/devign/prefilter/prefilter_scores.parquet) (`p_hat_beta`, `split == test`, reps 1–5) with θ from [reveal/decision/operating_points.json `<rep>.f1B.theta`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/reveal/decision/operating_points.json) and [devign/decision/operating_points.json](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/devign/decision/operating_points.json).

**ReVeal (v2 test n = 2,268, 227 vulnerable = 10.01%)**
- Ranking: ROC-AUC 0.8171, PR-AUC 0.4627 (matches [prefilter_metrics.csv lines 75–83](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/prefilter_metrics.csv) and [v2 README line 25](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/README.md)).
- θ_B per rep 0.14/0.15/0.14/0.14/0.16 (mean 0.146), F1 on B 0.4406 (`objective_on_b`). Test F1 at θ_B 0.4294 (P 0.351, R 0.553), flags 15.8% of functions; final v2 decisions F1 0.4302 — [tables.md line 37](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/tables.md).
- Oracle test-tuned threshold: F1 0.4434 (per rep 0.438–0.457; P 0.398, R 0.507; threshold ≈ 0.19, flags 12.9%).
- Recall = 0.5 operating point: P 0.389, F1 0.438 (per rep 0.434–0.449).
- Averaging p̂ over the 5 reps: AUC 0.8181, AP 0.4669, oracle F1 0.4490.
- B7 (fine-tuned UniXcoder): AUC 0.809, AP 0.413, F1 0.4026, oracle F1 0.4161 — computed from [reveal/baselines/b7_unixcoder_ft.parquet](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/reveal/baselines/b7_unixcoder_ft.parquet); [b7_summary.json `test_f1`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/reveal/baselines/b7_summary.json).
- Calibration set B is 8.95% vulnerable vs 10.01% on test (computed from `subset == b`).
- v1 claims P 0.5447 at R 0.5000 (F1 0.5214) with prefilter PR-AUC 0.4226 — [reveal_results_summary.json `metrics`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/reveal_results_summary.json). v2's LLM layer alone scores F1 0.2233 on 100% of ReVeal and zero-shot gpt-oss-20b 0.1775 — [tables.md lines 30–31](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/tables.md).

**Devign (v2 test n = 2,710, 1,235 vulnerable = 45.57%)**
- AUC 0.7311, AP 0.7173; θ_B 0.32–0.36; test F1 at θ_B 0.6697 (P 0.544, R 0.871; flags 72.9%) = B1 = v2 — [tables.md lines 9, 17](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/tables.md); oracle F1 0.6762 (P 0.533, R 0.926; flags 79.2%); R = 0.5: P 0.656, F1 0.568; B7 oracle F1 0.6733; 5-rep-averaged p̂ oracle F1 0.6765.
- v1 released Devign run predicts 2,294 of 2,726 functions positive (84.2%; TP 1,196 + FP 1,098) — [devign_results_summary.json `metrics`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/devign_results_summary.json).
- v1's LLM on Devign: in the 348-function inspect band (20.4% vulnerable) Qwen answered "Non-vulnerable" 334 times and "Vulnerable" 14 times (accuracy 0.790 vs majority-class 0.796); labelling the whole inspect band negative would give F1 0.6716 vs the reported 0.6723 — computed from [grace_hybrid_predictions_devign.csv `risk_band`, `prediction`, `llm_label`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/grace_hybrid_predictions_devign.csv). The isotonic calibrated score has only 58 distinct values (AUC 0.6986).

### Inferences
- ReVeal decomposition: threshold choice ≈ 0.014 F1 (0.429 → 0.443, partly because B is less positive than test); test composition ≈ 0 (trivial-F1 difference 0.0017); the remaining ≈ 0.08 to v1's 0.521 cannot be bought with any threshold on v2's score. Because v1's own prefilter ranked worse than v2's, a genuine v1 advantage would have to come from its LLM stage (87% of ReVeal functions). That conflicts with v2's evidence that LLMs add no signal on ReVeal and with v1's own Devign log, where the LLM contributed +0.0007 F1. Q2's arithmetic inconsistency is the more parsimonious explanation; Q6's twin artifact is a second candidate.
- Devign: the 0.672 vs 0.670 difference is smaller than v1's seed SD (0.0053) and smaller than the 0.0075 trivial-F1 shift caused by the different positive rates (46.37% vs 45.57%). Both systems operate near "flag almost everything", where F1 mostly tracks the base rate.

### Gaps
- v1's per-record ReVeal scores are missing, so v1's PR curve (precision at R = 0.5 from the prefilter alone) cannot be computed. For Devign, the v1/v2 comparison at equal flag rate is limited to the 258 common test records.

## Q4. Where do v2's errors concentrate, which views carry the signal, and what does stacking add?

### Takeaway
Ranking quality collapses on long functions: Devign AUC falls from 0.82 (≤128 tokens) to 0.61 (>1,024), where the prefilter flags 88–95% of functions. ReVeal's weak spots are the debian subset (F1 0.35 vs chrome 0.56) and functions without a near-twin in train (F1 0.22). Joern failure is a minor factor and CWE cannot be analysed. The fine-tuned view carries the most signal and the token view is second; the frozen-UniXcoder "semantic" view is nearly redundant. Dropping the AST view raises ReVeal F1, and joint fusion has 1-rep hints of gains on ReVeal/PrimeVul but loses on Devign.

### Cited Findings
Bucket metrics (computed, `a4_errors_knn.py`; mean over 5 reps at θ_B; lengths from [features/ids.parquet `n_code_tokens`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/reveal/features/ids.parquet); Joern status from [llm/decisions.parquet `reason == joern_error`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/reveal/llm/decisions.parquet); similarity from [retrieval/max_sim.parquet](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/reveal/retrieval/max_sim.parquet)):

| ReVeal bucket | share of test | % vulnerable | AUC | F1 | recall | flag rate |
|---|---|---|---|---|---|---|
| ≤128 tokens | 46.1% | 5.6 | 0.793 | 0.417 | 0.342 | 0.036 |
| 129–320 | 28.7% | 9.2 | 0.798 | 0.423 | 0.493 | 0.123 |
| 321–512 | 9.5% | 11.2 | 0.813 | 0.409 | 0.642 | 0.239 |
| 513–1,024 | 9.4% | 19.7 | 0.690 | 0.389 | 0.610 | 0.422 |
| >1,024 | 6.3% | 29.2 | 0.681 | 0.494 | 0.829 | 0.688 |
| chrome | 18.5% | 19.5 | 0.817 | 0.564 | 0.737 | 0.315 |
| debian | 81.5% | 7.8 | 0.802 | 0.352 | 0.450 | 0.122 |
| Joern error (229 fns) | 10.1% | 7.9 | 0.855 | 0.381 | 0.389 | 0.082 |
| max cos to train < 0.80 | 58.5% | 4.2 | 0.711 | 0.220 | 0.286 | 0.068 |
| max cos ≥ 0.98 | 10.2% | 43.7 | 0.623 | 0.555 | 0.705 | 0.674 |

| Devign bucket | share | % vulnerable | AUC | F1 | flag rate |
|---|---|---|---|---|---|
| ≤128 tokens | 34.4% | 43.7 | 0.817 | 0.709 | 0.549 |
| 129–320 | 29.6% | 48.3 | 0.726 | 0.687 | 0.709 |
| 321–512 | 13.5% | 45.8 | 0.676 | 0.641 | 0.880 |
| 513–1,024 | 13.5% | 44.9 | 0.623 | 0.621 | 0.933 |
| >1,024 | 9.0% | 44.4 | 0.610 | 0.627 | 0.954 |
| FFmpeg | 34.8% | 50.2 | 0.691 | 0.697 | 0.879 |
| qemu | 65.2% | 43.1 | 0.744 | 0.651 | 0.649 |
| Joern error (123 fns) | 4.5% | 46.3 | 0.654 | 0.650 | 0.746 |
| max cos ≥ 0.98 | 16.5% | 46.1 | 0.575 | 0.619 | 0.783 |

- CWE: "Vulnerable functions with CWE: 0" for both Devign and ReVeal — [data_card.md lines 37, 52](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/data_card.md).
- Fine-tuned view AUC by length on Devign: ≤320 tokens 0.778 → 0.780, 321–512 0.692 → 0.703, >512 0.639 → 0.631 (2 vs 3 epochs at 512 tokens); 52% of Devign functions exceed 320 tokens — [v2 README lines 319–325](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/README.md).
- Drop-one-view ranking (mean of 5 rows each, ROC-AUC / PR-AUC) — computed from [prefilter_metrics.csv](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/prefilter_metrics.csv) row labels:
  - ReVeal: stacked main 0.8171/0.4627; −finetune 0.7994/0.4025; −token 0.8081/0.4058; −numeric 0.8151/0.4340; −ast 0.8150/0.4413; −semantic 0.8164/0.4489; `single-r*` 0.8128/0.4407; `joint-r1` (1 run) 0.8148/0.4591.
  - Devign: main 0.7311/0.7173; −finetune 0.7033/0.6783; −token 0.7191/0.7051; −ast 0.7227/0.7088; −numeric 0.7236/0.7092; −semantic 0.7283/0.7148; `single` 0.7273/0.7128; `joint` 0.7164/0.7043.
- A1 F1 — [tables.md lines 98–102, 113, 131–135, 146](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/tables.md): ReVeal full 0.4302; without ast 0.4406, finetune 0.4153, numeric 0.4137, semantic 0.4281, token 0.4078. Devign full 0.6697; without ast 0.6646, finetune 0.6599, numeric 0.6707, semantic 0.6682, token 0.6688. "A1 bỏ finetune" = the rep-1 base network without stacking — [v2 README line 334](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/README.md).
- Stacking / fusion: A14 joint fusion (1 rep) Devign 0.6636, ReVeal 0.4385, PrimeVul 0.2305 vs full 0.2047; A2 no ensemble Devign 0.6706, ReVeal 0.4272; A4 isotonic Devign 0.6723, ReVeal 0.4274; A3 (no pairwise loss) exists only for PrimeVul, 0.2264 (1 rep) — [tables.md lines 107–109, 123, 125, 140–142](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/tables.md).
- v2 vs B7 is not significant: F1 +0.002 on Devign (p = 0.59), +0.023 on ReVeal (p = 0.26) — [v2 README lines 38–39](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/README.md); [significance.csv](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/significance.csv).

### Inferences
- The fine-tuned view (+0.018/+0.028 AUC; +0.060/+0.039 AP on ReVeal/Devign) and the token view account for most of the signal; the frozen semantic view adds ≤ 0.003 AUC. The AST view hurts ReVeal F1 by 0.010 despite a slight AP gain, which suggests threshold/noise effects rather than useful signal.
- Stacking the fine-tuned logit over the base network is what lifts the prefilter above B7. The joint alternative is unresolved (Devign −0.006, ReVeal +0.008, PrimeVul +0.026, each 1 rep) and needs 5 reps.
- On Devign, the >320-token functions (36% of test) have AUC 0.61–0.68 and are flagged at 88–95%, effectively "all-positive". This is the clearest legitimate ranking headroom, and it lines up with the fine-tuned view's 512-token truncation.
- On ReVeal, recall is poor on short functions (0.34 at ≤128 tokens, 46% of test) and on debian, where most functions and most false negatives sit.

### Gaps
- Per-bucket metrics for v1 cannot be computed for ReVeal/Big-Vul (no record-level outputs). The `single-r*` and `lovo-*` rows of `prefilter_metrics.csv` are not documented line by line; the exact stacking configuration per row label was inferred from README line 334 only.

## Q5. What would a fair "v1 under v2's protocol" baseline take?

### Takeaway
No such code exists in the repository, and the v2 plan explicitly excluded it. It is mechanically easy, because v1 reads splits from `GRACE_SPLITS_DIR`, so exporting v2's records in v1's jsonl format would be enough. The cost is GPU time for the Qwen-7B verifier, about 3 h per run per Devign/ReVeal run on Kaggle 2×T4, so about 30 GPU-hours for 5 reps of both. A near-free proxy, v2's A1 "leave out finetune" (v1-like four views, no stacking), already exists: F1 0.660 Devign, 0.415 ReVeal.

### Cited Findings
- No exporter of v2 splits to v1 format and no v1-on-v2-split runner exist; plan decision D1 says "Không chạy lại v1", and §7.3 is "Baseline (không có v1)" — [VulGuard_v2_implementation_plan.md lines 20, 343](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/VulGuard_v2_implementation_plan.md).
- v1 reads processed data and splits from env vars `GRACE_PROCESSED_DIR` and `GRACE_SPLITS_DIR` — [v1 common.py lines 39–40](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/baseline/baseline2/common.py). The revision harness sets `GRACE_SPLITS_DIR` per run and has `validate_split_integrity`, which rejects duplicate ids and code-hash leakage — [experiment_config.py lines 155, 245](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/revision_experiments/experiment_config.py). The expected format is train/val/test jsonl + `split_index.csv` + `split_summary.json` — [02_create_splits.py lines 45–67, 69–81](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/baseline/baseline2/02_create_splits.py).
- v2 `records.parquet` holds `id`, `split`, `subset`, `code`, `label`, `project`, `code_hash` for every record — [reveal/records.parquet](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/reveal/records.parquet) (schema).
- Cost data: one end-to-end v1 run takes about 3 h on Devign and ReVeal and about 24 h on Big-Vul on Kaggle with 2× T4 (§IV-C) — [v1 paper](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/1571309665.pdf). The LLM mean latency is 12.55 s per call (Devign) — [top README line 38](/home/khanhtg/Documents/VulGuardVN/README.md); [devign_results_summary.json `timing_ms.llm_mean_per_llm_call`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/devign_results_summary.json). ReVeal routes 1,976 LLM calls per run — [reveal_results_summary.json `llm_calls`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/reveal_results_summary.json). The verifier is `unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit` (same file, `run_signature`). The local machine has a Quadro P2000 4 GB — [v2 README line 4](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/README.md).
- Existing proxy: v2's four base views mirror v1 (token CNN, AST-like skeleton CNN using v1's `build_skeleton`, UniXcoder projection, 24 numeric features) — [plan line 239](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/VulGuard_v2_implementation_plan.md); [v2 README line 266](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/README.md). A1 "leave out finetune" scores F1 0.6599 on Devign and 0.4153 on ReVeal ([tables.md lines 99, 132](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/tables.md)) with AUC 0.7033 / 0.7994 ([prefilter_metrics.csv `lovo-finetune` rows](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/prefilter_metrics.csv)).

### Inferences
- A fair rerun needs:
  - a ~50-line exporter that maps v2's train, valid (or B only) and test into v1's train/val/test files;
  - v1's TensorFlow prefilter and calibration on those files (minutes);
  - the Qwen-7B inspect stage on Kaggle: about 3 h × 5 reps × 2 datasets ≈ 30 T4-hours, plus about 24 h per Big-Vul rep;
  - record-level predictions and run signatures saved, so paired tests (McNemar/bootstrap) against v2 become possible.
- A Qwen-7B 4-bit verifier probably will not fit the local 4 GB P2000; this is not tested.
- Cheapest informative steps, in order:
  1. v1 prefilter-only on v2 splits. This is probably sufficient for Devign, where v1's LLM changed F1 by +0.0007.
  2. One full v1 run on ReVeal's official HF split with record-level outputs. This would settle the Q2 inconsistency, because v1's and v2's ReVeal test sets are ~99.7% the same records.

### Gaps
- No measured v1 runtime per stage for ReVeal beyond the paper's ~3 h; the VRAM requirement of the 4-bit 7B verifier was not tested on the local GPU.

## Q6. Other internal evidence: promising levers and dead ends

### Takeaway
The single largest lever is a benchmark artifact. Near-duplicate "twins" (cosine ≥ 0.98, typically the patched/unpatched version of the same function) are split across train and test, and their labels are anti-correlated. A label-free rule built on this matches v1's ReVeal F1 (0.522). Stacking it with v2's score, fitted on B only, lifts ReVeal F1 from 0.43 to 0.61 and Devign from 0.670 to 0.690. This is leakage of the benchmark construction, not detection skill. It should be used to (a) design a twin-aware split and (b) qualify any v1/v2 comparison, not sold as a method gain. The legitimate levers left are long-function modelling, the debian/short-function recall problem, and possibly joint fusion. Everything on the LLM side is confirmed dead on Devign/ReVeal.

### Cited Findings
- Twin structure on v2's ReVeal test (computed, `a4_errors_knn.py`/`a5_twin.py`, frozen UniXcoder embeddings [reveal/features/unixcoder.npy](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/reveal/features/unixcoder.npy), 512 tokens, mean-pooled, normalized per [unixcoder_config.json](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/reveal/features/unixcoder_config.json); neighbours drawn from v2 train only):
  - 231 test functions (10.2%) have a train neighbour with cosine ≥ 0.98, and 101 of the 227 test positives (44.5%) are among them. The vulnerable rate is 43.7% inside this bucket vs 6.2% outside (B set: 39.0% vs 6.0%).
  - The nearest neighbour's label is wrong for 80% of them (1-NN accuracy 0.199); only 7 of the 101 positives have a vulnerable nearest neighbour.
  - The rule "cos ≥ 0.98 and nearest train label = 0 ⇒ vulnerable" alone flags 133 functions: TP 94, P 0.707, R 0.414, F1 0.522.
  - Logistic stacking of logit(p̂) + nearest-neighbour cosine + twin-flip terms, fitted and thresholded on B (test labels unused), gives on test (5 reps): F1 0.4294 → 0.6074 (per rep 0.594–0.623), AUC 0.817 → 0.860, AP 0.463 → 0.661.
- The same on Devign: the bucket holds 16.5% of test, with no base-rate shift (46.2% vs 45.5%); 1-NN accuracy is 0.345. The rule alone scores F1 0.193 (P 0.609, R 0.115). The stack moves F1 0.6697 → 0.6898 (per rep 0.687–0.692), AUC 0.731 → 0.768, AP 0.717 → 0.750 (computed, `a5_twin.py`).
- Plain kNN label voting (no flip) is weak and adds nothing when stacked: ReVeal kNN-10 AUC 0.760, oracle F1 0.387; Devign kNN-10 AUC 0.663 (computed, `a4_errors_knn.py`).
- v2's router already uses `max_sim_to_demo_bank` as a feature (e.g. importance 134.9 in `rep1_cr1`), but the router only decides LLM routing, whose budget the guard sets to 0 — [reveal/decision/router_importance.json](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/reveal/decision/router_importance.json); [v2 README §0.3](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/README.md).
- In v1's ReVeal setting (HF split as-is), even exact twins of 59 test functions sat in train with the opposite label (Q1); v1's inspect prompt used 2 retrieved UniXcoder demonstrations per function — [devign_results_summary.json `run_signature.inspect_demos`, `retrieval_backend`](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/devign_results_summary.json).
- LLM-side pilots, all failing their pre-registered criteria:
  - gpt-oss-120b: fusion gain +0.001 (Devign) / +0.028 (ReVeal), CI includes 0 — [pilot120_summary.md](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/pilot120_summary.md).
  - Knowledge RAG: ≤ +0.049, CI includes 0; "vuln. rate" 0.49–0.72 — [kbrag_summary.md](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/kbrag_summary.md).
  - Self-consistency: vote AUC 0.50–0.55; ReVeal fusion +0.057 [+0.005, +0.114], attributed to the Joern-failure flag — [selfcons_summary.md](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/selfcons_summary.md); [v2 README lines 104, 147](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/README.md).
  - Frozen Qwen2.5-Coder-0.5B view: +0.001 AUC — [qwen_view_summary.md](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/qwen_view_summary.md).
- Oracle router F1 0.7548 (Devign) / 0.6083 (ReVeal) — [tables.md lines 14, 34](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/tables.md). The README notes that a random-coin oracle scores higher (0.766 / 0.673) — [v2 README line 112](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/README.md).
- Robustness on PrimeVul: renaming variables shifts the prefilter score by 0.566 on average vs 0.167 for dead code; skip-miss 0.88% vs 0.22% — [rq5_robustness_summary.json](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/results/rq5_robustness_summary.json).
- Snapshots: Devign prefilter AUC was 0.722–0.726 before the 2026-11-25 fixes ([2026-11-25_before_fixes/prefilter_metrics.csv](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts_snapshots/2026-11-25_before_fixes/prefilter_metrics.csv)) and 0.715–0.722 in the ft512×3 joint snapshot ([2026-11-26_ft512x3_joint/prefilter_metrics.csv](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts_snapshots/2026-11-26_ft512x3_joint/prefilter_metrics.csv)), vs 0.728–0.733 now ([prefilter_metrics.csv lines 39–47](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/prefilter_metrics.csv)).
- v1 `revision_experiments/` (E01–E06) contains only orchestration code and dry-run notebooks; no result files (.json/.csv) are committed — [revision_experiments/](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/revision_experiments/).
- PrimeVul's pairs are kept within one split (train 3,697 / valid 473 / test 427 pairs) — [data_card.md lines 13–15](/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/data_card.md).

### Inferences
- A retrieval-augmented verifier that sees the labelled near-twin (as v1's 2-demo prompt could) has access to the same artifact. That is a plausible mechanism, unverified for v1, for how a Qwen-7B stage might have reached about 0.52 on ReVeal. It is the only internal mechanism found that reaches v1's ReVeal level on v2's test.
- Any "beat v1" claim on ReVeal/Devign is confounded by how much each system exploits cross-split twins. A fair re-evaluation should group near-twins (e.g. cos ≥ 0.98, or diff-based vulnerable/fixed pairing) into the same split for both systems, and/or report results on the twin-free subset: 58.5% of ReVeal test has max cos < 0.80, where v2 F1 is 0.220.
- Exploiting the twin artifact on Devign/ReVeal would "beat v1" numerically but contradicts v2's own leakage stance and should not transfer to PrimeVul's paired split. It is better framed as a diagnostic contribution ("twin leakage inflates function-level benchmarks").
- Legitimate levers still open:
  - long-function handling, e.g. a chunked or sliding-window fine-tuned view, since >512-token AUC is about 0.63;
  - recall on short ReVeal/debian functions;
  - 5-rep confirmation of joint fusion and of dropping the AST view on ReVeal;
  - averaging the 5 prefilter reps (+0.005 oracle F1 on ReVeal);
  - robustness to identifier renaming.
- LLM-layer work on Devign/ReVeal remains a dead end.

### Gaps
- The twin lever was evaluated only on v2's existing splits, with a B-fitted stacker (ReVeal B has 101 positives). It has not been checked under a twin-aware split, on PrimeVul, or with a diff-based (rather than embedding-based) twin definition. Whether v1's prompts actually surfaced the labelled twin cannot be checked without v1's ReVeal retrieval logs.
