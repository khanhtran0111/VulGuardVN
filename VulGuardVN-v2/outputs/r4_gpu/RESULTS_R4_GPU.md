# R4 results: CodeBERT under the standard CodeXGLUE setup (16 Dec 2026)

## Procedure

| Step | Details |
|---|---|
| Timing (N8) | One epoch of `codebert_full_123456`. No validation accuracy, no test scoring, not reused |
| Lock | Tier `core7`, chosen from the measured timing only. Lock file: `lock/plan/lock.json`. The `deviations` entry in `lock/settings.json` lists every difference from the original code |
| Training code | `code/r4_train.py`, adapted from CodeXGLUE `run.py` and `model.py` at `ac74a628` (originals in `reference/`). Uses the protocol kit's `export_scores` hook and `r4.py choose` |
| Main run (N9) | All 7 runs finished without errors. `r4.py report` returns `R4_TABLES_OK` |
| Actual cost | About 6.4 h on T4×2, i.e. about 12.7 GPU-hours (15.4 estimated beforehand). One epoch: 918 s on `full`, 544 s on `matched` and `clean` |

## Per-run results (checkpoint selected on validation)

| Training set | Seed | Selected epoch | Test accuracy | ROC-AUC | AP | Top 5% (/136) | F1 (p > 0.5) |
|---|---|---|---|---|---|---|---|
| full | 123456 | 4 | 63.54% | 0.709 | 0.682 | 128 | 0.523 |
| matched | 123456 | 4 | 61.57% | 0.671 | 0.630 | 109 | 0.573 |
| matched | 43 | 3 | 61.38% | 0.671 | 0.629 | 111 | 0.540 |
| matched | 44 | 4 | 61.13% | 0.674 | 0.647 | 119 | 0.533 |
| clean | 123456 | 2 | 57.91% | 0.602 | 0.576 | 103 | 0.364 |
| clean | 43 | 3 | 57.47% | 0.596 | 0.577 | 106 | 0.465 |
| clean | 44 | 4 | 55.97% | 0.576 | 0.554 | 100 | 0.493 |

- The published CodeBERT reference is 62.08%. The `full` run reaches 63.54%.
- Predicting every function as negative gives 54.06%.
- Flagging every function gives F1 0.630, higher than the F1 of every run.

## Contrasts (`report/contrasts.csv`, 2,000 bootstrap draws)

| Contrast | Estimate | 95% CI |
|---|---|---|
| **Primary: Accuracy(matched) − Accuracy(clean), mean of 3 seeds** | **+4.25 pp** | **[1.79, 6.66]** |
| ROC-AUC matched − clean | +0.081 | [0.043, 0.121] |
| AP matched − clean | +0.066 | [0.032, 0.104] |
| Top 5% matched − clean | +10.0 | [−0.01, 19.7] |
| Fixed epoch 5, accuracy matched − clean | +5.56 | [2.90, 8.32] |
| full − matched (seed 123456), accuracy | +1.98 | [−0.11, 3.94] |
| 1,777 functions sharing a commit with `full`, matched − clean | +8.23 | [5.39, 11.00] |
| Remaining 955 functions, matched − clean | −3.18 | [−5.67, −0.81] |
| 1,789 functions sharing no commit with validation (sensitivity check) | +0.76 | [−1.08, 2.56] |
| 2,526 functions without cues, matched − clean | +4.12 | [1.72, 6.51] |
| 2,526 functions, ROC-AUC CodeBERT clean − TF-IDF clean | +0.008 | [−0.012, 0.028] |

## Interpretation

- **The effect sits in functions linked to the training set.**
  - At equal training-set size, keeping commit and near-duplicate links to the test set raises accuracy by 4.25 points.
  - The gain lies in test functions that have a same-commit function in train: +8.2 points.
  - Functions without such links do better when trained on `clean`: −3.2 points.
  - This contrast cannot separate commit links from near-duplicate links.
- **The group sharing no commit with validation.**
  - The confidence interval includes 0.
  - This group mixes 706 functions that are still linked to `matched` with 1,083 functions that are not.
  - Post hoc point estimates (descriptive only) are +6.8 and −3.2 points, which cancel out.
  - A fixed epoch 5 (no checkpoint selection) gives +5.56 points, so the effect is not caused by selecting checkpoints on validation; the sensitivity check, however, cannot tell the two explanations apart.
- **On the 2,526 functions without cues.** CodeBERT trained on `clean` is indistinguishable from TF-IDF trained on `clean`.
