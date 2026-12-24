# R5.2 results: CodeBERT after also matching on commit size

A sensitivity analysis of the R4 result. It was specified after the R4 and TF-IDF results were known,
and its design was locked before any score of the new runs was read. R4 stays the main result.

## Design

| Training subset | Name in the paper | Relation to `clean` |
|---|---|---|
| `clean` | Clean | No commit or near-duplicate link to a test function |
| `matched` | Matched | Same size and same joint counts of project, label, length bin and the two formatting cues |
| `six_orig` | Size-matched | As `matched`, and also the same counts of commit size in the full training set |

All three hold 12,896 functions. `matched` and `six_orig` share 9,935 of them; 2,961 were replaced.
Training, checkpoint selection and scoring follow R4 (`r4_gpu/code/r4_train.py`), with seeds 123456,
43 and 44. Lock: `lock/six_lock.json`.

| Same-commit exposure | `matched` | `six_orig` |
|---|---|---|
| Training functions sharing a commit with a test function | 4,137 | 2,014 |
| Test functions sharing a commit with a training function | 1,554 | 1,589 |
| Same-commit train–test pairs | 25,357 | 5,552 |
| Mean / median training functions per exposed test function | 16.3 / 4 | 3.5 / 2 |

1,434 test functions are exposed under both subsets, 120 only under `matched` and 155 only under
`six_orig`, so 275 change status while the total moves by 35.

## Accuracy differences

Percentage points, mean of three seeds, 95% paired cluster-bootstrap intervals (2,000 draws).

| Checkpoint | Contrast | 123456 | 43 | 44 | Mean [95% CI] |
|---|---|---:|---:|---:|---:|
| Validation | **six_orig − clean** | +2.20 | +1.46 | +3.04 | **+2.23 [0.46, 4.29]** |
| Validation | matched − clean (R4) | +3.66 | +3.92 | +5.16 | +4.25 [1.79, 6.66] |
| Validation | six_orig − matched | −1.46 | −2.45 | −2.12 | −2.01 [−3.69, −0.28] |
| Epoch 5 | six_orig − clean | +2.78 | +3.07 | +4.98 | +3.61 [1.89, 5.32] |
| Epoch 5 | six_orig − matched | −1.68 | −2.12 | −2.05 | −1.95 [−3.71, −0.09] |

Mean accuracy: `clean` 57.11%, `six_orig` 59.35%, `matched` 61.36%.

| Test functions | matched − clean | six_orig − clean |
|---|---:|---:|
| 1,777 that share a commit with the full training set | +8.23 [5.39, 11.00] | +3.75 [1.51, 6.26] |
| 955 that do not | −3.18 [−5.67, −0.81] | −0.59 [−2.48, 1.14] |
| Difference between the two groups | +11.41 [7.38, 15.01] | +4.35 [1.54, 7.38] |
| 2,526 without either formatting cue | +4.12 [1.72, 6.51] | +2.60 [0.88, 4.53] |

The gap between the two groups narrows by 7.07 points [3.53, 10.30].

## Post hoc ROC-AUC

| Test functions | matched − clean | six_orig − clean | six_orig − matched |
|---|---:|---:|---:|
| All | +0.081 [0.043, 0.121] | +0.037 [0.015, 0.063] | −0.044 [−0.066, −0.020] |
| 1,777 that share a commit | +0.138 [0.088, 0.189] | +0.055 [0.026, 0.087] | −0.083 [−0.110, −0.053] |
| 955 that do not | −0.030 [−0.057, −0.003] | 0.000 [−0.018, 0.017] | +0.030 [0.003, 0.057] |
| Difference between the two groups | +0.169 [0.113, 0.225] | +0.055 [0.022, 0.091] | −0.113 [−0.153, −0.072] |
| 2,526 without either cue | +0.092 [0.053, 0.133] | +0.038 [0.015, 0.065] | −0.055 [−0.078, −0.029] |

`posthoc/operating_points.csv` lists accuracy, ROC-AUC, flag rate, true-positive rate and
false-positive rate at p > 0.5 for every run.

## Interpretation

- After matching on commit size as well, the accuracy difference from `clean` is about half the R4
  value and stays positive in all three runs. A fixed fifth epoch gives the same direction.
- The remaining difference lies in test functions that share a commit with the training set.
- Matching on commit size also changes the number of same-commit pairs and which functions are in
  the training set, so the reduction cannot be attributed to commit size alone.
- The intervals describe uncertainty from sampling test clusters given three trained runs. They do
  not cover variation from retraining.

## Files

| Path | Contents |
|---|---|
| `code/six_orig/` | Design, training, scoring and report code, kept as it ran; `verified/` holds the reference design |
| `code/paired/membership.csv` | Test and training membership, label, cluster and cue flags by function ID |
| `lock/` | Locked design: training IDs, pairs with `clean`, test groups, code hashes |
| `results/scores/` | Per-function scores, training history and receipt of each run |
| `results/report/` | Tables written by the notebook |
| `posthoc/recompute.py` | Independent recomputation of the tables above from the per-function scores (NumPy only) |

Two helper files written by the kit (`GUI_THAY_R52.zip` and a Vietnamese `SUMMARY.md`) appear in the
log and are not stored here, because they repeat the tables in `results/report/`.

## Rerun

```bash
python r5_gpu/posthoc/recompute.py --out <new folder>
python r5_gpu/code/six_orig/run6.py report --plan r5_gpu/lock --pin <SHA-256 of six_lock.json> --work r5_gpu/results/scores --out <new folder>
```
