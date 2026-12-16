# R3 · seeds 43 and 44 (Kaggle, 13–14 Dec 2026)

Both sessions ran to completion without warnings, and every fit has a `done.json`. The hashes of the report ZIPs match the logs:

- `GUI_THAY_R3_devign.zip`: `88e23960b60c6c5b78bef6667820c776ef48e6b457365a36e80d597844628d34`
- `GUI_THAY_R3_bigvul.zip`: `01deaf28fd31cf0c881250351ac0473545197ed46f222866e0064a432032fa67`

**Environment:** Python 3.13.16, CUDA 13.0, torch 2.11.0+cu130, NumPy 2.1.3, transformers 5.20.2, tokenizers 0.23.3, 2 × Tesla T4. Same as R2.

**Timing.** The locks were created at 14:34 and 14:35 UTC on 13 Dec.

| Session | Run start (UTC) | Wall time | T4 GPU-hours |
|---|---|---:|---:|
| N6 Big-Vul | 13 Dec 15:26 | 2.36 h | 4.7 |
| N5 Devign | 13 Dec 21:03 | 4.79 h | 9.6 |
| Total | | | ≈ 14.3 |

GPU-hours are wall time × 2 GPUs, excluding start-up.

**Quality check.** For functions whose token sequence does not change, the raw and variant logits are identical: `max_abs` = 0.0 for both seeds and both datasets. This covers 2,630 Devign functions and 18,516 Big-Vul functions in the `both` variant.

## Devign (2,732 test functions, 1,185 with a donor)

ROC-AUC. 95% cluster-bootstrap intervals, 2,000 draws, conditional on the fitted models.

| Contrast | Seed 42 (R2) | Seed 43 | Seed 44 | Mean of 43, 44 |
|---|---|---|---|---|
| **D, donor group (primary)** | +0.094 [0.066, 0.122] | +0.077 [0.050, 0.106] | +0.082 [0.053, 0.112] | **+0.080 [0.055, 0.105]** |
| Δcx, donor group | +0.044 | +0.025 | +0.043 | +0.034 [0.020, 0.049] |
| Δflip, donor group | −0.051 | −0.053 | −0.039 | −0.046 [−0.061, −0.030] |
| D, no-donor group | −0.005 | +0.019 | −0.002 | +0.008 [−0.013, 0.027] |
| D donor minus no-donor | +0.100 | +0.059 [0.023, 0.096] | +0.084 [0.050, 0.120] | +0.071 [0.040, 0.105] |
| Raw minus LF added (control) | +0.030 | +0.032 | +0.029 | +0.031 [0.022, 0.040] |

- **D replicates in all three seeds**, and no per-seed CI includes 0. Both components replicate: Δcx is positive and Δflip is negative. In the no-donor group, D ≈ 0.
- Adding the LF changes the tokens of 102 functions, all positive. Their mean logit drops by 6.6 (seed 43) and 5.8 (seed 44). Positives in the top 5% fall from 136 to 102 (seed 43) and 111 (seed 44); mean −29.5 [−41, −17.5]. Raw top 5% is 136/136 positive in all three seeds.

### CPU supplement (`bo_sung/devign_duoi.py --r3`; exploratory, seed 42 IDs held fixed)

- **52 functions score high in every seed.** The seed 43 top 52 shares 48 of 52 IDs with seed 42; seed 44 shares 51. Functions with the tail flag make up 48/52 (seed 43) and 52/52 (seed 44) of the new top 52.
- On the 2,526-ID set (functions missing LF or carrying the tail flag removed), the donor-group D is 0.092, 0.073 and 0.082 in the three seeds; no CI includes 0.
- **Remaining performance (RQ5), on the 2,526-ID set:**

| Seed | AUC cx | AUC TF-IDF | cx minus TF-IDF | Top 5% (k = 126): cx vs TF-IDF |
|---|---:|---:|---|---|
| 42 | 0.568 | 0.559 | +0.009 [−0.015, 0.032] | 71 vs 70 |
| 43 | 0.579 | 0.559 | +0.020 [−0.006, 0.045] | 70 vs 70 |
| 44 | 0.559 | 0.559 | −0.001 [−0.022, 0.021] | 53 vs 70 (−17 [−33, −2]) |

- With the cue functions removed, UniXcoder beats TF-IDF in no seed, and its AUC is only about 0.56–0.58. Seed 44 finds fewer positives than TF-IDF in the top 5%. TF-IDF here is a single fixed fit from the pilot.

## Big-Vul (20,271 anchors, 864 positive)

| Contrast (ROC-AUC) | Seed 42 | Seed 43 | Seed 44 | Mean of 43, 44 |
|---|---|---|---|---|
| **Raw minus both (primary), full set** | — | −0.0003 | −0.0001 | **−0.0002 [−0.0008, 0.0004]** |
| Raw minus trail | — | −0.00002 | −0.00002 | ≈ 0 |
| Raw minus lead | — | −0.0003 | −0.0001 | −0.0002 [−0.0008, 0.0004] |
| Raw minus both, `never_cut` (17,923 functions) | — | −0.0007 | −0.0003 | −0.0005 [−0.0016, 0.0004] |
| Raw minus cx (two separate fits) | +0.252 | +0.194 | +0.217 | **+0.206 [0.173, 0.238]** |

- **The minimal edits barely change the ranking.** `both` changes the tokens of 1,755 functions (232 positive), but the mean logit change is only about 0.006–0.025. Positives in the top 5% change by −0.5 [−1.5, 3].
- **Collapsing whitespace makes the model collapse**, and this replicates in all three seeds. AP falls from 0.832 to 0.127. Positives in the top 5% fall from 686 to 183.5 (mean of the two new seeds). The cx AUC is 0.754 and 0.738.
- This matches the assessment made before the GPU runs: R3 does not edit the strongest cue. That cue is whitespace-only lines (AUC 0.777) and body indentation (AUC 0.825). Almost all of the raw–cx gap therefore lies in cues that R3 left untouched, or in differences due to retraining.
- **Proposed next step:** score `wsline` and `dedent` variants with the saved raw checkpoints of seeds 43 and 44, locked before scoring, at under 1 GPU-hour and without retraining. This was run as R3b (see `../kaggle_results_r3b/`). The checkpoints are in the output of the N6 Kaggle session.

## Files

- `devign/`, `bigvul/`: reports, locks, `summary.csv`, `metrics.json`, per-ID scores for every fit, `done.json` (checkpoints not included).
- `../r3_work/bo_sung/ca_ba_seed/`: the Devign CPU supplement for all three seeds.
