# Two CPU analyses (11 Dec 2026)

Both are exploratory analyses run after the test set had been opened. No model was retrained.

## (a) Formatting cues reveal the label in Devign

Scripts: `pilot_top5_diagnostics.py`, `split_artifact_check.py`, `pilot_artifact_check.py`. Outputs: `pilot_top5/`, `split_artifact_check.csv`, `pilot_artifact_check.json`.

**Findings**
- In the original `function.json`, a normal function has blank lines between its lines (`\n\n`) and ends with a newline.
- **1,793 functions do not end with a newline, and 100% of them are vulnerable.** They make up 14.4% of all vulnerable functions.
- This format follows the commit: in 1,317 commits every function has the unusual format.
- The official test set contains 181 such functions, all vulnerable.

**Pilot**
- The UniXcoder top 5% is 136/136 correct in both arms, and all 136 functions carry the unusual format.
- Two alternative explanations were ruled out: near-duplicates (median similarity 0.12) and same-name functions in train (33%, close to the overall 29%).

**Pipeline v2 (split 1 and split 2)**
- v2 strips the trailing newline, but 746 functions without blank lines remain, almost all vulnerable.
- UniXcoder (B7) and the prefilter learn this cue; TF-IDF does not, because it ignores whitespace.

| Top 5% | Split 1: PF / B7 / TF-IDF / random | Split 2: PF / B7 / TF-IDF / random |
|---|---|---|
| As reported (cue functions included) | 114 / 113 / 78 / 64.1 | 123 / 121 / 80 / 64.0 |
| Of which cue functions | 76 / 76 / 8 | 88 / 88 / 8 |
| Cue functions removed (131 examined) | 78 / 82 / 71 / 60.2 | 81 / 82 / 76 / 59.8 |

- Precision in the top 5% drops from 0.84–0.91 to 0.60–0.63.
- PF and B7 still beat random selection, but are only slightly better than TF-IDF.
- Confidence intervals need to be recomputed on the set without cue functions.

**The pilot result still holds.** With cue functions removed, the UniXcoder AUC difference (same-commit arm minus control arm) is:
- full test set: +0.026, CI [0.018, 0.036];
- group with a same-commit function: +0.054, CI [0.040, 0.069].

The absolute UniXcoder AUC on the full test set falls from 0.648 to 0.602 (same-commit arm) and from 0.626 to 0.576 (control arm). In the control arm, once the cue is removed, UniXcoder is only slightly above TF-IDF (0.563).

### Filter used for each table (added 12 Dec)

| Table | Exclusion rule | Computed on |
|---|---|---|
| Pilot (`pilot_top5/`, `pilot_artifact_check.json`) | The **original** code does not end with LF, **or** contains no two consecutive LFs. On the official test set this coincides with "missing final LF in the original code" (181 functions; 2,551 remain). | original `function.json` |
| Splits 1 and 2 (`split_artifact_check.csv`) | No two consecutive LFs in the `code` column **after v2 preprocessing**, i.e. "no internal blank line". | v2 `records.parquet` |

The denominators 114 (split 1) and 123 (split 2) are the numbers of positives the prefilter found in its top 5% **before filtering**.

### Re-check with the protocol script (`devign/grouped_sensitivity.py`)

Results are in `grouped_split{1,2}_{no_internal_blank,missing_terminal_lf}.json`. Top 5% after removing functions with the "no internal blank line" cue:

| | Split 1 | Split 2 |
|---|---|---|
| PF / B7 / TF-IDF / random | 78 / 82 / 71 / 60.2 | 81 / 82 / 76 / 59.8 |
| PF − TF-IDF, top-5% recall (pp) | +0.58, CI [−1.03, +2.20] | +0.42, CI [−0.96, +1.81] |
| PF − TF-IDF, top-10% recall (pp) | +0.99, CI [−0.91, +2.99] | +1.09, CI [−0.86, +3.29] |
| PF − B7, top-10% recall (pp) | −0.58, CI [−1.11, +0.07] | +0.67, CI [−0.17, +1.15] |

**Conclusion:** once the formatting cue is removed, the prefilter is **no longer clearly better than TF-IDF** at the top 5% or top 10% on either split. Filtering by "missing final LF in the original code" gives the same picture.

## (b) Big-Vul as a second dataset for the pilot

Script: `bigvul_audit.py`. Output: `bigvul/bigvul_audit.json`. Source: `data/bigvul/MSR_data_cleaned.csv`.

**Size:** 188,636 functions, 10,900 vulnerable (5.8%), 310 projects, 4,058 commits, 3,539 CVEs. Median 20 functions per commit; mean 46, maximum 1,520.

**Labels within a commit: the opposite of Devign**
- 3,484 of 4,058 commits contain both label 0 and label 1. 96% of vulnerable functions are in these commits.
- In a commit that has a vulnerable function, only about 6% of its functions are vulnerable.
- No label-revealing formatting cue like Devign's was found at this stage.

**Under a random 80/10/10 split by function (the usual Big-Vul split; 5 simulated seeds)**
- 99.8% of test functions have a same-commit function in train.
- The label-copy rule used for Devign (take the maximum label within the commit) reaches only F1 ≈ 0.09: precision 0.05, recall 0.76. On Devign the same rule reaches F1 0.7355.
- The majority-label rule: precision ≈ 0.57, recall ≈ 0.09.

**What this means for the pilot**
- In Devign, same-commit functions share a label, so any benefit from having seen a same-commit function may be label lookup.
- In Big-Vul, same-commit functions mostly carry the opposite label.
- If UniXcoder still benefits on Big-Vul, the benefit comes from commit or file context rather than label lookup. If it does not, the Devign mechanism is label lookup.

**Feasibility**
- A commit-grouped split (seed 42) gives 405 test commits: 20,643 functions, 920 vulnerable. 372 commits have at least 2 functions, and 336 have both vulnerable and clean functions.
- 1,314 identical code strings carry conflicting labels, so a deduplication rule is needed.
- CVE publication dates span 2006–2019 (7% missing), so a time-based split is also possible.
- GPU cost could not be estimated before a design existed. The Devign pilot took about 0.95 T4-hours per arm with 11,292 training functions (fp32).
