# R5 results: CPU checks on Devign source mapping and Big-Vul ROC-AUC

Both checks reuse finished runs. They train nothing and read no new test function. The mapping
criterion was fixed before the check was run; the third matching rule (`within_span`) was defined
after the first two results were known and is a sensitivity analysis.

## 1. Devign: keep only functions with a unique upstream counterpart

A function is kept only if exactly one definition before the fixing commit and one region after it
match in the same file.

| Group | Planned | Unique | Excluded |
|---|---|---|---|
| Functions with a formatting cue | 206 | 203 | 3 (2 `multiple_pre`, 1 `no_pre`) |
| Controls | 120 | 89 | 31 (19 `no_post`, 4 `multiple_pre`, 4 `no_eligible_files`, 2 `different_files`, 1 `multiple_post`, 1 `no_pre`) |

All 287 functions located in both R4 and R5 receive the same status and the same rule outcome.

**Functions with a cue** (columns give `file` / `intersecting_hunks` / `within_span`):

| Sample | Intact | Altered (deletion only + other) | Exact reconstruction of altered functions | False deletion on intact functions |
|---|---|---|---|---|
| All | 98 | 105 (82 + 23) | 75, 79, 82 of 105 | 14, 1, 0 of 98 |
| Without the 24 pilot functions | 96 | 89 (67 + 22) | 61, 64, 67 of 89 | 14, 1, 0 of 96 |
| Without the pilot commits | 95 | 89 (67 + 22) | 61, 64, 67 of 89 | 14, 1, 0 of 95 |

- Every deletion-only function is predicted to lose lines under all three rules. The rules
  reproduce 75, 79 and 82 of these 82 functions exactly.
- **Controls:** none of the 89 located controls is altered, yet the rules predict a deletion for 36,
  27 and 27 of them. Narrowing the rule to `within_span` does not reduce this error.
- Compared with R4 (75 and 79 of 100 altered functions), the numerators are unchanged. The
  denominator grows because five newly located functions fall in the `other` class.

## 2. The 23 altered functions that are not pure deletions

Exploratory and post hoc; the classification above is unchanged.

| Compared with the post-commit version | Functions |
|---|---|
| Consistent with the post-commit version after losing some of its lines | 22 |
| Different from both versions (ID 14376) | 1 |

In all 22, every missing line is a line the commit added, and no line removed by the commit is
present. In 21 of 22 the function still holds at least one added line. Applying the R3.1 rule to the
post-commit version reproduces only 1 of 22, so the choice of missing lines is not explained.
A subsequence test is easy to satisfy when many lines are missing, so these counts are descriptive.

## 3. Big-Vul: ROC-AUC recomputed by function ID

ROC-AUC was recomputed from the R3b scores and the labels in the R2 design (20,271 functions, 864
vulnerable). It equals the R3b report within 1e-12 for both seeds, all three edits and both cohorts.

| Edit (mean of seeds 43 and 44) | 20,271 functions | raw − edit | 17,923 never-truncated functions | raw − edit |
|---|---|---|---|---|
| none (`raw`) | 0.952 | | 0.944 | |
| blank whitespace-only lines (`wsline`) | 0.948 | 0.004 | 0.941 | 0.003 |
| remove indentation (`dedent`) | 0.680 | 0.272 | 0.587 | 0.358 |
| strip both line edges (`flat`) | 0.679 | 0.273 | 0.587 | 0.358 |

## Files

| Path | Contents |
|---|---|
| `check_mapping/` | `mapping.csv` (one row per function), `counts.csv` (all tables above), `audit.json`, `code/` |
| `check_bigvul/` | `cues.csv`, `devign.csv`, `bigvul.csv`, `audit.json`, `code/` |
| `other23/` | `other23.py`, `out/other23.csv`, `out/summary.json` |
| `build_input_archive.py` | Rebuilds the ZIP that both checks read, from the R3, R3b and R4 results |

## Rerun

Run from `VulGuardVN-v2/outputs`. `r3_work/duoi52/source_rule.py` downloads the upstream files into
`r3_work/duoi52/cache` first.

```bash
python r5_work/build_input_archive.py --out R4_TONG_HOP.zip
python r5_work/check_mapping/code/unique.py --zip R4_TONG_HOP.zip --functions <function.json> --cache r3_work/duoi52/cache --out <new folder>
python r5_work/check_bigvul/code/audit.py --zip R4_TONG_HOP.zip --design <R2 Big-Vul design.json> --out <new folder>
python r5_work/other23/other23.py --kit r5_work/check_mapping/code --mapping r5_work/check_mapping/mapping.csv --functions <function.json> --cache r3_work/duoi52/cache --out <new folder>
```
