# R4 CPU tasks (15 Dec 2026)

All four parts were run with the tools in the R4 protocol kit, without modifying the kit's code. The new parts are analyses made after the scores were seen; they use only saved scores and tables, with no retraining.

## 1. Devign: checking the line-deletion rule (`devign_cues/`)

**How the table was filled.** `filled.csv` is recomputed from the upstream source files already downloaded in R3.1 (cache, no new downloads) with `r3_work/duoi52/fill_cues.py`. Steps:
- Join on the original ID.
- Compare lines as in the paper: drop blank lines, strip whitespace at both ends.
- `observed`:
  - `unchanged`: same as the pre-commit version.
  - `deletion`: only lines missing, order preserved.
  - `other`: anything else.

The 326-ID sample matches the protocol's sample list exactly.

**Results** (`doi_chieu/tables.csv`):

| Group (located) | Actually changed | File-level rule (stated in advance) | Function-level rule (tried afterwards) |
|---|---|---|---|
| Cue present, content intact (100) | 0 | Wrong deletion in **15/100** (specificity 0.85) | Wrong deletion in **1/100** (specificity 0.99; ID 17337) |
| Cue present, content altered (100: 82 deletion only, 18 other) | 100 | Exact match 75/100 (75/82 deletion-only cases) | Exact match 79/100 (79/82) |
| Normal-format controls (115) | 0 | Would delete in 45/115 | Would delete in 27/115 |

- **Cue group.** For 99 of the 100 intact functions, the function-level rule correctly predicts that no line is deleted. These functions are therefore consistent with the same content-based deletion mechanism; the fix simply adds no line whose content appears in the function.
- **Control group.** For 27 of 115 functions the rule would delete lines, yet no line is missing. Normal-format functions did not go through this export path.
- **21 cases do not match the function-level rule.** In 20 the rule over-deletes: the stored version still has some lines the rule removes. One case both over- and under-deletes.
- **The earlier 24-case pilot.** All 24 cases are inside the extended sample: 15 missing a closing brace, 3 only missing the LF, 6 controls. The extended sample is therefore not a fully independent check.
- **Not located:** 6 functions that only lack the LF and 5 positive controls.

## 2. Devign: removing cues in two steps, all 3 seeds (`devign_subsets/`)

`check_subsets.py` was run with the original R3.1 kit, `GUI_THAY_R3_devign.zip` and `function.json`. Result: `SUBSET_CHECK_OK`, and the seed 42 rows match the kit's `verified/subsets.csv` exactly.

| Test set | k | Top-5% positives, cx_C seed 42 / 43 / 44 | TF-IDF_C | raw_C 42 / 43 / 44 |
|---|---|---|---|---|
| All 2,732 | 136 | 108 / 104 / 93 | 82 | 136 / 136 / 136 |
| 181 functions missing LF removed | 127 | 80 / 80 / 63 | 71 | 81 / 74 / 79 |
| A further 25 functions not ending in `}` removed | 126 | 71 / 70 / 53 | 70 | 70 / 66 / 70 |

- After step one, cx still places 18–22 functions carrying the second cue in its top 127, against 2 for TF-IDF. After step two, cx and TF-IDF are level in all three seeds.
- **750 vs 749:** one definition is "fewer than 80% of newlines sit in `\n\n` pairs" (750 functions, 748 positive; `r3_work/duoi52/style_stats.py`). The protocol's definition is "no `\n\n` pair at all" (749 functions, 747 positive). The two counts differ by one function only because the definitions differ. The manuscript uses the protocol's definition.

## 3. Big-Vul: how the 405 test commits were chosen (`bigvul_405/`)

**The original procedure has been identified.** It is in `cpu_followups/bigvul_audit.py`, written on 11 Dec, before any Big-Vul model score existed:
1. Take the `project:commit` keys over all of `MSR_data_cleaned.csv`, ordered by pandas `groupby`.
2. Draw `4058 // 10 = 405` keys with `numpy.random.default_rng(42).choice(..., replace=False)`.

`replay_split.py` replays this procedure independently from the raw CSV (numpy 2.3.5, pandas 3.1.2).

Full-mode output of `audit_405.py` (`audit_full/audit.json`):
- `roles_check = ORIGINAL_HASH_AND_MEMBERSHIP_MATCH`
- `replay_check = EXACT_TEST_IDS_AND_COMMIT_KEYS`, and `roles_replayed.csv` is **byte-identical** to the locked `roles.csv`.
- `score_ids = EXACT_ANCHOR_SET` (against the N3 scores).
- Counts match: 405 commits, 20,643 functions, 920 positives, 167,993 functions in the training pool.

Reported split: a random 10% of commits, seed 42, with (project, commit) as the unit. The commit list is in `test_commits.csv`.

## Related files

- R3 and R3b results: per-ID score tables, reports, locks and code in `../kaggle_results_r3/`, `../kaggle_results_r3b/` and `../r3b_work/`.
- `../r3_work/duoi52/` (the upstream C source cache is not published) and `../r3_work/bo_sung/`.
