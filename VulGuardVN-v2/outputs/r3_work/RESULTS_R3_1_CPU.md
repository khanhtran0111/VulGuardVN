# R3.1 · CPU part (13 Dec 2026)

Every analysis here is **exploratory and post hoc**, done after the R2 seed 42 scores were known. No model was trained, and no split or label was changed.

## 0. Kit check and replication

- Manifests match: 52/52 R3.1 files and 27/27 R3 files. Tests pass: `bo_sung` 7/7, `R3` 22/22 (with PyTorch CPU; no test skipped).
- `devign_duoi.py` (the seed 42 version, and the version that regenerates the flags from `function.json` with the R2 tokenizer) matches the kit's `chi_tiet.json`, `devign_52.csv`, `devign_test_2732_diem_va_co.csv` and `donor.csv` byte for byte. `xep_hang.csv` and `doi_chieu.csv` differ only in the last decimal digit of AP (floating-point summation order). `flags.json` differs only in `tokenizers_version` (0.23.3 vs 0.22.2); flags and token lengths match.
- Environment: Python 3.12.16, NumPy 2.3.5, SciPy 1.17.1, scikit-learn 1.8.0, torch 2.15 CPU, transformers 5.27.1, tokenizers 0.23.3.

## 1. Big-Vul: donor vs no-donor groups (seed 42)

Commands: `bigvul_doi_chieu.py` and `cpu/kiem_chung.py`, on the one-donor `design.json` (75f49855…), stratified cluster bootstrap with 10,000 draws. The N3/N4 score check passes.

| Donor minus no-donor | Estimate | 95% CI |
|---|---:|---|
| D | +0.0078 | −0.039 to 0.063 |
| Δraw | −0.0046 | −0.014 to 0.004 |
| Δcx | +0.0101 | −0.006 to 0.024 |

- D in the donor group is +0.0265 [−0.014, 0.066] (12,127 functions, 246 clusters). D in the no-donor group is +0.0187 [−0.020, 0.043] (8,144 functions, 84 clusters).
- Big-Vul shows **no** concentration of the effect in the donor group. Devign does: the difference in D is +0.0997 [0.066, 0.135], with similar results in both projects: FFmpeg +0.093 [0.038, 0.148], QEMU +0.113 [0.066, 0.162].
- Big-Vul control arm, raw minus cx (two separate fits): AUC +0.252 [0.208, 0.291]. AP 0.834 vs 0.119. Positives in the top 5%: 682 vs 143.

## 2. Devign: what causes the group of 52 functions

### 2a. Check against the upstream source

**Method.** For each ID, download `github.com/<repo>/commit/<commit_id>.patch` and the post-commit `.c`/`.h` files from `raw.githubusercontent.com` (QEMU, FFmpeg). Reverse the patch to get the pre-commit file, locate the function by its first line, then cut it at the matching brace. Compare after stripping leading and trailing whitespace on each line and dropping blank lines. No function code is written to the outputs.

**Sample as proposed in the protocol** (`source_check.csv`). Three IDs per cell of missing LF × over 512 tokens, in SHA-256 order of `42/{id}`, plus 12 control IDs outside the 52. All 24 IDs were found upstream.

- All 12 IDs from the 52 are the **pre-fix version** of the function, but with every line that contains only `}` missing. Three of the 12 also lose a few other lines (`return -1;`, `return AVERROR_INVALIDDATA;`, `goto out;`, …). **Every missing line has the same content as a line that the fixing commit adds.** There are no extra lines. The functions are **not truncated at the end**: the last statements are still there; only the closing-brace lines are missing.
- Controls outside the 52:
  - 3/3 functions with the tail flag are altered in the same way.
  - Of the 3 functions that only lack the final LF, 2 match the pre-commit function exactly; the third (25828) loses 4 `return AVERROR_INVALIDDATA;` lines but still ends with `}`.
  - 3/3 normal positives and 2/3 negatives match the pre-commit function **exactly**. The remaining negative (11840) has two definitions inside `#ifdef _WIN32`, and the wrong one was picked; the extension below fixes this.

**Extension** (`source_rule.csv`, `rule_local.txt`). The sample was fixed before any source was downloaded: all 206 test IDs that lack the LF or carry the tail flag, plus 60 other positives and 60 negatives, chosen in SHA-256 order of `42/{id}`. The pre-commit version was found for 315 of 326 IDs.

| Test group | Found | Matches pre-commit | Altered |
|---|---:|---:|---:|
| Negatives | 60/60 | 60 | 0 |
| Normal positives | 55/60 | 55 | **0** |
| Missing LF, no tail flag | 135/141 | 100 | 35 |
| Tail flag | 65/65 | 0 | **65** |
| Of which: the 52 | 52/52 | 0 | 52 |

- **Predictive rule.** Rule stated before running the extension: Devign version = pre-fix function with every line removed whose content equals a line that the patch adds to the same file. This rule matches 75 of the 100 altered functions **exactly**.
  - Two variants tried afterwards:
    - Count only lines added inside the function itself: 79/100 match (47/52 of the 52).
    - Count lines added anywhere in the commit: still 75/100.
  - The remaining 21 functions differ from the function-level variant by 1 to 9 lines (median 2).
- 64 of 65 tail-flag functions have `}` lines upstream but no `}` line at all in Devign.
- No negative or normal positive is altered, even though the rule would have removed at least one line in 21/55 normal positives and 24/60 negatives. Line deletion therefore happens only in the group of positives with the unusual format.

**Interpretation (a hypothesis that fits the data; Devign's extraction code is not available).** Part of Devign's positives appear to have been rebuilt from the fixing commit by deleting added lines **by content** rather than **by position**. If the fix adds a `}` line, every `}` line in the function is deleted with it. The function then does not end with `}`, and it has more `{` than `}`. Only this group of positives went through the rebuild, so the cue is almost perfectly tied to the label.

### 2b. Statistics on all of Devign (27,318 functions)

- 714 of 720 tail-flag functions have no line consisting only of `}`, and all 714 are positive. Among functions with at least 2 lines ending in `{`, 619 have no `}` line, and 617 of them are positive.
- **A third cue: the newline style.** 750 functions use a single `\n` instead of `\n\n`, and 748 of them are positive. 742 of the 750 also lack the final LF. Whitespace collapsing (cx) removes this cue but does **not** restore the missing `}` lines.

### 2c. Why cx still scores these functions high

- Whitespace collapsing does not touch braces, so the `{`/`}` imbalance stays in the cx input. TF-IDF tokenises only words and does not see braces. This is consistent with cx and TF-IDF being nearly equal once the 206 IDs are removed (71 vs 70).
- The 512-token limit: in 6/6 sampled functions longer than 512 tokens, the first deleted `}` line sits at roughly token 156–273 of the cx input (`visible_prefix.txt`). The cue is therefore inside the part the model sees.
- **The 2,526-ID set:** in the sample, no function outside the 206 IDs is altered (0/55 positives, 0/60 negatives). With this sample, if altered functions remain among the other positives, their share is most likely below about 5%. 100 of 200 functions in the 206 group differ only in format; their content is not altered.
- Literature: Croft et al. (ICSE 2023, *Data Quality for Software Vulnerability Datasets*) report 265 Devign functions "truncated at the end". Their definition has not been compared; by the check here, tail-flag functions lose lines throughout the body rather than being truncated. No work describing the content-based deletion mechanism was found.

## 3. Big-Vul: what the R3 formatting edits cover

`r3.py prepare bigvul` reports the number of functions whose text changes: `trail` 204 (21 positive), `lead` 1,588 (221 positive), `both` 1,788 (238 positive), out of 864 positives.

ROC-AUC of single features on the 20,271 test functions (`bv_single_feats.txt`, `bv_trailing_kinds.txt`):

| Feature | AUC | Edited by R3? |
|---|---:|---|
| Number of whitespace-only lines | 0.777 | No, `layout.py` keeps these lines |
| Trailing whitespace on code lines | 0.507 | Yes, via `trail` |
| Share of indented body lines | 0.825 | No, `lead` edits only the first line |
| First line indented | 0.595 | Yes, via `lead` |

- 488 of 864 positives have at least one whitespace-only line; among negatives the figure is 248 of 19,407.
- **Consequence:** R3's `raw_minus_both` measures only the weaker cues. It is a lower bound on formatting sensitivity, not the whole of it.
- **Proposal:** keep R3 as locked. After R3, lock two more variants and score them with the saved raw checkpoints of seeds 43 and 44, without retraining: `wsline` (whitespace-only lines become empty lines) and `dedent` (remove leading indentation on body lines). Estimated cost under 1 GPU-hour. This was run as R3b (see `../r3b_work/`).

## 4. R3 locks

| Lock | SHA-256 | Created (UTC) |
|---|---|---|
| `devign.lock.json` | `d09ac8bbffa98d1a3a7c7071d7eaf05b2bdaa3c801d8d5ca8bad31aeb333fa68` | 2026-12-13T14:34:57 |
| `bigvul.lock.json` | `cf9bc6d0cfc1ced18036af856b9f539cf74ebb831edfb5b05a6201c36d6e87c8` | 2026-12-13T14:35:08 |

- Devign: 181/181 functions changed by adding the LF are positive. The cx and cx_dao data hashes match N2. 10 fits.
- Big-Vul: 20,271 IDs, 864 positive, 330 clusters, 775 positives per training arm. 4 fits. The safety filter skips 81 functions (73 with possible line continuations, 6 with raw strings, 2 with unmatched comment terminators).
- External timestamp: the `vg-r3` Kaggle Dataset version, uploaded **before** any GPU run.
- Known at lock time: all of R2 seed 42, the R3.1 analyses, and sections 1–3 above.

## Files

- `bo_sung/`: `bigvul_doi_chieu.json`, `cpu_r2_bigvul.json` (Devign and Big-Vul), `lap_lai_42/`, `tao_lai_co/`.
- `duoi52/`: scripts and CSV/TXT outputs. The upstream source cache (`cache/`) is not published; `source_rule.py` downloads it again.
- `locks/`, `logs/`, `kaggle/build_r3_kaggle.py`.
