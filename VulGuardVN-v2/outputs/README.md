# VulGuardVN-v2 · Experiment outputs

This folder holds the code, protocol locks, logs, notebooks and per-ID results for the
study of how data splitting and source formatting change the measured performance of
vulnerability detectors. Devign is the main dataset; Big-Vul is the comparison dataset.

## Layout by study round

| Round | Question | Folders | Summary |
|---|---|---|---|
| Pipeline, split 1 | VulGuardVN-v2 screening pipeline (prefilter → router → LLM) on a commit-grouped Devign split | [`vgp/`](vgp/), [`prefilter_split1_results/`](prefilter_split1_results/) | [`vgp/summary_pipeline_split1.md`](vgp/summary_pipeline_split1.md) |
| Split 2 and commit-sibling pilot | Confirmation split; does seeing a same-commit function in training raise test scores? | [`split2/`](split2/), [`kaggle_upload/`](kaggle_upload/) (A, B), [`kaggle_results/`](kaggle_results/), [`vgj_pilot_run/`](vgj_pilot_run/) | |
| CPU follow-ups | Formatting cues in Devign and three other datasets, Big-Vul audit, label-copy baselines | [`cpu_followups/`](cpu_followups/) | [`RESULTS.md`](cpu_followups/RESULTS.md), [`format_all/RESULTS.md`](cpu_followups/format_all/RESULTS.md) |
| R2 | Matched-donor label flip (cx vs cx_dao) on Devign and Big-Vul; raw-format control | [`r2_work/`](r2_work/), [`r2_kaggle_upload/`](r2_kaggle_upload/) (N1–N4), [`kaggle_results_r2/`](kaggle_results_r2/) | [`RESULTS_R2.md`](kaggle_results_r2/RESULTS_R2.md) |
| R3 / R3.1 | Seeds 43–44 replication; upstream reconstruction of the Devign line-deletion cue; Big-Vul minimal edits | [`r3_work/`](r3_work/), [`r3_kaggle_upload/`](r3_kaggle_upload/) (N5–N6), [`kaggle_results_r3/`](kaggle_results_r3/) | [`RESULTS_R3_1_CPU.md`](r3_work/RESULTS_R3_1_CPU.md), [`RESULTS_R3.md`](kaggle_results_r3/RESULTS_R3.md) |
| R3b | Big-Vul layout variants (wsline, dedent, flat) scored with fixed weights | [`r3b_work/`](r3b_work/), [`r3b_kaggle_upload/`](r3b_kaggle_upload/) (N7), [`kaggle_results_r3b/`](kaggle_results_r3b/) | [`LOCK_NOTES.md`](r3b_work/LOCK_NOTES.md) |
| R4 · CPU | Devign deletion-rule 2×2 check, matched/clean training subsets, Big-Vul 405-commit split replay | [`r4_work/`](r4_work/) | [`RESULTS_R4_CPU.md`](r4_work/RESULTS_R4_CPU.md) |
| R4 · GPU | CodeBERT under the CodeXGLUE setup, trained on full / matched / clean | [`r4_gpu/`](r4_gpu/), [`r4_kaggle_upload/`](r4_kaggle_upload/) (N8–N9) | [`RESULTS_R4_GPU.md`](r4_gpu/RESULTS_R4_GPU.md) |
| R5 · CPU | Devign source mapping restricted to unique counterparts; altered functions that are not pure deletions; Big-Vul ROC-AUC recomputed by function ID | [`r5_work/`](r5_work/) | [`RESULTS_R5_CPU.md`](r5_work/RESULTS_R5_CPU.md) |
| R5.2 · GPU | CodeBERT on a third training subset, also matched on commit size (sensitivity analysis of R4) | [`r5_gpu/`](r5_gpu/), [`r5_kaggle_upload/`](r5_kaggle_upload/) (N10) | [`RESULTS_R5_2_GPU.md`](r5_gpu/RESULTS_R5_2_GPU.md) |

## Notebooks

- `*_kaggle_upload/notebooks/` holds each Kaggle notebook next to its run log.
- [`notebooks_exp/`](notebooks_exp/) collects every notebook used in the study, grouped by
  round, including the notebooks of the protocol kits.

After the runs, markdown and printed messages were put into English and code comments were removed.
The code itself is unchanged, which was checked cell by cell against the syntax trees of the
notebooks that ran. The run logs therefore show some messages in their original Vietnamese
wording.

| `notebooks_exp/` | Purpose |
|---|---|
| `split1_prefilter/prefilter_start.ipynb` | Prefilter ranking analyses on split 1 (CPU) |
| `split2/01_lock_design.ipynb` | Lock the split 2 design (CPU) |
| `split2/train_devign_split2.ipynb`, `split2/A_split2_train_GPU.ipynb` | Split 2 training; A is the copy that ran |
| `split2/03_scoring.ipynb` | Split 2 scoring (CPU) |
| `commit_pilot/run_pilot.ipynb`, `commit_pilot/B_pilot_fit_unixcoder.ipynb` | Commit-sibling pilot; B is the configured copy that ran |
| `format_followup/run_followup.ipynb` | Format follow-up and raw-format control |
| `r2/devign_r2.ipynb`, `r2/bigvul_cpu.ipynb` | R2 Devign driver; Big-Vul design and TF-IDF scoring (CPU) |
| `r2/N1`–`N4` | R2 GPU runs: Devign raw control, Devign R2, Big-Vul UniXcoder, Big-Vul R2 |
| `r3/run_r3.ipynb`, `r3/supplement_cpu.ipynb` | R3 driver; R3.1 supplementary CPU steps |
| `r3/N5`, `r3/N6` | R3 GPU runs on Devign and Big-Vul |
| `r3b/N7` | R3b layout variants on Big-Vul |
| `r4/N8`, `r4/N9` | R4 timing run and main CodeBERT run |
| `r5/N10` | R5.2 CodeBERT run on the size-matched subset |

## Folder conventions

| Pattern | Contents |
|---|---|
| `*_work/` | CPU code, lock files, logs and intermediate data for a round |
| `*_kaggle_upload/notebooks/` | Kaggle notebooks |
| `*_kaggle_upload/results/` | Kaggle run logs (`N*-log*.txt`) |
| `kaggle_results*/`, `r4_gpu/results/`, `r5_gpu/results/` | Outputs downloaded from Kaggle: per-ID scores, reports, run receipts |
| `locks/`, `lock/`, `*.lock.json` | Protocol locks written before any test score was read |
| `RESULTS*.md` | Result summary for the round |
| `posthoc/` | Analyses specified after the results were known |
| `LOCK_NOTES.md`, `DECISION_*.md` | What was locked or decided, and what was known at that time |

## Files kept verbatim

Some files must stay byte-for-byte as they were, because a lock or manifest records their
SHA-256 or because they are raw records. English versions sit next to them where useful.

| Kept as is | Reason | English version |
|---|---|---|
| `r2_work/bigvul/QUYET_DINH_GPU_BIGVUL.md`, `r2_work/bigvul_r2/QUYET_DINH_BIGVUL_R2.md` | Pinned by `gpu.lock.json` and `bigvul_r2.lock.json` | `DECISION_GPU_BIGVUL.md`, `DECISION_BIGVUL_R2.md` in the same folders |
| `r3_work/kaggle/vg_r3/R3/` (kit documentation and `CHAY_R3.ipynb`) | Pinned by `R3/MANIFEST.sha256` and the R3 locks | [`r3_work/kaggle/R3_docs_en/`](r3_work/kaggle/R3_docs_en/), `notebooks_exp/r3/run_r3.ipynb` |
| `r5_gpu/code/six_orig/`, `r5_work/*/code/` | Programs pinned by `six_lock.json`, or kept as they ran; some messages are in Vietnamese | — |
| `*_kaggle_upload/results/*.txt` | Raw run logs | — |
| Two docstrings in `vgp/src/` | Pinned by `vgp/artifact_manifest_pipeline_split1.json` | — |

## Vietnamese names in files and columns

Some file, folder and column names come from the protocol kits and are read by code, so they keep
their original Vietnamese form. Meanings:

| Name | Meaning |
|---|---|
| `bo_sung` | supplement (R3.1 CPU supplement) |
| `duoi52` | the 52 high-scoring Devign functions with the "tail" cue (missing closing-brace lines) |
| `ca_ba_seed`, `lap_lai_42`, `tao_lai_co` | all three seeds; seed 42 replay; regenerated flags |
| `doi_chieu`, `xep_hang`, `chi_tiet` | cross-check; ranking metrics; details |
| `diem_va_co`, `so_sanh` | scores and flags; comparison |
| `kiem_chung`, `devign_da_kiem`, `bien_the` | verification; checked Devign reference result; variants |
| `ket_qua_*`, `GUI_THAY_*` | result packages written by the kit notebooks (the names appear in the logs) |
| `six_orig` | subset matched on six variables, the sixth being commit size in the original training set |
| `R4_TONG_HOP` | the R3–R4 results collected in one archive, read by the R5 checks |

Column names in `bo_sung/*/devign_52.csv` and `devign_test_2732_diem_va_co.csv` combine these
words: `nhan` label, `du_an` project, `co` has/flag, `donor_cung_commit` same-commit donor,
`thieu` missing, `LF_cuoi` final LF, `them` added, `lam_doi_token` changes the tokens, `hang` rank,
`tren` out of, `duoi` tail, `khac` other than, `ngoac_mo` / `ngoac_dong` opening / closing brace,
`tru` minus, `tho` raw text, `ket_thuc` ends with, `cham_phay` semicolon, `so_token` token count,
`vuot` exceeds, `hoac` or, `bat_thuong` unusual, `trong` in.

## Kaggle runs

All GPU notebooks ran on Kaggle with **GPU T4 x2** and **Internet On**.

| Notebook | Kaggle inputs |
|---|---|
| A · split 2 training | `vulguard-split2` |
| B · pilot, UniXcoder fit | `vulguard-commit-pilot` |
| N1 · Devign raw-format control | `vg-r2` |
| N2 · Devign R2 | `vg-r2` |
| N3 · Big-Vul UniXcoder | `vg-r2`, `vg-bigvul-gpu` |
| N4 · Big-Vul R2 | `vg-r2`, `vg-bigvul-gpu`, `vg-bigvul-r2` |
| N5 · R3 Devign | `vg-r2`, `vg-r3` |
| N6 · R3 Big-Vul | `vg-r2`, `vg-bigvul-gpu`, `vg-r3` |
| N7 · R3b Big-Vul layout | `vg-r2`, `vg-bigvul-gpu`, `vg-r3`, `vg-r3b`, output of N6 (raw checkpoints) |
| N8 · R4 timing | `vg-r4`, `vg-r2` |
| N9 · R4 CodeBERT | `vg-r4`, `vg-r4-plan`, `vg-r2` |
| N10 · R5.2 CodeBERT | the R5.2 kit (`r5_gpu/code`), its lock (`r5_gpu/lock`), `vg-r2` |

The Kaggle dataset archives are rebuilt from this folder by
`r2_work/build_kaggle_kit.py`, `r3_work/kaggle/build_r3_kaggle.py`,
`r3b_work/build_r3b_kaggle.py` and `r4_gpu/build_r4_kaggle.py`.

## Not stored here

- **Datasets and derived copies.** Devign `function.json`, Big-Vul `MSR_data_cleaned.csv`
  and the other benchmarks belong in the repository-level `data/` folder. Derived copies
  (edited Devign variants, Big-Vul records, record tables) are rebuilt by the scripts in
  the `*_work/` folders.
- **Feature caches and model weights.** Embeddings (`*.npy`), CPG caches and trained
  weights (`*.pt`) are not kept. The reported numbers are computed from the per-ID scores
  and reports in this folder, so the weights are not needed to reproduce the tables.
- **Upstream sources.** The upstream files used to reconstruct the Devign line-deletion
  cue are re-downloaded from GitHub by `r3_work/duoi52/source_rule.py`.
