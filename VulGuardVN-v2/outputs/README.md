# VulGuardVN-v2 · Experiment outputs

This folder holds the code, protocol locks, logs, notebooks and per-ID results for the
study of how data splitting and source formatting change the measured performance of
vulnerability detectors. Devign is the main dataset; Big-Vul is the comparison dataset.

## Layout by study round

| Round | Question | Folders |
|---|---|---|
| Pipeline, split 1 | VulGuardVN-v2 screening pipeline (prefilter → router → LLM) on a commit-grouped Devign split | [`vgp/`](vgp/), [`prefilter_split1_results/`](prefilter_split1_results/) |
| Split 2 and commit-sibling pilot | Confirmation split; does seeing a same-commit function in training raise test scores? | [`split2/`](split2/), [`kaggle_upload/`](kaggle_upload/) (A, B), [`kaggle_results/`](kaggle_results/), [`vgj_pilot_run/`](vgj_pilot_run/) |
| CPU follow-ups | Format artefacts, Big-Vul audit, label-copy baselines | [`cpu_followups/`](cpu_followups/) |
| R2 | Matched-donor label flip (cx vs cx_dao) on Devign and Big-Vul; raw-format control | [`r2_work/`](r2_work/), [`r2_kaggle_upload/`](r2_kaggle_upload/) (N1–N4), [`kaggle_results_r2/`](kaggle_results_r2/) |
| R3 / R3.1 | Seeds 43–44 replication; upstream reconstruction of the Devign line-deletion cue; Big-Vul minimal edits | [`r3_work/`](r3_work/), [`r3_kaggle_upload/`](r3_kaggle_upload/) (N5–N6), [`kaggle_results_r3/`](kaggle_results_r3/) |
| R3b | Big-Vul layout variants (wsline, dedent, flat) scored with fixed weights | [`r3b_work/`](r3b_work/), [`r3b_kaggle_upload/`](r3b_kaggle_upload/) (N7), [`kaggle_results_r3b/`](kaggle_results_r3b/) |
| R4 · CPU | Devign deletion-rule 2×2 check, matched/clean training subsets, Big-Vul 405-commit split replay | [`r4_work/`](r4_work/) |
| R4 · GPU | CodeBERT under the CodeXGLUE setup, trained on full / matched / clean | [`r4_gpu/`](r4_gpu/), [`r4_kaggle_upload/`](r4_kaggle_upload/) (N8–N9) |

## Notebooks

Two copies of each notebook are kept:

- **As run.** `*_kaggle_upload/notebooks/` holds the notebooks exactly as they ran on
  Kaggle. Some text in them is in Vietnamese, and protocol locks record their hashes,
  so they are not edited.
- **English.** [`notebooks_exp/`](notebooks_exp/) holds English translations of every
  notebook used in the study, grouped by round. Only markdown, comments and messages were
  translated; the code is unchanged, which was checked cell by cell against the
  originals' syntax trees.

| `notebooks_exp/` | Purpose |
|---|---|
| `split1_prefilter/prefilter_start.ipynb` | Prefilter ranking analyses on split 1 (CPU) |
| `split2/01_lock_design.ipynb` | Lock the split 2 design (CPU) |
| `split2/train_devign_split2.ipynb`, `split2/A_split2_train_GPU.ipynb` | Split 2 training; A is the configured copy that ran |
| `split2/03_scoring.ipynb` | Split 2 scoring (CPU) |
| `commit_pilot/run_pilot.ipynb`, `commit_pilot/B_pilot_fit_unixcoder.ipynb` | Commit-sibling pilot; B is the configured copy that ran |
| `format_followup/run_followup.ipynb` | Format follow-up and raw-format control |
| `r2/devign_r2.ipynb`, `r2/bigvul_cpu.ipynb` | R2 Devign driver; Big-Vul design and TF-IDF scoring (CPU) |
| `r2/N1`–`N4` | R2 GPU runs: Devign raw control, Devign R2, Big-Vul UniXcoder, Big-Vul R2 |
| `r3/run_r3.ipynb`, `r3/supplement_cpu.ipynb` | R3 driver; R3.1 supplementary CPU steps |
| `r3/N5`, `r3/N6` | R3 GPU runs on Devign and Big-Vul |
| `r3b/N7` | R3b layout variants on Big-Vul |
| `r4/N8`, `r4/N9` | R4 timing run and main CodeBERT run |

## Folder conventions

| Pattern | Contents |
|---|---|
| `*_work/` | CPU code, lock files, logs and intermediate data for a round |
| `*_kaggle_upload/notebooks/` | Kaggle notebooks as run |
| `*_kaggle_upload/results/` | Kaggle run logs (`N*-log*.txt`) |
| `kaggle_results*/`, `r4_gpu/results/` | Outputs downloaded from Kaggle: per-ID scores, reports, run receipts |
| `locks/`, `lock/`, `*.lock.json` | Protocol locks written before any test score was read |
| `KET_QUA_*.md` | Result summary for the round (Vietnamese) |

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
