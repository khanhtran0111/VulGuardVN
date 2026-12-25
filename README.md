# VulGuardVN

Function-level vulnerability detection for C/C++ with selective use of large language models (LLMs), and a
controlled study of what scores on the Devign and Big-Vul benchmarks measure.

| Part | What it is | Where |
|---|---|---|
| **1. Selective pipeline (v1)** | A calibrated multi-view classifier scores every function, and only uncertain functions go to a local LLM. Described in our APSIPA ASC 2026 paper ([PDF](VulGuardVN-v1/1571309665.pdf)). | [VulGuardVN-v1](VulGuardVN-v1/README.md) |
| **2. Guarded pipeline (v2)** | Adds a fine-tuned UniXcoder, a skip rule with a bounded miss rate, and a guard that allows LLM calls only if they help on held-out data. | [VulGuardVN-v2, Part I](VulGuardVN-v2/README.md#part-i--the-screening-pipeline) |
| **3. Benchmark study** | Experiments on fixed test sets that separate three sources of a score: labels shared within a commit, formatting left by dataset construction, and the code itself. | [VulGuardVN-v2, Part II](VulGuardVN-v2/README.md#part-ii--what-benchmark-scores-measure) |

## Main findings

**What the benchmark scores measure**

1. **The official Devign split leaks labels through commits.** 1,777 of its 2,732 test functions (65.0%) share a commit
   with a training function, and all functions of a commit carry the same label. A rule that copies this label, without
   reading any code, reaches 80.78% accuracy. The published CodeBERT result is
   [62.08%](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection).
2. **A fine-tuned model responds to these labels.** We trained UniXcoder on two sets that differ in 907 functions. One
   set takes them from commits of the test set, the other from unrelated commits with the same project, label and length
   range. The first set raises ROC-AUC on the test functions of those commits by 0.034. After the labels of the 907
   functions are flipped in both sets, it lowers ROC-AUC by 0.046. The two effects differ by 0.080 (95% CI 0.055 to
   0.105). On Big-Vul, where most commits mix both labels, the experiment is inconclusive (0.027, 95% CI −0.015 to
   0.066).
3. **Formatting reveals labels.** In Devign, 1,793 functions lack the final line feed, and all of them are labelled
   vulnerable. In Big-Vul, a classifier that sees only layout reaches ROC-AUC 0.903, and removing indentation from the
   test functions lowers a trained UniXcoder from 0.952 to 0.680.
4. **The Devign cue marks altered code.** 206 test functions lack the final line feed or the closing brace, and 203 of
   them have a unique match in the FFmpeg or QEMU history. 105 of the 203 differ from the version before the commit that
   labelled them. None of the 89 matched comparison functions does.
5. **Scores fall when these signals are removed.** At equal training size, CodeBERT trained without links to the test
   set is 4.25 accuracy points below CodeBERT trained with them (95% CI 1.79 to 6.66). The gap is 2.23 points (0.46 to
   4.29) when commit size is matched as well. Without the 206 cue functions, UniXcoder (ROC-AUC 0.567) is close to a
   TF-IDF baseline (0.559).

**What the pipelines achieve**

6. **v1** resolves 34.6% of the functions without an LLM call, averaged over Devign, Big-Vul and ReVeal. Its mean F1 is
   0.099 higher than in our single run of a reproduced GRACE-style baseline (a descriptive comparison).
7. **v2** ranks functions better than TF-IDF on two commit-grouped Devign splits, but not clearly better than the fine-tuned
   UniXcoder it contains. Its LLM tier flags 69% of the functions labelled vulnerable and 65% of the others, so the
   guard keeps the LLM switched off.

## Results

**CodeBERT on the official Devign test set** (2,732 functions; a constant prediction reaches 54.06% accuracy)

| Training set | Functions | Test functions sharing a commit with it | Accuracy | ROC-AUC |
|---|---:|---:|---:|---:|
| Full | 21,854 | 1,777 | 63.54% | 0.709 |
| Matched: same size as Clean, links kept | 12,896 | 1,554 | 61.36% | 0.672 |
| Size-matched: commit size matched as well | 12,896 | 1,589 | 59.35% | 0.628 |
| Clean: no commit or near-duplicate link to the test set | 12,896 | 0 | 57.11% | 0.591 |

Full is one run. The other rows are means of three training seeds.

**UniXcoder when one condition changes** (ROC-AUC, means over training seeds)

| Benchmark | Condition | UniXcoder | TF-IDF |
|---|---|---:|---:|
| Devign | Original code | 0.622 | 0.566 |
| Devign | Final line feed added to the test functions, same weights | 0.592 | 0.566 |
| Devign | Cue functions left out of the test set | 0.567 | 0.559 |
| Big-Vul | Original code | 0.952 | 0.733 |
| Big-Vul | Indentation removed from the test functions, same weights | 0.680 | 0.733 |
| Big-Vul | Trained and tested on code with collapsed whitespace | 0.731 | 0.733 |

TF-IDF ignores whitespace, so layout edits do not change its scores.

**Selective pipeline v1** (mean ± standard deviation of 25 runs per dataset)

| Dataset | F1 | Recall | ROC-AUC of the classifier | Functions sent to the LLM |
|---|---:|---:|---:|---:|
| Devign | 0.667 ± 0.005 | 0.921 ± 0.023 | 0.698 ± 0.005 | 16.4% |
| Big-Vul | 0.401 ± 0.003 | 0.500 ± 0.008 | 0.842 ± 0.003 | 93.2% |
| ReVeal | 0.522 ± 0.005 | 0.502 ± 0.014 | 0.829 ± 0.004 | 86.7% |

Sources: [CodeBERT runs](VulGuardVN-v2/outputs/r5_gpu/RESULTS_R5_2_GPU.md),
[label flip and line-feed edit](VulGuardVN-v2/outputs/kaggle_results_r3/RESULTS_R3.md),
[project history and Big-Vul edits](VulGuardVN-v2/outputs/r5_work/RESULTS_R5_CPU.md),
[layout-only classifiers](VulGuardVN-v2/outputs/cpu_followups/format_all/RESULTS.md),
[v2 pipeline](VulGuardVN-v2/outputs/vgp/summary_pipeline_split1.md),
[v1 runs](VulGuardVN-v1/outputs/runseed_metrics.csv).

## Checks to run before comparing detectors on a benchmark

1. **Overlap.** Report the share of test functions whose commit also occurs in training.
2. **Reference rules.** Report constant predictions and the commit-label rule next to every model score.
3. **Layout cues.** Train a classifier on layout alone, and report results without the functions that carry a cue.
4. **Fixed-weight edits.** Change one property of the test code and score the same trained model again.
5. **Results by overlap.** Compare training sets of equal size with and without links to the test set.

## Repository

| Path | Contents |
|---|---|
| [`VulGuardVN-v1/`](VulGuardVN-v1/README.md) | Code, notebooks and released results of the APSIPA ASC 2026 paper |
| [`VulGuardVN-v2/v2/`](VulGuardVN-v2/v2/) | Code of the v2 pipeline |
| [`VulGuardVN-v2/outputs/`](VulGuardVN-v2/outputs/README.md) | Experiments of the benchmark study: training code, Kaggle notebooks and logs, per-function scores and result summaries |
| [`GRACE-main/`](GRACE-main/) | Reference implementation of GRACE, on which v1 builds |

## Reproduce

**Recompute the CodeBERT comparison** from the published per-function scores. This needs only NumPy and takes about
15 seconds on a CPU.

```bash
git clone -b v2 https://github.com/khanhtran0111/VulGuardVN.git
cd VulGuardVN/VulGuardVN-v2/outputs
pip install numpy
python r5_gpu/posthoc/recompute.py --out recomputed
```

**Train the models again.** The GPU runs of the benchmark study are Kaggle notebooks for two T4 GPUs.
[`outputs/README.md`](VulGuardVN-v2/outputs/README.md#kaggle-runs) lists the inputs of each notebook.

**Run the pipelines.** Follow the instructions for [v1](VulGuardVN-v1/README.md#run) or
[v2](VulGuardVN-v2/README.md#run-the-pipeline).

## Data

The datasets are not included. Download them from the sources below and place them in `data/`.

| Dataset | Expected files | Source |
|---|---|---|
| Devign | `data/devign/function.json` | [CodeXGLUE defect detection](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection) |
| Big-Vul | `data/bigvul/MSR_data_cleaned.csv` | [Big-Vul](https://github.com/ZeoVan/MSR_20_Code_vulnerability_CSV_Dataset) |
| ReVeal | `data/reveal/{train,validation,test}-00000-of-00001.parquet` | [Hugging Face copy](https://huggingface.co/datasets/claudios/ReVeal) of [ReVeal](https://github.com/VulDetProject/ReVeal) |
| PrimeVul v0.1 | `data/primevul/primevul_{train,valid,test}{,_paired}.jsonl` | [PrimeVul](https://github.com/DLVulDet/PrimeVul) |

## Limitations

- "Vulnerable" means labelled vulnerable in the benchmark. We did not verify the labels.
- Devign covers two projects, FFmpeg and QEMU. Results may differ for other projects and models.
- Confidence intervals describe the sampling of test functions, given the trained models. They do not cover variation
  from retraining, which we address only by repeating the main runs with several seeds.
- The v1 splits keep identical functions together but not commits, so the effects described above can also contribute
  to the v1 scores.

## Citation

```bibtex
@inproceedings{tran2026vulguardvn,
  title     = {Deep Learning-Assisted Pre-Filtering for Selective Graph-Structured {LLM}-Based Vulnerability Detection},
  author    = {Tran, Gia Khanh and Vo, Minh Dung and Nguyen, Dai Tho},
  booktitle = {2026 Asia Pacific Signal and Information Processing Association Annual Summit and Conference (APSIPA ASC)},
  year      = {2026}
}
```

VulGuardVN-v1 builds on [GRACE](https://doi.org/10.1016/j.jss.2024.112031) ([code](https://github.com/P-E-Vul/GRACE)).
