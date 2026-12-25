# VulGuardVN v2

This folder has two parts:

- **[Part I](#part-i--the-screening-pipeline)** is a screening pipeline for C/C++ functions. A calibrated classifier
  handles most functions, and a guard decides whether an LLM may be used at all.
- **[Part II](#part-ii--what-benchmark-scores-measure)** is a study of the benchmarks behind such pipelines. It asks how
  much of a score on Devign or Big-Vul comes from labels shared within a commit and from formatting, not from the code.

Training code, lock files, notebooks, logs and per-function scores are in [`outputs/`](outputs/README.md).

## Part I · The screening pipeline

### Method

| Stage | What it does |
|---|---|
| Prefilter | Scores each function from its tokens, a code skeleton, a UniXcoder embedding and 24 numeric features. Logistic regression combines this score with a fine-tuned UniXcoder, and the result is calibrated. |
| Skip rule | Clears functions with a low score. The threshold is set on separate data so that at most 1% of the functions labelled vulnerable are skipped, with 95% confidence. |
| Router and guard | The router estimates for which functions an LLM call is worth its cost. The guard allows calls only if the lower confidence bound of their benefit on held-out data is above zero. |
| LLM verifier | Proposes a concrete vulnerability, then tries to confirm or refute it. Checks on the code property graph (Joern) accept or reject each proposal. |

### Results on commit-grouped Devign splits

These splits keep functions of the same commit and near-duplicates together. The table shows ROC-AUC.

| Test split | Functions | v2 prefilter | Fine-tuned UniXcoder | TF-IDF |
|---|---:|---:|---:|---:|
| 1 | 2,714 | 0.622 | 0.622 | 0.533 |
| 2 | 2,709 | 0.626 | 0.622 | 0.566 |

- **Ranking.** The comparison for split 2 was locked before scoring: recall in the top 10%, prefilter minus fine-tuned
  UniXcoder. The difference is +0.16 points (95% CI −0.24 to 0.60), so the additional views bring no measurable gain.
- **Formatting.** Without the functions that carry the Devign formatting cue, the prefilter is no longer clearly better
  than TF-IDF. In the same metric, the differences are +0.99 points (−0.91 to 2.99) and +1.09 points (−0.86 to 3.29).
- **Skip rule.** On split 1 it skipped 0.4% of the test functions and missed 3 of the 1,288 functions labelled
  vulnerable.
- **LLM tier.** On 6,507 development functions, Qwen3.5-35B-A3B flagged 69% of the functions labelled vulnerable and 65%
  of the others. The guard therefore stayed closed, and the pipeline returns the decisions of the prefilter. Without the
  guard, the average loss on the test set would not have improved (change +0.013, −0.008 to 0.044).

Sources: [split 1 summary](outputs/vgp/summary_pipeline_split1.md), [split 1 ranking](outputs/prefilter_split1_results/ranking/),
[LLM rates](outputs/prefilter_split1_results/llm_dev/llm_rates.csv), [split 2 evaluation](outputs/kaggle_results/split2/evaluation/),
[results without the cue](outputs/cpu_followups/RESULTS.md).

### Earlier evaluation on three datasets

| | Devign | ReVeal | PrimeVul |
|---|---:|---:|---:|
| F1 of v2 | 0.670 | 0.430 | 0.205 |
| ROC-AUC of the prefilter | 0.731 | 0.817 | 0.862 |
| Functions sent to the LLM | 0% | about 0.15% | about 1% |

These are means of five repetitions with gpt-oss-20b as the LLM. Devign was split at random by function after removing
duplicates, and ReVeal and PrimeVul used their official splits. F1 did not differ clearly from fine-tuned UniXcoder on
Devign (+0.002, p = 0.59) and ReVeal (+0.023, p = 0.26). On PrimeVul the prefilter alone reached F1 0.214, against 0.160
for UniXcoder. Calling the LLM for every function was worse than the prefilter on all three datasets. The result files
of these runs are not stored here. For Devign, use the commit-grouped results above.

## Part II · What benchmark scores measure

| Question | Experiment | Answer |
|---|---|---|
| **1.** How much of the Devign test set can be solved by copying a label from the same commit? | Overlap of the official split; a rule that copies the training label of the commit | 65.0% of the test functions are covered. The rule reaches 80.78% accuracy without reading code. |
| **2.** Does a trained model respond to the labels of same-commit functions? | Pairs of training sets that differ in one function per commit, with true and with flipped labels | Yes on Devign: the effect on ROC-AUC moves from +0.034 to −0.046. |
| **3.** Do formatting cues reveal the label, do models use them, and where do they come from? | Layout-only classifiers; edits of the test code with fixed weights; comparison with the project history | Yes on both benchmarks. In Devign the cue marks functions that differ from their original source. |
| **4.** Does the same-commit effect extend to Big-Vul? | Experiment 2 on Big-Vul | Inconclusive: 0.027 (95% CI −0.015 to 0.066). |
| **5.** How do models score without these signals? | Test sets without cue functions; CodeBERT on training sets of equal size with and without links to the test set | Accuracy falls by 4.25 points without links. Without cue functions, UniXcoder is close to TF-IDF. |

Square brackets below contain 95% confidence intervals.

### 1. Same-commit overlap

Devign assigns one label to every function of a commit. In the official CodeXGLUE split, 1,777 of the 2,732 test functions
share a commit with a training function. Copying the training label, and predicting "not vulnerable" otherwise, gives
80.78% accuracy and F1 0.736. ([label and overlap of each test function](outputs/r5_gpu/code/paired/membership.csv))

### 2. Label transfer within commits

Two training sets share 10,385 functions and differ in 907. One set receives a *donor* from each of 907 test commits. The
other receives a function from an unrelated commit with the same project, label and length range. Δ is the difference in
ROC-AUC between the two resulting models on the same test functions. Both models are then trained again with the labels
of the 907 functions flipped. Test labels never change, and whitespace is collapsed so that layout plays no role.

| UniXcoder on Devign | Seed 42 | Mean of seeds 43 and 44 |
|---|---:|---:|
| Δ with true labels, test functions with a donor | +0.044 | +0.034 [0.020, 0.049] |
| Δ with flipped labels, test functions with a donor | −0.051 | −0.046 [−0.061, −0.030] |
| **Change caused by the flip, with a donor** | +0.094 [0.066, 0.122] | **+0.080 [0.055, 0.105]** |
| Change caused by the flip, without a donor | −0.005 | +0.008 [−0.013, 0.027] |

The effect appears where a same-commit donor exists, which is consistent with the model reusing the label of the commit.
The experiment measures sensitivity to these labels, not the internal mechanism.
([results](outputs/kaggle_results_r3/RESULTS_R3.md))

### 3. Formatting cues

**Devign.** 1,793 functions do not end with a line feed, and all are labelled vulnerable. Another cue is a missing closing
brace at the end (720 functions, 717 labelled vulnerable). In the official test set, 206 functions carry at least one of
the two, all labelled vulnerable. They fill the whole top 5% of UniXcoder (136 functions) for each of three seeds.

**Origin of the Devign cue.** 203 of the 206 functions have a unique match in the FFmpeg or QEMU history. 105 of them
differ from the version before the commit that labelled them, and none of 89 matched comparison functions does. Deleting
every line whose content also occurs among the lines added by the commit reproduces 75 of the 105 exactly. The same rule
would also change 36 of the 89 unaltered comparison functions, so it does not explain why only some functions were
altered. ([results](outputs/r5_work/RESULTS_R5_CPU.md))

**Edits of the test code with fixed weights** (mean ROC-AUC of UniXcoder)

| Benchmark | Edit | Before | After | Drop |
|---|---|---:|---:|---:|
| Devign | Add the final line feed | 0.620 | 0.589 | 0.031 [0.022, 0.040] |
| Big-Vul | Empty the lines that contain only whitespace | 0.952 | 0.948 | 0.004 [0.002, 0.006] |
| Big-Vul | Remove indentation | 0.952 | 0.680 | 0.272 [0.236, 0.304] |
| Big-Vul | Remove whitespace at both line edges | 0.952 | 0.679 | 0.273 [0.238, 0.306] |

The table uses seeds 43 and 44. Training UniXcoder again on Big-Vul code with collapsed whitespace gives ROC-AUC 0.731
(three seeds), the level of TF-IDF (0.733), which ignores whitespace.

**Layout-only classifiers.** Logistic regression on whitespace features reaches ROC-AUC 0.903 on Big-Vul, against 0.744 for
function length alone. On ReVeal and PrimeVul, layout adds nothing to length, but length alone already reaches 0.83 on
PrimeVul. ([results](outputs/cpu_followups/format_all/RESULTS.md))

### 4. The same experiment on Big-Vul

Big-Vul labels single functions, and 3,484 of its 4,058 commits contain both labels. With one donor from each of 246 test
commits, the flip changes the effect on test functions with a donor by +0.027 [−0.015, 0.066]. The change is not larger
there than for functions without a donor (difference 0.008 [−0.039, 0.063]). The experiment neither shows nor excludes
label transfer on Big-Vul. ([results](outputs/kaggle_results_r2/RESULTS_R2.md),
[commit audit](outputs/cpu_followups/bigvul/bigvul_audit.json))

### 5. Scores without these signals

| CodeBERT, official Devign test set | Training functions | Test functions sharing a commit with them | Accuracy | ROC-AUC |
|---|---:|---:|---:|---:|
| Full official training set (one run) | 21,854 | 1,777 | 63.54% | 0.709 |
| Matched: links to the test set kept | 12,896 | 1,554 | 61.36% | 0.672 |
| Size-matched: commit size matched as well | 12,896 | 1,589 | 59.35% | 0.628 |
| Clean: no commit or near-duplicate link | 12,896 | 0 | 57.11% | 0.591 |

- **Matched minus Clean** is +4.25 accuracy points [1.79, 6.66]. The gain lies in the 1,777 test functions that share a
  commit with the official training set (+8.23 [5.39, 11.00]). On the other 955 it is negative (−3.18 [−5.67, −0.81]).
- **Size-matched minus Clean** is +2.23 points [0.46, 4.29]. Matching commit size, a sensitivity analysis added after the
  first result was known, roughly halves the gap.
- **Without the 206 cue functions**, UniXcoder reaches ROC-AUC 0.567 and TF-IDF 0.559. CodeBERT trained on Clean is not
  distinguishable from TF-IDF trained on the same functions (+0.008 [−0.012, 0.028]).
- **F1 needs a reference.** Flagging every test function gives F1 0.630. The CodeBERT runs reach 0.36 to 0.57.

([main runs](outputs/r4_gpu/RESULTS_R4_GPU.md), [size-matched runs](outputs/r5_gpu/RESULTS_R5_2_GPU.md))

### How the experiments are controlled

- The test functions stay the same within every comparison.
- Confidence intervals come from a paired cluster bootstrap. A cluster joins functions of one commit and near-duplicates
  (Jaccard similarity of at least 0.85 on 5-token shingles).
- The design, the primary comparison and the code of each main experiment were fixed in a lock file before its test scores
  were read. The lock files are project records, not public preregistrations. Analyses made after the results were known
  are marked as exploratory or post hoc in the result summaries.
- The Devign label experiment and the CodeBERT subsets use three training seeds. The Big-Vul label experiment uses one.

## Run the pipeline

The scripts expect Linux, Python 3.12, an NVIDIA GPU, [Joern](https://joern.io) and, for the LLM tier,
[llama.cpp](https://github.com/ggml-org/llama.cpp). Datasets go to `data/` at the root of the repository
([list](../README.md#data)).

```bash
cd VulGuardVN-v2
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1
uv pip install --python .venv/bin/python -r requirements.txt

./run_devign.sh check       # what is done, what is missing, and the next command
./run_devign.sh prep        # data, Joern graphs, features, fine-tuned UniXcoder
./run_devign.sh train       # prefilter, scores and calibration
./run_devign.sh dev         # prompt development on PrimeVul, once before the first LLM run
./run_devign.sh freeze --if-ok
./run_devign.sh llm         # LLM tier with a local server
./run_devign.sh offline     # verification, decisions and evaluation, without LLM calls
```

The paths to Joern, the JDK, the UniXcoder weights and the LLM are set in [`v2/configs/`](v2/configs/).
`.venv/bin/python -m v2.scripts.run_p0_check` tests the environment. `run_reveal.sh`, `run_primevul.sh` and
`run_bigvul.sh` take the same arguments, and `run_all.sh` runs several datasets. Every step can be resumed. The commit-grouped Devign runs use the Kaggle notebook
[`vulguardvn-pipeline-devign.ipynb`](notebooks/vulguardvn-pipeline-devign.ipynb).

The benchmark study runs on Kaggle with two T4 GPUs. [`outputs/README.md`](outputs/README.md#kaggle-runs) lists its
notebooks and their inputs. The CodeBERT comparison can be recomputed from the published scores without a GPU:
`python r5_gpu/posthoc/recompute.py --out recomputed`, run from `outputs/`.

## Folder layout

| Path | Contents |
|---|---|
| [`v2/`](v2/) | Pipeline code: data, features, prefilter, decision rules, LLM verifier, graph checks and evaluation |
| [`notebooks/`](notebooks/) | Devign notebooks for the pipeline runs |
| [`outputs/`](outputs/README.md) | Experiments by round: code, lock files, Kaggle notebooks and logs, per-function scores and result summaries |
| `run_*.sh` | Entry points of the pipeline |
