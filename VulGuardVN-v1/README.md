# VulGuardVN v1: selective LLM-based vulnerability detection

Code, notebooks and released results of the paper *Deep Learning-Assisted Pre-Filtering for Selective Graph-Structured
LLM-Based Vulnerability Detection* (APSIPA ASC 2026, [PDF](1571309665.pdf)).

A GRACE-style pipeline builds a prompt with graph information and retrieved examples and calls an LLM for every
function. This version puts a calibrated classifier in front of it, so that the LLM is called only for functions whose
score is uncertain.

## Method

```mermaid
flowchart LR
    accTitle: VulGuardVN Decision Flow
    accDescr: Four prefilter views produce a calibrated score. Low and high bands receive direct decisions, while the inspect band is sent to a local LLM under the released Devign policy.

    functions["C/C++ functions"]
    views["Token, structural,<br/>semantic, numeric views"]
    prefilter["Multi-view CNN prefilter"]
    calibration["Probability calibration"]
    routing{"Risk band"}
    skip["Skip<br/>direct negative"]
    inspect["Inspect<br/>local LLM"]
    high["High<br/>direct positive"]
    results["Predictions"]

    functions --> views
    views --> prefilter
    prefilter --> calibration
    calibration --> routing
    routing -->|low| skip
    routing -->|middle| inspect
    routing -->|high| high
    skip --> results
    inspect --> results
    high --> results

    classDef input fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef model fill:#ede9fe,stroke:#7c3aed,stroke-width:1px,color:#4c1d95
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class functions input
    class views,prefilter,calibration,inspect model
    class routing,skip,high decision
    class results output
```

**Prefilter views**

| View | Implementation |
|---|---|
| Token sequence | Embedding, two `Conv1D` layers and global max pooling |
| Structural sequence | AST-like linearization encoded by a small CNN |
| Semantic embedding | Precomputed UniXcoder embeddings with a dense projection |
| Numeric summary | 24 code and graph features |

The prefilter is trained with Adam (learning rate `7e-4`, batch size 128, at most 10 epochs, dropout 0.25) and binary
cross-entropy. Focal loss and hard-negative mining are optional. It is not an end-to-end graph neural network: graph
features come from Joern when it is available and from a heuristic extractor otherwise.

**Routing by calibrated probability `p`**

| Band | Condition | Decision |
|---|---|---|
| `skip` | `p <= tau_low` | Not vulnerable |
| `inspect` | `tau_low < p < tau_high` | Local LLM |
| `high` | `p >= tau_high` | Vulnerable, unless inspection of this band is enabled |

The LLM receives the source code, suspicious slices, a graph summary, the calibrated score and retrieved examples. The
default models are `microsoft/unixcoder-base-nine` for embeddings and retrieval, and
`unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit` as the local LLM.

## Results

**Repeated runs.** Mean ± standard deviation of 25 runs per dataset (5 repetitions of seeds 1, 7, 21, 42 and 100), from
[runseed_metrics.csv](outputs/runseed_metrics.csv). ROC-AUC and PR-AUC are computed from the calibrated prefilter
probabilities. The other metrics describe the final decisions.

| Dataset | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | LLM call ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Devign | 0.583 ± 0.011 | 0.523 ± 0.005 | 0.921 ± 0.023 | 0.667 ± 0.005 | 0.698 ± 0.005 | 0.635 ± 0.016 | 16.4% ± 3.3% |
| Big-Vul | 0.919 ± 0.001 | 0.335 ± 0.004 | 0.500 ± 0.008 | 0.401 ± 0.003 | 0.842 ± 0.003 | 0.389 ± 0.006 | 93.2% ± 0.9% |
| ReVeal | 0.849 ± 0.005 | 0.545 ± 0.012 | 0.502 ± 0.014 | 0.522 ± 0.005 | 0.829 ± 0.004 | 0.423 ± 0.006 | 86.7% ± 0.7% |

**Released single runs.**

| Dataset | Functions | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | LLM call ratio | Released data |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Devign | 2,726 | 0.5723 | 0.5214 | 0.9462 | 0.6723 | 0.6986 | 0.6484 | 12.77% | [Predictions](outputs/grace_hybrid_predictions_devign.csv), [run state](outputs/grace_hybrid_run_state_devign.json), [summary](outputs/devign_results_summary.json) |
| Big-Vul | 21,709 | 0.9186 | 0.3350 | 0.5000 | 0.4012 | 0.8420 | 0.3890 | 93.17% | [Summary](outputs/bigvul_results_summary.json) |
| ReVeal | 2,274 | 0.8492 | 0.5447 | 0.5000 | 0.5214 | 0.8290 | 0.4226 | 86.90% | [Summary](outputs/reveal_results_summary.json) |

The Devign run favours recall. Its confusion matrix is TP 1,196, TN 364, FP 1,098 and FN 68, so the high number of false
positives should be reported with the headline metrics. With isotonic calibration, `tau_low = 0.130435` and
`tau_high = 0.266667`, 98 functions were skipped, 348 went to the LLM and 2,280 were flagged directly. All 348 LLM calls
used the heuristic graph extractor and took about 12.5 seconds each.

## Files

| Path | Contents |
|---|---|
| [`full_pipeline.ipynb`](full_pipeline.ipynb) | Complete pipeline for Kaggle; runs Devign by default |
| [`grace-improve-devign.ipynb`](grace-improve-devign.ipynb), [`grace-improve-bigvul.ipynb`](grace-improve-bigvul.ipynb), [`grace-improve-reveal.ipynb`](grace-improve-reveal.ipynb) | The same pipeline for one dataset, with logs and exported predictions |
| [`baseline/baseline2/`](baseline/baseline2/) | The pipeline as scripts, from asset checks to evaluation |
| [`baseline/baseline1/`](baseline/baseline1/) | Earlier version of the scripts |
| [`revision_experiments/`](revision_experiments/), [`kaggle_notebooks/`](kaggle_notebooks/README.md) | Seeds, removal of single views, branch errors, calibration, routing policies and run time |
| [`outputs/`](outputs/) | Released results |
| [`original/`](original/) | Original copies of the three dataset notebooks |
| [`../figures/pipeline_overview.png`](../figures/pipeline_overview.png) | Pipeline figure |

## Run

Open [`full_pipeline.ipynb`](full_pipeline.ipynb) on Kaggle with a GPU and Internet access, and choose the datasets in
the first configuration cell:

```python
DATASET_NAMES = ["devign"]          # also "bigvul", "reveal"
REQUIRE_ALL_DATASETS = False        # True when several datasets must all be present
```

The notebook trains the prefilter on the CPU to keep GPU memory for UniXcoder and the quantized LLM. Restart the kernel
after changing device settings. Predictions are written as JSONL and CSV.

The repeated runs use [`revision_experiments/`](revision_experiments/). Each run seed sets both the data split and the
training of the prefilter, so the baseline and the selective pipeline share one split per seed. Results go to
`outputs/rerun_2408/{dataset}/{seed}/{arm}/`, where `arm` is `baseline` or `selective`.

The datasets are downloaded by the notebook or read from local folders. Accepted paths are listed in
[`baseline/baseline2/datasets.py`](baseline/baseline2/datasets.py).

| Dataset | Source used by the code |
|---|---|
| Devign | GRACE copy on Google Drive, or a CodeXGLUE mirror |
| Big-Vul | GRACE CSV file, or a Parquet copy on Hugging Face |
| ReVeal | Parquet copy on Hugging Face, or local split folders |

## Scope and limitations

- **What can be checked.** The Devign release contains predictions for all test functions, the run configuration, routing
  fields and latencies, so its metrics can be recomputed. Big-Vul and ReVeal are released as aggregate results only,
  because their prediction files, feature stores and caches are too large for Git.
- **What is missing for retraining.** The repository does not contain the datasets, the generated splits, feature
  stores, graph caches, trained weights, calibration files, the bank of retrieved examples or model snapshots. The released runs did not record a commit,
  a package lock or a hardware manifest.
- **Splits.** Splits are stratified and keep identical functions together, but not functions of the same commit. ReVeal
  keeps its source splits when they are available. The benchmark study in [VulGuardVN-v2](../VulGuardVN-v2/README.md)
  shows how same-commit functions and formatting can raise scores on Devign.
- **Seeds.** The test split changes with the seed. The repeated runs are therefore a robustness check, not repeated
  measurements on one test set.
- **Comparisons.** Predictions of the baseline are not released with matching function IDs, so paired tests such as
  McNemar's test are not possible.
- **Determinism.** The LLM runs at temperature 0, but results can still vary with library, CUDA and backend versions.
  Reports should name the retrieval and graph backends that were actually used, not only the `auto` setting.

## Provenance

This version builds on [GRACE: Empowering LLM-based software vulnerability detection with graph structure and in-context
learning](https://doi.org/10.1016/j.jss.2024.112031). The reference implementation is available from its
[authors](https://github.com/P-E-Vul/GRACE) and in [`GRACE-main/`](../GRACE-main/).
