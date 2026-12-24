# VulGuardVN v2

VulGuardVN v2 started as a screening pipeline for function-level vulnerability detection in C/C++: a cheap,
calibrated prefilter decides which functions are worth sending to an LLM verifier. Evaluating that pipeline
carefully led to a second question that turned out to matter more: **what do scores on the standard benchmarks
actually measure?** This README summarizes both parts. Code, protocol locks, logs, notebooks and per-ID results of
the second part are in [outputs/](outputs/README.md).

## Part I · The screening pipeline

### Method

| Stage | What it does |
|---|---|
| Multi-view prefilter | An ensemble scores each function from four views: tokens, an AST-like code skeleton, a UniXcoder embedding, and 24 numeric features from a heuristic program graph. A fine-tuned UniXcoder view is added by stacking (logistic regression fit on a held-out development set), and the scores are calibrated. |
| Conformal skip gate | Functions with a low calibrated score are cleared without further analysis, with a guaranteed upper bound α on the miss rate. |
| Learned router with a guard | A LightGBM router chooses which remaining functions to send to the LLM within a budget. A guard keeps the budget at zero unless routing helps out of fold, so the pipeline is never worse than the prefilter alone. |
| LLM verifier | Two passes: the first proposes a concrete vulnerability hypothesis (a missing check), the second verifies or refutes it against a reference pair. Joern code-property-graph checks (sinks, data flow from inputs, guarding conditions) accept or reject each hypothesis. |

The pipeline was evaluated on Devign, ReVeal and PrimeVul (paired vulnerable/patched functions, time-based split)
against eight baselines: flag everything (B0), prefilter only (B1), LLM on every function (B2), zero-shot LLM (B3),
an uncertainty cascade (B4), random routing (B5), an oracle router (B6) and fine-tuned UniXcoder (B7). Results are
means over 5 repetitions with confidence intervals.

### Results

| | Devign | ReVeal | PrimeVul |
|---|---|---|---|
| v2 F1 | 0.670 | 0.430 | 0.205 |
| Prefilter ROC-AUC | 0.731 | 0.817 | 0.862 |
| Share of functions the guard sends to the LLM | 0% | ~0.15% | ~1% |

- **Calibration and the skip gate work as designed.** ECE is at most 0.03, and the conformal gate keeps its
  guarantee: at α = 1% the observed miss rate is 1.2% on Devign, 0.53% on ReVeal and 0.33% on PrimeVul.
- **The pipeline is not clearly better than fine-tuned UniXcoder (B7) on Devign and ReVeal** (F1 +0.002, p = 0.59;
  +0.023, p = 0.26). On PrimeVul the prefilter alone beats B7 (F1 0.214 vs 0.160, CI excluding 0), and v2 is slightly
  below the prefilter (0.205), because the small share of functions sent to the LLM lowers the score.
- **The LLM layer adds no signal.** Running the LLM on every function is worse than the prefilter (F1 0.58 vs 0.67 on
  Devign, 0.22 vs 0.43 on ReVeal). The learned router recovers only 0–2% of the oracle's gain, so the guard sets the
  LLM budget to zero and v2 reduces to the prefilter. On PrimeVul's 427 vulnerable/patched pairs the LLM cannot tell
  the two versions apart: it moves pairs out of "both clean" mostly into "both vulnerable" or "reversed", and
  P-C − P-R is only +0.015, no better than zero-shot. Larger models, retrieval of knowledge instead of code examples,
  self-consistency voting and a frozen code-LLM embedding view all failed their pre-set criteria.
- **Why.** A single function rarely contains the evidence: the missing guard usually sits in a caller or callee.
  Devign and ReVeal labels mark "functions changed by a fixing commit", not verified vulnerabilities. And the LLM fails
  on the same functions as the prefilter.

The Devign result raised a further question. If a calibrated prefilter, a fine-tuned transformer and an LLM pipeline
all land at the same score, what is that score made of?

## Part II · What Devign scores measure: splits and formatting

### Questions

1. Does seeing a function from the **same commit** in training raise test scores, and is that a label lookup?
2. Do **formatting cues** reveal the label, and how much of a model's score do they explain?
3. Where do the cues in Devign come from?
4. Does Big-Vul, where same-commit functions usually carry the opposite label, behave the same way?
5. How do models perform once these effects are controlled, including under the standard CodeXGLUE setup?

### Method

- **Matched-donor design.** Two training sets differ in one function per commit: the exposed arm keeps a "donor" from
  the same commit as a test function; the control arm replaces it with a function from another commit, matched on
  project, label and length. Both arms are scored on the same test functions. Δ = AUC(exposed) − AUC(control).
- **Label flip.** Repeating the design with the donors' (and matched controls') training labels flipped gives
  D = Δ(true labels) − Δ(flipped labels). Test labels never change. A positive D concentrated in the group of test
  functions that have a donor is the signature of label copying from same-commit functions.
- **Whitespace-collapsed input (cx)** removes layout cues before training and scoring.
- **Fixed-weight edits.** A trained model is scored on minimally edited copies of the same test functions (add a final
  newline; strip trailing or leading whitespace; blank whitespace-only lines; remove indentation). Only the input
  changes, so any score difference is the model's sensitivity to that cue.
- **Upstream reconstruction.** For a sample of Devign functions, the original source before and after the fixing
  commit was fetched from QEMU and FFmpeg and compared line by line with the Devign text.
- **Standard-setup replication.** CodeBERT trained with the CodeXGLUE defect-detection setup on the full official
  training set and on two subsets of equal size: `matched`, which keeps commit and near-duplicate links to the test
  set, and `clean`, which removes them.
- **Safeguards.** Every confirmatory comparison was locked (design, primary metric, code hashes) before any test score
  was read, and results are reported regardless of sign. Intervals are paired cluster-bootstrap CIs with commits (or
  commit groups) as clusters. Key results are replicated over independent training seeds.

### Results

**1. Devign carries a near-perfect formatting cue.** 1,793 functions do not end with a newline, and 100% of them are
labelled vulnerable (14.4% of all vulnerable functions). On the official test split, adding the missing newline to
181 functions without changing the model's weights lowers UniXcoder's ROC-AUC from 0.626 to 0.596 and its top-5%
hits from 136 to 118. A second cue, single `\n` line breaks instead of `\n\n`, marks 750 functions, 748 of them
vulnerable.

**2. The cue comes from how part of Devign was rebuilt.** Positives with the cue are the pre-fix function with every
line removed whose *content* equals a line the fix adds — so when a fix adds a `}` line, every `}` line disappears.
Among 203 cue functions with a unique upstream counterpart, 105 are altered, and a rule stated in advance reproduces
75 of them exactly (79 with a function-level variant). None of the 89 located normal-format controls is altered, but the
same rule would have removed lines from 36 of them (27 with the function-level variant), so it does not explain why
only some functions were rebuilt this way. Brace-only lines are missing in 714 of 720 functions with
the tail cue, all vulnerable. Devign's extraction code is not public, so this remains the explanation that fits the data
rather than a confirmed mechanism.

**3. Same-commit exposure works through the labels.** On Devign, flipping the donors' training labels reverses the
advantage of exposure:

| UniXcoder, test functions with a donor | Seed 42 | Seeds 43–44 (mean) |
|---|---|---|
| D = Δ(true) − Δ(flipped) | +0.094 [0.066, 0.122] | +0.080 [0.055, 0.105] |
| D, functions without a donor | −0.005 | +0.008 [−0.013, 0.027] |

The effect appears only where a same-commit donor exists, and it replicates across seeds; TF-IDF shows the same
pattern (D = +0.159). This is consistent with models copying the label of same-commit functions; the design measures
sensitivity to those labels, not the internal mechanism.

**4. Big-Vul behaves differently, but has its own cue.** Same-commit functions in Big-Vul are mostly of the opposite
label, and the label flip gives no clear effect (D = +0.027, CI including 0; no concentration in the donor group).
Big-Vul instead carries a strong whitespace cue: a logistic regression on whitespace features alone reaches ROC-AUC
0.90. With weights fixed, removing indentation and edge whitespace drops UniXcoder from 0.952 to 0.679
(raw − flat = +0.273 [0.238, 0.306]); blanking whitespace-only lines changes almost nothing (+0.004). Retraining on
whitespace-collapsed code gives about 0.70–0.75, roughly the level of TF-IDF (0.73).

**5. Without the cues, little remains.**
- On the 2,526 Devign test functions without either cue, UniXcoder reaches ROC-AUC 0.56–0.58 and is not better than
  TF-IDF in any of three seeds.
- On commit-grouped Devign splits, the Part I prefilter is no longer clearly better than TF-IDF at the top 5% or 10%
  once the cue functions are removed.
- **CodeBERT under the standard setup.** Trained on the full official set it reaches 63.54% accuracy, close to the
  published 62.08%. At equal training-set size, `matched` beats `clean` by +4.25 accuracy points [1.79, 6.66]; the
  gain lies in test functions that share a commit with training (+8.2 points), while unlinked functions do better
  with `clean` (−3.2). When the subset is also matched on commit size, the difference from `clean` is +2.23 points
  [0.46, 4.29], about half as large and positive in all three runs. On the cue-free functions, CodeBERT trained on `clean` is indistinguishable from TF-IDF
  (ΔAUC +0.008 [−0.012, 0.028]). Every run's F1 is below the 0.630 obtained by flagging every function as vulnerable.

**Other datasets.** ReVeal and PrimeVul show no whitespace cue beyond what function length explains, but PrimeVul has
a strong length confound (length alone reaches ROC-AUC 0.83). The same-commit design cannot be built on either:
ReVeal has no commit IDs, and PrimeVul keeps each commit on one side of the split.

### Implications

- Report results on **commit-grouped splits**; random function-level splits let models look up labels from
  same-commit functions.
- **Probe for formatting and length cues** with a layout-only classifier and fixed-weight edits before trusting a
  score, and report results with the cue functions removed.
- Always report the **trivial baselines**: under the standard Devign setup, flagging every function as vulnerable
  gives a higher F1 than every CodeBERT run.

## Repository layout

| Path | Contents |
|---|---|
| [`v2/`](v2/) | Pipeline code: data loading and splits, features, prefilter, conformal and routing decisions, LLM verifier, CPG checks, evaluation |
| [`notebooks/`](notebooks/) | Devign notebooks for the pipeline runs |
| [`outputs/`](outputs/README.md) | Part II: per-round code, locks, Kaggle notebooks and logs, per-ID scores and result summaries |
| `run_*.sh` | Entry points for the pipeline (`./run_all.sh local`, `./run_<dataset>.sh <phase>`) |
