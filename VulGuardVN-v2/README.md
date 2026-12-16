# VulGuardVN v2 — local screening pipeline

> **Experiment outputs.** Code, protocol locks, logs, notebooks and per-ID results of the
> split and formatting study are in [outputs/](outputs/README.md).

A full implementation of the VulGuard v2 plan (the plan document itself is not published), running
entirely on a local machine (Quadro P2000 4 GB, 12 cores, 30 GB RAM). No Kaggle and no paid API are needed.

**LLM (from 2 Dec 2026): Qwen3.5-4B Q4_K_M running locally** on a llama.cpp server (`llama-server`,
OpenAI-style API); see section 7. Before that date the LLM layer called the OpenRouter API
(`openai/gpt-oss-20b`, provider `coreweave/fp4`), so every LLM number in section 0 comes from gpt-oss-20b
and has not been re-run with Qwen3.5-4B.

## Current status (December 2026)

- Sections 0–7 document the pipeline as built and evaluated between late November and early December 2026.
- The LLM layer added no signal on Devign, ReVeal or PrimeVul (section 0.3). It is paused.
- On commit-grouped Devign splits, once the formatting cues in Devign are removed, the prefilter is no longer
  clearly better than TF-IDF at the top 5% or 10%
  ([outputs/cpu_followups/RESULTS.md](outputs/cpu_followups/RESULTS.md)).
- The work therefore moved to a study of how data splitting and source formatting shape benchmark results,
  with Devign as the main dataset and Big-Vul for comparison. Its rounds (R2–R4), locks and results are
  indexed in [outputs/README.md](outputs/README.md). The pipeline itself is documented in sections 0–7 below.

## 0. Pipeline results (as of 2 Dec 2026)

This section summarizes the Devign, ReVeal and PrimeVul results and the direction taken after the pilots of
27–30 Nov 2026. All LLM results here were measured with gpt-oss-20b through OpenRouter (the 120b pilot used
gpt-oss-120b). From 2 Dec 2026, every later LLM step uses Qwen3.5-4B Q4_K_M locally (section 7).
The detailed analysis and literature notes were kept in internal notes that are not published.

### 0.1 Devign/ReVeal results

Main configuration: router `learned_guard`, budget 20%, α = 1%, θ chosen on B (`f1B`), mean of 5 reps. Sources:
`v2/artifacts/results/tables.md` and `v2/artifacts/{ds}/prefilter/prefilter_metrics.json`.

| Metric | Devign | ReVeal |
|---|---|---|
| F1 | 0.670 [0.668, 0.672] | 0.430 [0.421, 0.439] |
| Precision / Recall | 0.544 / 0.871 | 0.352 / 0.555 |
| Specificity | 0.389 | 0.886 |
| MCC | 0.292 | 0.363 |
| ROC-AUC / PR-AUC (prefilter) | 0.731 / 0.717 | 0.817 / 0.463 |
| ECE (prefilter, beta) | 0.028 | 0.021 |
| Functions sent to the LLM | 0 | ~6 (0.15%) |

**What works**
- Good calibration: ECE about 0.02–0.03.
- The conformal skip gate keeps its guarantee: α = 1% gives an actual miss rate of 1.2% on Devign and 0.53% on ReVeal.
- The router guard ensures that v2 is never worse than the prefilter. LLM cost is close to zero.
- Statistically significant gains (p < 0.001) over: random routing (B5), the LLM on 100% of functions (B2),
  zero-shot gpt-oss-20b (B3), and flagging everything as vulnerable (B0).
- Data are deduplicated, with zero leakage between splits. Results have 5 reps with confidence intervals and significance tests.

**What does not improve**
- Against B7 (fine-tuned UniXcoder), v2 is not significantly better: F1 +0.002 on Devign (p = 0.59), +0.023 on
  ReVeal (p = 0.26).
- The skip gate removes only about 9% of functions at α = 1%.
- The LLM layer contributes nothing (see 0.3).

### 0.2 PrimeVul results (2 Dec 2026)

The test set has 24,768 functions, 2.2% vulnerable, including 427 vulnerable/patched pairs; the split is by time.
Main configuration as in 0.1, mean of 5 reps. The PrimeVul API cost was about 6.3 USD.

| Method | F1 | MCC | Recall | Precision |
|---|---|---|---|---|
| B1 prefilter only | **0.214** [0.204, 0.224] | **0.196** | 0.222 | 0.207 |
| **v2 (router + guard)** | 0.205 [0.193, 0.217] | 0.187 | 0.218 | 0.194 |
| B7 fine-tuned UniXcoder | 0.160 | 0.156 | 0.120 | 0.239 |
| B4 uncertainty cascade | 0.145 | 0.155 | 0.425 | 0.088 |
| B5 random routing | 0.097 | 0.088 | 0.301 | 0.058 |
| B3 zero-shot gpt-oss-20b | 0.058 | 0.038 | 0.383 | 0.031 |
| B2 LLM on 100% of functions | 0.051 | 0.029 | 0.540 | 0.027 |
| B0 flag everything as vulnerable | 0.043 | 0 | 1.0 | 0.022 |

Prefilter: ROC-AUC 0.862, PR-AUC 0.161, ECE 0.003, VD-S 0.90 (at FPR ≤ 0.5% it misses 90% of vulnerable functions).

**What works**
- The prefilter beats B7 significantly: F1 +0.053, with a confidence interval that excludes 0. On Devign/ReVeal this gap
  is not significant.
- The conformal skip gate keeps its guarantee on the time-based split:

  | α | Actual miss rate | Share of functions skipped |
  |---|---|---|
  | 0.5% | 0.00% | 4.1% |
  | 1% | 0.33% | 15.5% |
  | 2% | 0.63% | 20.0% |
  | 5% | 3.43% | 39.2% |

- Robustness at α = 1%: renaming variables gives a miss rate of 0.88% and inserting dead code 0.22%, both below 1%. The
  prefilter is far more sensitive to variable names than to dead code: mean score shift 0.57 vs 0.17.

**What does not improve**
- v2 is slightly below the prefilter (−0.009 F1). The guard still sends about 1% of functions to the LLM, and that part lowers the score.
- The LLM layer cannot tell vulnerable functions from their patched versions. Results on the 427 pairs:

  | Decision | P-C | P-V | P-B | P-R | P-C − P-R |
  |---|---|---|---|---|---|
  | Prefilter | 0.004 | 0.212 | 0.769 | 0.016 | −0.012 |
  | v2 LLM layer | 0.132 | 0.409 | 0.341 | 0.117 | +0.015 |
  | Without CPG verification (A10) | 0.159 | 0.536 | 0.192 | 0.112 | +0.047 |
  | Zero-shot (B3) | 0.148 | 0.239 | 0.508 | 0.105 | +0.043 |

  P-C: both versions correct. P-V: both flagged as vulnerable. P-B: both flagged as clean. P-R: reversed. A random guesser
  gives P-C − P-R = 0. The LLM layer pulls P-B down from 0.77 to 0.34, but most of those pairs move to P-V (+0.20) and P-R
  (+0.10), and only a small share to P-C (+0.13). CPG verification lowers P-C, and neither v2 variant beats zero-shot.

### 0.3 Conclusion: the LLM layer adds no signal

The results show that the LLM layer does not help:
- **The LLM on 100% of functions (B2) is worse than the prefilter:** F1 0.58 vs 0.67 on Devign, 0.22 vs 0.43 on ReVeal.
- **The learned router captures almost nothing:** it recovers only 0–2% of the oracle's gain, while the oracle reaches F1
  0.755 on Devign and 0.608 on ReVeal. The guard therefore fixes the budget at B = 0, and v2 reduces to the prefilter (= B1).

Every cheap pilot looking for a signal failed its pre-set criterion:

| Pilot (A-pool, 300/500 functions near θ) | Script | Result | Cost |
|---|---|---|---|
| gpt-oss-120b instead of 20b | `run_pilot_120b.py` | Fusion gain +0.001 (Devign), +0.028 (ReVeal), CI includes 0. Correct on functions the prefilter gets wrong: 0.36 / 0.28 | 0.32 USD |
| Knowledge RAG instead of code demos | script not in the repository; results in `results/kbrag_summary.md` | Fusion gain ≤ +0.05, CI includes 0. Pass 2 still says "vulnerable" about 95% of the time | 0.14 USD |
| Self-consistency K=5, T=0.7 | `run_pilot_selfcons.py` | Vote-fraction AUC 0.50–0.55. The gain on ReVeal comes from the "Joern failed" flag, not from the LLM | 0.38 USD |
| Frozen Qwen2.5-Coder-0.5B view (direction 2) | `run_qwen_view.py`, `features/qwen.py` | Test AUC +0.001 (CI includes 0), F1 unchanged | ~2.2 h GPU |

The cause is the structure of the task, not the prompt or the model size:
1. The input is a single function, while the missing guard sits in a caller or callee, so the LLM defaults to "vulnerable".
2. Devign/ReVeal labels measure "function changed by a commit", not an actual vulnerability.
3. The LLM's errors coincide with the prefilter's: on functions the prefilter gets wrong, the LLM is right only about 0.3–0.4 of the time, below 0.5.

B6 (oracle router) does not demonstrate complementarity: the oracle of a random coin scores even higher (0.766 / 0.673).

PrimeVul paired confirms this conclusion on the very benchmark where the literature expects LLMs to have the largest advantage (see 0.2).

### 0.4 Direction as of 2 Dec 2026 (superseded)

> Superseded in December 2026 by the split and formatting study; see [Current status](#current-status-december-2026).

**The paper story changed.** It was no longer "the LLM compensates for the prefilter's errors". The new contribution had two parts:
- **A cascade with guarantees:** a calibrated multi-view prefilter, a conformal skip gate with a guaranteed miss rate, and
  a router guard that is never worse than the prefilter. Cost is close to zero.
- **The LLM layer as a controlled negative result:** reported with a diagnostic suite for prefilter + LLM-verifier
  architectures. No published work offered such a suite.

Steps in order of increasing cost, each with its own go/no-go:

1. **Diagnostics for the paper (from existing logs, nearly free).**
   - Place B6 next to the oracles of Bernoulli(0.5) and Bernoulli(acc_LLM).
   - Report P(LLM correct | prefilter wrong), the Q-statistic and double-fault.
   - Measure the AUC of the LLM score within each p_hat decile.
   - Report the "vulnerable" rate against the base rate, and TN→FP versus FP→TN flips on ReVeal.
   - Replace B6 with an upper bound that does not use test labels: a cross-fitted GBM on p_hat plus LLM features, and the
     routing-rate curve against a random router.
   - Every v2-vs-B1 comparison must give B1 the same threshold-tuning budget.
2. **PrimeVul paired as the main benchmark. Done on 2 Dec 2026; the result was no-go.**
   - Main metrics: P-C/P-V/P-B/P-R and VD-S. Devign/ReVeal kept as historical benchmarks.
   - Go criterion: the LLM layer raises P-C over the prefilter and lowers P-B, without a matching rise in P-V.
   - Result: P-C rose by 0.13 and P-B fell by 0.43, but P-V rose by 0.20, more than P-C. P-C − P-R was only +0.015,
     and the LLM layer did not beat zero-shot (see 0.2).
   - Big-Vul was to follow as an additional large dataset.
3. **Only if step 2 showed a signal. No grounds to proceed.**
   - Add filtered interprocedural context (callers/callees/globals from a repository-level CPG).
   - Train a small R2Vul-style verifier on paired data: QLoRA SFT on traces generated by local Qwen3.5-4B Q4_K_M
     (instead of gpt-oss-20b through the API), then ORPO. Score = log-likelihood margin. No labels or CVEs in the teacher prompt.
     A 4B teacher is much weaker than R2Vul's 32B teacher, so filtering traces by consistency is mandatory.
   - The 4 GB P2000 is not enough for this; it needs Kaggle or another GPU.

**Not to be redone on Devign/ReVeal:** changing the LLM (120b), raising reasoning effort, code demos or knowledge RAG,
self-consistency, frozen embedding views. The "Joern failed" flag cannot be used as a feature, because Joern does not run on
train and the flag gives zero gain on test.

## 1. Setup (already done on this machine)

```bash
cd VulGuardVN-v2
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1
uv pip install --python .venv/bin/python -r requirements.txt
```

| Component | Location | Notes |
|---|---|---|
| Python 3.12 + torch 2.14.1 cu126 | `.venv/` | the cu126 build still has sm_60 kernels for Pascal GPUs; cu128+ dropped Pascal |
| JDK 21 (Temurin 21.0.13.1) | `tools/jdk-21/` | no system Java needed |
| Joern v4.0.674 | `tools/joern-cli/` | version pinned, sha512 checksum verified |
| UniXcoder `microsoft/unixcoder-base-nine` | `models/unixcoder-base-nine/` | |
| Data | `../data/{primevul,bigvul,devign,reveal}` | |
| llama.cpp `llama-server` (own build b10590, CUDA 12.4, sm_61) | `~/.local/bin/llama-server` (wrapper) | official builds no longer support Pascal; change the path in `llm.yaml: server.binary` or the `LLAMA_SERVER` variable |
| Main LLM: Qwen3.5-4B Q4_K_M (2.74 GB) | `models/qwen3.5-4b-gguf/` | `unsloth/Qwen3.5-4B-GGUF`; use the GGUF from Hugging Face, not the Ollama blob (this build cannot read it) |
| LLM for RQ5: Qwen3.5-2B Q4_K_M (1.28 GB) | `models/qwen3.5-2b-gguf/` | `unsloth/Qwen3.5-2B-GGUF` |
| API key | not needed | since 2 Dec 2026 OpenRouter is no longer called; `OPENROUTER_API_KEY` in `.env` is no longer read |

Download the models if missing:

```bash
hf download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf --local-dir models/qwen3.5-4b-gguf
hf download unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf --local-dir models/qwen3.5-2b-gguf
```

Environment check: `.venv/bin/python -m v2.scripts.run_p0_check` (also checks the GGUF files, `llama-server` and the LLM server).

## 2. Running

```bash
./run_all.sh local     # P0-P3: data, Joern, features, 25 prefilter models per dataset, ablations A1/A3   (no LLM calls)
./run_all.sh server    # start | stop | restart | status of the local LLM server (Qwen3.5-4B Q4_K_M, section 7)
./run_all.sh archive   # once before running a new LLM: snapshot the old model's index/decisions/results
./run_all.sh dev       # P4 step 4: prompt development loop on the 300-function dev set (local LLM, ~5 h) -> dev_report.json
./run_all.sh freeze    # P4 step 5: freeze the prompt hash (D6), only if dev_report.decision_point_step4.ok_to_freeze
./run_all.sh llm       # P4: A-pool -> test (+ zero-shot B3), A7/A8, RQ5 (Qwen3.5-2B), uncertainty check
./run_all.sh offline   # P5 CPG verification, P6 decision layer, P7 experiments + robustness             (no LLM calls)
./run_all.sh b7        # (optional) baseline B7: fine-tune UniXcoder on the local GPU (stop the LLM server first)
./run_all.sh status    # LLM calls / tokens / hours used so far
./run_all.sh smoke     # whole pipeline on a small subset with a mock LLM (artifacts_smoke/, no LLM calls)
```

### Per dataset and per seed

`./run_<dataset>.sh <phase> [--reps ...]` (= `./run_dataset.sh <dataset> <phase> ...`), with dataset ∈
`primevul | bigvul | devign | reveal`:

| Phase | What it does | LLM |
|---|---|---|
| `check` | status of each step + the command to run next | no |
| `prep` | P1 data, P2 Joern, P3 features (UniXcoder is slow, resumable) | no |
| `train --reps 1,2` | train the prefilter for the chosen reps, then score + calibrate | no |
| `ablations` | retrain A1 (drop one view at a time) and A3 (drop the pairwise loss) | no |
| `estimate` | check prerequisites + estimate GPU hours, no LLM calls | no |
| `llm` | P4 A-pool → test (+ zero-shot); for PrimeVul also A7/A8, RQ5, uncertainty | **yes** (local, starts the server) |
| `offline` | P5 + P6 for this dataset, P7 over every finished dataset | no |
| `b7 --seed 42` | baseline B7 (fine-tune UniXcoder on the local GPU) | no |
| `all` | prep → train → llm → offline | **yes** (local) |

**Seed = rep.** Rep `r` uses ensemble seeds `{10r, …, 10r+4}`; it is also the seed of the router (LightGBM, 80% subsample
of A) and of the random-routing baseline (§7.5). Reps are independent, resumable and can run in any order:

```bash
./run_devign.sh prep
./run_devign.sh train --reps 1        # one rep today
./run_devign.sh train --reps 2,3      # more reps the next day
./run_devign.sh offline               # P6/P7 always use every rep that has been trained and scored
```

The LLM layer does not depend on the seed (D5), so it runs **once** per dataset. Adding reps later does not call the LLM again.
Before the first `llm` of any dataset, and after every LLM change: `./run_all.sh dev` (PrimeVul dev set)
→ `./run_all.sh freeze`. `llm` always checks its prerequisites before calling the LLM (Joern complete, feature store present,
prompt frozen with the configured model, server serving the right model, index free of another model's answers), prints an
hour estimate, and stops if anything is missing.

### Switching the LLM layer to Qwen3.5-4B (once)

The existing LLM index (`v2/artifacts/{ds}/llm/index.parquet`) holds gpt-oss-20b answers, and every result in section 0 is
built from it. The scripts refuse to write another model's answers over the same stage. Order:

```bash
./run_all.sh archive                 # copies index, decisions, decision/, pilot/, results/ to
                                     # v2/artifacts_snapshots/<date>_gpt-oss-20b/, then removes the active index + decisions
                                     # (llm_cache.jsonl is kept: cache keys include the model name, so nothing mixes)
./run_all.sh dev                     # dev loop on 300 functions with Qwen3.5-4B (starts the server)
./run_all.sh freeze                  # freezes only if v2 > zero-shot on the dev set (D6), records frozen_with_model
DATASETS=devign ./run_all.sh llm     # then offline as before
./run_all.sh server stop             # give the GPU back to UniXcoder / the prefilter
```

The LLM server takes almost all 4 GB of VRAM, so it does not run alongside UniXcoder fine-tuning or prefilter training.
Time estimates are in section 7.

A7/A8, RQ5, the uncertainty check and the robustness experiments run only for PrimeVul. `results/`, `prefilter_metrics.csv`
and `p6_summary.json` always pool every dataset run so far; router transfer between datasets (RQ3) appears only once ≥ 2
datasets have finished P6. `./run_all.sh` can still run several datasets at once.

`DATASETS=primevul,devign ./run_all.sh local` runs several datasets at once. Every step is resumable: re-running skips what
already exists (UniXcoder chunks, trained seeds, Joern batches, LLM cache keys). Detach long runs from the terminal:

```bash
setsid nohup ./run_all.sh local > v2/artifacts/logs/local.log 2>&1 &
```

Each script also runs on its own: `.venv/bin/python -m v2.scripts.run_pN_... --help`.

## 3. Structure (section 4 of the plan)

```
v2/
  configs/     datasets.yaml, prefilter.yaml, llm.yaml, decision.yaml, experiments.yaml, cpg.yaml
  data/        loaders (primevul, bigvul, devign, reveal), dedup, splits, A/B, dev set, demo bank
  features/    heuristic graph + 24 numeric features, token/skeleton ids, UniXcoder feature store
  cpg/         extract.sc (Joern script) + batch runner
  prefilter/   4-view model (PyTorch), pairwise loss, ensemble, weighted calibrator
  llm/         local llama.cpp client (OpenAI-style API) + cache, prompts/*.j2, schemas/*.json, retrieval, runner
  verify/      cpg_decide.py (V1-V3, decision table 6.5)
  decision/    conformal, bayes, router (LightGBM), cost_model, budget, frame
  eval/        metrics (VD-S, pair metrics, F1, MCC...), simulate, stats
  experiments/ transforms.py (variable renaming, dead-code insertion)
  scripts/     run_p0_check ... run_p7_experiments, run_p7_robustness, run_b7_unixcoder_ft, run_llm_server
  localizer.py
  artifacts/   (gitignored) records, features, cpg_cache, prefilter, llm (llm_cache.jsonl), decision, predictions, results
```

Main outputs: `v2/artifacts/data_card.md`, `{ds}/cpg_cache/stats.json`, `prefilter_metrics.csv`,
`{ds}/llm/dev_report.json`, `{ds}/llm/verify_stats.json`, `{ds}/llm/manual_review_30.md`, `p6_summary.json`,
`results/tables.md`, `results/*.csv`, `results/figures/*.png`. Every run writes its config hash to `artifacts/run_log.jsonl`.

## 4. Timings measured on this machine

| Task | Measured | Plan estimate |
|---|---|---|
| P1 data (4 datasets) | ~3 min (the 10.8 GB Big-Vul CSV takes ~2 min) | |
| Joern | ~50 functions/s with 2 JVMs → ~60k functions in ~20–30 min | 1–2 days |
| UniXcoder embeddings | 15–30 functions/s (fp32) → ~460k functions in **~6–9 h** | 1–2 h |
| Heuristic features | < 1 min per 30k functions (10 processes) | a few hours |
| One prefilter model | Devign, 19.5k training functions: 7.4 s/epoch, 12 epochs ≈ 1.5 min, ~1 GB GPU | |
| 25 prefilter models (extrapolated) | PrimeVul/Big-Vul ≈ 12 min/model → ~5 h; Devign/ReVeal ≈ 40 min | one night per dataset |
| LLM layer, local Qwen3.5-4B (4 slots) | 52 s/function (Pass 1 + 2 × Pass 2), 59 s with zero-shot (section 7) | ~2 calls/s through the API |
| Label-blind description view, local Qwen3.5-4B | 8.2 s/function (~150 output tokens) | |

The P2000 is a Pascal GPU: fp16 is ~3 times slower than fp32 (measured), so everything runs in fp32.

## 5. Deviations from the plan (and why)

1. **The AST-like view is a code skeleton** (keywords/operators/`id`/`call`/`lit`, the `build_skeleton` function from v1). The
   AST sequence from the heuristic graph has only ~10 symbols and almost no signal. The 24 numeric features still come from the heuristic graph (D7).
2. **The router label is renamed `delta(x)`** (the plan calls it `u(x)`, which clashes with the ensemble variance `u(x)` used as a feature).
3. **V1–V3 verification is offline.** Joern runs once in P2 and exports everything needed (calls/derefs/indexing per line,
   variables tainted from parameters/sources via the DDG, dominating or controlling conditions per line). P5 never calls Joern again.
   V2 uses intraprocedural DDG reachability (an approximation of `reachableByFlows`, fast and deterministic).
4. **The demo bank does not need Joern.** A demo is the diff region (changed lines ± 3 lines) between the vulnerable and patched
   versions, with a UniXcoder embedding of the vulnerable region. Query = the CPG slice around the sink of the strongest hypothesis.
5. **Big-Vul uses `MSR_data_cleaned.csv`** (188,636 rows → 18,398 test functions after dedup), not the 217k HF release used by v1.
   Vulnerable/patched pairs: 8,284 (the patch is an auxiliary record with `in_main=False`, used only for pair metrics and the pairwise loss).
6. **No `commit_date`** in the released data; PrimeVul's split is already time-based.
7. **Joern parse rate.** C++ functions labelled as C (empty file_name), functions without a return type and kernel annotations
   (`__user`, …) make c2cpg fail. The runner detects C++, replaces annotations with whitespace of the same length (keeping
   line numbers), adds `int` when the return type is missing, and re-runs a second pass with the language mode flipped for functions that still fail.
8. PrimeVul A-pool: 300 vulnerable + 2,700 non-vulnerable as planned (B keeps 291 vulnerable → smallest α 0.34%). ReVeal: B has only
   101 vulnerable → smallest α 0.98%, so α = 0.5% is not attainable (recorded in `conformal.json`).
9. A11 is implemented as "flag the top p̂ directly at the same recall as v2" (FP comparison at the same operating point).
10. **Not implemented:** the optional part of P7 step 5, "1,000 transformed functions through the LLM layer" (the prefilter/skip part exists).
11. **Dev loop (P4 step 4), 23 Nov 2026** — on the PrimeVul dev set only (taken from train), before freezing:
    - Round 1: v2 P-C 0.10 < zero-shot 0.12 → not frozen. Cause: V3 treated every condition that mentions the variable as a guard
      (62 of 105 refutations), V1 did not match descriptive sinks, and V2 refuted global variables/fields.
    - Verification rules fixed (v2.1, `verify/cpg_decide.py`): V3 counts only conditions that match `required_guard` (≥ 2/3 of the
      identifiers, correct comparison type); V1 matches sink names more loosely; V2 accepts fields/globals; refutation mode also accepts
      clamping assignments. Prompt `pass2_refute.j2` fixed (lists the kinds of protection to look for).
    - Round 2: neutral v2 P-C **0.18**, refutation 0.11, zero-shot 0.12 → prompt hash frozen. Whole dev loop cost ≈ 0.1 USD.
12. **Fifth view `finetune` + B7 (23 Nov 2026)**: UniXcoder fine-tuned on the local GPU with **K=5-fold cross-fitting** on
    train (folds by pair, stratified by label). Training functions get out-of-fold logits; A/B/test get the mean of the 5 models →
    no leakage into the prefilter. The same run also yields baseline B7 (5-model ensemble, best-F1 threshold on train_dev).
    Configuration `prefilter.yaml → finetune` (fp32, batch 8 × accumulation 4; from 25 Nov: 3 epochs, max_len 512, see item 17).
    Devign: 4.5 samples/s at 320 tokens → ~11 h for 5 folds × 2 epochs; resumable per epoch. To drop the view, remove `finetune` from
    `model.views`.
13. **`reasoning.effort: medium`** (old D2: low) and `max_tokens: 8192` so the reasoning does not cut off the JSON. Every LLM call
    re-runs (different cache key), and the dev loop + freeze is redone. `./run_<ds>.sh freeze --if-ok` freezes only when
    dev_report reports `ok_to_freeze`.
14. **Dev loop of 24 Nov 2026** (back to `reasoning: low`; medium gave v2 0.12 < zero-shot 0.14, 5.6% of calls cut off at
    8,192 tokens, and ×3 cost):
    - `max_tokens` 16,384; prompt code budget 400 lines / 24,000 characters (previously 220 / 14,000), 40-line slices, 12 sinks.
    - New prompts (old ones in `v2/llm/prompts/history/2026-11-23_*`): Pass 1 gives a hypothesis only when it can name a specific
      missing check; neutral Pass 2 has 3 steps (list the checks → find an unguarded path → compare with the reference pair);
      refuting Pass 2 uses the reference pair. The zero-shot prompt (B3) is unchanged.
    - §6.5 rule "refuted + no hypothesis": plan = 1, now = 0 (`decision.yaml: refute_without_hypothesis`), because with the new
      Pass 1 "no hypothesis" is evidence of safety (dev: refutation P-C 0.05 → 0.20). The original rule = ablation **A12**.
    - Dev result: neutral v2 0.20, refutation 0.20, zero-shot 0.16, 100% valid JSON → frozen.
15. **Operating point chosen on B (25 Nov 2026)**, `decision/operating.py`. Besides the preset cost ratios (cr1/3/5/10,
    θ* = 1/(1+r)), there is `f1B`: θ chosen on B (the calibration set, never the test set) to maximize the prefilter's F1;
    the implied ratio r = (1−θ)/θ is used for the router label `delta` and for choosing the LLM mode. The main configuration
    (`experiments.yaml → main`) uses `f1B`; `cr5` is the old rule. Expected cost in the baseline/ablation tables is always reported at
    c_FN/c_FP = 5 (`eval_cost_ratio`). Reason: on Devign θ* = 1/6 flags almost everything as vulnerable (recall 0.98, specificity 0.17); θ on B ≈ 0.24–0.35.
16. **Router guard (25 Nov 2026)**, `decision.yaml: router_guard`. The learned router may send functions at budget B only if its
    out-of-fold benefit on A at B is > 0; otherwise B = 0 → v2 is never worse than the prefilter on A. Router
    `learned_guard` is in the grid; ablation **A13** = no guard. Reason: on Devign the LLM layer has almost no signal
    (P(clean | prefilter "vulnerable", LLM "clean") = 0.48–0.53 against a base of 0.50), and the learned router lowers F1.
    Devign with the old prefilter: v2 F1 0.658 → **0.671**, MCC 0.239 → **0.286** (= B7, p = 0.91).
17. **Fine-tuning at 512 tokens, 3 epochs (25 Nov 2026)**: 52% of Devign functions are longer than 320 tokens (320 keeps only 35% of the code).
    max_len 320 → 512, 2 → 3 epochs, linear LR schedule (6% warm-up), length-bucketed batches (sorted by length within
    random blocks, then batches shuffled) → cost per epoch ≈ 1.1× the 320 version instead of ~1.8×. GPU peak 2.4–2.8 GB. Resume
    loads the checkpoint onto the CPU (previously one copy stayed on the GPU). Results before this change: `v2/artifacts_snapshots/`.
    **Settled on 26 Nov 2026: 512 tokens, 2 epochs, constant LR, length-bucketed batches kept** for every dataset. The 512/3-epoch
    run on Devign: fine-tune view AUC 0.716 → 0.717 (not significant). By function length: ≤ 320 tokens (same input, only
    epochs/LR schedule differ) 0.778 → 0.780; 321–512 tokens 0.692 → 0.703; > 512 tokens 0.639 → 0.631. The fold-0 model after 3 epochs: AUC
    0.845 on its own training data, 0.745 on the held-out fold → the third epoch only memorizes more. (The current Devign artifacts
    are still the 512/3-epoch fine-tune until `b7` is re-run with the settled configuration.)
18. **Stacking the fine-tune view (26 Nov 2026)**, `prefilter.yaml: model.fusion: stacked`, `prefilter/stacking.py`. The
    multi-view network trains on 4 views (token, AST, semantic, numeric; folder `base-r{r}`), then
    s(x) = c + a·s_net(x) + b·logit_finetune(x), a logistic regression fit on **train_dev** (not A: calibrator/router,
    not B: conformal/θ, not test). Reason: trained jointly, the network puts weight 0.73 on the fine-tune view (it looks stronger
    on train: out-of-fold AUC 0.728 vs 0.717 on test), while the best linear weight is ≈ 0.45–0.5; the 5-view prefilter AUC drops
    0.725 → 0.719. Check (weights fit on B): A 0.732 → 0.740, test 0.719 → 0.730. The old approach = ablation
    **A14** (`main-r1`, `experiments.yaml: ablations.joint_reps`). A1 "drop finetune" = the base network of rep 1 (no stacking).

## 6. Pipeline status (as of 2 Dec 2026)

- **Devign, ReVeal:** P0 → P7 done with 5 reps. Results are in `v2/artifacts/results/tables.md` and the pilots'
  `*_summary.md` files. See section 0.
- **PrimeVul:** P0 → P7 done with 5 reps, including A7/A8, the uncertainty check and the robustness experiments
  (`results/rq5_robustness*.{csv,json}`). RQ5 skipped (`SKIP_RQ5=1`). See section 0.2.
- **Big-Vul:** not run through this pipeline. Big-Vul is used in the split and formatting study instead; see
  [outputs/README.md](outputs/README.md).
- Total API cost of the project up to 2 Dec 2026: 8.07 USD. From 2 Dec 2026 the LLM layer runs on local Qwen3.5-4B Q4_K_M
  (section 7), with no API cost. Qwen3-Coder-30B-A3B was removed from `models/` (3 times slower, see section 7).
- `SKIP_RQ5=1 ./run_all.sh llm` skips switching the verifier to Qwen3.5-2B (RQ5; before 2 Dec 2026 this was gpt-oss-120b).

History (22–23 Nov 2026), kept for reference:

- `./run_all.sh smoke` and `./run_<dataset>.sh <phase> --smoke` (small subset, mock LLM) run all of P0 → P7 + robustness.
- The actual status is available at any time with `./run_<dataset>.sh check` (or `python -m v2.scripts.run_status`).
- 23 Nov 2026: artifacts were wiped again (after adding the `finetune` view and switching to `reasoning: medium`); Devign was re-run
  in full. Each dataset is built when it is run.
- `dev` builds exactly what it needs (PrimeVul records + Joern for the 300 dev functions), so any dataset can come first.

## 7. Local LLM: Qwen3.5-4B Q4_K_M (from 2 Dec 2026)

From 2 Dec 2026 the project stopped using the OpenRouter API because of cost. Every LLM step (the v2 verifier layer, the pilots, and
the label-blind description view of step 5 of the then-current roadmap) runs on the P2000 through a llama.cpp server. The LLM
results in section 0 are from gpt-oss-20b and have not been re-run.

### 7.1 Model choice

Comparison on 2 Dec 2026 on the same 16 Devign test functions, five-part description prompt, 4 slots. "Invented names" is the
number of backticked identifiers that do not occur in the code, over all backticked identifiers.

| Model | s/function | Mean output tokens | VRAM | Invented names |
|---|---|---|---|---|
| Qwen3.5-2B Q4_K_M | 5.3 | 250 | 1.65 GB | 1/104 |
| **Qwen3.5-4B Q4_K_M (chosen)** | 8.2 | 150 | 3.58 GB | 1/38 |
| Qwen3-Coder-30B-A3B IQ4_XS | 26.3 | 230 | 2.68 GB + CPU | 0/119 |

- Qwen3-Coder-30B-A3B has to offload experts to the CPU (`--n-cpu-moe 48`) and uses only 44% of the GPU, so it is three times slower
  than the 4B. Removed from `models/` (16.4 GB).
- No model spotted the `uint8_t` truncation bug in devign_01782 (`rgb16tobgr15`). With a generic description prompt, larger
  models do not look deeper; prompt design matters more than size.
- Do not fit in 4 GB: Qwen3.5-9B, Gemma 4 E4B (4.98 GB), Foundation-Sec-8B (4.0–4.9 GB).
- Models tuned for vulnerabilities (VulnLLM-R, OpenVul) are not used as describers: they may have seen benchmark data, and they
  are trained to give verdicts.
- Qwen3.5-2B Q4_K_M is kept as the alternative verifier for RQ5.

### 7.2 Server

```bash
.venv/bin/python -m v2.scripts.run_llm_server start      # = ./run_all.sh server start; log in v2/artifacts/logs/llm_server.log
.venv/bin/python -m v2.scripts.run_llm_server status
.venv/bin/python -m v2.scripts.run_llm_server restart --model qwen3.5-2b-q4_k_m    # RQ5
.venv/bin/python -m v2.scripts.run_llm_server stop
```

Actual command: `llama-server -m models/qwen3.5-4b-gguf/Qwen3.5-4B-Q4_K_M.gguf --alias qwen3.5-4b-q4_k_m -ngl 99 -np 4
-kvu -c 16384 -ub 256 -ctk f16 -ctv f16 -fa auto --host 127.0.0.1 --port 8091`. All parameters are in `llm.yaml: server`.

| Choice | Reason (measured 2 Dec 2026) |
|---|---|
| 4 slots (`-np 4`) | about 2× one slot; 8 slots are not faster |
| 16k shared context (`-kvu`) | a single prompt can use up to 16k tokens; the longest v2 prompt seen was about 17.6k (PrimeVul), Devign/ReVeal q99 about 6k. Longer prompts get HTTP 400 and fall back to the prefilter |
| f16 KV, `-ub 256` | 3.70 GB VRAM. `-ub 512` loads (3.99 GB) but runs out of VRAM during inference. q8_0 KV fits a 32k context but is twice as slow, because Pascal has no flash attention and that part falls back to the CPU |
| thinking off | `chat_template_kwargs.enable_thinking=false`; turn it back on with `VG2_LLM_THINKING=1` for separate experiments |
| JSON schema | llama.cpp compiles the schema into a grammar, so the output is always syntactically valid |

- Uses a llama.cpp build compiled for sm_61 (`~/.local/bin/llama-server`) and GGUF files from Hugging Face. This build cannot read
  Ollama's `qwen35` blobs. Ollama 0.32.14 also cannot run this architecture in parallel (2B: 10.4 s/function vs
  4.8 s with llama-server and 4 slots).
- The server takes almost all 4 GB of VRAM: it does not run at the same time as UniXcoder fine-tuning (2.4–2.8 GB) or prefilter
  training. The card holds one model at a time, so RQ5 needs a server restart (`./run_all.sh llm` does it).
- The client checks `/props` and `/v1/models` before the first call: the server must serve the right alias and GGUF file.
  The cache key includes the alias, the GGUF file and the KV cache type, so answers from different models never mix.
- `temperature=0` and `seed=42` as before. llama.cpp batches the slots together, so results are not guaranteed to be
  bit-identical across runs, even though two measurements of the same 12 prompts produced the same token counts.
- `cost_usd` is 0 for every local call. The P6 cost model therefore treats all functions as equally expensive, and the router ranks
  functions by Û only. Budget B is defined as a share of functions, so it is unchanged. LLM time is in the `latency_s` column.

### 7.3 Throughput and time estimates

Measured on real v2 prompts (Devign A-pool), 4 slots: prompt reading about 130 tokens/s per slot, generation about 3.4 tokens/s
per slot (15–18 tokens/s combined). The full LLM layer (Pass 1 + neutral Pass 2 + refutation) takes **52 s per function**,
59 s with zero-shot (`llm.yaml: seconds_per_function`). On 12 Devign A-pool functions: Pass 1 took 311 s
(mean prompt 2,500 tokens, 177 output tokens), Pass 2 took 309 s for the 10 functions with a hypothesis (45–49 output tokens), zero-shot
84 s; 100% valid JSON in all four stages. 12 functions are too few to say anything about the model's "vulnerable" bias.

| Task | Functions | Estimated time |
|---|---|---|
| Label-blind description view: gate A | 2,000 | ~4.6 h |
| Description view: Devign + ReVeal | 49,241 | ~112 h |
| Description view: full PrimeVul | 223,540 | ~21 days, so subsample |
| v2 verifier layer: dev loop (with zero-shot) | 300 | ~5 h |
| Verifier layer: Devign A-pool + test | 1,355 + 2,710 | ~64 h |
| Verifier layer: ReVeal A-pool + test | 1,129 + 2,268 | ~54 h |
| Verifier layer: PrimeVul A-pool + test | 3,000 + 24,768 | ~19 days |
| A7 + A8, RQ5 (Qwen3.5-2B), uncertainty on a PrimeVul subset | 2,870 | ~42 + 14 + 7 h |

The verifier layer was already a negative result with gpt-oss-20b (section 0.3), so re-running it with Qwen3.5-4B is only meaningful
as a check of "does the conclusion change with the model". The GPU priority at the time was the description view (step 5 of the roadmap).
