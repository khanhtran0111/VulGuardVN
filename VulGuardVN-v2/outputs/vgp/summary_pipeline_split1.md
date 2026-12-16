# VulGuardVN: proposed pipeline, devign / pipeline_split1

Updated 2026-12-09T03:14, session 20261208T211557Z. Run on test: yes.

## Progress

| stage | session | minutes |
|---|---|---|
| data | 20261208T033307Z | 0.2 |
| embeddings | 20261208T033307Z | 2.7 |
| twins | 20261208T033307Z | 0.4 |
| split | 20261208T033307Z | 0 |
| features | 20261208T033307Z | 0.8 |
| finetune | 20261208T033307Z | 27.8 |
| prefilter | 20261208T033307Z | 1.9 |
| scores | 20261208T033307Z | 0 |
| skip | 20261208T033307Z | 0 |
| cpg_dev | 20261208T033307Z | 8.9 |
| llm_dev | 20261208T211557Z | 347.6 |
| decisions_dev | 20261208T211557Z | 0.1 |
| router | 20261208T211557Z | 0 |
| lock | 20261208T211557Z | 0 |
| test_plan | 20261208T211557Z | 0 |
| test_llm | 20261208T211557Z | 10.7 |
| test_eval | 20261208T211557Z | 0.1 |

## Group-aware split

| role | functions | positives | rate | groups | groups_with_positive |
|---|---|---|---|---|---|
| train_fit | 13546 | 5935 | 0.4381 | 2442 | 1536 |
| train_dev | 2165 | 1024 | 0.4730 | 1032 | 621 |
| cal | 2170 | 1025 | 0.4724 | 907 | 539 |
| fit | 2717 | 1284 | 0.4726 | 1170 | 643 |
| guard | 3790 | 1793 | 0.4731 | 1712 | 1060 |
| test | 2714 | 1288 | 0.4746 | 1077 | 669 |

Skip calibration unit: `group-min`, 539 positive units in `cal`.

## Tier 1: prefilter on dev (cal ∪ fit ∪ guard)

| n | roc_auc | pr_auc | ece | at_threshold_f1 | at_threshold_mcc |
|---|---|---|---|---|---|
| 8677 | 0.6216 | 0.6258 | 0.0377 | 0.6416 | 0.0944 |

## Tier 0: skip gate on dev (high_confidence, α = 0.01, δ = 0.05)

| k | threshold_s | coverage | miss_rate_functions | miss_count | positives |
|---|---|---|---|---|---|
| 2 | -2.4107 | 0.0068 | 0.0013 | 4 | 3077 |

## Tier 2 on dev: Qwen3.5-35B-A3B on all of fit ∪ guard

| functions | calls | valid_json_rate | pass1_with_hypothesis | gpu_seconds_per_function | gpu_hours | prompt_tokens_mean |
|---|---|---|---|---|---|---|
| 6507 | 12435 | 0.9994 | 0.9110 | 17.6307 | 31.8675 | 2080.9086 |

CPG verification by mode: `{"neutral": {"functions": 644, "fallback_rate": 0.0357}, "refute": {"functions": 6442, "fallback_rate": 0.0495}}`

## Router and guard (locked on fit, checked on guard)

Router channel P(z | y, bin, mode): group-weighted (`route_offline_gw.py`, amendment 3).

| guard_groups | guard_rows | routed_on_guard | observed_gain_per_group | predicted_gain_per_group | lcb | point_open | lcb_open | delta |
|---|---|---|---|---|---|---|---|---|
| 1712 | 3790 | 52 | -0.0057 | 0.0003 | -0.0665 | False | False | 0.0500 |

Guard **CLOSED**. Smallest gain the guard can detect with 1712 groups: `{"sd=0.5": 0.08388995482309264, "sd=1.0": 0.11671311210045965, "sd=2.0": 0.18235942665519367}` FP per group.

Tier 2 on dev: right on 30.5% where the prefilter is wrong and 72.1% where it is right; flags 70.3% (positive rate 47.3%); abstains 4.9%.

## TEST: the locked pipeline on every test function

Loss = 5 × FN + FP + λ × GPU-seconds (FP per function); net gain relative to `prefilter_skip`, group-bootstrap 95% CIs. `pipeline` is the proposed system; `router_no_guard` is the counterfactual without a guard.

| policy | routed | f1 | precision | recall | mcc | loss_per_function | call_cost_per_function | net_gain_per_function | net_gain_ci95_group_bootstrap | fn_fixed | fp_fixed | new_fn | new_fp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prefilter_only | 0 | 0.6500 | 0.4837 | 0.9907 | 0.1076 | 0.5239 | 0 | 0 | [0.0, 0.0] | 0 | 0 | 0 | 0 |
| prefilter_skip | 0 | 0.6500 | 0.4837 | 0.9907 | 0.1076 | 0.5239 | 0 | 0 | [0.0, 0.0] | 0 | 0 | 0 | 0 |
| pipeline | 0 | 0.6500 | 0.4837 | 0.9907 | 0.1076 | 0.5239 | 0 | 0 | [0.0, 0.0] | 0 | 0 | 0 | 0 |
| router_point_guard | 0 | 0.6500 | 0.4837 | 0.9907 | 0.1076 | 0.5239 | 0 | 0 | [0.0, 0.0] | 0 | 0 | 0 | 0 |
| router_no_guard | 93 | 0.6436 | 0.4765 | 0.9915 | 0.0341 | 0.5372 | 0.0000 | -0.0133 | [-0.04438372959913101, 0.007615475065464999] | 2 | 3 | 1 | 44 |

Tier 1 on test: ROC-AUC 0.6221, PR-AUC 0.6128, F1 at the train_dev threshold 0.6582.

Tier 0 on test: skips 0.4% of functions, misses 3/1288 positive functions (0.2%, CI [0.0, 0.005641240158603699]).

Tier 2 on test: 93 functions called, 178 calls, 0.27 GPU-hours.
