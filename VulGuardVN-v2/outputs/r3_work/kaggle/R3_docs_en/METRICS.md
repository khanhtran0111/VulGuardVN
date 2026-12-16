# How to read the R3 results

## Read the CSV table first

Each row is a comparison on the same set of functions. The `estimate` column is `left` minus `right`. Filter with `cohort`, `contrast` and `metric`. Export the whole table to the appendix, including small or sign-changing differences.

Per `protocol.json`, both primary comparisons use `metric = roc_auc`. For Devign, read the `donor / D` row. For Big-Vul, read the `all / raw_minus_both` row. In each case, read seeds 43 and 44 separately and the mean of the two new seeds. The planned number of bootstrap draws is 2,000.

| Question | `cohort` filter | `contrast` filter | Reading |
|---|---|---|---|
| Is Devign sensitive to the labels of the substituted pair? | `donor`, `no_donor` | `delta_cx`, `delta_flip`, `D` | Look at both Δs before interpreting D. |
| Is the change in D concentrated in the donor group? | `all` | `D_donor_minus_no_donor` | Direct difference between D in the two groups, with its own interval. |
| How much does adding the final LF change the Devign ranking? | `all` | `raw_minus_lf` | Control arm, same weights within each seed. |
| How do the Big-Vul results move when whitespace is collapsed? | `all` | `raw_minus_cx` | Two separate training runs of the control arm. |
| Which specific cue changes the Big-Vul ranking? | `all`, then `never_cut` | `raw_minus_trail`, `raw_minus_lead`, `raw_minus_both` | Same weights for all four inputs of each seed. |

**Direction of the difference.** A positive `raw_minus_lf` means the summary score is higher on the original than after adding the LF. To report the effect of an edit as "after minus before", flip the sign of the estimate and swap the endpoints, from [a, b] to [−b, −a]. Use one direction throughout the paper.

**Seeds.** The `aggregation` column holds each seed and the following means.

- `42` is the historical reference, seen before R3 was designed. `43` and `44` are two new repetitions of the same design.
- Prefer `mean_new`, the mean of the seed 43 and 44 differences. Look at the two separate rows to catch possible sign changes. `mean_all` adds seed 42 when the corresponding measurement exists.
- The small Big-Vul edits exist only for seeds 43 and 44. Do not use the seed 42 `cx` run in place of a small edit. Do not derive a new D for Big-Vul, because this round repeats only the control arm.
- `descriptive_sd` is the sample standard deviation of the differences across seeds, for description only. Avoid reporting many digits or over-reading two repetitions. Every seed uses the same test set, so the number of functions does not change.

## The metrics

- **Devign.** Δ(cx) is the AUC of the exposed arm minus the AUC of the control arm with the original labels kept. Δ(flip) is computed the same way after flipping the training labels of both the donors and their matched controls. D = Δ(cx) − Δ(flip). Test labels do not change. D reflects label sensitivity under this design. Flipping also changes the class ratio and the class weights in the loss. Do not conclude from D that the model's internal mechanism has been identified. The two test groups may also differ in composition.
- **Big-Vul.** `all` keeps every anchor of the one-donor design. `never_cut` contains only functions of at most 512 tokens, special tokens included, in all four inputs raw, trail, lead and both. The condition is decided with the tokenizer before any metric is computed. This analysis uses the same subset for all three edits. `cx` changes the training, the formatting and how much code is visible, so it is compared with raw only on the full test set.
- **Ranking.** ROC-AUC counts ties as half. Average precision (AP) groups functions with equal scores before computing precision. `positive_functions_top_5pct` and `positive_functions_top_10pct` are the numbers of positively labelled functions in the top k, with k the integer part of 5% or 10% of the functions in the set. Ties at the top-k boundary are broken by the SHA-256 of the string `42/{id}`, fixed across seeds. Recall divides the positives found by all positives in the set. Multiply recall differences by 100 to report percentage points. The labels belong to the dataset; they are not counts of verified vulnerabilities.

## Reading the JSON and quality checks

1. Open `warnings` and `cohorts`. Confirm the numbers of functions, positives and clusters. Subset tables compute the budget k on the subset itself. The sampling unit is the design's `group`, which can contain several commits.
2. Under `token_checks → all → <variant>`, read `text_changed`, `token_changed` and `text_only`. The third counts cases where the text was edited but the token sequence the model receives is unchanged. Also look at the positives and negatives in the token-changed set. If few functions are affected, a small full-set difference can still go with a large local change.
3. Under `raw_minus_variant_logit → <seed>`, check `tokens_same.max_abs` and `text_only.max_abs` before reading `token_changed.mean`. With the same effective input and the same weights, the logits are expected to be identical. The runner checks this during inference, and the summarizer also warns on absolute differences above 0.00001. If a warning appears, check batch ordering, padding, the checkpoint and the ID join before interpreting anything. Do not drop unusual rows by hand. The mean logit change of token-changed functions is descriptive.
4. Cross-check `ranking`, `donor` and the `summary` table. In the table of D differences between groups, `left` is D for the donor group and `right` is D for the no-donor group. The k columns are used only for top-k results.

## Confidence intervals and scope of inference

In each bootstrap draw, clusters are sampled with replacement, and **the same multiplicity of each cluster** is used for every score column and seed in the comparison. For D, sampling is done separately within the donor and no-donor groups, and the two groups' D values are subtracted within the same draw. For rankings, clusters are sampled on the set in question, ranks are recomputed, and k is recomputed in each draw. Per-seed differences are averaged within each draw; scores from different training runs are never pooled.

The 95% interval uses the 2.5% and 97.5% percentiles of the differences, with sampling seed 42. The number of draws is in `protocol.draws`. If a draw lacks a class, the two related CI columns are left empty; see `valid_draws`. For a subset without both classes or at least two clusters, drop the corresponding inference table and state the limitation. The software keeps the original point estimates whenever they can be computed.

These intervals measure only the variation from resampling the test set, conditional on the design, the matched pairs and the trained models. They do not cover the full variation of training or of choosing a new split. The per-metric CIs are individual intervals, not adjusted for multiple comparisons. State the primary comparison in the lock. Keep the CIs reported in R2 separate from the recomputed R3 results, because the number of draws and the cluster-sampling order may differ.
