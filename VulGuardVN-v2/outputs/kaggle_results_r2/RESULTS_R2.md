# R2 GPU results (N1–N4), 12–13 Dec 2026

The Kaggle run logs are in `r2_kaggle_upload/results/`. Extracted outputs are in `n1/`, `n2/`, `n3/` and `n4/` (the 0.5 GB checkpoints are not kept).

| Notebook | Wall time | GPUs used / allocated | Status |
|---|---|---|---|
| N1 raw-control | 0.93 h | 1 / 2 T4 | Done. Re-run logits match the pilot exactly (2,732/2,732 IDs) |
| N2 R2 (4 fits) | 3.81 h | 1 / 2 T4 | Done. `interaction.json` written |
| N3 Big-Vul UniXcoder | 1.01 h | 2 / 2 T4 | Done. Two arms in parallel (3,391 s and 3,322 s) |

## N1: causal effect of the final newline (same weights)

Retraining the control arm reproduced the old pilot logits value for value. With the weights fixed, one LF was added to the 181 test functions that lack it:
- ROC-AUC falls from 0.6259 to 0.5960, Δ = −0.0300, CI [−0.0387, −0.0213].
- Top 5%: positives fall from 136 to 118. Top 10%: from 225 to 193.
- For the 102 functions whose tokens change when the LF is added, the logit drops by 7.0 on average (median 9.7). For the 79 functions whose tokens do not change, the logit does not change either.

→ UniXcoder uses the "missing final LF" signal directly to rank functions at the top.

## N2: Devign R2, flipping the donors' training labels (UniXcoder, seed 42)

| Cohort | Δ(cx), true labels | Δ(cx_dao), flipped labels | D = Δ(cx) − Δ(cx_dao) |
|---|---|---|---|
| 1,185 functions with a donor | +0.0436 [0.0237, 0.0612] | −0.0509 [−0.0679, −0.0354] | **+0.0945 [0.0644, 0.1216]** |
| 1,547 functions without a donor | +0.0002 [−0.0114, 0.0102] | +0.0054 [−0.0059, 0.0190] | −0.0053 [−0.0252, 0.0131] |
| All 2,732 functions | +0.0192 [0.0099, 0.0298] | −0.0196 [−0.0285, −0.0102] | +0.0387 [0.0240, 0.0544] |

- Flipping the labels of same-commit donors **reverses** the advantage into a disadvantage. The effect appears only in commits that have a donor, which indicates that the model **copies the label** of the same-commit function.
- In the donor group, Δ(raw) − Δ(cx) = +0.006 [−0.010, 0.023]: the same-commit effect does **not** come from formatting.
- Collapsing whitespace (cx) lowers each arm's AUC by about 0.03–0.04 on the full test set, as expected when the formatting cue is removed.
- For comparison, TF-IDF: D = +0.159 [0.133, 0.187].

## N3: Big-Vul one-donor design with UniXcoder (locked design 75f49855…)

| Cohort | AUC exposed | AUC control | Δ AUC | Δ within-commit AUC |
|---|---|---|---|---|
| All (20,271 functions, 864 positive) | 0.9448 | 0.9526 | **−0.0079 [−0.0128, −0.0033]** | −0.0105 [−0.0198, −0.0028] |
| With donor (12,127) | 0.9382 | 0.9478 | −0.0095 [−0.0166, −0.0032] | −0.0130 [−0.0208, −0.0058] |
| Without donor (8,144) | 0.9566 | 0.9616 | −0.0049 [−0.0123, 0.0012] | −0.0057 [−0.0270, 0.0125] |

Rank change by donor label (descriptive, mean percentile):
- negative donor: positive anchors −0.009, negative anchors −0.001;
- positive donor: negative anchors +0.012, positive anchors −0.008 (only 49 functions).

### ⚠️ Big-Vul carries a strong formatting cue

Checked on CPU after N3 had been opened, so this analysis is exploratory:
- A logistic regression on 5 whitespace features, without reading the code content, reaches **AUC 0.904** on the scored set. All 6 features (adding length) reach 0.898.
- Single signals: the number of lines with trailing whitespace reaches AUC 0.775 (positives average 1.57 such lines, negatives 0.06); the share of indented lines reaches 0.846.
- Removing functions with trailing whitespace or a leading-whitespace start leaves 17,898 anchors but only 243 of 864 positives, so 72% of positives carry at least one of the two signals. UniXcoder's AUC on the remaining set falls to 0.87–0.88.
- TF-IDF ignores whitespace and reaches only AUC 0.73.

→ UniXcoder's AUC of 0.95 on Big-Vul comes largely from formatting. The negative effect of a same-commit donor is consistent with label copying (same-commit functions are mostly negative, so they pull positives down). A whitespace-collapsed run is still needed to separate this effect from the formatting cue.

## N4: Big-Vul R2 (cx, cx_dao), UniXcoder, 2 T4 (13 Dec 2026)

Wall time about 2.0 h: cx took 3,487 s and 3,379 s, cx_dao took 3,473 s and 3,354 s, with the two arms in parallel. The lock `bigvul_r2.lock.json` (085e8b8b…) matches 10/10 entries. Results are in `n4/bv_r2/interaction.json`.

Per-arm AUC on the donor group (12,127 anchors, 570 positive):

| | Exposed | Control |
|---|---|---|
| raw (N3) | 0.9382 | 0.9478 |
| cx (whitespace collapsed) | 0.6802 | 0.6703 |
| cx_dao (whitespace collapsed + donor labels flipped) | 0.6012 | 0.6179 |

Differences on the donor group (95% CI, 1,000 shared cluster draws):

| | Global AUC | Within-commit AUC (197 commits) |
|---|---|---|
| Δ raw | −0.0095 [−0.0166, −0.0032] | −0.0130 [−0.0208, −0.0058] |
| Δ cx | +0.0099 [−0.0009, 0.0207] | +0.0072 [−0.0018, 0.0152] |
| Δ cx_dao | −0.0166 [−0.0532, 0.0230] | −0.0177 [−0.0426, 0.0079] |
| **D = Δcx − Δcx_dao** (primary) | **+0.0265 [−0.0151, 0.0661]** | +0.0249 [−0.0005, 0.0507] |
| Δraw − Δcx | −0.0194 [−0.0323, −0.0075] | |
| raw − cx, control arm | +0.2774 [0.2228, 0.3311] | |

All anchors: D = +0.0220 [−0.0068, 0.0477]. Group without a donor: D = +0.0187 [−0.0224, 0.0431].

Reading the results:
- Collapsing whitespace lowers UniXcoder's AUC on Big-Vul by about 0.25 (from 0.95 to 0.70), below even TF-IDF (0.73). Most of UniXcoder's apparent skill on Big-Vul comes from whitespace cues.
- The negative donor effect in the raw run is tied to the formatting cue: after collapsing whitespace, Δ becomes +0.010 and its CI just touches 0.
- Flipping donor labels moves Δ in the direction of the label-copy mechanism (positive D), but the CI includes 0. D on Big-Vul (+0.027) is about 3.5 times smaller than on Devign (+0.094).
- Caveat: the flip on Big-Vul changes 492 training labels (in each arm, 212 from negative to positive and 34 from positive to negative). Positives in each arm's training set therefore rise from 775 to 953 (+23%), and the AUC of both cx_dao arms drops. This may make the test less sensitive than on Devign, where the flip keeps the class balance nearly unchanged.
