# Decision: Big-Vul R2 GPU run (13 Dec 2026)

> English translation of [`QUYET_DINH_BIGVUL_R2.md`](QUYET_DINH_BIGVUL_R2.md). The original is kept unchanged because
> `bigvul_r2.lock.json` records its SHA-256.

Decided by: the student, with a proposal from Claude. The supervisor had delegated the decision.

## Design

Apply exactly the two Devign R2 interventions to the locked one-donor Big-Vul design (`design.json` SHA `75f49855…`):

| Variant | Input | Training labels | Test labels |
|---|---|---|---|
| `cx` | `" ".join(code.split())` for every training and test function | true | true |
| `cx_dao` | as `cx` | flipped at the 492 substituted positions (246 donors and 246 matched controls) | true |

Each variant has 2 arms (exposed, control), for 4 UniXcoder fits in total, seed 42, with the same `UNIX` configuration and the same pinned pretrained checkpoint as the Devign pilot. Scores for the "raw" arm come from N3: `scores.csv`, SHA `922682ad…`.

## Metrics

- **Primary:** D = [AUC(E,cx) − AUC(C,cx)] − [AUC(E,cx_dao) − AUC(C,cx_dao)], global ROC-AUC on the **donor anchor group** (12,127 functions). Computed with `devign/variants_run.py::auc_contrasts`: one shared cluster draw for all 6 score columns, 1,000 draws, seed 42. This is the same primary metric as Devign R2.
- **Main secondary:** the same D computed on the mean within-commit AUC over commits that still have both labels, weighted as in `evaluate_cohort`.
- **Also reported:** Δ(raw), Δ(cx), Δ(cx_dao), Δ(raw) − Δ(cx) on the all / donor / no-donor groups; for each variant, `evaluate_cohort` (AP, top 5% and top 10%).
- No equivalence margin is set. Results are reported regardless of sign.

## Known at decision time

- N3 (raw): ΔAUC −0.0079 [−0.0128, −0.0033]; within-commit ΔAUC −0.0105 [−0.0198, −0.0028]; absolute AUC about 0.95.
- Big-Vul carries a whitespace cue: a logistic regression on whitespace alone reaches AUC 0.903, far above a length-only model (0.744).
- Big-Vul with TF-IDF: one donor ≈ 0; multiple donors ≈ 0.
- Devign R2 with UniXcoder: D = +0.094 [0.064, 0.122]. With TF-IDF: D = +0.159.

## Rationale

This run mirrors Devign R2. `cx` removes the whitespace cue that UniXcoder uses on Big-Vul; `cx_dao` tests the label-copy mechanism directly. The design was fixed on Devign before any Big-Vul result was seen. The decision to run rests on this reasoning, not on the sign of N3.

## Cost

4 fits on 2 T4s, two in parallel per round, so about 2 hours of wall time (about 4 GPU-hours).
