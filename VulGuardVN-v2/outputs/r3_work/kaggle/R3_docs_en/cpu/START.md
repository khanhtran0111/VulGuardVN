# Supplementary check of R2 (13 Dec 2026)

This is a **post hoc analysis** that reuses existing scores. The N1–N4 reports, locks and primary results stay unchanged. No model is re-run. The code only reads the CSV and JSON files in the result archive and needs Python 3.10 or later and NumPy. No model, C/C++ source file or checkpoint is needed.

## Running on CPU

These are the instructions for the optional `cpu_r2` phase. In the R3 notebook, just select that phase. From the command line, open a terminal in `R3/cpu`. The commands below use the bundled score archive `../frozen/seed42.r2`; a path to the student's original result ZIP also works.

**Devign already has a result** in `devign_da_kiem.json`. To re-run it:

```bash
python kiem_chung.py "../frozen/seed42.r2" --out "devign_lap_lai.json"
```

**To include Big-Vul**, also provide the original `bigvul/bv_plan/design.json` of the one-donor design, SHA-256 starting with `75f49855`. Use the locked copy; do not re-save it in an editor. One command covers both datasets.

```bash
python kiem_chung.py "../frozen/seed42.r2" --bigvul-design "bigvul/bv_plan/design.json" --out "kiem_tra_hai_bo.json"
```

In a notebook, prefix the Python command with `!`. Choose a new output name each time to avoid overwriting. Use the default parameters when reporting numbers. Send back the JSON, the code version and the design hash. If an independent Big-Vul recomputation is needed, send the locked design file to the co-author as well.

## Reading the results

1. `posthoc_D.D_donor_minus_no_donor` compares the effect directly between the two test groups. Within each group, Δ is the AUC of the exposed arm minus the AUC of the control arm, and D = Δ(cx) − Δ(cx_dao). The new quantity is D in the donor group minus D in the no-donor group. Estimates are per function. Bootstrap with 10,000 draws, sampling seed 42, resampling `group` clusters with replacement within each group, with the same weights for all 4 score columns. The code stops if the two groups share a cluster. The 95% interval is the 2.5% and 97.5% percentiles. The donor and no-donor groups may differ in composition. This is a test of whether the effect is concentrated.
2. `control_arm_all` uses the full test set of the control arm. **The sign is raw minus variant.** On Devign it compares raw with LF added, with the same N1 weights. On Big-Vul it compares raw N3 with the retrained cx N4, so the whole difference cannot be attributed to a single character. Metrics: ROC-AUC, average precision (AP), number of positively labelled functions and recall at 5% and 10%. 2,000 shared cluster draws for the two columns on the full test set. Each draw takes the integer part of the fraction times the resampled number of functions. Top-k ties are ordered by the SHA-256 of `42/{id}`; AUC counts ties as half; AP groups by score level. Do not infer a number of distinct vulnerabilities from the number of positive functions.
3. The intervals describe only the uncertainty from sampling the test set, given the existing split, matched pairs and models. They do not measure training variation. Keep the official 1,000-draw CIs of N1–N4 in the original tables. Report the new contrasts in a supplement, including unclear results. Do not treat many draws as many seeds. If any draw lacks a class, the corresponding CI is left empty.
4. On Devign, `posthoc_by_project` recomputes D and the difference in D separately for QEMU and FFmpeg in the same way. Per-project results are only a supplementary check on the same split, not two independent training runs. `original_top5_unchanged_token_count` counts the functions in the original top 5% whose input tokens are identical after adding the LF.

## Sources and limits

- `devign_rows.json` contains only the test IDs, labels, cluster IDs, project names and donor flags, extracted from the Devign pilot's `base/design.json`, SHA-256 `25d1aaf55fc9d99fade4e714e312e5a4c4c741b19da2f6b38d1017cb983742ec`. No function code is included. The R3 score extract and the original R2 ZIP differ in container hash, while the content of each score table is unchanged.
- Run on real Devign scores. The `R2_GPU.zip` received had Big-Vul scores but not the design with labels and groups. The ID order and SHA-256 of these three score files were checked, and the computations were tested on simulated data. No independent Big-Vul result is computed here. When run with the original design file, the program checks the score measurements against N3 and N4 before writing results.
- The code is only for the R2 seed 42 results in the ZIP of 13 Dec. It does not modify the locks and is not used to train new seeds.
