"""Exact definition and confusion counts of the Big-Vul copy-label rule reported as F1 ~0.09 (cpu_followups/bigvul_audit.py).
Split: function-level i.i.d. 80/10/10 via numpy default_rng(seed).random(n) over rows in source order (<0.8 train, <0.9 valid, else test).
Rule A (copy max label): for a test function, if >=1 TRAIN function shares its (project, commit), predict the maximum
training label among them (1 if any same-commit training function is vulnerable); otherwise predict 0. Validation unused.
Rule B (copy majority): predict 1 if the mean training label among same-commit training functions is > 0.5; else 0."""
import json, sys
import numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1], usecols=["id", "project", "commit", "label"], dtype={"id": str, "project": str, "commit": str})
d["key"] = d.project + ":" + d.commit
out = []
for seed in (1, 7, 21, 42, 100):
    u = np.random.default_rng(seed).random(len(d))
    tr, te = d[u < 0.8], d[u >= 0.9]
    stats = tr.groupby("key").label.agg(["max", "mean"])
    covered = te.key.isin(stats.index)
    res = {"seed": seed, "train_rows": int(len(tr)), "test_rows": int(len(te)), "test_positives": int(te.label.sum()),
           "covered_test_rows": int(covered.sum()), "coverage": round(float(covered.mean()), 4)}
    for name, pred in (("copy_max_label", te.key.map(stats["max"]).fillna(0).astype(int)),
                       ("copy_majority_label", (te.key.map(stats["mean"]).fillna(0) > 0.5).astype(int))):
        y = te.label.to_numpy(); p = pred.to_numpy()
        tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn)
        res[name] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 4), "recall": round(rec, 4),
                     "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}
    out.append(res)
json.dump({"definition": __doc__, "records_sha256_note": "records.csv from bigvul/prepare_source.py", "splits": out},
          open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for r in out: print(r["seed"], r["test_rows"], r["coverage"], r["copy_max_label"], r["copy_majority_label"])
