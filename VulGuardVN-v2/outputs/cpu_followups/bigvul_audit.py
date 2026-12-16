"""Big-Vul as a second dataset for the same-commit pilot: commit structure, label mixing, exposure under a
function-level random split, copy-label shortcut, duplicates, formatting cues and dates. Metadata and code only;
no model is trained. Usage: python bigvul_audit.py MSR_data_cleaned.csv OUT_DIR
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cols = ["commit_id", "project", "vul", "func_before", "CVE ID", "Publish Date", "file_name"]
d = pd.read_csv(src, usecols=cols, dtype={"commit_id": str, "project": str, "CVE ID": str, "file_name": str})
d = d.rename(columns={"CVE ID": "cve", "Publish Date": "published"})
d["func_before"] = d.func_before.fillna("")
d["key"] = d.project.fillna("") + ":" + d.commit_id.fillna("")
res = {"rows": int(len(d)), "positives": int(d.vul.sum()), "projects": int(d.project.nunique()),
       "commits": int(d.key.nunique()), "cves": int(d.cve.nunique())}

g = d.groupby("key").vul.agg(["size", "sum"])
res["functions_per_commit"] = {"median": float(g["size"].median()), "mean": round(float(g["size"].mean()), 2),
                               "p90": float(g["size"].quantile(0.9)), "max": int(g["size"].max())}
res["commit_label_mix"] = {"all_negative": int((g["sum"] == 0).sum()), "all_positive": int((g["sum"] == g["size"]).sum()),
                           "mixed": int(((g["sum"] > 0) & (g["sum"] < g["size"])).sum())}
pos_in_mixed = d[d.key.isin(g[(g["sum"] > 0) & (g["sum"] < g["size"])].index)].vul.sum()
res["share_of_positives_in_mixed_commits"] = round(float(pos_in_mixed / d.vul.sum()), 4)
res["positive_rate_within_commits_with_a_positive"] = round(float(d[d.key.isin(g[g["sum"] > 0].index)].vul.mean()), 4)

# Exact duplicates after removing all whitespace, and label conflicts among them.
norm = d.func_before.str.replace(r"\s+", "", regex=True)
dup = norm.map(norm.value_counts())
lab = d.groupby(norm).vul.agg(["min", "max"])
res["exact_duplicates"] = {"rows_with_a_duplicate": int((dup > 1).sum()), "distinct_codes_with_conflicting_labels":
                           int((lab["min"] != lab["max"]).sum())}

# Formatting cues that might leak the label (the Devign lesson).
cues = {"no_trailing_newline": ~d.func_before.str.endswith("\n"), "no_blank_line": ~d.func_before.str.contains("\n\n", regex=False),
        "has_tab": d.func_before.str.contains("\t", regex=False), "has_cr": d.func_before.str.contains("\r", regex=False)}
res["formatting_cues"] = {k: {"rows": int(m.sum()), "positive_rate": round(float(d[m].vul.mean()), 4) if m.any() else None}
                          for k, m in cues.items()}
res["base_positive_rate"] = round(float(d.vul.mean()), 4)

# Function-level random 80/10/10 split (as in common Big-Vul practice), several seeds.
def split_stats(seed):
    rng = np.random.default_rng(seed)
    u = rng.random(len(d))
    role = np.where(u < 0.8, "train", np.where(u < 0.9, "valid", "test"))
    tr, te = d[role == "train"], d[role == "test"]
    tr_keys = tr.groupby("key").vul.agg(["size", "max", "mean"])
    has = te.key.isin(tr_keys.index)
    pred_max = te.key.map(tr_keys["max"]).fillna(0).astype(int)
    pred_major = (te.key.map(tr_keys["mean"]).fillna(0) > 0.5).astype(int)
    def prf(pred):
        tp = int(((pred == 1) & (te.vul == 1)).sum()); fp = int(((pred == 1) & (te.vul == 0)).sum())
        fn = int(((pred == 0) & (te.vul == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}
    sib_pos = te.key.map(tr[tr.vul == 1].groupby("key").size()).fillna(0)
    return {"seed": seed, "test_rows": int(len(te)), "test_positives": int(te.vul.sum()),
            "test_with_same_commit_in_train": round(float(has.mean()), 4),
            "test_positives_with_same_commit_in_train": round(float(has[te.vul == 1].mean()), 4),
            "test_positives_with_positive_sibling_in_train": round(float((sib_pos[te.vul == 1] > 0).mean()), 4),
            "test_negatives_with_positive_sibling_in_train": round(float((sib_pos[te.vul == 0] > 0).mean()), 4),
            "copy_max_label_rule": prf(pred_max), "copy_majority_label_rule": prf(pred_major)}
res["random_function_split_80_10_10"] = [split_stats(s) for s in (1, 7, 21, 42, 100)]

# Commit-grouped split: how many test commits could receive a donor if one sibling were moved to train.
keys = g.index.to_numpy()
rng = np.random.default_rng(42)
test_keys = set(rng.choice(keys, size=len(keys) // 10, replace=False))
te = d[d.key.isin(test_keys)]
tk = te.groupby("key").vul.agg(["size", "sum"])
res["commit_grouped_split_example"] = {
    "test_commits": int(len(tk)), "test_rows": int(len(te)), "test_positives": int(te.vul.sum()),
    "test_commits_with_2plus_functions": int((tk["size"] >= 2).sum()),
    "test_commits_with_a_positive_and_a_negative": int(((tk["sum"] > 0) & (tk["sum"] < tk["size"])).sum()),
    "note": "Eligible donor commits need at least two functions so one can move to train while the rest stay in test."}

dates = pd.to_datetime(d.published, errors="coerce")
res["publish_date"] = {"min": str(dates.min().date()) if dates.notna().any() else None,
                       "max": str(dates.max().date()) if dates.notna().any() else None,
                       "missing": int(dates.isna().sum())}
(out / "bigvul_audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))
