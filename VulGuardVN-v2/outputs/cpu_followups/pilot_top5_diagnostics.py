"""Why are the pilot UniXcoder top-5% test functions all positive in both arms?

Exploratory, post hoc diagnostics on the opened pilot test. Uses saved scores only.
Usage: python pilot_top5_diagnostics.py FUNCTION_JSON DESIGN_JSON PILOT_WORK_DIR OUT_DIR
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

functions_path, design_path, work, out = map(Path, sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
data = json.loads(functions_path.read_text(encoding="utf-8"))
design = json.loads(design_path.read_text(encoding="utf-8"))
test = design["test"]
core = sorted(set(design["train_exposed"]) & set(design["train_control"]))
assert len(core) == design["counts"]["core_rows"]

# Same lexer as pilot/design.py: comments dropped, strings/idents/numbers/punctuation as tokens.
LEXER = re.compile(r'''(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)|"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|[A-Za-z_]\w*|[0-9]+(?:\.\w+)?|[^\s]''')
NAME = re.compile(r"([A-Za-z_]\w*)\s*\(")


def tokens(code):
    return [m[0] for m in LEXER.finditer(code) if m.lastgroup != "comment"]


def func_name(code):
    head = code.split("{", 1)[0]
    names = NAME.findall(head)
    return names[-1] if names else None


ids = list(test) + core
tok = {i: tokens(data[i]["func"]) for i in ids}
vocab, rows, cols = {}, [], []
for r, i in enumerate(ids):
    t = tok[i]
    sh = {tuple(t[j:j + 5]) for j in range(max(1, len(t) - 4))}
    for s in sh:
        rows.append(r)
        cols.append(vocab.setdefault(s, len(vocab)))
M = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(ids), len(vocab)))
size = np.asarray(M.sum(1)).ravel()
T, C = M[: len(test)], M[len(test):].T.tocsc()
core_label = np.array([data[i]["target"] for i in core])
best_j, best_lab = np.zeros(len(test)), np.zeros(len(test), dtype=int)
for a in range(0, len(test), 256):
    inter = (T[a:a + 256] @ C).toarray()
    union = size[a:min(a + 256, len(test)), None] + size[None, len(test):] - inter
    jac = inter / np.maximum(union, 1)
    k = jac.argmax(1)
    best_j[a:a + 256] = jac[np.arange(len(k)), k]
    best_lab[a:a + 256] = core_label[k]

name_core = {}
for i in core:
    n = func_name(data[i]["func"])
    if n:
        name_core.setdefault((data[i]["project"], n), []).append(data[i]["target"])

scores = pd.read_csv(work / "unixcoder.csv")
tfidf = pd.read_csv(work / "tfidf.csv").rename(columns={"score_exposed": "tfidf_exposed", "score_control": "tfidf_control"})
df = pd.DataFrame({"id": test, "y": [data[i]["target"] for i in test], "project": [data[i]["project"] for i in test],
                   "n_tokens": [len(tok[i]) for i in test], "nn_jaccard_core": best_j, "nn_label_core": best_lab})
df["name"] = [func_name(data[i]["func"]) for i in test]
labs = [name_core.get((p, n), []) for p, n in zip(df.project, df.name)]
df["same_name_in_core"] = [len(v) > 0 for v in labs]
df["same_name_core_any_pos"] = [any(v) for v in labs]
df["same_name_core_all_pos"] = [len(v) > 0 and all(v) for v in labs]
df = df.merge(scores, on="id").merge(tfidf, on="id")
k = len(df) * 5 // 100
top = {arm: set(df.nlargest(k, f"score_{arm}").id) for arm in ("exposed", "control")}
df["top5_exposed"] = df.id.isin(top["exposed"])
df["top5_control"] = df.id.isin(top["control"])
df.to_csv(out / "pilot_test_diagnostics.csv", index=False)


def describe(mask, label):
    s = df[mask]
    return {
        "group": label, "n": int(len(s)), "positives": int(s.y.sum()), "precision": round(float(s.y.mean()), 4),
        "median_tokens": float(s.n_tokens.median()), "qemu_share": round(float((s.project == "qemu").mean()), 4),
        "median_nn_jaccard": round(float(s.nn_jaccard_core.median()), 4),
        "share_nn_jaccard_ge_0.5": round(float((s.nn_jaccard_core >= 0.5).mean()), 4),
        "share_nn_jaccard_ge_0.7": round(float((s.nn_jaccard_core >= 0.7).mean()), 4),
        "nn_label_positive_share": round(float(s.nn_label_core.mean()), 4),
        "same_name_in_core_share": round(float(s.same_name_in_core.mean()), 4),
        "same_name_core_all_positive_share": round(float(s.same_name_core_all_pos.mean()), 4),
    }


summary = [describe(df.top5_exposed, "top 5% UniXcoder (exposed arm)"),
           describe(df.top5_control, "top 5% UniXcoder (control arm)"),
           describe(df.id.isin(set(df.nlargest(k, "tfidf_exposed").id)), "top 5% TF-IDF (exposed arm)"),
           describe(df.y == 1, "all test positives"), describe(df.y == 0, "all test negatives"),
           describe(df.y >= 0, "all test")]

# Shortcut rules that use only training labels (no model): how precise are they?
rules = {}
for name, mask in {"nn_jaccard>=0.7 and nn_label=1": (df.nn_jaccard_core >= 0.7) & (df.nn_label_core == 1),
                   "nn_jaccard>=0.5 and nn_label=1": (df.nn_jaccard_core >= 0.5) & (df.nn_label_core == 1),
                   "same name in core, all those labels positive": df.same_name_core_all_pos,
                   "same name in core, any label positive": df.same_name_core_any_pos}.items():
    s = df[mask]
    rules[name] = {"flagged": int(len(s)), "positives": int(s.y.sum()),
                   "precision": round(float(s.y.mean()), 4) if len(s) else None,
                   "overlap_with_top5_exposed": int((mask & df.top5_exposed).sum())}

# How does UniXcoder precision vary along the score ranking, and where does the 100% run end?
order = df.sort_values("score_exposed", ascending=False).y.to_numpy()
first_negative_rank = int(np.argmax(order == 0)) + 1
result = {"k_top5": k, "top5_same_set_both_arms": len(top["exposed"] & top["control"]),
          "first_negative_rank_exposed_arm": first_negative_rank,
          "precision_at": {str(r): round(float(order[:r].mean()), 4) for r in (50, 100, 136, 200, 273, 500)},
          "groups": summary, "shortcut_rules": rules,
          "note": "Exploratory post hoc diagnostics on the opened pilot test. Nearest neighbour computed against the 10,385 training rows shared by both arms, Jaccard on 5-token shingles with the pilot lexer."}
(out / "pilot_top5_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
