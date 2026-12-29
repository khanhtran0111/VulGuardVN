"""Whitespace-only label probe on ReVeal (HF split) and PrimeVul v0.1 (official split). Exploratory, CPU.
A logistic regression sees only layout counts (no code tokens): fit on train, ROC-AUC on test."""
import json, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
DATA = sys.argv[1]
def feats(c):
    lines = c.split("\n")
    return [sum(1 for l in lines if l != l.rstrip()), float(np.mean([l[:1] in (" ", "\t") for l in lines])),
            float(c[:1].isspace()), float("\t" in c), float("\n\n" in c), float(c.endswith("\n")), float("\r" in c)]
NAMES = ["trailing_space_lines", "frac_indented", "starts_whitespace", "has_tab", "has_blank_line", "ends_newline", "has_cr"]
def probe(name, tr_code, tr_y, te_code, te_y):
    Xtr = np.array([feats(c) for c in tr_code]); Xte = np.array([feats(c) for c in te_code])
    lr = LogisticRegression(max_iter=3000).fit(Xtr, tr_y)
    single = {}
    for j, n in enumerate(NAMES):
        try: a = roc_auc_score(te_y, Xte[:, j]); single[n] = round(max(a, 1 - a), 3)
        except ValueError: single[n] = None
    res = {"dataset": name, "train": int(len(tr_y)), "test": int(len(te_y)), "test_positives": int(np.sum(te_y)),
           "whitespace_only_lr_auc": round(roc_auc_score(te_y, lr.decision_function(Xte)), 4), "single_feature_auc": single}
    print(json.dumps(res, ensure_ascii=False)); return res
out = []
tr = pd.read_parquet(f"{DATA}/reveal/train-00000-of-00001.parquet"); te = pd.read_parquet(f"{DATA}/reveal/test-00000-of-00001.parquet")
out.append(probe("ReVeal (HF split)", tr.functionSource, tr.label, te.functionSource, te.label))
def jl(p):
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return pd.DataFrame({"func": [r["func"] for r in rows], "target": [int(r["target"]) for r in rows]})
ptr = jl(f"{DATA}/primevul/primevul_train.jsonl"); pte = jl(f"{DATA}/primevul/primevul_test.jsonl")
out.append(probe("PrimeVul v0.1 (official split)", ptr.func, ptr.target, pte.func, pte.target))
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
