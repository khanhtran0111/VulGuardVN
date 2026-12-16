"""Single layout-feature ROC-AUC on the locked Big-Vul anchors (exploratory)."""
import csv, json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
W = "d:/Code/UET/VulGuardVN/VulGuardVN-v2/outputs/r2_work"
d = json.load(open(f"{W}/bigvul/bv_plan/design.json", encoding="utf-8")); csv.field_size_limit(2**31 - 1)
rec = {}
with open(f"{W}/bigvul/source/records.csv", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        rec[r["id"]] = (int(r["label"]), r["code"])
test = d["test"]
y = np.array([rec[i][0] for i in test]); C = [rec[i][1] for i in test]
def f_all(c):
    L = c.split("\n")
    first = L[0]
    return dict(trailing_space_lines=sum(1 for l in L if l != l.rstrip()),
                any_trailing=float(any(l != l.rstrip() for l in L)),
                first_line_indented=float(first[:1] in (" ", "\t")),
                frac_indented=float(np.mean([l[:1] in (" ", "\t") for l in L])),
                body_indented_lines=float(np.mean([l[:1] in (" ", "\t") for l in L[1:]])) if len(L) > 1 else 0.0,
                has_tab=float("\t" in c), has_blank=float("\n\n" in c), ends_newline=float(c.endswith("\n")),
                has_cr=float("\r" in c), n_lines=len(L))
X = [f_all(c) for c in C]
print("test n", len(y), "pos", int(y.sum()))
for k in X[0]:
    v = np.array([x[k] for x in X])
    a = roc_auc_score(y, v)
    pos_rate = None
    if set(np.unique(v)) <= {0.0, 1.0}:
        pos_rate = (int(v.sum()), int(v[y == 1].sum()))
    print(f"{k:24s} auc={a:.3f}  binary(n_flag,pos_flag)={pos_rate}")
