"""Where does Big-Vul trailing whitespace sit? Exploratory, test anchors only."""
import csv, json, collections
import numpy as np
from sklearn.metrics import roc_auc_score
W = "d:/Code/UET/VulGuardVN/VulGuardVN-v2/outputs/r2_work"
d = json.load(open(f"{W}/bigvul/bv_plan/design.json", encoding="utf-8")); csv.field_size_limit(2**31 - 1)
need = set(d["test"]); rec = {}
with open(f"{W}/bigvul/source/records.csv", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        if r["id"] in need: rec[r["id"]] = (int(r["label"]), r["code"])
tab = collections.Counter(); y = []; ws_only = []; code_tr = []; indent_body = []
for i in d["test"]:
    lab, c = rec[i]
    L = c.split("\n")
    a = sum(1 for l in L if l.strip() == "" and l != "")          # whitespace-only lines
    b = sum(1 for l in L if l.strip() != "" and l != l.rstrip())   # code lines with trailing ws
    tab[(a > 0, b > 0, lab)] += 1
    y.append(lab); ws_only.append(a); code_tr.append(b)
    body = L[1:]
    indent_body.append(np.mean([l[:1] in (" ", "\t") for l in body if l.strip()]) if any(l.strip() for l in body) else 0)
print("(has whitespace-only line, has code line w/ trailing ws, label): n")
for k in sorted(tab): print(k, tab[k])
y = np.array(y)
print("AUC #whitespace-only lines", round(roc_auc_score(y, ws_only), 3))
print("AUC #code lines with trailing ws", round(roc_auc_score(y, code_tr), 3))
print("AUC frac indented non-blank body lines", round(roc_auc_score(y, indent_body), 3))
ib = np.array(indent_body)
for lab in (0, 1):
    v = ib[y == lab]
    print("label", lab, "share with body indentation==0:", round(float(np.mean(v == 0)), 3), "median", round(float(np.median(v)), 3))
