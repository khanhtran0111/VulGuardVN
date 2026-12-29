"""What do Big-Vul whitespace cues look like? Test anchors only, exploratory."""
import csv, json, collections, re
import numpy as np
from sklearn.metrics import roc_auc_score
W = "d:/Code/UET/VulGuardVN/VulGuardVN-v2/outputs/r2_work"
d = json.load(open(f"{W}/bigvul/bv_plan/design.json", encoding="utf-8")); csv.field_size_limit(2**31 - 1)
need = set(d["test"]); rec = {}
with open(f"{W}/bigvul/source/records.csv", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        if r["id"] in need: rec[r["id"]] = (int(r["label"]), r["code"])
ws_kinds = {0: collections.Counter(), 1: collections.Counter()}
lastline = {0: collections.Counter(), 1: collections.Counter()}
col0 = {0: [], 1: []}; minind = {0: collections.Counter(), 1: collections.Counter()}
feat_min = []; ys = []
for i in d["test"]:
    y, c = rec[i]
    L = c.split("\n")
    for l in L:
        if l and not l.strip():
            ws_kinds[y][repr(l[:6]) + ("..." if len(l) > 6 else "")] += 1
    nonblank = [l for l in L if l.strip()]
    last = nonblank[-1] if nonblank else ""
    lastline[y]["last_line_starts_ws" if last[:1] in " \t" else "last_line_col0"] += 1
    body = nonblank[1:]
    col0[y].append(np.mean([l[:1] not in " \t" for l in body]) if body else 0)
    m = min((len(l) - len(l.lstrip(" \t")) for l in body), default=0)
    minind[y][min(m, 4)] += 1
    feat_min.append(m); ys.append(y)
for y in (0, 1):
    n = sum(lastline[y].values())
    print(f"label {y}: n={n}")
    print("  last non-blank line:", dict(lastline[y]))
    print("  min indentation of body lines (capped 4):", dict(sorted(minind[y].items())))
    print("  mean share of body lines at column 0:", round(float(np.mean(col0[y])), 3))
    print("  top whitespace-only line contents:", ws_kinds[y].most_common(5))
print("AUC min body indentation:", round(roc_auc_score(ys, feat_min), 3))
