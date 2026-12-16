"""Does whitespace layout predict labels beyond function length? Length-only vs whitespace+length LR, all four datasets."""
import csv, json, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
DATA, W, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
def ws(c):
    L = c.split("\n")
    return [sum(1 for l in L if l != l.rstrip()), float(np.mean([l[:1] in (" ", "\t") for l in L])), float(c[:1].isspace()),
            float("\t" in c), float("\n\n" in c), float(c.endswith("\n"))]
def ln(c): return [np.log1p(len(c)), np.log1p(c.count("\n")), np.log1p(len(c.split()))]
def run(name, trc, try_, tec, tey):
    res = {"dataset": name, "test": len(tey), "pos": int(np.sum(tey))}
    for tag, f in (("length_only", ln), ("whitespace_only", ws), ("whitespace_plus_length", lambda c: ws(c) + ln(c))):
        Xtr = np.array([f(c) for c in trc]); Xte = np.array([f(c) for c in tec])
        m = LogisticRegression(max_iter=3000).fit((Xtr - Xtr.mean(0)) / (Xtr.std(0) + 1e-9), try_)
        res[tag] = round(roc_auc_score(tey, m.decision_function((Xte - Xtr.mean(0)) / (Xtr.std(0) + 1e-9))), 4)
    print(json.dumps(res)); return res
out = []
# Devign: official CodeXGLUE split, raw function.json
fj = json.load(open(f"{W}/../vgp/data/devign/function.json", encoding="utf-8"))
idx = {s: [int(x) for x in open(f"{W}/../advisor_kits/VulGuardVN_Q1_CommitPilot/audit/indices/{s}.txt").read().split()] for s in ("train", "test")}
out.append(run("Devign (official split, raw)", [fj[i]["func"] for i in idx["train"]], [fj[i]["target"] for i in idx["train"]],
               [fj[i]["func"] for i in idx["test"]], [fj[i]["target"] for i in idx["test"]]))
# Big-Vul: locked one-donor design (control train, fixed anchors)
d = json.load(open(f"{W}/bigvul/bv_plan/design.json", encoding="utf-8")); csv.field_size_limit(2**31 - 1)
need = set(d["test"]) | set(d["train_control"]); rec = {}
with open(f"{W}/bigvul/source/records.csv", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        if r["id"] in need: rec[r["id"]] = (int(r["label"]), r["code"])
out.append(run("Big-Vul (locked design)", [rec[i][1] for i in d["train_control"]], [rec[i][0] for i in d["train_control"]],
               [rec[i][1] for i in d["test"]], [rec[i][0] for i in d["test"]]))
tr = pd.read_parquet(f"{DATA}/reveal/train-00000-of-00001.parquet"); te = pd.read_parquet(f"{DATA}/reveal/test-00000-of-00001.parquet")
out.append(run("ReVeal (HF split)", list(tr.functionSource), list(tr.label), list(te.functionSource), list(te.label)))
def jl(p):
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return [r["func"] for r in rows], [int(r["target"]) for r in rows]
a, b = jl(f"{DATA}/primevul/primevul_train.jsonl"); c, e = jl(f"{DATA}/primevul/primevul_test.jsonl")
out.append(run("PrimeVul v0.1 (official split)", a, b, c, e))
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
