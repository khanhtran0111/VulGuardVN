"""Pilot exposure effect with and without the odd-format test functions. Exploratory; same cluster bootstrap unit as the pilot."""
import sys, json, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
functions, design, work = sys.argv[1:4]
data = json.load(open(functions, encoding="utf-8"))
rows = pd.DataFrame(json.load(open(design, encoding="utf-8"))["rows"])
sc = pd.read_csv(f"{work}/unixcoder.csv").merge(pd.read_csv(f"{work}/tfidf.csv"), on="id", suffixes=("_u", "_t"))
d = rows.merge(sc, on="id")
d["odd"] = [(not data[i]["func"].endswith("\n")) or ("\n\n" not in data[i]["func"]) for i in d.id]
def auc(y, s):
    r = pd.Series(s).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rng = np.random.default_rng(42)
def effect(sub, a, b, draws=1000):
    y = sub.label.to_numpy(); point = auc(y, sub[a].to_numpy()) - auc(y, sub[b].to_numpy())
    groups = sub.group.unique(); idx = {g: np.where(sub.group.to_numpy() == g)[0] for g in groups}; vals = []
    for _ in range(draws):
        ii = np.concatenate([idx[g] for g in rng.choice(groups, len(groups))]); yy = y[ii]
        if 0 < yy.sum() < len(yy): vals.append(auc(yy, sub[a].to_numpy()[ii]) - auc(yy, sub[b].to_numpy()[ii]))
    return round(point, 4), [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]
out = {}
for model, a, b in (("unixcoder", "score_exposed_u", "score_control_u"), ("tfidf", "score_exposed_t", "score_control_t")):
    for name, mask in (("all test", d.label >= 0), ("all test, odd-format removed", ~d.odd),
                       ("exposed subgroup", d.exposed), ("exposed subgroup, odd-format removed", d.exposed & ~d.odd)):
        sub = d[mask].reset_index(drop=True)
        out[f"{model} | {name}"] = dict(n=len(sub), odd=int(sub.odd.sum()), delta_auc=effect(sub, a, b),
                                         auc_exposed=round(auc(sub.label.to_numpy(), sub[a].to_numpy()), 4),
                                         auc_control=round(auc(sub.label.to_numpy(), sub[b].to_numpy()), 4))
json.dump(out, open("pilot_artifact_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in out.items(): print(k, v)
