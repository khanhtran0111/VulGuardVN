"""Post-hoc checks for the 13 December R2 results. Python >=3.10, NumPy.

Read only csv/json members of the supplied ZIP, never import the training code.
The resampling unit is design.rows[].group, NOT a function or a training seed.
"""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
def sha(data):
    return hashlib.sha256(data).hexdigest()

def check(condition, message):
    if not condition:
        raise ValueError(message)

def member(z, name):
    hits = [n for n in z.namelist() if n == name or n.endswith("/" + name)]
    check(len(hits) == 1, f"Expected exactly one member: {name}")
    return z.read(hits[0])

def read_scores(z, name, digest, ids, fields):
    data = member(z, name)
    check(sha(data) == digest, f"Score hash mismatch: {name}")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    lookup = {r['id']: r for r in rows}
    check(len(rows) == len(lookup) and set(lookup) == set(ids), f"Duplicate/missing ID: {name}")
    scores = np.array([[float(lookup[i][k]) for k in fields] for i in ids])
    check(np.isfinite(scores).all(), "Non-finite score")
    return scores

class Ranking:
    """AUC with half credit for ties, block-wise AP, and floor budgets with locked ID tie-break."""
    def __init__(self, x, y, tie_keys):
        self.order = np.lexsort((tie_keys, -x))
        self.y = y[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(x[self.order])) + 1]

    def metrics(self, weights, full=False):
        w = weights[self.order]
        pos = w * self.y
        p, tot = int(pos.sum()), int(w.sum())
        if p == 0 or p == tot:
            return np.full(6, np.nan) if full else np.nan
        bp = np.add.reduceat(pos, self.starts)
        b = np.add.reduceat(w, self.starts)
        neg = b - bp
        auc = float(bp @ ((tot - p) - neg.cumsum() + 0.5 * neg)) / (p * (tot - p))
        if not full:
            return auc
        cum = b.cumsum()
        ap = float(bp @ np.divide(bp.cumsum(), cum, out=np.zeros(len(b)), where=cum>0)) / p
        values = [auc, ap]
        before = w.cumsum() - w
        for pct in (5, 10):
            k = tot * pct // 100
            found = int(np.minimum(w, np.maximum(0, k - before)) @ self.y)
            values.extend([found, found / p])
        return np.array(values)

def resample(rng, n):
    return np.bincount(rng.integers(n, size=n), minlength=n)

def interval(point, draws):
    x = np.asarray(draws)
    ok = np.isfinite(x)
    return dict(point=float(point), valid_draws=int(ok.sum()),
                ci95=np.quantile(x, [0.025, 0.975]).tolist() if ok.all() else None)

def contrast(y, groups, exposed, ties, scores, draws):
    # Groups are disjoint across the two exposure strata in the R2 designs.
    # Preserve the number of groups per stratum, pair all four columns within a draw.
    check(not (set(groups[exposed]) & set(groups[~exposed])), "Exposure strata share clusters")
    rng = np.random.default_rng(42)
    parts = []
    stats = {}
    for name, mask in (("donor", exposed), ("no_donor", ~exposed)):
        names, index = np.unique(groups[mask], return_inverse=True)
        index = index.reshape(-1)
        rankers = [Ranking(x[mask], y[mask], ties[mask]) for x in scores.T]
        def d(w):
            a, b, c, e = [r.metrics(w[index]) for r in rankers]
            return (a-b)-(c-e)
        val = d(np.ones(len(names), dtype=int))
        check(np.isfinite(val), "D undefined")
        parts.append((len(names), index, rankers, val))
        stats[name] = dict(n=int(mask.sum()), positives=int(y[mask].sum()), groups=len(names))
    values = np.empty((draws, 2))
    for t in range(draws):
        for j, (size, index, rankers, _) in enumerate(parts):
            w = resample(rng, size)[index]
            a, b, c, e = [r.metrics(w) for r in rankers]
            values[t,j] = (a-b)-(c-e)
    for j, name in enumerate(("donor","no_donor")):
        stats[name]["D"] = interval(parts[j][-1], values[:,j])
    stats["D_donor_minus_no_donor"] = interval(parts[0][-1] - parts[1][-1], values[:,0]-values[:,1])
    return stats

def compare(y, groups, ties, scores, draws, treatment):
    # All groups drawn together for the full test-set endpoints.
    rng = np.random.default_rng(42)
    names, index = np.unique(groups, return_inverse=True)
    index = index.reshape(-1)
    rankers = [Ranking(x, y, ties) for x in scores.T]
    raw, alt = [r.metrics(np.ones(len(y), dtype=int), True) for r in rankers]
    diffs = np.empty((draws,len(raw)))
    for t in range(draws):
        w = resample(rng,len(names))[index]
        diffs[t] = rankers[0].metrics(w,True)-rankers[1].metrics(w,True)
    fields = ["roc_auc", "average_precision", "positive_functions_top_5pct", "recall_top_5pct",
              "positive_functions_top_10pct", "recall_top_10pct"]
    return {name:dict(raw=float(raw[c]), **{treatment:float(alt[c])},
                      raw_minus_variant=interval(raw[c]-alt[c],diffs[:,c])) for c,name in enumerate(fields)}

def analyze(z, bv_design, n_d, n_rank):
    big = bv_design is not None
    if big:
        data = Path(bv_design).read_bytes()
        n4 = json.loads(member(z, "N4_bigvul_R2/interaction.json"))
        n3 = json.loads(member(z, "N3_bigvul_unixcoder/report.json"))
        check(sha(data) == n4["design_sha256"] == "75f49855171542dd57aca4bbd340388cf9644a2e25898b924b7b5b7ec30e20b6",
              "Need original, unmodified one-donor Big-Vul design.json")
        rows = json.loads(data)["rows"]
        folder, suffix = "N4_bigvul_R2/", "_scores.csv"
        meta = n4["variants"]
        alt = "cx"
    else:
        data = (BASE/"devign_rows.json").read_bytes()
        rows = json.loads(data)["rows"]
        n2 = json.loads(member(z, "N2_devign_R2/interaction.json"))
        folder, suffix = "N2_devign_R2/", "_unixcoder.csv"
        meta = n2["meta"]
        alt = "lf"
    ids = [str(r["id"]) for r in rows]
    check(len(set(ids)) == len(ids) == (20271 if big else 2732), "Design count or ID mismatch")
    y = np.array([r["label"] for r in rows], dtype=int)
    g = np.array([str(r["group"]) for r in rows])
    exp = np.array([r["exposed"] for r in rows], dtype=bool)
    check(set(y)=={0,1} and (int(y.sum()),int(exp.sum()),len(set(g))) ==
          ((864,12127,330) if big else (1255,1185,1899)), "Unexpected design")
    ties = np.array([sha(f"42/{i}".encode()) for i in ids])
    fields = ["score_exposed", "score_control"]
    def variant(v):
        return read_scores(z, folder+v+suffix, meta[v]["scores_sha256"], ids, fields)
    cx, flip = variant("cx"), variant("cx_dao")
    if big:
        check(n3["scores_sha256"] == n4["raw_scores_sha256"], "Raw archive mismatch")
        raw = read_scores(z,"N3_bigvul_unixcoder/scores.csv",n3["scores_sha256"],ids,fields)
        pair = np.column_stack([raw[:,1],cx[:,1]])
    else:
        n1 = json.loads(member(z, "N1_devign_raw_control/raw_control.evaluation.json"))
        x = read_scores(z,"N1_devign_raw_control/raw_control.csv",n1["scores_sha256"],ids,
                        ["archived_raw","replay_raw","replay_lf","changed_tokens"])
        check(np.array_equal(x[:,0],x[:,1]) and np.all(x[x[:,3]==0,1] == x[x[:,3]==0,2]),
              "Replayed or unchanged logits disagree")
        pair = x[:,1:3]
    results = contrast(y,g,exp,ties,np.column_stack([cx,flip]),n_d)
    for k, label in (("donor","exposed"), ("no_donor","unexposed")):
        ref = n4["cohorts"][label]["global_auc"] if big else n2["cohorts"][label+"_test"]
        expected = ref["metrics"]["interaction_cx_minus_cx_dao"]["point"]
        check(abs(results[k]["D"]["point"]-expected)<1e-9, "D disagrees with the R2 report")
    ranking = compare(y,g,ties,pair,n_rank,alt)
    if big:
        for k,r in ranking.items():
            for variant_name, target in [("raw",n3["cohorts"]), ("cx",n4["per_variant_evaluation"]["cx"])]:
                check(abs(r[variant_name]-target["all"]["metrics"][k]["control"])<1e-9,
                      "Ranking disagrees with the R2 reports")
    report = dict(checked_data_sha256=sha(data),n=len(y), positives=int(y.sum()), groups=len(set(g)),
                  posthoc_D=results, control_arm_all=ranking)
    if not big:
        projects = np.array([r["project"] for r in rows])
        report["posthoc_by_project"] = {}
        for name in sorted(set(projects.tolist())):
            m = projects == name
            report["posthoc_by_project"][name] = contrast(
                y[m], g[m], exp[m], ties[m], np.column_stack([cx[m],flip[m]]), n_d)
        top = np.lexsort((ties, -pair[:,0]))[:len(y)*5//100]
        report["original_top5_unchanged_token_count"] = int((x[top,3]==0).sum())
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("zip", type=Path)
    p.add_argument("--bigvul-design",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--draws",type=int,default=10000)
    p.add_argument("--rank-draws",type=int,default=2000)
    a=p.parse_args()
    check(a.draws>=100 and a.rank_draws>=100, "At least 100 draws for smoke testing")
    check(not a.out.exists(), "Output already exists, choose a new --out")
    result=dict(scope="Post hoc; conditional on split, donor assignment and fitted seed 42. No GPU.",
                seed_bootstrap=42, draws_D=a.draws, draws_ranking=a.rank_draws,
                numpy=np.__version__, zip_sha256=sha(a.zip.read_bytes()))
    with zipfile.ZipFile(a.zip) as z:
        result["devign"] = analyze(z,None,a.draws,a.rank_draws)
        if a.bigvul_design:
            result["bigvul"] = analyze(z,a.bigvul_design,a.draws,a.rank_draws)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    for name in ("devign","bigvul"):
        if name in result:
            print(name,"D(donor) - D(no donor)",result[name]["posthoc_D"]["D_donor_minus_no_donor"])
    print("Output:",a.out)

if __name__=="__main__":
    main()
