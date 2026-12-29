"""Same TF-IDF+LR (advisor's cpu_baselines config) on the original v2 split vs the grouped split 1.
Original test is split by whether a same-commit function exists in original train."""
import sys, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
rec = pd.read_parquet(sys.argv[1], columns=["id","code","label","commit_id","orig_split","role","group"])
sc = pd.read_csv(sys.argv[2], dtype=str)  # exported shortcut_original.csv (id, split, commit, y)
rec = rec.merge(sc[["id","split"]].rename(columns={"split":"osplit"}), on="id", how="left", validate="1:1")
def fit_score(tr, te):
    vec = TfidfVectorizer(lowercase=False, token_pattern=r"[A-Za-z_]\w*|\d+|[^\w\s]",
                          ngram_range=(1, 2), sublinear_tf=True, max_features=50000)
    X = vec.fit_transform(tr.code); m = LogisticRegression(solver="liblinear", random_state=42, max_iter=1000)
    m.fit(X, tr.label.astype(int)); return m.predict_proba(vec.transform(te.code))[:, 1]
def topk(y, s, b):
    k = len(y)*b//100; o = np.argsort(-s, kind="stable")[:k]; return int(y[o].sum()), k
def row(name, y, s):
    y = np.asarray(y, int); a5, k5 = topk(y, s, 5); a10, k10 = topk(y, s, 10)
    print(f"{name:34s} n={len(y):5d} pos={y.sum():5d} prev={y.mean():.3f} AUC={roc_auc_score(y,s):.3f} AP={average_precision_score(y,s):.3f} "
          f"top5%={a5}/{k5} (prec {a5/k5:.2f}) top10%={a10}/{k10} (prec {a10/k10:.2f})")
# original split
tr = rec[rec.osplit=="train"]; te = rec[rec.osplit=="test"].copy()
te["s"] = fit_score(tr, te)
train_commits = set(tr.commit_id.dropna()) - {""}
te["covered"] = te.commit_id.isin(train_commits)
row("ORIGINAL split, all test", te.label, te.s.values)
row("ORIGINAL, covered (commit in train)", te[te.covered].label, te[te.covered].s.values)
row("ORIGINAL, uncovered", te[~te.covered].label, te[~te.covered].s.values)
# grouped split 1: train_fit only (as in advisor's baseline), test role
gtr = rec[rec.role=="train_fit"]; gte = rec[rec.role=="test"]
row("GROUPED split 1, test", gte.label, fit_score(gtr, gte))
