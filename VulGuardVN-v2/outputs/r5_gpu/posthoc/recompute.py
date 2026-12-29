"""Recompute the CodeBERT exposure results from per-function scores (NumPy only, no training).

Inputs, all inside this repository:
  r4_gpu/results/scores/codebert_{clean,matched}_{seed}/test.csv      p_best, p_last
  r5_gpu/results/scores/codebert_six_orig_{seed}/test.csv             p_best, p_last
  r5_gpu/code/paired/membership.csv                                   label, cluster, overlap, cue flags
  r5_gpu/lock/test_groups.csv                                         overlap with six_orig
  r4_gpu/lock/plan/matched.txt, r5_gpu/lock/six_orig_train.txt        training IDs

Outputs:
  accuracy_contrasts.csv   paired accuracy differences in percentage points
  auc_contrasts.csv        paired ROC-AUC differences (post hoc)
  operating_points.csv     accuracy, ROC-AUC, TPR, FPR and flag rate at p > 0.5 (post hoc)
  overlap_changes.csv      exposure status of each test function under both subsets

Intervals are 95% percentile intervals from 2,000 paired cluster-bootstrap draws (seed 42).
Accuracy within a subset resamples the clusters of that subset. Differences between strata and all
ROC-AUC contrasts resample the clusters of the full test set jointly.

Usage:
  python r5_gpu/posthoc/recompute.py [--out r5_gpu/posthoc]
"""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1]
SEEDS = (123456, 43, 44)
ARMS = ("clean", "matched", "six_orig")
PAIRS = (("matched", "clean"), ("six_orig", "clean"), ("six_orig", "matched"))
RULES = {"validation": "p_best", "epoch5": "p_last"}
DRAWS = 2000


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, records):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def load():
    test = sorted((r for r in rows(OUTPUTS / "r5_gpu/code/paired/membership.csv") if r["role"] == "test"),
                  key=lambda r: int(r["idx"]))
    ids = [r["idx"] for r in test]
    six = {r["idx"]: r["shared_six"] == "1" for r in rows(OUTPUTS / "r5_gpu/lock/test_groups.csv")}
    data = {
        "ids": ids,
        "label": np.array([int(r["label"]) for r in test]),
        "cluster": np.unique([r["group"] for r in test], return_inverse=True)[1],
        "full": np.array([r["full"] == "1" for r in test]),
        "matched": np.array([r["matched"] == "1" for r in test]),
        "six_orig": np.array([six[i] for i in ids]),
        "cue": np.array([r["cue"] != "0" for r in test]),
    }
    scores = {}
    for arm in ARMS:
        root = OUTPUTS / ("r5_gpu" if arm == "six_orig" else "r4_gpu") / "results/scores"
        for seed in SEEDS:
            table = {r["idx"]: r for r in rows(root / f"codebert_{arm}_{seed}" / "test.csv")}
            if set(table) != set(ids):
                raise ValueError(f"Test IDs differ for {arm}, seed {seed}")
            for rule, column in RULES.items():
                scores[rule, arm, seed] = np.array([float(table[i][column]) for i in ids])
    return data, scores


def interval(draws):
    return np.quantile(draws, [0.025, 0.975])


def accuracy_draws(diff, cluster, strata):
    """Bootstrap mean paired differences; returns one array of draws per stratum."""
    used, index = np.unique(cluster, return_inverse=True)
    picks = np.random.default_rng(42).integers(len(used), size=(DRAWS, len(used)))
    out = []
    for mask in strata:
        size = np.bincount(index[mask], minlength=len(used))[picks].sum(axis=1)
        total = np.bincount(index[mask], weights=diff[mask], minlength=len(used))[picks].sum(axis=1)
        out.append(100 * total / size)
    return out


def weighted_auc(label, score, weights):
    """ROC-AUC with half credit for ties, for each row of integer weights."""
    order = np.argsort(score, kind="stable")
    y, s, w = label[order], score[order], weights[:, order].astype(np.int64)
    first = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    pos = np.add.reduceat(w * y, first, axis=1)
    neg = np.add.reduceat(w * (1 - y), first, axis=1)
    wins = (pos * (np.cumsum(neg, axis=1) - neg / 2)).sum(axis=1)
    return wins / (pos.sum(axis=1) * neg.sum(axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    data, scores = load()
    label, cluster, shared = data["label"], data["cluster"], data["full"]
    everyone = np.ones(len(label), bool)
    subsets = {"all": everyone, "shared": shared, "unshared": ~shared, "neither_cue": ~data["cue"]}
    correct = {key: ((value > 0.5) == (label == 1)).astype(int) for key, value in scores.items()}

    accuracy = []
    for rule in RULES:
        for name in ("all", "shared", "unshared", "shared_minus_unshared", "neither_cue"):
            for left, right in PAIRS:
                per_seed = [correct[rule, left, s] - correct[rule, right, s] for s in SEEDS]
                diff = np.mean(per_seed, axis=0)
                if name == "shared_minus_unshared":
                    a, b = accuracy_draws(diff, cluster, (shared, ~shared))
                    draws, n = a - b, len(label)
                    seeds = [100 * (d[shared].mean() - d[~shared].mean()) for d in per_seed]
                else:
                    mask = subsets[name]
                    draws, = accuracy_draws(diff[mask], cluster[mask], (np.ones(mask.sum(), bool),))
                    seeds, n = [100 * d[mask].mean() for d in per_seed], int(mask.sum())
                lo, hi = interval(draws)
                accuracy.append(dict(checkpoint=rule, subset=name, n=n, left=left, right=right,
                                     delta_pp=np.mean(seeds), lo95_pp=lo, hi95_pp=hi,
                                     **{f"seed_{s}_pp": v for s, v in zip(SEEDS, seeds)}))
    write(out / "accuracy_contrasts.csv", accuracy)

    n_clusters = cluster.max() + 1
    rng = np.random.default_rng(42)
    weights = np.stack([np.bincount(rng.integers(n_clusters, size=n_clusters), minlength=n_clusters)
                        for _ in range(DRAWS)])
    point, boot, operating = {}, {}, []
    for rule in RULES:
        for name, mask in subsets.items():
            y = label[mask]
            for arm in ARMS:
                per_seed, sampled = [], []
                for seed in SEEDS:
                    s = scores[rule, arm, seed][mask]
                    auc = weighted_auc(y, s, np.ones((1, len(y)), int))[0]
                    sampled.append(np.concatenate([weighted_auc(y, s, weights[i:i + 100][:, cluster[mask]])
                                                   for i in range(0, DRAWS, 100)]))
                    flag = s > 0.5
                    per_seed.append(dict(roc_auc=auc, accuracy_pct=100 * (flag == (y == 1)).mean(),
                                         flagged_pct=100 * flag.mean(), tpr_pct=100 * flag[y == 1].mean(),
                                         fpr_pct=100 * flag[y == 0].mean()))
                point[rule, name, arm] = np.array([r["roc_auc"] for r in per_seed])
                boot[rule, name, arm] = np.mean(sampled, axis=0)
                mean = {k: np.mean([r[k] for r in per_seed]) for k in per_seed[0]}
                for seed, record in zip((*SEEDS, "mean"), (*per_seed, mean)):
                    operating.append(dict(checkpoint=rule, subset=name, n=len(y), positive=int(y.sum()),
                                          majority_class_accuracy_pct=100 * max(y.mean(), 1 - y.mean()),
                                          arm=arm, seed=seed, **record))
    write(out / "operating_points.csv", operating)

    ranking = []
    for rule in RULES:
        for arm in ARMS:
            for table in (point, boot):
                table[rule, "shared_minus_unshared", arm] = table[rule, "shared", arm] - table[rule, "unshared", arm]
        for name in ("all", "shared", "unshared", "shared_minus_unshared", "neither_cue"):
            for left, right in PAIRS:
                seeds = point[rule, name, left] - point[rule, name, right]
                lo, hi = interval(boot[rule, name, left] - boot[rule, name, right])
                ranking.append(dict(checkpoint=rule, subset=name, left=left, right=right, delta_auc=seeds.mean(),
                                    lo95=lo, hi95=hi, **{f"seed_{s}": v for s, v in zip(SEEDS, seeds)}))
    write(out / "auc_contrasts.csv", ranking)

    train = [set((OUTPUTS / p).read_text().split()) for p in
             ("r4_gpu/lock/plan/matched.txt", "r5_gpu/lock/six_orig_train.txt")]
    m, s = data["matched"], data["six_orig"]
    write(out / "overlap_changes.csv", [
        dict(quantity="training functions in both subsets", count=len(train[0] & train[1])),
        dict(quantity="training functions replaced", count=len(train[0] - train[1])),
        dict(quantity="test functions exposed under both", count=int((m & s).sum())),
        dict(quantity="test functions exposed only under matched", count=int((m & ~s).sum())),
        dict(quantity="test functions exposed only under six_orig", count=int((~m & s).sum())),
        dict(quantity="shared test functions exposed under neither", count=int((shared & ~m & ~s).sum())),
        dict(quantity="unshared test functions", count=int((~shared).sum())),
    ])

    for record in accuracy:
        if record["checkpoint"] == "validation":
            print("{subset:22s} {left:>8s} - {right:8s} {delta_pp:+6.2f} [{lo95_pp:.2f}, {hi95_pp:.2f}]".format(**record))


if __name__ == "__main__":
    main()
