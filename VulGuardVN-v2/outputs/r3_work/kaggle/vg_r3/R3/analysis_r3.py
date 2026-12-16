"""Paired, conditional audit of archived R2 and repeated R3 benchmark scores.

Rows are in the caller's verified design order. Only NumPy and the standard
library are used. Never fit a model or select an operating point here.
"""
import csv
import hashlib
import io

import numpy as np


METRICS = ("roc_auc", "average_precision", "positive_functions_top_5pct",
           "recall_top_5pct", "positive_functions_top_10pct", "recall_top_10pct")
SEEDS = (42, 43, 44)
RNG_SEED = 42
_DRIFT = 1e-5  # diagnostic flag only; no values are replaced or dropped


def _require(ok, why):
    if not ok:
        raise ValueError(why)


class _Ranking:
    """Equivalent to expanding sampled clusters and ranking the resulting rows.

    Store only the positions of positives and the start and end of their score
    blocks. This keeps AP and tied AUC exact while reducing memory on Big-Vul.
    """
    def __init__(self, x, y, ties, group):
        order = np.lexsort((ties, -x))
        self.groups = group[order]
        pos = np.flatnonzero(y[order])
        self.p = pos
        self.pg = self.groups[pos]
        # a and b delimit the block of samples tied with each positive
        ascending = -x[order]
        self.a = np.searchsorted(ascending, ascending[pos], side="left")
        self.b = np.searchsorted(ascending, ascending[pos], side="right")
        # corresponding block offsets among positives only
        self.pa = np.searchsorted(pos, self.a)
        self.pb = np.searchsorted(pos, self.b)

    @staticmethod
    def _prefix(w):
        c = np.empty((w.shape[0], w.shape[1]+1), dtype=np.int64)
        c[:, 0] = 0
        np.cumsum(w, axis=1, dtype=np.int64, out=c[:, 1:])
        return c

    def evaluate(self, weights, auc_only=False):
        """One row per draw, first one normally the identity draw."""
        count = self._prefix(weights[:, self.groups])
        pos_w = weights[:, self.pg]
        positive = self._prefix(pos_w)
        size, p = count[:, -1], positive[:, -1]
        n = size-p
        valid = (p > 0) & (n > 0)
        end_n, end_p = count[:, self.b], positive[:, self.pb]
        neg_before = count[:, self.a]-positive[:, self.pa]
        neg_through = end_n-end_p
        # A positive beats all negatives below its score plus half of ties.
        wins = n[:, None] - 0.5*(neg_before + neg_through)
        auc = (pos_w*wins).sum(axis=1) / np.maximum(1, p*n)
        auc[~valid] = np.nan
        if auc_only:
            return auc
        ap = (pos_w*(end_p/np.maximum(1, end_n))).sum(axis=1) / np.maximum(1, p)
        values = [auc, ap]
        before = count[:, self.p]
        for pct in (5, 10):
            k = size * pct // 100
            found = np.minimum(pos_w, np.maximum(0, k[:, None]-before)).sum(axis=1)
            values.extend([found, found / np.maximum(1, p)])
        table = np.column_stack(values)
        table[~valid] = np.nan
        return table


def _weights(rng, n_groups, draws):
    """First row evaluates the original cohort. Each later row is a cluster draw."""
    w = np.empty((draws+1, n_groups), dtype=np.int32)
    w[0] = 1
    for i in range(1, draws+1):
        w[i] = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
    return w


def _evaluate(ranker, w, auc_only):
    batch = max(1, min(128, 450000 // max(len(ranker.groups), 1)))
    return np.concatenate([ranker.evaluate(w[j:j+batch], auc_only)
                           for j in range(0, len(w), batch)])


def _cohort(y, groups, mask):
    labels = y[mask]
    names, group = np.unique(groups[mask], return_inverse=True)
    info = dict(n=len(labels), positives=int(labels.sum()), clusters=len(names),
                k5=len(labels)*5//100, k10=len(labels)*10//100)
    return info, group.reshape(-1)


def _record(report, cohort, contrast, metric, left, right):
    """Input is paired draws keyed by training seed. Average contrasts, not scores."""
    seeds = sorted(left)
    sections = [(str(s), [s]) for s in seeds]
    sections.append(("mean_new", [43, 44]))
    if 42 in seeds:
        sections.append(("mean_all", seeds))
    detail = {}
    group_info = report["cohorts"][cohort]
    for name, subset in sections:
        lhs = np.array([left[s] for s in subset])
        rhs = np.array([right[s] for s in subset])
        per_seed = lhs - rhs
        point_values = per_seed[:, 0]
        dif = per_seed.mean(axis=0)
        valid = int(np.isfinite(dif[1:]).sum())
        interval = None
        if valid == len(dif)-1 and group_info["clusters"] >= 2:
            interval = np.quantile(dif[1:], [0.025, 0.975]).tolist()
        est = dict(training_seeds=subset, left=float(lhs[:, 0].mean()),
                   right=float(rhs[:, 0].mean()), point=float(dif[0]),
                   ci95=interval, valid_draws=valid,
                   descriptive_sd=float(point_values.std(ddof=1)) if len(subset)>1 else None)
        detail[name] = est
        report["summary"].append(dict(
            dataset=report["dataset"], cohort=cohort, contrast=contrast, metric=metric,
            aggregation=name, training_seeds="|".join(map(str, subset)),
            **group_info, left=est["left"], right=est["right"], estimate=est["point"],
            ci95_low=interval[0] if interval else None, ci95_high=interval[1] if interval else None,
            valid_draws=valid, descriptive_sd=est["descriptive_sd"]))
    return detail


def _ranking(report, y, groups, ties, sources, name, mask, variants, draws):
    info, g = _cohort(y, groups, mask)
    report["cohorts"][name] = info
    if info["clusters"] < 2 or not 0 < info["positives"] < info["n"]:
        report["warnings"].append(f"{name}: insufficient clusters or classes, no ranking inference")
        return
    w = _weights(np.random.default_rng(RNG_SEED), info["clusters"], draws)
    ys, tie = y[mask], ties[mask]
    values = {}
    for s, series in sources.items():
        for key in ("raw", *variants):
            if key in series:
                ranker = _Ranking(series[key][mask], ys, tie, g)
                values[s, key] = _evaluate(ranker, w, False)
    rows = report["ranking"][name] = {}
    for variant in variants:
        available = [s for s in SEEDS if (s, variant) in values]
        metrics = rows[variant] = {}
        for j, field in enumerate(METRICS):
            left = {s: values[s, "raw"][:, j] for s in available}
            right = {s: values[s, variant][:, j] for s in available}
            metrics[field] = _record(report, name, "raw_minus_"+variant, field, left, right)


def _donor(report, y, groups, ties, sources, exposed, draws):
    _require(not set(groups[exposed]).intersection(groups[~exposed]),
             "Exposure cohorts share a cluster")
    # Sample the strata separately. Each draw reuses a common set of
    # multiplicities across all four model columns and training seeds.
    rng = np.random.default_rng(RNG_SEED)
    effects = {}
    for name, mask in (("donor", exposed), ("no_donor", ~exposed)):
        info, g = _cohort(y, groups, mask)
        report["cohorts"][name] = info
        _require(info["clusters"] >= 2 and 0 < info["positives"] < info["n"],
                 "Devign subgroup needs >=2 clusters and both labels")
        w = _weights(rng, info["clusters"], draws)
        auc = {}
        for s, series in sources.items():
            for key in ("cx_e", "cx_c", "flip_e", "flip_c"):
                ranker = _Ranking(series[key][mask], y[mask], ties[mask], g)
                auc[s, key] = _evaluate(ranker, w, True)
        rows = report["donor"][name] = {}
        deltas = {}
        for key in ("cx", "flip"):
            left = {s: auc[s, key+"_e"] for s in SEEDS}
            right = {s: auc[s, key+"_c"] for s in SEEDS}
            rows["delta_"+key] = _record(report, name, "delta_"+key, "roc_auc", left, right)
            deltas[key] = {s: left[s] - right[s] for s in SEEDS}
        rows["D"] = _record(report, name, "D", "roc_auc", deltas["cx"], deltas["flip"])
        effects[name] = {s: deltas["cx"][s] - deltas["flip"][s] for s in SEEDS}
    report["donor"]["D_donor_minus_no_donor"] = _record(
        report, "all", "D_donor_minus_no_donor", "roc_auc", effects["donor"], effects["no_donor"])


def _shift(values, selected):
    x = values[selected]
    if not len(x):
        return dict(n=0, mean=None, median=None, max_abs=None, n_abs_gt_1e_5=0)
    return dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)),
                max_abs=float(np.abs(x).max()), n_abs_gt_1e_5=int((np.abs(x) > _DRIFT).sum()))


def _token_checks(report, token_info, sources, y, variants):
    flags = {}
    for seed in (43, 44):
        for key in ("raw", *variants):
            data = token_info[seed][key]
            _require(len(data) == len(y), f"Token metadata misaligned: {seed}/{key}")
            for field in ("cut", "changed", "text_changed", "length"):
                a = np.asarray([v[field] for v in data])
                if field == "length":
                    _require(a.dtype.kind in "iu" and (a>0).all(), "Invalid token length")
                else:
                    _require(np.isin(a, [False, True]).all(), "Invalid token flags")
                    a = a.astype(bool)
                _require(seed == 43 or np.array_equal(a, flags[key, field]),
                         f"Different token metadata between seeds for {key}/{field}")
                flags[key, field] = a
            _require(np.array_equal(flags[key, "cut"], flags[key, "length"] > 512),
                     "Inconsistent cut flag")
            _require(not np.any(flags[key, "changed"] & ~flags[key, "text_changed"]),
                     "Input IDs changed despite identical source text")
            if key == "raw":
                _require(not flags[key, "text_changed"].any(), "Raw reference is marked edited")
    uncut = ~np.logical_or.reduce([flags[v, "cut"] for v in ("raw", *variants)])
    for name, mask in (("all", np.ones(len(y), bool)), ("never_cut", uncut)):
        checks = report["token_checks"][name] = {}
        for key in variants:
            changed = mask & flags[key, "changed"]
            text = mask & flags[key, "text_changed"]
            fixed = mask & ~changed
            out = checks[key] = dict(
                n=int(mask.sum()), raw_cut=int((mask & flags["raw", "cut"]).sum()),
                variant_cut=int((mask & flags[key, "cut"]).sum()),
                text_changed=int(text.sum()), token_changed=int(changed.sum()),
                tokens_changed_positive=int(y[changed].sum()), tokens_changed_negative=int((1-y[changed]).sum()),
                text_only=int((text & fixed).sum()), raw_minus_variant_logit={})
            for s in (43, 44):
                diff = sources[s]["raw"] - sources[s][key]
                parts = {"token_changed":changed, "token_changed_positive":changed & (y==1),
                         "token_changed_negative":changed & (y==0), "tokens_same":fixed,
                         "text_only":text & fixed}
                q = {n:_shift(diff, m) for n, m in parts.items()}
                out["raw_minus_variant_logit"][str(s)] = q
                if name=="all" and q["tokens_same"]["n_abs_gt_1e_5"]:
                    report["warnings"].append(
                        f"{s}/{key}: matching inputs with logit discrepancy >1e-5, inspect before interpretation")
            if name=="all" and not changed.any():
                report["warnings"].append(f"{key}: no effective input token changes")
    return uncut


def analyze(dataset, rows, scores, token_info, baseline, draws=2000):
    """Analyze R2 seed 42 and paired R3 fits on the original held-out rows."""
    _require(dataset in ("devign", "bigvul"), "Unsupported R3 dataset")
    _require(isinstance(draws, int) and draws>=1, "Number of bootstrap draws must be positive")
    _require(set(scores)==set(token_info)=={43,44}, "Need both new training seeds")
    ids = [str(r["id"]) for r in rows]
    _require(len(ids)==len(set(ids)) and len(ids)>0, "Test IDs missing or repeated")
    _require(all(r["label"] in (0,1) and r["group"] is not None for r in rows),
             "Invalid labels or missing clusters")
    y = np.asarray([r["label"] for r in rows], dtype=int)
    g = np.asarray([str(r["group"]) for r in rows])
    _require(set(y)=={0,1} and len(set(g))>=2, "Need both labels and at least two clusters")
    ties = np.asarray([hashlib.sha256(("42/"+i).encode()).hexdigest() for i in ids])
    dev = dataset=="devign"
    fixed = ("lf",) if dev else ("trail", "lead", "both")
    r2 = ("raw","lf","cx_e","cx_c","flip_e","flip_c") if dev else ("raw","cx")
    sources = {}
    for s, table in ((42,baseline), (43,scores[43]), (44,scores[44])):
        sources[s] = {}
        for key in (*r2, *(() if dev or s==42 else fixed)):
            a = np.asarray(table[key], dtype=float)
            _require(a.shape==(len(y),) and np.isfinite(a).all(), f"Bad score vector: {s}/{key}")
            sources[s][key] = a
    report = dict(dataset=dataset, protocol=dict(
        reference_training_seed=42, repeated_training_seeds=[43,44], draws=draws,
        bootstrap_seed=RNG_SEED, intervals="Paired 95% percentile cluster bootstrap, conditional on fixed fits and design.",
        tie_break="sha256('42/{id}')", unit="benchmark-positive functions",
        direction="raw minus variant; delta = exposed arm minus control; D = delta_cx minus delta_flip.",
        means="mean_new uses 43/44; mean_all adds historical 42 where available. No seed pooling of functions."),
        cohorts={}, ranking={}, donor={}, token_checks={}, warnings=[], summary=[])
    uncut = _token_checks(report, token_info, sources, y, fixed)
    _ranking(report, y, g, ties, sources, "all", np.ones(len(y), bool),
             fixed if dev else ("cx", *fixed), draws)
    if dev:
        exposed = np.asarray([r["exposed"] for r in rows], dtype=bool)
        _donor(report, y, g, ties, sources, exposed, draws)
    else:
        _ranking(report, y, g, ties, sources, "never_cut", uncut, fixed, draws)
    if any(row["ci95_low"] is None for row in report["summary"]):
        report["warnings"].append("Intervals with undefined bootstrap draws were omitted.")
    return report


def make_csv(result):
    """Return a plain CSV table of detailed per-seed and aggregated contrasts."""
    buf = io.StringIO(newline="")
    records = result["summary"]
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()
