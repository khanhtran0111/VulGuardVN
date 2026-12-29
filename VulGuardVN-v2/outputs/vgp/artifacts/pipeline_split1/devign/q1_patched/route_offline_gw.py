"""Offline comparison of fixed two-stage policies. See ROUTING.md for the design.

VulGuardVN amendment 2026-12-08 (route_offline_gw.py): channel_fit weights each function by 1/size of its group."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ratio", type=float, required=True, help="cost of FN when FP costs 1")
    p.add_argument("--call-cost", type=float, required=True, help="pre-call expected incremental cost in FP units")
    p.add_argument("--max-unit-cost", type=float, help="predeclared upper bound if CSV includes actual unit_cost")
    p.add_argument("--budget", type=float, default=0.20, help="target fraction fitted on fit; not a hard test cap")
    p.add_argument("--bins", type=int, default=5)
    p.add_argument("--pool", type=float, default=8.0, help="shrinkage strength of channel estimates")
    p.add_argument("--delta", type=float, default=0.05, help="one-sided failure probability for a fixed policy")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--freeze-only", action="store_true", help="read only fit/guard and save a locked model")
    args = p.parse_args()
    if not math.isfinite(args.ratio) or args.ratio <= 0 or not math.isfinite(args.call_cost) or args.call_cost < 0:
        p.error("ratio must be positive and call-cost nonnegative, both finite")
    if args.max_unit_cost is not None and (not math.isfinite(args.max_unit_cost) or args.max_unit_cost < 0):
        p.error("max-unit-cost must be finite and nonnegative")
    if not (0 <= args.budget <= 1 and 0 < args.delta < 1 and args.bins >= 1 and
            math.isfinite(args.pool) and args.pool > 0 and args.bootstrap >= 100 and args.seed >= 0):
        p.error("check budget, delta, bins, pool, bootstrap (>=100), and seed")
    return args


def binary(value, field):
    if value not in ("0", "1"):
        raise ValueError(f"{field} must be 0 or 1, found {value!r}")
    return int(value)


def finite(value, field):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{field} must be finite")
    return v


def load(args):
    allowed = ("fit", "guard") if args.freeze_only else ("fit", "guard", "test")
    by_part = {name: [] for name in allowed}
    ids, owners = set(), {}
    with args.input.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        fields = set(reader.fieldnames or ())
        if len(fields) != len(reader.fieldnames or ()):
            raise ValueError("duplicate input column")
        missing = {"id", "group", "split", "p", "y", "z"} - fields
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        if ("old_route" in fields) != ("old_pred" in fields):
            raise ValueError("provide both old_route and old_pred")
        if "unit_cost" in fields and args.max_unit_cost is None:
            raise ValueError("unit_cost requires --max-unit-cost set independently of outcomes")
        for line, raw in enumerate(reader, 2):
            try:
                row = {k: (v or "").strip() for k, v in raw.items() if k is not None}
                part, uid, group = row["split"], row["id"], row["group"]
                if part not in by_part or not uid or not group or uid in ids:
                    raise ValueError(f"split must be one of {allowed}; ID and group must be nonempty, ID unique")
                if owners.setdefault(group, part) != part:
                    raise ValueError(f"group spans splits: {group}")
                ids.add(uid)
                if row["z"] not in ("0", "1", "abstain"):
                    raise ValueError("z must be 0, 1 or an observed abstain; unlogged outcomes are missing")
                row["z"] = 2 if row["z"] == "abstain" else int(row["z"])
                for k in ("y", "skip", "old_route", "old_pred", "b1_pred"):
                    if k in fields and (k not in ("old_route", "old_pred", "b1_pred") or part == "test"):
                        row[k] = binary(row[k], k)
                row.setdefault("skip", 0)
                row.setdefault("mode", "main")
                row["p"] = finite(row["p"], "p")
                row["cost"] = finite(row["unit_cost"], "unit_cost") if "unit_cost" in fields else args.call_cost
                if not row["mode"] or not 0 <= row["p"] <= 1 or row["cost"] < 0:
                    raise ValueError("invalid mode, probability or cost")
                if args.max_unit_cost is not None and row["cost"] > args.max_unit_cost:
                    raise ValueError("cost exceeds the declared bound")
                by_part[part].append(row)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"row {line}: {exc}") from exc
    if not all(by_part.values()):
        raise ValueError(f"all required splits must have records: {allowed}")
    if len({r["y"] for r in by_part["fit"]}) < 2:
        raise ValueError("channel fit requires both label classes")
    data = {}
    for key, rows in by_part.items():
        rows.sort(key=lambda d: d["id"])
        data[key] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return data


def channel_fit(a, bins, pool):
    # Estimate P(Z|Y,b,mode); smooth sparse cells toward global within-class rates.
    # Amendment 2026-12-08: every group has total weight 1 (1/size per function), the equal-group unit of the guard
    # and of the test evaluation, so one large twin group cannot dominate a cell.
    _, group_index, group_size = np.unique(a["group"], return_inverse=True, return_counts=True)
    w = 1.0 / group_size[group_index]
    edges = np.unique(np.quantile(a["p"], np.arange(1, bins) / bins)) if bins > 1 else np.array([])
    b = np.searchsorted(edges, a["p"], side="right")
    prior = []
    for y in (0, 1):
        counts = np.bincount(a["z"][a["y"] == y], weights=w[a["y"] == y], minlength=3)
        prior.append((counts + 0.5) / (counts.sum() + 1.5))
    rates = {}
    for mode in np.unique(a["mode"]):
        m = a["mode"] == mode
        for j in range(len(edges)+1):
            mask = m & (b == j)
            pair = []
            for y in (0, 1):
                idx = mask & (a["y"] == y)
                counts = np.bincount(a["z"][idx], weights=w[idx], minlength=3)
                pair.append(((counts + pool * prior[y]) / (w[idx].sum()+pool)).tolist())
            rates[(mode, j)] = pair
    return edges, rates, prior


def score(a, channel, ratio):
    edges, rates, _ = channel
    bins = np.searchsorted(edges, a["p"], side="right")
    unseen = {m for m in a["mode"] if (m, 0) not in rates}
    if unseen:
        raise ValueError(f"unseen pre-call mode(s) {sorted(unseen)}; freeze mode or obtain independent fit data")
    channel_prob = np.array([rates[(m, b)] for m, b in zip(a["mode"], bins)])
    p = a["p"]
    pf = p >= 1/(1+ratio)
    # Per-outcome expected classification costs, multiplied by outcome probability.
    negative_risk = ratio * p[:, None] * channel_prob[:, 1, :]
    positive_risk = (1-p[:, None]) * channel_prob[:, 0, :]
    risk_after = np.minimum(negative_risk[:, :2], positive_risk[:, :2]).sum(axis=1)
    # An observed technical abstention keeps PF, even if its occurrence has predictive information.
    risk_after += np.where(pf, positive_risk[:, 2], negative_risk[:, 2])
    gain = np.maximum(0.0, np.minimum(ratio*p, 1-p) - risk_after)
    # Realized answer is used only to fuse, after the pre-call score has been computed.
    codes, index = a["z"], np.arange(len(p))
    fused = np.where(codes==2, pf, negative_risk[index,codes] >= positive_risk[index,codes]).astype(int)
    return gain, fused


def keyed_uniform(ids, seed, tag):
    def uniform(uid):
        msg = f"{seed}|{tag}|{uid}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(msg).digest()[:8], "big") / 2**64
    return np.array([uniform(uid) for uid in ids])


def cutoff_on_fit(scores, a, args):
    eligible = (scores > 0) & (a["skip"] == 0)
    target = math.floor(args.budget * len(scores))
    if target == 0:
        return None
    if eligible.sum() <= target:
        return (0.0, 0.0)
    ties = keyed_uniform(a["id"], args.seed, "routing")
    idx = np.flatnonzero(eligible)
    ranked = idx[np.lexsort((-ties[idx], -scores[idx]))]
    j = ranked[target-1]
    return float(scores[j]), float(ties[j])


def selected(a, scores, cutoff, seed):
    if cutoff is None:
        return np.zeros(len(scores), dtype=bool)
    value, tie = cutoff
    ties = keyed_uniform(a["id"], seed, "routing")
    return ((a["skip"] == 0) & (scores > 0) &
            ((scores > value) | ((scores == value) & (ties >= tie))))


def loss(y, pred, ratio):
    return ratio * ((y == 1) & (pred == 0)) + ((y == 0) & (pred == 1)).astype(float)


def group_avg(values, inverse, counts):
    return np.bincount(inverse, weights=values, minlength=len(counts)) / counts


def guard_result(guard, route, fused, benefit, args):
    base = (guard["p"] >= 1/(1+args.ratio)) & (guard["skip"] == 0)
    pred = np.where(route, fused, base)
    net = loss(guard["y"], base, args.ratio) - loss(guard["y"], pred, args.ratio) - route*guard["cost"]
    groups, inv, counts = np.unique(guard["group"], return_inverse=True, return_counts=True)
    same_weight = group_avg(net, inv, counts)
    pred_net = group_avg(route*(benefit-args.call_cost), inv, counts)
    n = len(groups)
    # One-sided empirical Bernstein bound for independent, identically distributed bounded group means.
    # Maurer & Pontil (2009), Thm 4; apply to -utility and rescale by its known range.
    cap = args.max_unit_cost if args.max_unit_cost is not None else args.call_cost
    span = 2 * max(1.0, args.ratio) + cap
    lcb = None
    if n >= 2:
        t = math.log(2/args.delta)
        lcb = float(same_weight.mean() - math.sqrt(2*same_weight.var(ddof=1)*t/n)
                    - 7*span*t/(3*(n-1)))
    return {"groups": n, "rows": len(net), "routed": int(route.sum()),
            "estimated_net_gain_per_group_mean": float(same_weight.mean()),
            "model_predicted_net_gain_per_group_mean": float(pred_net.mean()),
            "one_sided_lower_bound": lcb, "point_open": bool(same_weight.mean() > 0),
            "lcb_open": bool(lcb is not None and lcb > 0)}


def matched_mask(eligible, count, order):
    out = np.zeros(len(eligible), dtype=bool)
    idx = order[eligible[order]][:count]
    out[idx] = True
    return out


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as dst:
        w = csv.DictWriter(dst, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(test, benefit, fused, proposal, guards, args):
    y, cost = test["y"], test["cost"]
    pf = (test["p"] >= 1/(1+args.ratio)).astype(int)
    eligible = test["skip"] == 0
    base = np.where(eligible, pf, 0)
    zero = np.zeros(len(y), dtype=bool)
    random = np.argsort(keyed_uniform(test["id"], args.seed, "random"))
    uncertain = np.lexsort((keyed_uniform(test["id"], args.seed, "uncertain"),
                            np.abs(test["p"] - 1/(1+args.ratio))))
    policies = {}
    def put(name, routed, pred):
        predictions = np.asarray(pred, dtype=int)
        if name in policies:
            raise ValueError("duplicate policy name")
        policies[name] = (np.asarray(routed, dtype=bool), predictions)
    put("pf_only", zero, pf)
    put("pf_skip", zero, base)
    if "b1_pred" in test:
        put("b1_frozen", zero, test["b1_pred"])
    if "old_route" in test:
        put("v2_frozen", test["old_route"], test["old_pred"])
    verdict = np.where(test["z"]==2, base, test["z"])
    put("all_eligible_overwrite", eligible, np.where(eligible, verdict, base))
    for guard_name, is_open in (("point", guards["point_open"]), ("lcb", guards["lcb_open"])):
        picked = proposal if is_open else zero
        for name, mask in (("voi", picked), ("random", matched_mask(eligible, picked.sum(), random)),
                           ("uncertainty", matched_mask(eligible, picked.sum(), uncertain))):
            put(f"{guard_name}_{name}_fusion", mask, np.where(mask, fused, base))
        put(f"{guard_name}_voi_overwrite", picked, np.where(picked, verdict, base))

    groups, inv, counts = np.unique(test["group"], return_inverse=True, return_counts=True)
    names = list(policies)
    cost_by_group, rows = [], []
    for name, (route, pred) in policies.items():
        total = loss(y, pred, args.ratio) + route*cost
        grouped = group_avg(total, inv, counts)
        cost_by_group.append(grouped)
        tp, tn = int(((y==1)&(pred==1)).sum()), int(((y==0)&(pred==0)).sum())
        fp, fn = int(((y==0)&(pred==1)).sum()), int(((y==1)&(pred==0)).sum())
        predicted = ""
        if name.endswith("_fusion"):
            predicted = float(group_avg(route*(benefit-args.call_cost), inv, counts).mean())
        rows.append({"policy": name, "n": len(y), "groups": len(groups), "routed": int(route.sum()),
                     "observed_abstentions_on_routed_ids": int((route & (test["z"]==2)).sum()),
                     "incremental_call_cost_total_fp_units": float(cost[route].sum()),
                     "total_loss_micro_per_function": float(total.mean()),
                     "total_loss_equal_group_mean": float(grouped.mean()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "positive_f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else "",
                     "fn_fixed_vs_pf_skip": int(((y==1)&(base==0)&(pred==1)).sum()),
                     "fp_fixed_vs_pf_skip": int(((y==0)&(base==1)&(pred==0)).sum()),
                     "new_fn_vs_pf_skip": int(((y==1)&(base==1)&(pred==0)).sum()),
                     "new_fp_vs_pf_skip": int(((y==0)&(base==0)&(pred==1)).sum()),
                     "predicted_net_gain_vs_pf_skip_equal_group_mean": predicted,
                     "observed_net_gain_vs_pf_skip_equal_group_mean":
                         float(group_avg(loss(y,base,args.ratio)-total, inv, counts).mean())})
    write_rows(args.out/"test_metrics.csv", rows)
    # Paired, cluster-level bootstrap for the equal-group mean (with replacement, fixed policies).
    mat = np.asarray(cost_by_group)
    reps = np.empty((args.bootstrap, len(names)))
    rng = np.random.default_rng(args.seed)
    for i in range(args.bootstrap):
        sampled = rng.integers(len(groups), size=len(groups))
        reps[i] = mat[:, sampled].mean(axis=1)
    contrasts = []
    for j, name in enumerate(names):
        references = ["pf_only", "pf_skip", "v2_frozen", "b1_frozen"]
        for key in ("point", "lcb"):
            if name == key+"_voi_fusion":
                references.extend([key+"_voi_overwrite", key+"_random_fusion", key+"_uncertainty_fusion"])
        if name == "lcb_voi_fusion":
            references.append("point_voi_fusion")
        for ref in dict.fromkeys(references):
            if ref == name or ref not in names:
                continue
            k = names.index(ref)
            d = mat[k]-mat[j]
            lo, hi = np.quantile(reps[:, k]-reps[:, j], [0.025, 0.975])
            sufficient = len(groups) >= 2 and np.ptp(d) > 0
            mask_j, pred_j = policies[name]
            mask_k, pred_k = policies[ref]
            contrasts.append({"policy": name, "reference": ref, "net_gain_equal_group_mean": float(d.mean()),
                              "paired_cluster_boot_ci95_low": float(lo) if sufficient else "",
                              "paired_cluster_boot_ci95_high": float(hi) if sufficient else "",
                              "groups_nonzero_gain": int((d != 0).sum()), "groups": len(groups),
                              "different_route_ids": int((mask_j != mask_k).sum()),
                              "different_final_predictions": int((pred_j != pred_k).sum()),
                              "interval_status": "descriptive_percentile" if sufficient else "no_observed_group_variation"})
    write_rows(args.out/"test_contrasts.csv", contrasts)
    with (args.out/"test_decisions.csv").open("w", newline="", encoding="utf-8") as dst:
        writer = csv.writer(dst)
        writer.writerow(["id", "group", "y", "p", "z", "skip", "mode", "unit_cost", "gross_voi"] +
                        [f"{n}_{field}" for n in names for field in ("routed","pred")])
        for i in range(len(y)):
            z_out = "abstain" if test["z"][i]==2 else test["z"][i]
            writer.writerow([test["id"][i], test["group"][i], y[i], test["p"][i], z_out,
                             test["skip"][i], test["mode"][i], cost[i], benefit[i]] +
                            [int(col[i]) for pair in policies.values() for col in pair])


def main():
    args = parse_args()
    data = load(args)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("choose an empty or new output directory")
    fit = data["fit"]
    channel = channel_fit(fit, args.bins, args.pool)
    gains, _ = score(fit, channel, args.ratio)
    cutoff = cutoff_on_fit(gains - args.call_cost, fit, args)
    g, fused = score(data["guard"], channel, args.ratio)
    route = selected(data["guard"], g-args.call_cost, cutoff, args.seed)
    guards = guard_result(data["guard"], route, fused, g, args)
    args.out.mkdir(parents=True, exist_ok=True)
    proposed = None
    if not args.freeze_only:
        g, fused = score(data["test"], channel, args.ratio)
        route = selected(data["test"], g-args.call_cost, cutoff, args.seed)
        evaluate(data["test"], g, fused, route, guards, args)
        proposed = int(route.sum())
    digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
    metadata = {"format_version": 1,
                "args": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                "input_sha256": digest, "guard": guards, "cutoff_net_voi_and_hash": cutoff,
                "fit_probability_bin_edges": channel[0].tolist(),
                "signal_rates_by_y0_y1_and_z0_z1_abstain": [{"mode": str(m), "bin": int(b), "rates": v} for (m,b),v in channel[1].items()],
                "sizes": {s: {"rows": len(t["id"]), "groups": len(set(t["group"]))} for s,t in data.items()},
                "test_proposed_before_guard": proposed, "v2_comparison_columns_present": "old_route" in data.get("test", {})}
    for column in ("id", "group"):
        values = set(fit[column]) | set(data["guard"][column])
        metadata["development_" + column + "_sha256"] = sorted(
            hashlib.sha256(str(value).encode("utf-8")).hexdigest() for value in values)
    (args.out/"run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {args.out}; guard point={guards['point_open']}, LCB={guards['lcb_open']}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
