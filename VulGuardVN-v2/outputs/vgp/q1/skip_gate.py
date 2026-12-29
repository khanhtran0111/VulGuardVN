"""Evaluate marginal and high-confidence positive-class skip thresholds on disjoint data."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
from statistics import NormalDist

import numpy as np


@dataclass(frozen=True)
class Record:
    id: str
    group: str
    y: int
    score: float


def read_records(path, score_column):
    rows = []
    ids = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = {"id", "group", "y", score_column} - set(fields)
        if missing or len(set(fields)) != len(fields):
            raise ValueError(f"{path}: missing columns {sorted(missing)} or duplicate headers")
        for line, row in enumerate(reader, start=2):
            key = (row["id"] or "").strip()
            group = (row["group"] or "").strip()
            label = (row["y"] or "").strip()
            if not key or not group or key in ids or label not in {"0", "1"}:
                raise ValueError(f"{path}:{line}: invalid/duplicate id, empty group, or nonbinary y")
            score = float(row[score_column])
            if not math.isfinite(score) or (score_column == "p" and not 0 <= score <= 1):
                raise ValueError(f"{path}:{line}: invalid {score_column}")
            rows.append(Record(key, group, int(label), score))
            ids.add(key)
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows


def rank_risks(n, alpha, delta, marginal_k):
    """Compute Bin(n,alpha) lower tails in log space. k=0 denotes no skip."""
    log_alpha, log_one_minus = math.log(alpha), math.log1p(-alpha)
    log_mass = n * log_one_minus
    log_cdf = -math.inf
    best_k, best_tail, marginal_tail = 0, 0.0, 0.0
    for j in range(n):
        larger = max(log_cdf, log_mass)
        log_cdf = larger + math.log1p(math.exp(min(log_cdf, log_mass) - larger))
        k = j + 1
        tail = min(1.0, math.exp(log_cdf))
        if k == marginal_k:
            marginal_tail = tail
        if log_cdf <= math.log(delta):
            best_k, best_tail = k, tail
        elif k >= marginal_k:
            break
        log_mass += math.log(n - j) - math.log(j + 1) + log_alpha - log_one_minus
    return best_k, best_tail, marginal_tail


def wilson(success, n, confidence):
    """Two-sided approximate interval for an independent Bernoulli proportion."""
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = success / n
    d = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / d
    radius = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return [0.0 if success == 0 else max(0.0, center - radius),
            1.0 if success == n else min(1.0, center + radius)]


def rate_by_group(events, totals, confidence, repetitions, seed, disabled):
    """Ratio of record totals. Resample entire independent groups when necessary."""
    active = totals > 0
    numer, denom = events[active], totals[active]
    n, x = int(denom.sum()), int(numer.sum())
    result = {"count": x, "denominator": n, "groups": len(denom),
              "rate": x / n if n else None, "interval": None, "interval_method": None}
    if not n:
        result["interval_method"] = "undefined: empty denominator"
    elif disabled:
        result.update(interval=[0.0, 0.0], interval_method="disabled policy: identically zero")
    elif np.all(denom == 1):
        result.update(interval=wilson(x, n, confidence), interval_method="Wilson (approximate, independent units)")
    elif len(denom) < 2 or x in (0, n) or np.all(numer * n == denom * x):
        result["interval_method"] = "cluster bootstrap degenerate; descriptive point only"
    else:
        rng = np.random.default_rng(seed)
        ratios = []
        chunk = max(1, min(100, 200000 // len(denom)))
        for start in range(0, repetitions, chunk):
            count = min(chunk, repetitions - start)
            draws = rng.integers(len(denom), size=(count, len(denom)))
            ratios.extend(numer[draws].sum(axis=1) / denom[draws].sum(axis=1))
        t = (1 - confidence) / 2
        result.update(interval=np.quantile(ratios, [t, 1 - t]).tolist(),
                      interval_method="percentile cluster bootstrap (approximate)")
    return result


def evaluate(rows, threshold, confidence, repetitions, seed):
    groups = sorted({row.group for row in rows})
    index = {g: i for i, g in enumerate(groups)}
    counts = np.zeros((len(groups), 4), dtype=np.int64)
    decisions = []
    for row in rows:
        skip = threshold is not None and row.score < threshold
        counts[index[row.group]] += [1, int(skip), row.y, row.y * int(skip)]
        decisions.append(int(skip))
    total, skipped, positive, missed = counts.T
    metrics = {}
    for name, num, den in [
            ("coverage", skipped, total),
            ("miss_among_positive_functions", missed, positive),
            ("any_miss_among_positive_groups", (missed > 0).astype(int), (positive > 0).astype(int))]:
        metrics[name] = rate_by_group(num, den, confidence, repetitions, seed, threshold is None)
    return metrics, decisions


def run(args):
    if not 0 < args.alpha < 1 or not 0 < args.delta < 1 or not 0 < args.ci < 1:
        raise ValueError("alpha, delta, and ci must be strictly between 0 and 1")
    if args.bootstrap < 100:
        raise ValueError("use at least 100 bootstrap resamples")
    if args.test and args.cal.resolve() == args.test.resolve():
        raise ValueError("calibration and test files must be distinct")
    cal = read_records(args.cal, args.score)
    pos = [r for r in cal if r.y]
    group_counts = Counter(r.group for r in pos)
    multi = sum(n > 1 for n in group_counts.values())
    minima = {}
    for row in pos:
        minima[row.group] = min(minima.get(row.group, row.score), row.score)
    if args.cal_unit == "function" and multi:
        raise ValueError(f"{multi} calibration groups have multiple positives. Use a prospectively sampled "
                         "independent calibration set for a function-level claim, or --cal-unit group-min "
                         "for the different target of any positive skipped in a future positive group.")
    scores = sorted(r.score for r in pos) if args.cal_unit == "function" else sorted(minima.values())
    n = len(scores)
    k_marg = int((Decimal(str(args.alpha)) * (n + 1)).to_integral_value(rounding=ROUND_FLOOR))
    k_high, tail_high, tail_marg = rank_risks(n, args.alpha, args.delta, k_marg)
    report = {"alpha": args.alpha, "delta": args.delta, "ci_test": args.ci,
              "score": args.score, "rule": "skip iff score is strictly below threshold",
              "cal_unit": args.cal_unit, "cal_rows": len(cal), "cal_positive_functions": len(pos),
              "cal_positive_groups": len(group_counts), "cal_units": n, "repeated_unit_scores": n - len(set(scores)),
              "min_units_for_rank_one": math.ceil(math.log(args.delta) / math.log1p(-args.alpha)),
              "bootstrap_seed": args.seed, "bootstrap_repetitions": args.bootstrap,
              "input_sha256": {"cal": hashlib.sha256(args.cal.read_bytes()).hexdigest()},
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "policies": {}}
    for name, k, tail in [("marginal", k_marg, tail_marg), ("high_confidence", k_high, tail_high)]:
        threshold = scores[k - 1] if k else None
        report["policies"][name] = {
            "rank": k, "threshold": threshold, "status": "enabled" if k else "disabled: no eligible rank",
            "marginal_risk_bound": k / (n + 1), "calibration_exceedance_bound": tail}
    if args.frozen and json.loads(args.frozen.read_text(encoding="utf-8")) != report:
        raise ValueError("calibration data, code, or settings differ from the frozen plan")
    targets = [args.out / "skip_summary.json", args.out / "skip_decisions.csv", args.out / "skip_thresholds.json"]
    inputs = {path.resolve() for path in (args.cal, args.test) if path}
    if any(p.resolve() in inputs for p in targets):
        raise ValueError("an output path coincides with an input")
    if args.frozen and args.frozen.resolve() in {p.resolve() for p in targets[:2]}:
        raise ValueError("test outputs would overwrite the frozen plan")
    plan = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if targets[2].exists() and json.loads(targets[2].read_text(encoding="utf-8")) != report:
        raise ValueError("output folder already contains a different threshold plan; use a fresh folder")
    args.out.mkdir(exist_ok=True, parents=True)
    if not targets[2].exists():
        targets[2].write_text(plan, encoding="utf-8")
    if args.test is None:
        print(f"Calibration only. Marginal k={k_marg}. High-confidence k={k_high}. See {targets[2]}")
        return
    test = read_records(args.test, args.score)
    for key in ("id", "group"):
        overlap = {getattr(r, key) for r in cal} & {getattr(r, key) for r in test}
        if overlap:
            raise ValueError(f"cal/test share {len(overlap)} {key} values, e.g. {sorted(overlap)[:3]}")
    predictions = {}
    for name, policy in report["policies"].items():
        metrics, decisions = evaluate(test, policy["threshold"], args.ci, args.bootstrap, args.seed)
        policy["test"] = metrics
        predictions[name] = decisions
    report["test_rows"] = len(test)
    report["input_sha256"]["test"] = hashlib.sha256(args.test.read_bytes()).hexdigest()
    with targets[1].open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "group", "y", "score", "skip_marginal", "skip_high_confidence"])
        for i, row in enumerate(test):
            writer.writerow([row.id, row.group, row.y, row.score, predictions["marginal"][i],
                             predictions["high_confidence"][i]])
    targets[0].write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Calibration units: {n}. Marginal k={k_marg}. High-confidence k={k_high}. See {targets[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cal", type=Path, required=True)
    parser.add_argument("--test", type=Path, help="If omitted, only freeze thresholds using calibration data")
    parser.add_argument("--frozen", type=Path, help="Verify saved skip_thresholds.json before reading test rows")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score", default="p", help="Score ordered from low risk to high risk")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--delta", type=float, default=0.05, help="Confidence level on calibration draws is 1-delta")
    parser.add_argument("--ci", type=float, default=0.95, help="Nominal level of held-out descriptive intervals")
    parser.add_argument("--cal-unit", choices=["function", "group-min"], default="function")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
