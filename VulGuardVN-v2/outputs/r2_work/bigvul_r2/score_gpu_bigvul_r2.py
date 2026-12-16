"""Big-Vul R2: the Devign R2 interventions on the locked Big-Vul one-donor design, with UniXcoder.

cx      : every function (train and test) becomes " ".join(code.split()); true labels.
cx_dao  : cx plus flipped TRAINING labels at the substituted slots of both arms (the 246 donors and their
          246 matched controls); test labels unchanged.  Same derivation as devign/tao_bien_the_pilot.py.
raw     : the archived N3 UniXcoder run (scores.csv, checked by SHA-256).

Fit: base/fit.py fit_unixcoder (pilot UNIX config, pinned pretrained checkpoint), seed 42, one process per arm.
Report: devign/variants_run.py auc_contrasts (one shared group draw for all six score columns, 1000 draws,
seed 42), bigvul/score_cpu.py evaluate_cohort per variant, plus a within-commit interaction computed with the
same cluster weights as evaluate_cohort's macro within-commit AUC.

  python score_gpu_bigvul_r2.py fit-arm --variant cx --arm exposed ... --checkpoint DIR --out OUT
  python score_gpu_bigvul_r2.py report --raw-scores N3/scores.csv --expected-raw-sha256 SHA ... --out OUT
"""
import argparse
import csv
import io
import json
import math
import os
import platform
import sys
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

VARIANTS = ("cx", "cx_dao")


def load(args):
    sys.path.insert(0, str(args.kit))
    sys.path.insert(0, str(args.kit / "devign"))
    from base import evaluate, fit
    from bigvul import score_cpu as sc
    design = json.loads(args.design.read_bytes())
    if (design["schema"] != 1 or design["dataset"] != "Big-Vul" or design["near_check"]["status"] != "complete_map_supplied"
            or not design["feasibility"]["model_preflight_ok"]):
        raise ValueError("Expected the complete, preflight-approved Big-Vul design.")
    design_sha = fit.file_sha(args.design)
    if design_sha != args.expected_design_sha256.strip().lower():
        raise ValueError("design.json differs from the locked design.")
    records_sha = fit.file_sha(args.records)
    if records_sha != design["records_sha256"]:
        raise ValueError("records.csv differs from the locked design.")
    wanted = set(design["test"]) | set(design["train_exposed"]) | set(design["train_control"])
    data = sc.read_records(args.records, wanted)
    rows = sc.validate(design, data)
    if args.smoke:   # testing only: both labels in test, shared core prefix plus the first substituted slots
        pos = [j for j, r in enumerate(rows) if r["label"] == 1][:args.smoke]
        neg = [j for j, r in enumerate(rows) if r["label"] == 0][:args.smoke]
        keep = sorted(pos + neg)
        n_core = len(design["train_exposed"]) - len(design["matched_train_ids"])
        cut = lambda a: design[a][:args.smoke] + design[a][n_core:n_core + args.smoke // 2]
        design = dict(design, test=[design["test"][j] for j in keep], train_exposed=cut("train_exposed"),
                      train_control=cut("train_control"), matched_train_ids=design["matched_train_ids"][:args.smoke // 2])
        rows = [rows[j] for j in keep]
    return fit, evaluate, sc, design, design_sha, records_sha, data, rows


def derive(data, design, variant, sc):
    pairs = design["matched_train_ids"]
    targets = {i for pair in pairs for i in pair}
    if (len(targets) != 2 * len(pairs) or targets != set(design["train_exposed"]) ^ set(design["train_control"])
            or targets & set(design["test"])):
        raise ValueError("Substituted slots do not match the matched pairs.")
    out = {i: dict(r, func=" ".join(r["func"].split())) for i, r in data.items()}
    if variant == "cx_dao":
        for i in targets:
            out[i]["target"] = 1 - out[i]["target"]
    counts = [Counter(out[i]["target"] for i in design[f"train_{a}"]) for a in sc.ARMS]
    if counts[0] != counts[1]:
        raise ValueError("Train arm class counts differ.")
    if any(out[i]["target"] != data[i]["target"] for i in design["test"]):
        raise ValueError("Test labels changed.")
    summary = {"variant": variant, "representation": "' '.join(code.split()) for train and test",
               "flipped_training_labels": len(targets) if variant == "cx_dao" else 0,
               "train_class_counts_each_arm": {str(k): v for k, v in sorted(counts[0].items())},
               "donor_labels_after": dict(Counter(str(out[a]["target"]) for a, _ in pairs))}
    return out, summary


def fit_arm(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    fit, evaluate, sc, design, design_sha, records_sha, data, rows = load(args)
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable.")
    records, summary = derive(data, design, args.variant, sc)
    request = {"model": "unixcoder", "variant": summary, "records_sha256": records_sha, "design_sha256": design_sha,
               "seed": sc.SEED, "config": fit.UNIX,
               "model_source": {"repo": fit.REPO, "revision": fit.REVISION, "weights_sha256": fit.WEIGHTS_SHA256},
               "fit_sha256": fit.file_sha(Path(fit.__file__)), "runner_sha256": fit.file_sha(Path(__file__)),
               "versions": {n: version(n) for n in ("numpy", "torch", "transformers", "tokenizers")},
               "python": platform.python_version(), "smoke": args.smoke}
    out = args.out / args.variant
    request_bytes = fit.json_bytes(request)
    request_hash = fit.digest(request_bytes)
    fit.publish(out / "request.json", request_bytes)
    cache = out / f"{args.arm}.json"
    if cache.exists():
        print(f"{args.variant}/{args.arm} already done")
        return
    with tempfile.TemporaryDirectory(prefix="vg-bv2-model-") as stage:
        checkpoint, _ = fit.snapshot_source(args.checkpoint, Path(stage))
        train = design[f"train_{args.arm}"]
        print(f"Fitting unixcoder / {args.variant} / {args.arm} on {len(train)} rows, scoring {len(design['test'])}", flush=True)
        start = time.perf_counter()
        logits = fit.fit_unixcoder(records, train, design["test"], sc.SEED, checkpoint, args.device)
        elapsed = time.perf_counter() - start
    if len(logits) != len(design["test"]) or not all(math.isfinite(v) for v in logits):
        raise ValueError("Invalid logits.")
    bundle = {"request_sha256": request_hash, "arm": args.arm, "logits": logits, "logits_sha256": fit.digest(fit.json_bytes(logits))}
    hardware = torch.cuda.get_device_name(0) if args.device == "cuda" else platform.machine()
    fit.publish(out / f"{args.arm}.time.json", fit.json_bytes({"arm": args.arm, "request_sha256": request_hash,
                "logits_sha256": bundle["logits_sha256"], "wall_seconds": elapsed, "device": args.device, "hardware": hardware,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}), keep_first=True)
    fit.publish(cache, fit.json_bytes(bundle))
    print(f"Wrote {cache} in {elapsed:.0f} s", flush=True)


def macro_interaction(sc, rows, values, draws):
    """Within-commit version of the interaction, weighted like evaluate_cohort's macro within-commit AUC."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    y = np.array([r["label"] for r in rows], dtype=int)
    _, groups = np.unique([r["group"] for r in rows], return_inverse=True)
    _, commit = np.unique([r["commit"] for r in rows], return_inverse=True)
    clusters, scores = [], []
    for idx in np.split(np.argsort(commit, kind="stable"), np.cumsum(np.bincount(commit))[:-1]):
        if len(np.unique(y[idx])) < 2:
            continue
        clusters.append(groups[idx[0]])
        scores.append([roc_auc_score(y[idx], values[idx, j]) for j in range(values.shape[1])])
    if not scores:
        return {"mixed_commits": 0}
    clusters, scores = np.asarray(clusters), np.asarray(scores)
    def effects(w):
        if not w.sum():
            return None
        m = np.average(scores, axis=0, weights=w)
        d = {"delta_raw": m[0] - m[1], "delta_cx": m[2] - m[3], "delta_cx_dao": m[4] - m[5]}
        d["interaction_cx_minus_cx_dao"] = d["delta_cx"] - d["delta_cx_dao"]
        return d
    ng = len(np.unique(groups))
    point = effects(np.ones(len(clusters)))
    series = {k: [] for k in point}
    rng = np.random.default_rng(sc.SEED)
    for _ in range(draws):
        counts = np.bincount(rng.integers(ng, size=ng), minlength=ng)
        e = effects(counts[clusters])
        if e is not None:
            for k, v in e.items():
                series[k].append(v)
    ok = len(set(clusters.tolist())) >= 2
    return {"mixed_commits": int(len(scores)), "mixed_commit_clusters": int(len(set(clusters.tolist()))),
            "metrics": {k: {"point": float(v), "ci95": (np.percentile(series[k], [2.5, 97.5]).tolist()
                                                         if ok and len(series[k]) == draws else None),
                            "valid_draws": len(series[k])} for k, v in point.items()}}


def report(args):
    import numpy as np
    fit, evaluate, sc, design, design_sha, records_sha, data, rows = load(args)
    from variants_run import auc_contrasts
    if fit.file_sha(args.raw_scores) != args.expected_raw_sha256.strip().lower():
        raise ValueError("Raw (N3) scores differ from the locked file.")
    raw = {}
    with args.raw_scores.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            raw[r["id"]] = (float(r["score_exposed"]), float(r["score_control"]))
    cols = [[raw[i][0] for i in design["test"]], [raw[i][1] for i in design["test"]]]
    per_variant = {}
    for variant in VARIANTS:
        req = fit.digest((args.out / variant / "request.json").read_bytes())
        pair = []
        for arm in sc.ARMS:
            b = json.loads((args.out / variant / f"{arm}.json").read_bytes())
            if b["request_sha256"] != req or b["arm"] != arm or fit.digest(fit.json_bytes(b["logits"])) != b["logits_sha256"]:
                raise ValueError(f"Invalid cache {variant}/{arm}")
            pair.append(b["logits"])
        cols += pair
        buf = io.StringIO(newline="")
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["id", "score_exposed", "score_control"])
        w.writerows(zip(design["test"], *pair, strict=True))
        content = buf.getvalue().encode()
        fit.publish(args.out / variant / "scores.csv", content)
        per_variant[variant] = {"scores_sha256": fit.digest(content), "request_sha256": req}
    values = np.column_stack(cols)
    draws = sc.DRAWS if not args.smoke else 20
    masks = {k: [j for j, r in enumerate(rows) if v is None or r["exposed"] == v]
             for k, v in (("all", None), ("exposed", True), ("unexposed", False))}
    result = {"model": "unixcoder", "design_sha256": design_sha, "raw_scores_sha256": args.expected_raw_sha256,
              "order": "raw E,C (N3) | cx E,C | cx_dao E,C", "variants": per_variant,
              "definition": "D = [AUC(E,cx) - AUC(C,cx)] - [AUC(E,cx_dao) - AUC(C,cx_dao)]",
              "cohorts": {}, "per_variant_evaluation": {}}
    for k, ix in masks.items():
        sub = [rows[j] for j in ix]
        result["cohorts"][k] = {"global_auc": auc_contrasts(sub, values[ix], draws=draws, seed=sc.SEED),
                                "within_commit_auc": macro_interaction(sc, sub, values[ix], draws)}
    for j, variant in enumerate(VARIANTS):
        pair = values[:, 2 + 2 * j: 4 + 2 * j]
        result["per_variant_evaluation"][variant] = {k: sc.evaluate_cohort([rows[i] for i in ix], pair[ix], draws)
                                                     for k, ix in masks.items()}
    fit.publish(args.out / "interaction.json", fit.json_bytes(result))
    for k in ("exposed", "all"):
        g = result["cohorts"][k]["global_auc"]["metrics"]
        print(k, {m: (round(g[m]["point"], 4), g[m]["ci95"]) for m in ("delta_raw", "delta_cx", "delta_cx_dao", "interaction_cx_minus_cx_dao")} if g else g)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("fit-arm", "report"))
    for name in ("kit", "records", "design", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--expected-design-sha256", required=True)
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--arm", choices=("exposed", "control"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--raw-scores", type=Path)
    p.add_argument("--expected-raw-sha256", default="")
    p.add_argument("--smoke", type=int, default=0)
    a = p.parse_args()
    a.kit = a.kit.resolve()
    if a.command == "fit-arm":
        if not (a.variant and a.arm):
            p.error("fit-arm needs --variant and --arm")
        fit_arm(a)
    else:
        if not a.raw_scores:
            p.error("report needs --raw-scores")
        report(a)


if __name__ == "__main__":
    main()
