"""Big-Vul one-donor pilot with UniXcoder.

Same locked design, fit and evaluation code as the advisor's CPU score (bigvul/score_cpu.py), with
base/fit.py:fit_unixcoder (pilot UNIX config, pinned pretrained checkpoint) in place of fit_tfidf.
Each arm runs in its own process (one GPU each); `report` assembles scores and the paired report.

  python score_gpu_bigvul.py fit-arm --kit KIT --records records.csv --design design.json \
      --expected-design-sha256 SHA --checkpoint SNAPSHOT_DIR --arm exposed --out OUT
  python score_gpu_bigvul.py report  --kit KIT --records records.csv --design design.json \
      --expected-design-sha256 SHA --out OUT
"""
import argparse
import csv
import gc
import io
import json
import math
import os
import platform
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path


def load(args):
    sys.path.insert(0, str(args.kit))
    from base import evaluate, fit
    from bigvul import score_cpu as sc
    design = json.loads(args.design.read_bytes())
    if design["schema"] != 1 or design["dataset"] != "Big-Vul":
        raise ValueError("Expected Big-Vul design schema 1.")
    if design["near_check"]["status"] != "complete_map_supplied" or not design["feasibility"]["model_preflight_ok"]:
        raise ValueError("Design is not the complete, preflight-approved design.")
    design_sha = fit.file_sha(args.design)
    if design_sha != args.expected_design_sha256.strip().lower():
        raise ValueError("design.json differs from the locked design.")
    records_sha = fit.file_sha(args.records)
    if records_sha != design["records_sha256"]:
        raise ValueError("records.csv digest differs from the locked design.")
    wanted = set(design["test"]) | set(design["train_exposed"]) | set(design["train_control"])
    data = sc.read_records(args.records, wanted)
    rows = sc.validate(design, data)
    if args.smoke:
        # CPU smoke test only: tiny prefixes, never used for results.
        design = dict(design, test=design["test"][:args.smoke], train_exposed=design["train_exposed"][:args.smoke],
                      train_control=design["train_control"][:args.smoke])
        rows = rows[:args.smoke]
    return fit, evaluate, sc, design, design_sha, records_sha, data, rows


def request_for(args, fit, evaluate, sc, design_sha, records_sha):
    return {"model": "unixcoder", "records_sha256": records_sha, "design_sha256": design_sha, "seed": sc.SEED,
            "protocol_sha256": fit.file_sha(args.kit / "bigvul/protocol.json"), "config": fit.UNIX,
            "model_source": {"repo": fit.REPO, "revision": fit.REVISION, "weights_sha256": fit.WEIGHTS_SHA256},
            "fit_sha256": fit.file_sha(Path(fit.__file__)), "score_code_sha256": fit.file_sha(Path(sc.__file__)),
            "rank_code_sha256": fit.file_sha(Path(evaluate.__file__)), "runner_sha256": fit.file_sha(Path(__file__)),
            "versions": {n: version(n) for n in ("numpy", "torch", "transformers", "tokenizers", "scikit-learn")},
            "python": platform.python_version(), "bootstrap_draws": sc.DRAWS, "smoke": args.smoke}


def fit_arm(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    fit, evaluate, sc, design, design_sha, records_sha, data, rows = load(args)
    import torch
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use a GPU session (or --device cpu for a smoke test).")
    request = request_for(args, fit, evaluate, sc, design_sha, records_sha)
    request_bytes = fit.json_bytes(request)
    request_hash = fit.digest(request_bytes)
    fit.publish(args.out / "request.json", request_bytes)
    cache = args.out / f"{args.arm}.json"
    if cache.exists():
        print(f"{args.arm} already done: {cache}")
        return
    with tempfile.TemporaryDirectory(prefix="vg-bv-model-") as stage:
        checkpoint, _ = fit.snapshot_source(args.checkpoint, Path(stage))   # verifies the pinned weights
        train = design[f"train_{args.arm}"]
        print(f"Fitting unixcoder / {args.arm} on {len(train)} rows, scoring {len(design['test'])}", flush=True)
        start = time.perf_counter()
        logits = fit.fit_unixcoder(data, train, design["test"], sc.SEED, checkpoint, device)
        elapsed = time.perf_counter() - start
    gc.collect()
    if not all(math.isfinite(v) for v in logits) or len(logits) != len(design["test"]):
        raise ValueError("Invalid logits.")
    bundle = {"request_sha256": request_hash, "arm": args.arm, "logits": logits,
              "logits_sha256": fit.digest(fit.json_bytes(logits))}
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else platform.machine()
    fit.publish(args.out / f"{args.arm}.time.json", fit.json_bytes(
        {"arm": args.arm, "request_sha256": request_hash, "logits_sha256": bundle["logits_sha256"],
         "wall_seconds": elapsed, "device": device, "hardware": hardware,
         "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}), keep_first=True)
    fit.publish(cache, fit.json_bytes(bundle))
    print(f"Wrote {cache} in {elapsed:.0f} s", flush=True)


def report(args):
    import numpy as np
    fit, evaluate, sc, design, design_sha, records_sha, data, rows = load(args)
    request_bytes = (args.out / "request.json").read_bytes()
    request_hash = fit.digest(request_bytes)
    request = json.loads(request_bytes)
    if request["design_sha256"] != design_sha or request["records_sha256"] != records_sha or request["smoke"] != args.smoke:
        raise ValueError("request.json does not match this design/records/smoke setting.")
    columns = []
    for arm in sc.ARMS:
        stored = json.loads((args.out / f"{arm}.json").read_bytes())
        logits = stored["logits"]
        if (stored["request_sha256"] != request_hash or stored["arm"] != arm
                or fit.digest(fit.json_bytes(logits)) != stored["logits_sha256"] or len(logits) != len(rows)):
            raise ValueError(f"Invalid cached {arm} arm.")
        columns.append(logits)
    scores = np.column_stack(columns)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "score_exposed", "score_control"])
    writer.writerows(zip(design["test"], *columns, strict=True))
    content = buf.getvalue().encode()
    fit.publish(args.out / "scores.csv", content)
    masks = {k: [j for j, r in enumerate(rows) if value is None or r["exposed"] == value]
             for k, value in (("all", None), ("exposed", True), ("unexposed", False))}
    timing = {arm: json.loads((args.out / f"{arm}.time.json").read_bytes()) for arm in sc.ARMS}
    result = {"model": "UniXcoder (pretrained unixcoder-base-nine, base/fit.py UNIX config, seed 42)",
              "model_inputs": "pre-change code only", "request_sha256": request_hash,
              "scores_sha256": fit.digest(content), "near_check": design["near_check"], "threshold_selection": "none",
              "delta": "exposed minus control",
              "interval": "Paired cluster percentile interval, conditional on these fitted arms (same code as bigvul/score_cpu.py).",
              "within_commit": "Arithmetic mean of one ROC-AUC per mixed-label test commit (bigvul/score_cpu.py).",
              "donor_copy": sc.donor_baseline(rows), "exploratory_rank_strata": sc.rank_strata(rows, scores),
              "timing": {arm: {k: t[k] for k in ("wall_seconds", "device", "hardware", "cuda_visible_devices")} for arm, t in timing.items()},
              "cohorts": {k: sc.evaluate_cohort([rows[j] for j in ix], scores[ix], sc.DRAWS if not args.smoke else 20)
                          for k, ix in masks.items()}}
    fit.publish(args.out / "report.json", fit.json_bytes(result))
    m = result["cohorts"]["all"]["metrics"]
    for key in ("roc_auc", "macro_within_mixed_commit_auc"):
        print(key, m.get(key))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("fit-arm", "report"))
    p.add_argument("--kit", type=Path, required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--expected-design-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=("exposed", "control"))
    p.add_argument("--checkpoint", type=Path, help="Pinned snapshot dir; omit to download the pinned revision")
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", type=int, default=0, help="Testing only: truncate to N rows")
    a = p.parse_args()
    a.kit = a.kit.resolve()
    if a.command == "fit-arm":
        if not a.arm:
            p.error("--arm is required for fit-arm")
        fit_arm(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
