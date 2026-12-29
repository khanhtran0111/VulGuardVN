"""R3b: score extra Big-Vul layout edits on the saved R3 raw checkpoints (no refit).

    plan   (CPU)  count text/token changes, bind inputs and checkpoints, write the lock
    score  (GPU)  one seed: reload the verified raw state with R3 engine.run, score raw + edits
    report (CPU)  paired cluster bootstrap with the R3 analysis functions

The advisor's R3 kit is imported read-only from --kit. Nothing in it is modified.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import layout2  # noqa: E402

R3_LOCK_SHA = "cf9bc6d0cfc1ced18036af856b9f539cf74ebb831edfb5b05a6201c36d6e87c8"
SEEDS = (43, 44)
DRAWS = 2000


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def need(ok, why):
    if not ok:
        raise SystemExit("STOP: " + why)


def jbytes(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False).encode("utf-8")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def import_kit(kit):
    kit = Path(kit).resolve()
    bad = []
    for line in (kit / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, rel = line.split(None, 1)
            if sha_file(kit / rel.lstrip("*")) != h:
                bad.append(rel)
    need(not bad, f"R3 kit differs from its manifest: {bad}")
    sys.path.insert(0, str(kit))
    import study, layout, engine, analysis_r3  # noqa: E401
    from frozen import fit
    return kit, study, layout, engine, analysis_r3, fit


def own_hashes():
    return {"layout2.py": sha_file(HERE / "layout2.py"), "score_layout2.py": sha_file(Path(__file__))}


def load_inputs(a, study):
    records, design, rows = study.load("bigvul", Path(a.data), Path(a.design))
    data, train = study.variant(records, design, "bigvul", "raw")
    return data, design, rows, train


# ---------------------------------------------------------------- plan
def plan(a):
    kit, s, layout, engine, an, fit = import_kit(a.kit)
    need(sha_file(a.r3_lock) == R3_LOCK_SHA, "Wrong R3 Big-Vul lock")
    r3 = json.loads(Path(a.r3_lock).read_bytes())["plan"]
    data, design, rows, train = load_inputs(a, s)
    need(r3["test_order_sha256"] == fit.digest(fit.json_bytes(design["test"])), "Test order differs from R3")
    need({"train_n": len(train), "train_pos": sum(data[i]["target"] for i in train),
          "ordered_slots_sha256": fit.digest(fit.json_bytes(train))} == r3["jobs"]["raw"], "Raw training identity differs")
    T = layout2.make_transforms(layout.audit)
    test = design["test"]
    y = {r["id"]: r["label"] for r in rows}
    counts = {}
    for v, fn in T.items():
        changed = [i for i in test if fn(data[i]["func"]) != data[i]["func"]]
        counts[v] = {"text_changed": len(changed), "positive_changed": sum(y[i] for i in changed)}
    skips = {}
    for i in test:
        r = layout.audit(data[i]["func"])["skip_reason"]
        if r:
            skips[r] = skips.get(r, 0) + 1
    tok = {}
    if a.model:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, src = fit.snapshot_source(Path(a.model), Path(tmp))
            from transformers import AutoTokenizer
            tk = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
            def ids(t):
                return tk(t, truncation=False, padding=False, verbose=False)["input_ids"]
            raw = {i: ids(data[i]["func"]) for i in test}
            never = {i for i in test if len(raw[i]) <= 512}
            for v, fn in T.items():
                ch = pos = 0
                for i in test:
                    t = fn(data[i]["func"])
                    if t == data[i]["func"]:
                        continue
                    e = ids(t)
                    if len(e) > 512:
                        never.discard(i)
                    if e[:512] != raw[i][:512]:
                        ch += 1; pos += y[i]
                tok[v] = {"token_changed": ch, "positive_token_changed": pos}
            tok["never_cut"] = {"n": len(never), "positives": sum(y[i] for i in never)}
    states = {}
    for seed in SEEDS:
        folder = Path(a.n6_runs) / "bigvul" / f"s{seed}" / "raw"
        done = json.loads((folder / "done.json").read_bytes())
        meta_path = folder / "state" / "checkpoint.json"
        need(sha_file(meta_path) == done["checkpoint_meta_sha256"], f"Checkpoint metadata mismatch for {seed}")
        meta = json.loads(meta_path.read_bytes())
        states[str(seed)] = {"checkpoint_json_sha256": done["checkpoint_meta_sha256"],
                             "checkpoint_pt_sha256": meta["sha256"], "checkpoint_pt_bytes": meta["num_bytes"],
                             "n6_raw_scores_sha256": done["scores_sha256"], "n6_done_json_sha256": sha_file(folder / "done.json")}
    lock = {
        "study": "R3b: extra test-only Big-Vul layout edits on the saved R3 raw-control checkpoints (seeds 43, 44). No refit.",
        "created_utc": now(),
        "known_at_lock": [
            "All R2 results (seed 42) and all R3 results for seeds 43/44, including raw-minus-both near 0 and raw-minus-cx +0.206.",
            "Single-feature AUCs on the test anchors: whitespace-only lines 0.777, share of indented body lines 0.825, trailing blanks on code lines 0.507.",
            "Whitespace-only lines in vulnerable test functions are mostly a single space; vulnerable functions rarely have body lines at column 0.",
            "Before this lock, a CPU smoke test scored only the first 16 test anchors (all non-vulnerable) with the seed-43 "
            "checkpoint to check the pipeline. No metric was computed and no other R3b score exists.",
        ],
        "inputs": {"records_sha256": s.SRC["bigvul"][0], "design_sha256": s.SRC["bigvul"][1], "r3_lock_sha256": R3_LOCK_SHA,
                   "kit_manifest_sha256": sha_file(kit / "MANIFEST.sha256"), "engine_sha256": sha_file(kit / "engine.py"),
                   "layout_sha256": sha_file(kit / "layout.py"), "analysis_r3_sha256": sha_file(kit / "analysis_r3.py"),
                   "pretrained_sha256": fit.WEIGHTS_SHA256, "revision": fit.REVISION, **own_hashes()},
        "raw_training": r3["jobs"]["raw"],
        "checkpoints": states,
        "variants": {"wsline": "whitespace-only lines become empty", "dedent": "leading spaces/tabs removed on non-blank lines",
                     "flat": "leading and trailing spaces/tabs removed on every line"},
        "protected_by_layout_audit": skips,
        "text_changes": counts,
        "token_changes_first_512": tok,
        "primary": "ROC-AUC, raw minus flat, all 20,271 anchors, mean of seeds 43 and 44, same weights within seed.",
        "secondary": "raw minus wsline and raw minus dedent; AP and top-5/10% counts; never_cut subset; logit shift by label among token-changed functions.",
        "analysis": {"draws": DRAWS, "bootstrap_seed": 42, "unit": "design group (cluster)", "tie_break": "sha256('42/{id}')",
                     "functions": "R3 analysis_r3._token_checks and _ranking with the R3b variants"},
        "interpretation_rule": "Report every contrast. Sensitivity, not mechanism. No variant is chosen or dropped after scoring.",
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    need(not out.exists(), f"{out} exists; use a new path")
    out.write_bytes(jbytes(lock))
    print(json.dumps({k: lock[k] for k in ("text_changes", "token_changes_first_512", "protected_by_layout_audit")}, indent=1))
    print("Lock", out, "SHA256", sha_file(out))


# ---------------------------------------------------------------- score
def verify_lock(a, kit, fit):
    lock = json.loads(Path(a.lock).read_bytes())
    if a.lock_sha:
        need(sha_file(a.lock) == a.lock_sha, "Lock hash differs from the archived one")
    inp = lock["inputs"]
    need(inp["kit_manifest_sha256"] == sha_file(kit / "MANIFEST.sha256"), "Kit differs from lock")
    for k, v in own_hashes().items():
        need(inp[k] == v, f"{k} differs from lock")
    return lock


def score(a):
    kit, s, layout, engine, an, fit = import_kit(a.kit)
    lock = verify_lock(a, kit, fit)
    seed = a.seed
    state = Path(a.state)
    expect = lock["checkpoints"][str(seed)]
    need(sha_file(state / "checkpoint.json") == expect["checkpoint_json_sha256"], "checkpoint.json differs from lock")
    data, design, rows, train = load_inputs(a, s)
    test = design["test"]
    T = layout2.make_transforms(layout.audit)
    if a.limit:
        original = engine._score
        engine._score = lambda m, t, r, ids, d, v: original(m, t, r, ids[:a.limit], d, v)
        test_rows = rows[:a.limit]
    else:
        test_rows = rows
    import torch
    from importlib.metadata import version
    runtime = dict(python=platform.python_version(), torch=version("torch"), transformers=version("transformers"),
                   tokenizers=version("tokenizers"), numpy=version("numpy"), device=a.device,
                   hardware=torch.cuda.get_device_name(0) if a.device == "cuda" else platform.processor())
    print(f"Seed {seed}: {runtime}", flush=True)
    out = Path(a.out) / f"s{seed}"
    need(not (out / "done.json").exists(), f"{out} already finished")
    out.mkdir(parents=True, exist_ok=True)
    start, t0 = now(), time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint, src = fit.snapshot_source(Path(a.model), Path(tmp))
        scores, info = engine.run(data, train, test, seed, checkpoint, a.device, state, T)
    elapsed = time.monotonic() - t0
    ids = [r["id"] for r in test_rows]
    if not a.limit:
        for v in T:
            ch = [r for r, f in zip(rows, info[v], strict=True) if f["text_changed"]]
            need((len(ch), sum(r["label"] for r in ch)) ==
                 (lock["text_changes"][v]["text_changed"], lock["text_changes"][v]["positive_changed"]),
                 f"CPU/GPU text masks differ for {v}")
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    keys = ["raw", *T]
    fields = ("text_changed", "changed", "length", "cut")
    w.writerow(["id", *keys, *[k + "__" + f for k in keys for f in fields]])
    for n, i in enumerate(ids):
        need(all(math.isfinite(scores[k][n]) for k in keys), "Non-finite score")
        w.writerow([i, *[repr(scores[k][n]) for k in keys], *[int(info[k][n][f]) for k in keys for f in fields]])
    body = buf.getvalue().encode("utf-8")
    (out / "scores.csv").write_bytes(body)
    receipt = dict(seed=seed, lock_sha256=sha_file(a.lock), limit=a.limit, start_utc=start, end_utc=now(),
                   seconds=elapsed, runtime=runtime, scores_sha256=sha_bytes(body), n=len(ids))
    (out / "done.json").write_bytes(jbytes(receipt))
    print(f"Finished seed {seed} in {elapsed:.0f}s. scores sha {receipt['scores_sha256']}", flush=True)


# ---------------------------------------------------------------- report
def read_scores(path, ids, keys):
    rd = csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf-8-sig")))
    sc = {k: [] for k in keys}
    info = {k: [] for k in keys}
    for i, row in zip(ids, rd, strict=True):
        need(row["id"] == str(i), "ID order differs")
        for k in keys:
            sc[k].append(float(row[k]))
            info[k].append(dict(text_changed=bool(int(row[k + "__text_changed"])), changed=bool(int(row[k + "__changed"])),
                                length=int(row[k + "__length"]), cut=bool(int(row[k + "__cut"]))))
    return sc, info


def report(a):
    import numpy as np
    kit, s, layout, engine, an, fit = import_kit(a.kit)
    lock = verify_lock(a, kit, fit)
    design, rows = s.read_design("bigvul", Path(a.design))
    ids = [r["id"] for r in rows]
    keys = ["raw", *layout2.VARIANTS]
    sources, token_info, repro = {}, {}, {}
    for seed in SEEDS:
        folder = Path(a.runs) / f"s{seed}"
        done = json.loads((folder / "done.json").read_bytes())
        need(done["lock_sha256"] == sha_file(a.lock) and not done["limit"], f"Seed {seed} run is not a full run under this lock")
        need(sha_file(folder / "scores.csv") == done["scores_sha256"], "scores.csv altered")
        sc, info = read_scores(folder / "scores.csv", ids, keys)
        sources[seed] = {k: np.asarray(v, dtype=float) for k, v in sc.items()}
        token_info[seed] = info
        if a.n6_runs:
            n6 = Path(a.n6_runs) / "bigvul" / f"s{seed}" / "raw" / "scores.csv"
            need(sha_file(n6) == lock["checkpoints"][str(seed)]["n6_raw_scores_sha256"], "N6 raw scores differ")
            old = np.asarray([float(r["raw"]) for r in csv.DictReader(io.StringIO(n6.read_text(encoding="utf-8-sig")))])
            d = np.abs(old - sources[seed]["raw"])
            repro[str(seed)] = dict(max_abs=float(d.max()), n_exact=int((d == 0).sum()), n=len(d))
    y = np.asarray([r["label"] for r in rows], dtype=int)
    g = np.asarray([str(r["group"]) for r in rows])
    ties = np.asarray([hashlib.sha256(("42/" + str(i)).encode()).hexdigest() for i in ids])
    rep = dict(dataset="bigvul", protocol=dict(study="R3b", draws=a.draws, bootstrap_seed=an.RNG_SEED,
               direction="raw minus variant, same weights within seed", lock_sha256=sha_file(a.lock)),
               cohorts={}, ranking={}, donor={}, token_checks={}, warnings=[], summary=[], raw_reproduction_vs_n6=repro)
    uncut = an._token_checks(rep, token_info, sources, y, layout2.VARIANTS)
    an._ranking(rep, y, g, ties, sources, "all", np.ones(len(y), bool), layout2.VARIANTS, a.draws)
    an._ranking(rep, y, g, ties, sources, "never_cut", uncut, layout2.VARIANTS, a.draws)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_bytes(jbytes(rep))
    (out / "summary.csv").write_text(an.make_csv(rep), encoding="utf-8")
    print("warnings", rep["warnings"])
    print("raw reproduction vs N6", repro)
    for r in rep["summary"]:
        if r["metric"] == "roc_auc":
            print(r["cohort"], r["contrast"], r["aggregation"], round(r["estimate"], 4),
                  [round(x, 4) for x in (r["ci95_low"], r["ci95_high"]) if x is not None])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("plan"); q.set_defaults(func=plan)
    for k in ("--kit", "--data", "--design", "--r3-lock", "--n6-runs", "--out"):
        q.add_argument(k, required=True)
    q.add_argument("--model")
    q = sub.add_parser("score"); q.set_defaults(func=score)
    for k in ("--kit", "--data", "--design", "--model", "--lock", "--state", "--out"):
        q.add_argument(k, required=True)
    q.add_argument("--seed", type=int, choices=SEEDS, required=True)
    q.add_argument("--device", default="cuda")
    q.add_argument("--lock-sha")
    q.add_argument("--limit", type=int, default=0, help="Smoke test only: score the first N anchors")
    q = sub.add_parser("report"); q.set_defaults(func=report)
    for k in ("--kit", "--design", "--lock", "--runs", "--out"):
        q.add_argument(k, required=True)
    q.add_argument("--n6-runs")
    q.add_argument("--lock-sha")
    q.add_argument("--draws", type=int, default=DRAWS)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
