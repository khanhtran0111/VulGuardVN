"""Apply a saved router to fresh main/auxiliary IDs without training or reading labels for routing."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from route_offline import binary, evaluate, finite, score, selected


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="run.json from route_offline.py")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="fresh per-ID decisions CSV")
    parser.add_argument("--plan-only", action="store_true", help="emit pre-call route flags only, z optional")
    parser.add_argument("--evaluate-dir", type=Path, help="optional full evaluation on declared MAIN test population with labels and complete verifier logs")
    args = parser.parse_args()
    if args.output.exists() or (args.evaluate_dir is not None and args.evaluate_dir.exists() and any(args.evaluate_dir.iterdir())):
        parser.error("select a new output CSV and an empty or new evaluation directory")
    if args.plan_only and args.evaluate_dir:
        parser.error("--plan-only cannot be used with --evaluate-dir")
    model_bytes = args.model.read_bytes()
    model = json.loads(model_bytes)
    if model.get("format_version") != 1:
        raise ValueError("unsupported run.json format; freeze using this package version")
    cfg = SimpleNamespace(**model["args"])
    rates = {(row["mode"], row["bin"]): row["rates"] for row in model["signal_rates_by_y0_y1_and_z0_z1_abstain"]}
    channel = np.asarray(model["fit_probability_bin_edges"]), rates, None
    dev_ids, dev_groups = (set(model["development_"+key+"_sha256"]) for key in ("id","group"))
    with args.input.open(encoding="utf-8-sig", newline="") as file:
        source = csv.DictReader(file)
        fields = set(source.fieldnames or ())
        if len(fields) != len(source.fieldnames or ()):
            raise ValueError("duplicate column name")
        required = {"id", "group", "p"}
        if not args.plan_only:
            required.add("z")
        if args.evaluate_dir:
            required.add("y")
            if ("old_route" in fields) != ("old_pred" in fields):
                raise ValueError("provide both old_route and old_pred")
        if required - fields:
            raise ValueError(f"missing columns: {sorted(required-fields)}")
        rows, seen = [], set()
        for number, row in enumerate(source, 2):
            try:
                uid, gid = (row[k].strip() for k in ("id","group"))
                if not gid or not uid or uid in seen:
                    raise ValueError("missing group/ID or repeated ID")
                if digest(uid) in dev_ids or digest(gid) in dev_groups:
                    raise ValueError("ID or group overlaps the fit/guard populations")
                seen.add(uid)
                p = finite(row["p"], "p")
                if not 0 <= p <= 1:
                    raise ValueError("p outside [0,1]")
                entry = {"id": uid, "group": gid, "p": p, "mode": row.get("mode", "main").strip(),
                         "skip": binary(row.get("skip", "0").strip(), "skip")}
                raw = "" if args.plan_only else (row.get("z") or "").strip()
                if raw not in ("", "abstain", "0", "1"):
                    raise ValueError("z must be 0, 1, observed abstain or blank for uncalled IDs")
                entry["available"] = raw != ""
                entry["z"] = int(raw) if raw in ("0", "1") else 2
                if args.evaluate_dir:
                    if not entry["available"]:
                        raise ValueError("evaluation requires complete verifier outcomes")
                    for k in ("y", "old_route", "old_pred", "b1_pred"):
                        if k in fields:
                            entry[k] = binary(row[k].strip(), k)
                    entry["cost"] = finite(row["unit_cost"], "unit_cost") if "unit_cost" in fields else cfg.call_cost
                    if "unit_cost" in fields and (cfg.max_unit_cost is None or not 0 <= entry["cost"] <= cfg.max_unit_cost):
                        raise ValueError("actual unit_cost outside predeclared range or no range frozen")
                rows.append(entry)
            except (AttributeError, ValueError, TypeError) as exc:
                raise ValueError(f"row {number}: {exc}") from exc
    if not rows:
        raise ValueError("fresh CSV is empty")
    rows.sort(key=lambda r: r["id"])
    data = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    gain, fused = score(data, channel, cfg.ratio)
    proposed = selected(data, gain-cfg.call_cost, model["cutoff_net_voi_and_hash"], cfg.seed)
    guards = model["guard"]
    policies = {key+"_voi_fusion": proposed & bool(guards[key+"_open"]) for key in ("point","lcb")}
    needs = policies["point_voi_fusion"] | policies["lcb_voi_fusion"]
    if not args.plan_only and np.any(needs & ~data["available"]):
        raise ValueError("missing z for an ID selected by a policy; collect verdict, or run --plan-only")
    pf = (data["p"] >= 1/(1+cfg.ratio)).astype(int)
    base = np.where(data["skip"]==1, 0, pf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        header = ["id","group","gross_voi","pf_only","pf_skip","point_voi_fusion_routed","lcb_voi_fusion_routed"]
        if not args.plan_only:
            header.extend(["point_voi_fusion","lcb_voi_fusion"])
        w.writerow(header)
        for i, row in enumerate(rows):
            route = [int(mask[i]) for mask in policies.values()]
            values = [row["id"],row["group"],gain[i],int(pf[i]),int(base[i]),*route]
            if not args.plan_only:
                values.extend(int(fused[i]) if flag else int(base[i]) for flag in route)
            w.writerow(values)
    if args.evaluate_dir:
        args.evaluate_dir.mkdir(parents=True, exist_ok=True)
        cfg.out = args.evaluate_dir
        evaluate(data, gain, fused, proposed, guards, cfg)
        provenance = {"model_sha256": hashlib.sha256(model_bytes).hexdigest(),
                      "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                      "rows": len(rows), "test_groups": len(set(data["group"]))}
        (args.evaluate_dir/"frozen_evaluation.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"wrote {args.output} ({len(rows)} IDs)")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc))
