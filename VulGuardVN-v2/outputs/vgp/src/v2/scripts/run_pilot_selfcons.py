"""Pilot: does a self-consistency vote give the LLM layer a signal beyond the prefilter? (2026-11-28)

Run on 2026-11-28 with gpt-oss-20b on OpenRouter: no-go (README §0.3). Since 2026-12-02 it uses the local main model
(llm.yaml `model`, Qwen3.5-4B Q4_K_M on llama-server); the budget is GPU time (--max-hours), not USD.

Last cheap test of the LLM layer on Devign / ReVeal (research report tier 1a). The 120b and knowledge-RAG pilots showed
Pass 2 says "vulnerable" for 90-96% of the functions with a Pass-1 hypothesis, so a single greedy verdict is nearly
constant. Here Pass 2 is sampled K times (temperature T, seed 42+k) and the FRACTION of "vulnerable" votes is used as
a continuous score.

Same selection as the other pilots (A-pool, in_main, the N functions with p_hat nearest theta; never test), frozen
Pass 1 (cache hits), frozen Pass-2 templates with the main-run demo retrieval, same CPG verification. Stages:
sc{k}_neutral / sc{k}_refute (k = 1..K); the main pipeline never reads them.

    python -m v2.scripts.run_pilot_selfcons --dry-run
    python -m v2.scripts.run_pilot_selfcons                 # K=5, T=0.7
    python -m v2.scripts.run_pilot_selfcons --report-only

Scores per function (mode = refute if p_hat >= theta else neutral, as in the main cascade):
  vote_raw  fraction of samples whose LLM verdict is "vulnerable" (before CPG verification)
  vote_cpg  fraction of samples whose CPG-verified decision is 1 (fallback samples ignored)
Criteria, averaged over prefilter reps: S1 AUC of vote_raw or vote_cpg alone > 0.55; S2 CV logistic fusion
[logit p_hat + votes] - p_hat alone >= min gain with bootstrap 2.5% quantile > 0; S3 (vs the greedy main run) fusion
with votes beats fusion with the greedy verdict. PASS = S1 and S2.
Outputs: artifacts/{ds}/pilot/selfcons_{ids.json,decisions.parquet,report.json}, artifacts/results/selfcons_summary.md.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..common import dump_json, loads_or_none
from ..config import artifacts_dir, dataset_dir, get_logger, load_config, log_run_header, parse_datasets
from .run_pilot_120b import DEFAULT_N, bootstrap_gain, cv_auc, selection

log = get_logger("pilot_selfcons")
MODES = ("neutral", "refute")


def sample_stages(k: int) -> dict:
    return {mode: f"sc{k}_{mode}" for mode in MODES}


def estimate_hours(dataset: str, ids: list[str], k_samples: int) -> dict:
    """Wall time of the samples not run yet: the cached greedy Pass-2 latency on the same functions (main model) x 1.2
    (sampled answers can be longer), divided by the server slots; llm.yaml seconds_per_function if nothing is cached."""
    from ..llm.runner import load_index

    cfg = load_config("llm")
    index = load_index(dataset)
    part = index[index["id"].isin(set(ids)) & (index["model"] == cfg["model"])]
    p2 = part[part["stage"].isin(["pass2_neutral", "pass2_refute"])]
    per_sample = (float(p2["latency_s"].fillna(0).sum()) if len(p2)
                  else len(ids) * float(cfg.get("seconds_per_function", 52)) * 0.5 * int(cfg.get("concurrency", 4)))
    todo = [k for k in range(1, k_samples + 1) if not (part["stage"] == f"sc{k}_neutral").any()]
    hours = 1.2 * per_sample * len(todo) / int(cfg.get("concurrency", 4)) / 3600
    return {"functions": len(ids), "greedy_pass2_cached": int(len(p2)), "samples_todo": todo,
            "estimated_hours": round(hours, 2)}


def run_samples(dataset: str, ids: list[str], k_samples: int, temperature: float) -> float:
    from ..llm.runner import LLMLayer

    layer = LLMLayer(dataset)                                   # main model (llm.yaml `model`)
    p1 = layer.pass1(ids)                                       # frozen Pass 1: cache hits
    seed = int(layer.cfg["seed"])
    for k in range(1, k_samples + 1):
        out = layer.pass2(ids, p1, prefix=f"sc{k}", extra_params={"temperature": temperature, "seed": seed + k})
        log.info("[%s] sample %d/%d: %s | LLM time this session %.2f h", dataset, k, k_samples,
                 {s: len(v) for s, v in out.items()}, layer.client.session_seconds / 3600)
    return layer.client.session_seconds / 3600


def decisions(dataset: str, ids: list[str], k_samples: int) -> pd.DataFrame:
    """CPG verification (verify.cpg_decide.decide) of every sample and of the greedy main run (sample 0)."""
    from ..cpg.joern import load_facts
    from ..data.io import load_records
    from ..llm.runner import load_index
    from ..verify.cpg_decide import decide

    refute_no_hyp = int(load_config("decision").get("refute_without_hypothesis", 1))
    stages = {0: {m: f"pass2_{m}" for m in MODES}, **{k: sample_stages(k) for k in range(1, k_samples + 1)}}
    index = load_index(dataset)
    wanted = {"pass1", *[s for st in stages.values() for s in st.values()]}
    entry = {(r.id, r.stage): r for r in index[index["stage"].isin(wanted) & index["id"].isin(set(ids))].itertuples(index=False)}
    facts = load_facts(dataset, set(ids))
    records = load_records(dataset, ["id", "code"]).set_index("id")
    rows = []
    for record_id in ids:
        p1_row = entry.get((record_id, "pass1"))
        p1 = {"parsed": loads_or_none(p1_row.parsed)} if p1_row is not None else None
        n_hyp = len(((p1 or {}).get("parsed") or {}).get("hypotheses") or []) if p1 and p1["parsed"] is not None else np.nan
        for k, st in stages.items():
            for mode in MODES:
                p2_row = entry.get((record_id, st[mode]))
                parsed = loads_or_none(p2_row.parsed) if p2_row is not None else None
                out = decide(mode, p1, {"parsed": parsed} if parsed is not None else None, facts.get(record_id),
                             records.loc[record_id, "code"], refute_no_hyp)
                verdict = (parsed or {}).get("verdict")
                rows.append({"id": record_id, "sample": k, **out, "n_hyp": n_hyp,
                             "raw_vuln": float(verdict == "vulnerable") if verdict else np.nan,
                             "llm_s": float(p2_row.latency_s or 0.0) if p2_row is not None else 0.0})
    return pd.DataFrame(rows)


def per_function(dec: pd.DataFrame, frame: pd.DataFrame, theta: float) -> pd.DataFrame:
    """Votes in the mode the cascade would use for each function (refute if p_hat >= theta)."""
    mode_of = pd.Series(np.where(frame["p_hat"].to_numpy() >= theta, "refute", "neutral"), index=frame["id"])
    d = dec[dec["mode"].to_numpy() == mode_of.reindex(dec["id"]).to_numpy()]
    samples = d[d["sample"] > 0]
    cpg = samples.assign(dv=np.where(samples["fallback"] == 1, np.nan, samples["d"].astype(float)))
    out = pd.DataFrame({
        "vote_raw": samples.groupby("id")["raw_vuln"].mean(),
        "vote_cpg": cpg.groupby("id")["dv"].mean(),
        "n_raw": samples.groupby("id")["raw_vuln"].count(),
    })
    greedy = d[d["sample"] == 0].set_index("id")
    out["greedy_raw"] = greedy["raw_vuln"]
    out["greedy_cpg"] = np.where(greedy["fallback"] == 1, np.nan, greedy["d"].astype(float))
    out["n_hyp"] = greedy["n_hyp"]
    return out


def features(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    p = np.clip(frame["p_hat"].to_numpy(dtype=float), 1e-4, 1 - 1e-4)
    parts = [np.log(p / (1 - p))]
    for col in cols:
        v = frame[col].to_numpy(dtype=float)
        parts += [np.nan_to_num(v, nan=0.0), np.isnan(v).astype(float)]
    x = np.column_stack(parts)
    keep = x.std(0) > 0
    keep[0] = True
    x = x[:, keep]
    return (x - x.mean(0)) / (x.std(0) + 1e-9)


def auc_alone(y: np.ndarray, v: np.ndarray) -> float:
    ok = ~np.isnan(v)
    return float(roc_auc_score(y[ok], v[ok])) if ok.sum() > 10 and len(set(y[ok])) > 1 else np.nan


def evaluate_rep(frame: pd.DataFrame, theta: float, cv_repeats: int, n_boot: int, seed: int) -> dict:
    y = frame["label"].to_numpy().astype(int)
    pf_wrong = frame["d_pf"].to_numpy().astype(int) != y
    base = cv_auc(features(frame, []), y, cv_repeats, seed)
    greedy = cv_auc(features(frame, ["greedy_raw", "greedy_cpg", "n_hyp"]), y, cv_repeats, seed)
    votes = cv_auc(features(frame, ["vote_raw", "vote_cpg", "n_hyp"]), y, cv_repeats, seed)
    majority = np.where(np.isnan(frame["vote_cpg"]), frame["d_pf"], (frame["vote_cpg"] >= 0.5).astype(int)).astype(int)
    vote = frame["vote_raw"].to_numpy(dtype=float)
    return {
        "n": int(len(y)), "positives": int(y.sum()), "prefilter_wrong": int(pf_wrong.sum()),
        "auc_p_hat": float(roc_auc_score(y, frame["p_hat"])),
        "auc_vote_raw_alone": auc_alone(y, vote), "auc_vote_cpg_alone": auc_alone(y, frame["vote_cpg"].to_numpy(dtype=float)),
        "vote_raw_mean": float(np.nanmean(vote)),
        "vote_raw_unanimous": float(np.nanmean((vote == 0) | (vote == 1))),          # all K samples agree
        "majority_acc_where_prefilter_wrong": float((majority[pf_wrong] == y[pf_wrong]).mean()) if pf_wrong.any() else np.nan,
        "auc_p_hat_cv": float(roc_auc_score(y, base)), "auc_fusion_greedy_cv": float(roc_auc_score(y, greedy)),
        "auc_fusion_votes_cv": float(roc_auc_score(y, votes)),
        "gain_votes": float(roc_auc_score(y, votes) - roc_auc_score(y, base)),
        "gain_votes_ci95": bootstrap_gain(y, base, votes, n_boot, seed),
        "votes_minus_greedy": float(roc_auc_score(y, votes) - roc_auc_score(y, greedy)),
        "votes_minus_greedy_ci95": bootstrap_gain(y, greedy, votes, n_boot, seed),
    }


def report(dataset: str, sel: dict, args) -> dict:
    ids = sel["ids"]
    dec = decisions(dataset, ids, args.k)
    out_dir = dataset_dir(dataset, "pilot")
    dec.to_parquet(out_dir / "selfcons_decisions.parquet", index=False)
    router, ops = sel["router"], sel["ops"]
    per_rep = {}
    for rep in sorted(router["rep"].unique(), key=int):
        part = router[(router["rep"] == rep) & router["id"].isin(set(ids))][["id", "label", "p_hat", "d_pf"]]
        theta = float(ops[rep][sel["op"]]["theta"])
        frame = part.merge(per_function(dec, part, theta), left_on="id", right_index=True, how="left").reset_index(drop=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            per_rep[rep] = evaluate_rep(frame, theta, args.cv_repeats, args.bootstrap, int(rep))
    keys = [k for k, v in next(iter(per_rep.values())).items() if not isinstance(v, list)]
    summary = {k: float(np.nanmean([r[k] for r in per_rep.values()])) for k in keys}
    for k in ["gain_votes_ci95", "votes_minus_greedy_ci95"]:
        summary[k] = [float(np.mean([r[k][i] for r in per_rep.values()])) for i in (0, 1)]
    s1 = max(summary["auc_vote_raw_alone"], summary["auc_vote_cpg_alone"]) > 0.55
    s2 = summary["gain_votes"] >= args.min_auc_gain and summary["gain_votes_ci95"][0] > 0
    s3 = summary["votes_minus_greedy"] > 0 and summary["votes_minus_greedy_ci95"][0] > 0
    samples = dec[dec["sample"] > 0]
    result = {"dataset": dataset, "k": args.k, "temperature": args.temperature, "n_functions": len(ids),
              "selection": {k: v for k, v in sel.items() if k not in {"ids", "router", "ops"}},
              "model": load_config("llm")["model"], "llm_hours_samples": float(samples["llm_s"].sum()) / 3600,
              "summary_mean_over_reps": summary,
              "verdict": {"S1_vote_auc_alone_gt_0.55": bool(s1), f"S2_fusion_gain_ge_{args.min_auc_gain}_ci_low_gt_0": bool(s2),
                          "S3_votes_beat_greedy_ci_low_gt_0": bool(s3), "PASS": bool(s1 and s2)},
              "per_rep": per_rep}
    dump_json(out_dir / "selfcons_report.json", result)
    return result


def markdown(results: list[dict]) -> str:
    r0 = results[0]
    lines = [f"# Pilot self-consistency ({r0['model']}, K={r0['k']}, T={r0['temperature']}, A-pool functions nearest theta)", "",
             "Mean over prefilter reps. vote = fraction of 'vulnerable' among the K Pass-2 samples in the cascade's mode "
             "(raw LLM verdict / CPG-verified). Fusion = repeated 5-fold CV logistic regression on logit p_hat + features.", "",
             "| dataset | n | PF wrong | AUC p_hat | AUC vote raw | AUC vote CPG | mean vote | unanimous | majority acc PF wrong | "
             "AUC fusion greedy | AUC fusion votes | gain vs p_hat [95% CI] | votes - greedy [95% CI] |", "|" + "---|" * 13]
    for r in results:
        s = r["summary_mean_over_reps"]
        g, h = s["gain_votes_ci95"], s["votes_minus_greedy_ci95"]
        lines.append(f"| {r['dataset']} | {r['n_functions']} | {s['prefilter_wrong']:.0f} | {s['auc_p_hat']:.3f} | "
                     f"{s['auc_vote_raw_alone']:.3f} | {s['auc_vote_cpg_alone']:.3f} | {s['vote_raw_mean']:.2f} | "
                     f"{s['vote_raw_unanimous']:.2f} | {s['majority_acc_where_prefilter_wrong']:.3f} | "
                     f"{s['auc_fusion_greedy_cv']:.3f} | {s['auc_fusion_votes_cv']:.3f} | {s['gain_votes']:+.3f} "
                     f"[{g[0]:+.3f}, {g[1]:+.3f}] | {s['votes_minus_greedy']:+.3f} [{h[0]:+.3f}, {h[1]:+.3f}] |")
    lines += ["", "| dataset | S1 | S2 | S3 | PASS | LLM time (h, summed latency) |", "|---|---|---|---|---|---|"]
    for r in results:
        v = list(r["verdict"].values())
        lines.append(f"| {r['dataset']} | {v[0]} | {v[1]} | {v[2]} | **{v[3]}** | {r['llm_hours_samples']:.2f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default="devign,reveal")
    parser.add_argument("--n", type=int, default=None, help="functions per dataset (default 300; ReVeal 500)")
    parser.add_argument("--rep", default="1", help="prefilter rep used to pick the functions nearest theta")
    parser.add_argument("--k", type=int, default=5, help="Pass-2 samples per function and mode")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-hours", type=float, default=8.0, help="refuse to start if the estimate exceeds this")
    parser.add_argument("--min-auc-gain", type=float, default=0.02)
    parser.add_argument("--cv-repeats", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    log_run_header("run_pilot_selfcons", args, ["llm", "decision", "experiments"])
    from ..llm.runner import check_frozen

    if not (args.dry_run or args.report_only):
        check_frozen(["pass1", "pass2_neutral", "pass2_refute"])     # frozen prompts, for the configured model
    op = str(load_config("experiments")["main"]["operating_point"])
    datasets = parse_datasets(args.datasets)
    selections, estimates = {}, {}
    for dataset in datasets:
        sel = selection(dataset, op, args.rep, args.n or DEFAULT_N.get(dataset, 300))
        selections[dataset] = sel
        dump_json(dataset_dir(dataset, "pilot") / "selfcons_ids.json",
                  {"ids": sel["ids"], **{k: v for k, v in sel.items() if k not in {"ids", "router", "ops"}}})
        estimates[dataset] = estimate_hours(dataset, sel["ids"], args.k)
        log.info("[%s] %d functions nearest theta=%.3f, %d positives | %s", dataset, len(sel["ids"]), sel["theta"],
                 sel["positives"], estimates[dataset])
    total = sum(e["estimated_hours"] for e in estimates.values())
    log.info("estimated LLM time: %.2f h (max-hours %.1f)", total, args.max_hours)
    if args.dry_run:
        return
    if not args.report_only:
        if total > args.max_hours:
            raise SystemExit(f"estimated {total:.2f} h > --max-hours {args.max_hours}")
        for dataset in datasets:
            run_samples(dataset, selections[dataset]["ids"], args.k, args.temperature)
    results = [report(d, selections[d], args) for d in datasets]
    text = markdown(results)
    path = artifacts_dir() / "results" / "selfcons_summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text)
    log.info("written %s", path)


if __name__ == "__main__":
    main()
