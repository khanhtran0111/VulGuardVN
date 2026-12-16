"""Experiment (2026-11-28): does a frozen code-LLM embedding view raise the prefilter? ("hướng 2")

The LLM layer adds no signal on Devign / ReVeal (pilots 120b, knowledge RAG, self-consistency), so the score can only
move through the prefilter. New view, added the same way as the fine-tuned UniXcoder view (stacking.py):

  embed  Qwen2.5-Coder-0.5B, frozen, mean-pooled hidden states of layers 12/18/24 -> features/qwen05.npy
         (float16 [N, 2688], aligned with records.parquet; resumable chunks)
  probe  cross-fitted logistic probe on train (train_fit + train_dev), SAME folds as the fine-tune cross-fitting:
         out-of-fold logit on train, mean of the K fold probes elsewhere -> features/qwen05_logit.npy.
         C chosen by the out-of-fold AUC on train (test / A / B never used).
  eval   per main rep: stacking logistic regression fitted on train_dev, [s_base, ft] (current prefilter) vs
         [s_base, ft, qwen]; test ROC-AUC (+ paired bootstrap CI of the difference) and test F1 / MCC at the
         threshold of max F1 on B (as the f1B operating point). No model of the main pipeline is changed.

    python -m v2.scripts.run_qwen_view --datasets devign,reveal --stage all
Outputs: artifacts/{ds}/features/qwen05*.npy, artifacts/{ds}/prefilter/qwen_view_eval.json,
artifacts/results/qwen_view_summary.md.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

from ..common import atomic_save_npy, atomic_write_text, dump_json
from ..config import artifacts_dir, dataset_dir, get_logger, load_config, log_run_header, parse_datasets
from ..data.io import load_records

log = get_logger("qwen_view")
MODEL_DIR = "models/qwen2.5-coder-0.5b"
LAYERS = [12, 18, 24]
NAME = "qwen05"
CHUNK = 4096
C_GRID = [0.003, 0.01, 0.03, 0.1]


def fdir(dataset: str):
    return dataset_dir(dataset, "features")


# ---------------------------------------------------------------- embed
def stage_embed(dataset: str) -> None:
    from ..features.qwen import QwenEncoder

    final = fdir(dataset) / f"{NAME}.npy"
    if final.exists():
        log.info("[%s] %s exists - skip", dataset, final.name)
        return
    codes = load_records(dataset, ["code"])["code"].tolist()
    chunk_dir = dataset_dir(dataset, "features", f"{NAME}_chunks")
    encoder = QwenEncoder(MODEL_DIR, LAYERS)
    n_chunks = (len(codes) + CHUNK - 1) // CHUNK
    for index in range(n_chunks):
        path = chunk_dir / f"{index:04d}.npy"
        if path.exists():
            continue
        t0 = time.perf_counter()
        part = codes[index * CHUNK: (index + 1) * CHUNK]
        atomic_save_npy(path, encoder.encode(part, progress_every=1024).astype(np.float16))
        log.info("[%s] chunk %d/%d (%d fn) %.1f fn/s", dataset, index + 1, n_chunks, len(part),
                 len(part) / max(time.perf_counter() - t0, 1e-6))
    merged = np.concatenate([np.load(chunk_dir / f"{i:04d}.npy") for i in range(n_chunks)])
    if len(merged) != len(codes):
        raise RuntimeError(f"[{dataset}] chunks cover {len(merged)} rows, expected {len(codes)}")
    atomic_write_text(fdir(dataset) / f"{NAME}_config.json", json.dumps(encoder.export_config()))
    atomic_save_npy(final, merged)
    for i in range(n_chunks):
        (chunk_dir / f"{i:04d}.npy").unlink(missing_ok=True)
    log.info("[%s] %s saved %s", dataset, final.name, merged.shape)


# ---------------------------------------------------------------- probe
def _fit_predict(x: np.ndarray, y: np.ndarray, fit: np.ndarray, pred: list[np.ndarray], c: float) -> list[np.ndarray]:
    mu, sd = x[fit].mean(0), x[fit].std(0) + 1e-6
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=3000)
    model.fit((x[fit] - mu) / sd, y[fit])
    return [model.decision_function((x[p] - mu) / sd) for p in pred]


def stage_probe(dataset: str) -> None:
    from ..prefilter.finetune import TRAIN_SUBSETS, _assign_folds

    out_path = fdir(dataset) / f"{NAME}_logit.npy"
    if out_path.exists():
        log.info("[%s] %s exists - skip", dataset, out_path.name)
        return
    cfg = load_config("prefilter")["finetune"]
    records = load_records(dataset, ["id", "label", "subset", "pair_id"])
    x = np.load(fdir(dataset) / f"{NAME}.npy").astype(np.float32)
    y = records["label"].to_numpy()
    train = records["subset"].isin(TRAIN_SUBSETS).to_numpy()
    k = int(cfg["folds"])
    folds = _assign_folds(records, train, k, int(cfg["seed"]))          # same folds as the fine-tuned view
    other = np.flatnonzero(~train)
    best = None
    for c in C_GRID:
        oof = np.full(len(y), np.nan)
        others = []
        t0 = time.perf_counter()
        for fold in range(k):
            fit, hold = np.flatnonzero(train & (folds != fold)), np.flatnonzero(folds == fold)
            p_hold, p_other = _fit_predict(x, y, fit, [hold, other], c)
            oof[hold] = p_hold
            others.append(p_other)
        auc = roc_auc_score(y[train], oof[train])
        log.info("[%s] probe C=%g: train out-of-fold AUC %.4f (%.0fs)", dataset, c, auc, time.perf_counter() - t0)
        if best is None or auc > best[0]:
            best = (auc, c, oof, np.mean(others, axis=0))
    auc, c, oof, other_mean = best
    final = oof.copy()
    final[other] = other_mean
    dump_json(fdir(dataset) / f"{NAME}_probe.json", {"C": c, "train_oof_auc": auc, "folds": k, "layers": LAYERS})
    atomic_save_npy(out_path, final.astype(np.float32))
    log.info("[%s] probe C=%g chosen (train OOF AUC %.4f) -> %s", dataset, c, auc, out_path.name)


# ---------------------------------------------------------------- eval
def _f1_threshold(s: np.ndarray, y: np.ndarray) -> float:
    grid = np.quantile(s, np.linspace(0.01, 0.99, 197))
    return float(max(grid, key=lambda t: f1_score(y, (s >= t).astype(int), zero_division=0)))


def _paired_boot(y, a, b, n=2000, seed=0) -> list[float]:
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            diffs.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]


def stage_eval(dataset: str) -> dict:
    from ..prefilter import stacking
    from ..prefilter.finetune import logits_path
    from ..prefilter.train import load_logits
    from .run_p3_prefilter import main_seeds, trained_reps

    cfg = load_config("prefilter")
    records = load_records(dataset, ["id", "label", "subset", "in_main"])
    ft_all = np.load(logits_path(dataset)).astype(float)
    q_all = np.load(fdir(dataset) / f"{NAME}_logit.npy").astype(float)
    n = int(cfg["train"]["seeds_per_rep"])
    per_rep = {}
    for rep in trained_reps(dataset, cfg):
        logits = [load_logits(dataset, stacking.main_tag(rep, cfg), s) for s in main_seeds(rep, n)]
        index = logits[0]["index"]
        s_base = np.stack([l["fus"] for l in logits]).mean(0)
        sub = records.iloc[index].reset_index(drop=True)
        ft, q, y = ft_all[index], q_all[index], sub["label"].to_numpy()
        dev = (sub["subset"] == "train_dev").to_numpy()
        b = ((sub["subset"] == "b") & sub["in_main"]).to_numpy()
        test = ((sub["subset"] == "test") & sub["in_main"]).to_numpy()
        variants = {"current [s_base, ft]": np.column_stack([s_base, ft]),
                    "+ qwen [s_base, ft, qwen]": np.column_stack([s_base, ft, q]),
                    "qwen probe alone": q[:, None]}
        res, scores = {}, {}
        for name, x in variants.items():
            model = LogisticRegression(C=1e4, max_iter=5000).fit(x[dev], y[dev])
            s = model.decision_function(x)
            t = _f1_threshold(s[b], y[b])
            pred = (s[test] >= t).astype(int)
            scores[name] = s[test]
            res[name] = {"test_auc": float(roc_auc_score(y[test], s[test])), "test_f1": float(f1_score(y[test], pred)),
                         "test_mcc": float(matthews_corrcoef(y[test], pred)), "weights": model.coef_[0].round(3).tolist()}
        a, c = scores["current [s_base, ft]"], scores["+ qwen [s_base, ft, qwen]"]
        res["auc_diff"] = float(roc_auc_score(y[test], c) - roc_auc_score(y[test], a))
        res["auc_diff_ci95"] = _paired_boot(y[test], a, c, seed=rep)
        per_rep[str(rep)] = res
        log.info("[%s] rep %d: AUC %.4f -> %.4f (%+.4f [%+.4f, %+.4f]) | F1 %.4f -> %.4f | qwen alone AUC %.4f", dataset,
                 rep, res["current [s_base, ft]"]["test_auc"], res["+ qwen [s_base, ft, qwen]"]["test_auc"],
                 res["auc_diff"], *res["auc_diff_ci95"], res["current [s_base, ft]"]["test_f1"],
                 res["+ qwen [s_base, ft, qwen]"]["test_f1"], res["qwen probe alone"]["test_auc"])
    names = ["current [s_base, ft]", "+ qwen [s_base, ft, qwen]", "qwen probe alone"]
    summary = {name: {m: float(np.mean([r[name][m] for r in per_rep.values()])) for m in ["test_auc", "test_f1", "test_mcc"]}
               for name in names}
    summary["auc_diff"] = float(np.mean([r["auc_diff"] for r in per_rep.values()]))
    summary["auc_diff_ci95_mean"] = [float(np.mean([r["auc_diff_ci95"][i] for r in per_rep.values()])) for i in (0, 1)]
    summary["auc_diff_reps_positive"] = int(sum(r["auc_diff"] > 0 for r in per_rep.values()))
    result = {"dataset": dataset, "probe": json.loads((fdir(dataset) / f"{NAME}_probe.json").read_text()),
              "summary": summary, "per_rep": per_rep}
    dump_json(dataset_dir(dataset, "prefilter") / "qwen_view_eval.json", result)
    return result


def markdown(results: list[dict]) -> str:
    lines = ["# Qwen2.5-Coder-0.5B frozen embedding view (stacked with the current prefilter)", "",
             "Mean over prefilter reps. Stacking fitted on train_dev; F1 / MCC at the max-F1 threshold on B.", "",
             "| dataset | variant | test AUC | test F1 | test MCC |", "|---|---|---|---|---|"]
    for r in results:
        s = r["summary"]
        for name in ["current [s_base, ft]", "+ qwen [s_base, ft, qwen]", "qwen probe alone"]:
            lines.append(f"| {r['dataset']} | {name} | {s[name]['test_auc']:.4f} | {s[name]['test_f1']:.4f} | "
                         f"{s[name]['test_mcc']:.4f} |")
    lines += ["", "| dataset | probe train OOF AUC | AUC diff (+qwen - current) | mean 95% CI | reps with diff > 0 |",
              "|---|---|---|---|---|"]
    for r in results:
        s = r["summary"]
        lines.append(f"| {r['dataset']} | {r['probe']['train_oof_auc']:.4f} | {s['auc_diff']:+.4f} | "
                     f"[{s['auc_diff_ci95_mean'][0]:+.4f}, {s['auc_diff_ci95_mean'][1]:+.4f}] | "
                     f"{s['auc_diff_reps_positive']}/{len(r['per_rep'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default="devign,reveal")
    parser.add_argument("--stage", default="all", choices=["embed", "probe", "eval", "all"])
    args = parser.parse_args()
    log_run_header("run_qwen_view", args, ["prefilter", "datasets"])
    datasets = parse_datasets(args.datasets)
    for dataset in datasets:                     # embed everything first (GPU), then the CPU stages
        if args.stage in {"embed", "all"}:
            stage_embed(dataset)
    results = []
    for dataset in datasets:
        if args.stage in {"probe", "all"}:
            stage_probe(dataset)
        if args.stage in {"eval", "all"}:
            results.append(stage_eval(dataset))
    if results:
        text = markdown(results)
        path = artifacts_dir() / "results" / "qwen_view_summary.md"
        path.write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
