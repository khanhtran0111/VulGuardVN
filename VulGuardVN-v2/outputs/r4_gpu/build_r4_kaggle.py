"""Build the R4 Kaggle kit: dataset zip (advisor's Journal_R4 kit unchanged + training code) and notebooks.

    python build_r4_kaggle.py timing      # VG_R4_DATASET.zip + N8 timing notebook
    python build_r4_kaggle.py main        # after freeze: VG_R4_PLAN.zip (plan, settings, code) + N9 notebook
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
O = HERE.parent
KIT = O / "advisor_kits/VulGuardVN_Journal_R4/Journal_R4"
UP = O / "r4_kaggle_upload"
REV = "3b0952feddeffad0063f274080e3c23d75e7eb39"


def nb(cells):
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s,
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


FIND = f'''import hashlib, json, os, subprocess, sys, time, shutil
from pathlib import Path

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

INP = Path("/kaggle/input")
FUNC = next(p for p in INP.rglob("function.json")
            if sha(p) == "0a3b2d561dc6280e53795886ede727d0045c016d083905ba3e9ce384a7eab246")
PLANFILE = next(p for p in INP.rglob("train_test_ids.json")
                if sha(p) == "9a1f6d71d6909c48ae01fd99a62e49574b6a7e5ea0fe6629f2cab435d714e79e")
KIT = PLANFILE.parents[1]                      # .../Journal_R4
TRAIN = next(INP.rglob("r4_train.py"))
print("function.json", FUNC); print("kit", KIT); print("trainer", TRAIN, sha(TRAIN))

from huggingface_hub import snapshot_download
MODEL = snapshot_download("microsoft/codebert-base", revision="{REV}",
                          allow_patterns=["config.json", "merges.txt", "vocab.json", "pytorch_model.bin",
                                          "special_tokens_map.json", "tokenizer_config.json"])
print("model", MODEL)
import torch, transformers
print("GPUs", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
      "torch", torch.__version__, "transformers", transformers.__version__)
'''


def timing():
    UP.mkdir(exist_ok=True)
    (UP / "notebooks").mkdir(exist_ok=True)
    z = UP / "VG_R4_DATASET.zip"
    z.unlink(missing_ok=True)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(KIT.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                zf.write(p, "Journal_R4/" + p.relative_to(KIT).as_posix())
        zf.write(HERE / "code/r4_train.py", "code/r4_train.py")
        for p in sorted((HERE / "reference").iterdir()):
            zf.write(p, "reference_codexglue_ac74a628/" + p.name)
    run_cell = '''# Timing only: one epoch of codebert_full_123456 on both GPUs. No validation accuracy and no test scoring.
# One validation pass is timed and discarded. The run is not reused.
OUT = Path("/kaggle/working/timing")
def timing_run(accum):
    cmd = [sys.executable, str(TRAIN), "--kit", str(KIT), "--functions", str(FUNC), "--model", MODEL,
           "--run", "codebert_full_123456", "--scores", str(OUT / f"accum{accum}"), "--tmp", "/kaggle/tmp/r4",
           "--grad-accum", str(accum), "--timing-only"]
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-3000:]); print(r.stderr[-3000:])
    return r.returncode, time.time() - t

code, wall = timing_run(1)
ACCUM = 1
if code != 0:
    print("Global batch 32 over 2 GPUs failed (see error above); retrying with gradient accumulation 2")
    ACCUM = 2
    code, wall = timing_run(2)
assert code == 0, "timing run failed"
print("process wall seconds", round(wall))
'''
    est_cell = '''T = json.loads((OUT / f"accum{ACCUM}" / "codebert_full_123456" / "timing.json").read_text())
ep = T["epochs"][0]["train_seconds"]; val = T["valid_scoring_seconds_2732"]; n_gpu = T["n_gpu"]
N = {"full": 21854, "matched": 12896, "clean": 12896}
def run_hours(arm):   # 5 epochs + 5 validation passes + up to 2 test passes (test ~ valid size) + 10 min start-up
    return (5 * ep * N[arm] / N["full"] + 7 * val + 600) / 3600
tiers = {"first3": ["full", "matched", "clean"],
         "core7": ["full", "matched", "clean"] + ["matched", "clean"] * 2,
         "plus9": ["full", "matched", "clean"] + ["matched", "clean"] * 2 + ["full"] * 2}
est = {k: dict(wall_hours=round(sum(run_hours(a) for a in v), 2),
               t4_gpu_hours=round(n_gpu * sum(run_hours(a) for a in v), 2)) for k, v in tiers.items()}
report = dict(epoch_full_train_seconds=ep, valid_scoring_seconds=val, n_gpu=n_gpu, grad_accum=ACCUM,
              micro_batch=T["micro_batch"], updates_per_epoch=T["updates_per_epoch"],
              max_memory_gb=T["epochs"][0]["max_memory_gb"], versions=T["versions"], gpu=T["gpu"],
              estimate=est, note="Timing only, seed 123456 full arm, one epoch; not reused; no test scores.")
(OUT / "r4_timing_estimate.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
shutil.make_archive("/kaggle/working/R4_TIMING", "zip", OUT)
'''
    cells = [("markdown", "# R4 · CodeBERT timing (N8)\nOne epoch of `codebert_full_123456` on T4 x2, to estimate "
              "GPU-hours before the R4 lock. No validation accuracy, no test scoring, the run is not reused.\n"
              "Inputs: `vg-r4` (this kit) and `vg-r2` (function.json). Internet On."),
             ("code", FIND), ("code", run_cell), ("code", est_cell)]
    (UP / "notebooks/N8_R4_timing_GPU.ipynb").write_text(json.dumps(nb(cells), indent=1), encoding="utf-8")
    print("wrote", z, UP / "notebooks/N8_R4_timing_GPU.ipynb")


def main_kit():
    plan = HERE / "lock"
    assert (plan / "plan" / "lock.json").is_file(), "freeze first"
    z = UP / "VG_R4_PLAN.zip"
    z.unlink(missing_ok=True)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(plan.rglob("*")):
            if p.is_file():
                zf.write(p, "R4_PLAN/" + p.relative_to(plan).as_posix())
    run_cell = '''LOCKDIR = next(p.parent for p in INP.rglob("lock.json") if p.parent.name == "plan" and "R4_PLAN" in str(p))
SETTINGS = LOCKDIR.parent / "settings.json"
SOURCE = LOCKDIR.parent / "source" / "r4_train.py"
assert sha(SOURCE) == sha(TRAIN)
import csv
RUNS = [r["run"] for r in csv.DictReader(open(LOCKDIR / "runs.csv"))]
ONLY = os.environ.get("R4_RUNS")            # optional comma list to split the work over sessions
if ONLY:
    RUNS = [r for r in RUNS if r in ONLY.split(",")]
SCORES = Path("/kaggle/working/scores")
ACCUM = json.loads(SETTINGS.read_text())["batch_policy"].split("grad_accum=")[1].split()[0].strip(";,.")
for run in RUNS:
    if (SCORES / run / "receipt.json").exists():
        print("skip", run); continue
    cmd = [sys.executable, str(SOURCE), "--kit", str(KIT), "--functions", str(FUNC), "--model", MODEL,
           "--run", run, "--scores", str(SCORES), "--lock", str(LOCKDIR), "--config", str(SETTINGS),
           "--source", str(SOURCE), "--tmp", "/kaggle/tmp/r4", "--grad-accum", ACCUM]
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    (SCORES / run).mkdir(parents=True, exist_ok=True)
    (SCORES / run / "train.log").write_text(r.stdout + "\\n--- stderr ---\\n" + r.stderr)
    print(run, "exit", r.returncode, "minutes", round((time.time() - t) / 60, 1)); print(r.stdout[-800:])
    assert r.returncode == 0, r.stderr[-3000:]
'''
    rep_cell = '''done = [r for r in csv.DictReader(open(LOCKDIR / "runs.csv")) if (SCORES / r["run"] / "receipt.json").exists()]
if len(done) == sum(1 for _ in csv.DictReader(open(LOCKDIR / "runs.csv"))):
    r = subprocess.run([sys.executable, "-B", str(KIT / "R4" / "r4.py"), "report", "--functions", str(FUNC),
                        "--config", str(SETTINGS), "--source", str(SOURCE), "--lock", str(LOCKDIR),
                        "--scores", str(SCORES), "--out", "/kaggle/working/report"],
                       capture_output=True, text=True, cwd=KIT / "R4")
    print(r.stdout[-4000:]); print(r.stderr[-2000:])
else:
    print("runs complete:", len(done), "- report after all locked runs")
shutil.make_archive("/kaggle/working/GUI_THAY_R4_GPU", "zip", "/kaggle/working",
                    [p for p in ("scores", "report") if Path("/kaggle/working", p).exists()][0])
'''
    rep_cell = rep_cell.replace('''shutil.make_archive("/kaggle/working/GUI_THAY_R4_GPU", "zip", "/kaggle/working",
                    [p for p in ("scores", "report") if Path("/kaggle/working", p).exists()][0])''',
                                '''import zipfile
with zipfile.ZipFile("/kaggle/working/GUI_THAY_R4_GPU.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for base in ("scores", "report"):
        for p in Path("/kaggle/working", base).rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to("/kaggle/working"))
print("zip ok")''')
    cells = [("markdown", "# R4 · CodeBERT on Devign (N9)\nRuns the locked R4 schedule (`runs.csv`) with the frozen "
              "trainer. Inputs: `vg-r4`, `vg-r4-plan`, `vg-r2`. T4 x2, Internet On. Set `R4_RUNS` to split sessions."),
             ("code", FIND), ("code", run_cell), ("code", rep_cell)]
    (UP / "notebooks/N9_R4_codebert_GPU.ipynb").write_text(json.dumps(nb(cells), indent=1), encoding="utf-8")
    print("wrote", z, UP / "notebooks/N9_R4_codebert_GPU.ipynb")


if __name__ == "__main__":
    {"timing": timing, "main": main_kit}[sys.argv[1]]()
