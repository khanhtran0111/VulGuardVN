"""Build VG_R3B_DATASET.zip and notebook N7 for the R3b Big-Vul layout scoring."""
import hashlib, json, zipfile
from pathlib import Path

O = Path("d:/Code/UET/VulGuardVN/VulGuardVN-v2/outputs")
W = O / "r3b_work"
UP = O / "r3b_kaggle_upload"
(UP / "notebooks").mkdir(parents=True, exist_ok=True)
lock = W / "locks/bigvul_r3b.lock.json"
LOCK_SHA = hashlib.sha256(lock.read_bytes()).hexdigest()
L = json.loads(lock.read_bytes())

note = f"""# vg-r3b · extra Big-Vul layout variants scored with the raw R3 checkpoints

- `code/layout2.py`, `code/score_layout2.py`: R3b code (the supervisor's R3 kit is not modified; R3 is imported read-only).
- `locks/bigvul_r3b.lock.json`: SHA-256 `{LOCK_SHA}`, created {L['created_utc']}.

Variants: wsline (whitespace-only lines become empty lines), dedent (remove leading indentation on code lines),
flat (remove all leading and trailing spaces/tabs on every line). Primary contrast: raw − flat, ROC-AUC, all 20,271 anchors,
mean of seeds 43 and 44, same weights within each seed. No retraining.
The Kaggle Dataset version that contains this file is the external timestamp of the locks.
"""
zpath = UP / "VG_R3B_DATASET.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(W / "code/layout2.py", "code/layout2.py")
    z.write(W / "code/score_layout2.py", "code/score_layout2.py")
    z.write(lock, "locks/bigvul_r3b.lock.json")
    z.writestr("LOCK_NOTES.md", note)
print(zpath, zpath.stat().st_size, hashlib.sha256(zpath.read_bytes()).hexdigest()[:12])


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}


C1 = r'''from pathlib import Path
import hashlib, json, os, subprocess, sys, time, zipfile
INPUT = Path("/kaggle/input")
LOCK_SHA = "__LOCK_SHA__"
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
def find(name, digest):
    hits = sorted({p.resolve() for p in INPUT.rglob(name) if sha_file(p) == digest})
    assert hits, f"Could not find {name} with SHA-256 {digest[:8]}. Check the attached inputs."
    return hits[0]
LOCK = find("bigvul_r3b.lock.json", LOCK_SHA)
L = json.loads(LOCK.read_bytes())
CODE = LOCK.parent.parent / "code"
for f in ("layout2.py", "score_layout2.py"):
    assert sha_file(CODE / f) == L["inputs"][f], f"{f} differs from the lock"
kits = sorted({p.parent.resolve() for p in INPUT.rglob("r3.py") if (p.parent / "frozen/seed42.r2").is_file()})
assert len(kits) == 1, f"Need exactly one R3 folder, found {kits}"
KIT = kits[0]
assert sha_file(KIT / "MANIFEST.sha256") == L["inputs"]["kit_manifest_sha256"], "R3 kit differs from the lock"
RECORDS = find("records.csv", L["inputs"]["records_sha256"])
DESIGN = find("design.json", L["inputs"]["design_sha256"])
STATE = {}
for seed in ("43", "44"):
    want = L["checkpoints"][seed]["checkpoint_json_sha256"]
    hits = sorted({p.parent.resolve() for p in INPUT.rglob("checkpoint.json")
                   if p.parent.parent.name == "raw" and p.parent.parent.parent.name == "s" + seed and sha_file(p) == want})
    assert hits, f"Raw checkpoint for seed {seed} not found. Attach the output of notebook N6 (or the N6-results dataset)."
    STATE[seed] = hits[0]
N6_RUNS = STATE["43"].parents[3]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=False)
from huggingface_hub import snapshot_download
MODEL = Path(snapshot_download("microsoft/unixcoder-base-nine", revision="5f0dc256eb0904af496d427451da5d7f90261676",
    allow_patterns=["config.json", "merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json", "pytorch_model.bin"]))
import torch
N_GPU = torch.cuda.device_count()
OUT = Path("/kaggle/working/r3b")
OUT.mkdir(parents=True, exist_ok=True)
print("LOCK", LOCK, "\nKIT", KIT, "\nSTATE", STATE, "\nN6_RUNS", N6_RUNS, "\nMODEL", MODEL, "\nGPU", N_GPU)
'''.replace("__LOCK_SHA__", LOCK_SHA)

C2 = r'''# Score the two seeds in parallel, one GPU each. Per seed: raw + wsline + dedent + flat on 20,271 anchors.
common = ["--kit", str(KIT), "--data", str(RECORDS), "--design", str(DESIGN), "--model", str(MODEL),
          "--lock", str(LOCK), "--lock-sha", LOCK_SHA, "--out", str(OUT / "runs"), "--device", "cuda"]
procs = {}
for i, seed in enumerate(("43", "44")):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % max(N_GPU, 1)), CUBLAS_WORKSPACE_CONFIG=":4096:8",
               PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", PYTHONUTF8="1")
    cmd = [sys.executable, "-B", str(CODE / "score_layout2.py"), "score", *common, "--seed", seed, "--state", str(STATE[seed])]
    log = open(OUT / f"score_s{seed}.log", "w")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if N_GPU >= 2:
        procs[seed] = (p, log)
    else:
        p.wait(); log.close()
        assert p.returncode == 0, open(OUT / f"score_s{seed}.log").read()[-3000:]
start = time.time()
while procs and any(p.poll() is None for p, _ in procs.values()):
    time.sleep(120)
    print(f"{(time.time()-start)/60:.0f} min:", {s: open(OUT / f"score_s{s}.log").read().strip().splitlines()[-1:] for s in procs})
for seed, (p, log) in procs.items():
    log.close()
    if p.returncode != 0:
        print(open(OUT / f"score_s{seed}.log").read()[-3000:])
        raise RuntimeError(f"seed {seed} failed")
print("Both seeds finished.")
'''

C3 = r'''# Summarize on CPU: paired cluster bootstrap with 2,000 draws, using the R3 analysis functions
subprocess.run([sys.executable, "-B", str(CODE / "score_layout2.py"), "report", "--kit", str(KIT), "--design", str(DESIGN),
                "--lock", str(LOCK), "--lock-sha", LOCK_SHA, "--runs", str(OUT / "runs"), "--n6-runs", str(N6_RUNS),
                "--out", str(OUT / "report")], check=True, env=dict(os.environ, PYTHONUTF8="1"))
zp = Path("/kaggle/working/GUI_THAY_R3B_bigvul.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(LOCK, "bigvul_r3b.lock.json")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT).as_posix())
print(zp, sha_file(zp))
'''

nb = {"cells": [
    md("# R3b · Big-Vul: score wsline, dedent and flat with the raw R3 checkpoints (seeds 43, 44)\n\n"
       "Input: `vg-r2`, `vg-bigvul-gpu`, `vg-r3`, `vg-r3b` **and the output of notebook N6** (holds the checkpoints). "
       "Settings: **GPU T4 x2**, **Internet On**, then **Save & Run All (Commit)**. Expect about 45–60 minutes. No retraining.\n"),
    code(C1), md("## Scoring"), code(C2), md("## Summary"), code(C3)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(UP / "notebooks/N7_R3B_bigvul_layout_GPU.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("lock", LOCK_SHA)
