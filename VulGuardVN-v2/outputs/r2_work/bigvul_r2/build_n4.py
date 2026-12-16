"""Build N4_bigvul_R2_GPU.ipynb: cx pair then cx_dao pair, one arm per T4, then the interaction report."""
import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(keepends=True)})

md("""# Big-Vul R2 · whitespace-collapsed (cx) and donor label flip (cx_dao), UniXcoder (GPU T4 x2)

Input: **three** datasets `vg-r2`, `vg-bigvul-gpu` and `vg-bigvul-r2`. Settings: **GPU T4 x2**, **Internet On**, then **Save & Run All (Commit)**.

Round 1: cx (exposed arm on GPU 0, control arm on GPU 1). Round 2: cx_dao. Then the report. Expect about 2 hours.
""")
code('''from pathlib import Path
import hashlib, json, os, subprocess, sys, time, shutil
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/bv_r2")

def one(paths, what):
    paths = sorted({Path(p).resolve() for p in paths})
    if len(paths) != 1:
        raise ValueError(f"Found {len(paths)} {what}: {paths[:6]}. Attach only vg-r2, vg-bigvul-gpu, vg-bigvul-r2.")
    return paths[0]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

KIT = one([p.parent.parent for p in INPUT.rglob("bigvul/score_cpu.py")], "R2 kit")
DESIGN = one([p for p in INPUT.rglob("design.json") if p.parent.name == "bv_plan"], "design.json")
RECORDS = one(INPUT.rglob("records.csv"), "records.csv")
RUNNER = one(INPUT.rglob("score_gpu_bigvul_r2.py"), "score_gpu_bigvul_r2.py")
RAW = one(INPUT.rglob("n3_raw_scores.csv"), "n3_raw_scores.csv")
LOCK = json.loads(one(INPUT.rglob("bigvul_r2.lock.json"), "bigvul_r2.lock.json").read_bytes())
checks = {"design": (sha(DESIGN), LOCK["design_sha256"]), "records": (sha(RECORDS), LOCK["records_sha256"]),
          "runner": (sha(RUNNER), LOCK["runner_sha256"]), "raw": (sha(RAW), LOCK["raw_scores_sha256"]),
          **{rel: (sha(KIT / rel), h) for rel, h in LOCK["kit_files_sha256"].items()}}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
if bad:
    raise ValueError(f"Differs from the lock: {bad}")
print("Matches the lock:", list(checks))
''')
code('''subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=False)
from huggingface_hub import snapshot_download
CHECKPOINT = Path(snapshot_download("microsoft/unixcoder-base-nine", revision="5f0dc256eb0904af496d427451da5d7f90261676",
    allow_patterns=["config.json", "merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json", "pytorch_model.bin"]))
import torch
N_GPU = torch.cuda.device_count()
print("Checkpoint:", CHECKPOINT, "| GPU:", N_GPU)
common = ["--kit", str(KIT), "--records", str(RECORDS), "--design", str(DESIGN),
          "--expected-design-sha256", LOCK["design_sha256"], "--out", str(OUT)]
OUT.mkdir(parents=True, exist_ok=True)

def run_pair(variant):
    procs = {}
    for i, arm in enumerate(("exposed", "control")):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % max(N_GPU, 1)), CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")
        log = open(OUT / f"{variant}_{arm}.log", "w")
        cmd = [sys.executable, str(RUNNER), "fit-arm", *common, "--variant", variant, "--arm", arm,
               "--checkpoint", str(CHECKPOINT), "--device", "cuda"]
        if N_GPU >= 2:
            procs[arm] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log)
        else:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True); log.close()
    start = time.time()
    while procs and any(p.poll() is None for p, _ in procs.values()):
        time.sleep(300)
        print(variant, f"{(time.time()-start)/60:.0f} min:", {a: open(OUT / f"{variant}_{a}.log").read().strip().splitlines()[-1:] for a in procs})
    for arm, (p, log) in procs.items():
        log.close()
        if p.returncode != 0:
            print(open(OUT / f"{variant}_{arm}.log").read()[-3000:])
            raise RuntimeError(f"{variant}/{arm} failed")
    print(variant, "xong.")
''')
md("## Round 1: cx")
code('run_pair("cx")\n')
md("## Round 2: cx_dao")
code('run_pair("cx_dao")\n')
md("## Report")
code('''subprocess.run([sys.executable, str(RUNNER), "report", *common, "--raw-scores", str(RAW),
                "--expected-raw-sha256", LOCK["raw_scores_sha256"]], check=True)
shutil.make_archive("/kaggle/working/ket_qua_bigvul_r2", "zip", OUT)
print("Download: /kaggle/working/ket_qua_bigvul_r2.zip")
''')
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parent / "N4_bigvul_R2_GPU.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out)
