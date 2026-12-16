"""Build N3_bigvul_unixcoder_GPU.ipynb: two arms in parallel (one T4 each), then the paired report."""
import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(keepends=True)})

md("""# Big-Vul · pilot 1 donor với UniXcoder (GPU T4 x2)

Input: dataset `vg-r2` (bộ mã + bản khóa thiết kế) **và** dataset `vg-bigvul-gpu` (`records.csv`, `score_gpu_bigvul.py`, `gpu.lock.json`).
Settings: **GPU T4 x2**, **Internet On**. Chọn **Save & Run All (Commit)**.

Hai nhánh (có donor, đối chứng) chạy song song, mỗi nhánh một T4, cùng seed 42, cùng `fit_unixcoder` và cấu hình của pilot Devign.
Chấm bằng đúng các hàm của `bigvul/score_cpu.py`. Dự trù khoảng 1,5–2 giờ.
""")
code('''from pathlib import Path
import hashlib, json, os, subprocess, sys, time
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/bv_unixcoder")
EXPECTED_DESIGN_SHA256 = "75f49855171542dd57aca4bbd340388cf9644a2e25898b924b7b5b7ec30e20b6"

def one(paths, what):
    paths = sorted({Path(p).resolve() for p in paths})
    if len(paths) != 1:
        raise ValueError(f"Tìm được {len(paths)} {what}: {paths[:6]}. Chỉ gắn vg-r2 và vg-bigvul-gpu.")
    return paths[0]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

KIT = one([p.parent.parent for p in INPUT.rglob("bigvul/score_cpu.py")], "bộ mã R2")
DESIGN = one([p for p in INPUT.rglob("design.json") if p.parent.name == "bv_plan"], "design.json")
RECORDS = one(INPUT.rglob("records.csv"), "records.csv")
RUNNER = one(INPUT.rglob("score_gpu_bigvul.py"), "score_gpu_bigvul.py")
LOCK = json.loads(one(INPUT.rglob("gpu.lock.json"), "gpu.lock.json").read_bytes())
checks = {"design": (sha(DESIGN), LOCK["design_sha256"]), "records": (sha(RECORDS), LOCK["records_sha256"]),
          "runner": (sha(RUNNER), LOCK["runner_sha256"]), "fit.py": (sha(KIT / "base/fit.py"), LOCK["fit_sha256"]),
          "score_cpu.py": (sha(KIT / "bigvul/score_cpu.py"), LOCK["score_cpu_sha256"]),
          "evaluate.py": (sha(KIT / "base/evaluate.py"), LOCK["evaluate_sha256"])}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
if bad or LOCK["design_sha256"] != EXPECTED_DESIGN_SHA256:
    raise ValueError(f"Khác bản khóa: {bad}")
print("Khớp bản khóa:", list(checks))
''')
code('''import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=False)
from huggingface_hub import snapshot_download
CHECKPOINT = Path(snapshot_download("microsoft/unixcoder-base-nine", revision="5f0dc256eb0904af496d427451da5d7f90261676",
    allow_patterns=["config.json", "merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json", "pytorch_model.bin"]))
import torch
print("Checkpoint:", CHECKPOINT, "| GPU:", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
''')
md("## Chạy hai nhánh song song (mỗi nhánh một GPU)")
code('''common = ["--kit", str(KIT), "--records", str(RECORDS), "--design", str(DESIGN),
          "--expected-design-sha256", EXPECTED_DESIGN_SHA256, "--out", str(OUT)]
n_gpu = torch.cuda.device_count()
procs = {}
OUT.mkdir(parents=True, exist_ok=True)
for i, arm in enumerate(("exposed", "control")):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % max(n_gpu, 1)), CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")
    log = open(OUT / f"{arm}.log", "w")
    cmd = [sys.executable, str(RUNNER), "fit-arm", *common, "--arm", arm, "--checkpoint", str(CHECKPOINT), "--device", "cuda"]
    if n_gpu >= 2:
        procs[arm] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log)
    else:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
start = time.time()
while procs and any(p.poll() is None for p, _ in procs.values()):
    time.sleep(300)
    print(f"{(time.time()-start)/60:.0f} phút:", {a: open(OUT / f"{a}.log").read().strip().splitlines()[-1:] for a in procs})
for arm, (p, log) in procs.items():
    log.close()
    if p.returncode != 0:
        print(open(OUT / f"{arm}.log").read()[-3000:])
        raise RuntimeError(f"Nhánh {arm} lỗi, xem {arm}.log")
print("Xong hai nhánh.")
''')
md("## Chấm và đóng gói")
code('''subprocess.run([sys.executable, str(RUNNER), "report", *common], check=True)
import shutil
shutil.make_archive("/kaggle/working/ket_qua_bigvul_unixcoder", "zip", OUT)
print("Tải về: /kaggle/working/ket_qua_bigvul_unixcoder.zip")
''')
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parent / "N3_bigvul_unixcoder_GPU.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out)
