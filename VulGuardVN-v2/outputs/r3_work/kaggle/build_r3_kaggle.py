"""Build the Kaggle dataset zip (vg-r3) and two wrapper notebooks for R3.

The advisor's R3 kit is copied byte-for-byte. Notebooks reuse the advisor's
CHAY_R3.ipynb cells verbatim (setup, phase runner, progress) and only add a
first cell that locates inputs by SHA-256 and downloads the pinned snapshot.
"""
import hashlib, json, shutil, zipfile
from pathlib import Path

O = Path("d:/Code/UET/VulGuardVN/VulGuardVN-v2/outputs")
KIT = O / "advisor_kits/VulGuardVN_R3_1/R3_1/R3"
LOCKS = O / "r3_work/locks"
DST = O / "r3_work/kaggle"
UP = O / "r3_kaggle_upload"
UP.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


LOCK_SHA = {n: sha(LOCKS / f"{n}.lock.json") for n in ("devign", "bigvul")}
DATA_SHA = {
    "function.json": "0a3b2d561dc6280e53795886ede727d0045c016d083905ba3e9ce384a7eab246",
    "records.csv": "aa5f4fd783eb071cbe73fb6a2dfd3d39bed8eb3472548a074dc450a0d14479b6",
    "design.json": "75f49855171542dd57aca4bbd340388cf9644a2e25898b924b7b5b7ec30e20b6",
}

# ---------------- dataset zip ----------------
note = f"""# vg-r3 · bộ mã R3 của thầy và hai bản khóa

- `R3/`: chép nguyên từ gói R3.1 (`VulGuardVN_R3_1_Khanh.zip`), khớp `R3/MANIFEST.sha256`.
- `locks/devign.lock.json`: SHA-256 `{LOCK_SHA['devign']}`
- `locks/bigvul.lock.json`: SHA-256 `{LOCK_SHA['bigvul']}`

Hai bản khóa tạo bằng `r3.py prepare` trên máy cục bộ ngày 13/12/2026, trước mọi lượt huấn luyện seed 43/44.
Phiên bản Kaggle Dataset chứa tệp này là mốc thời gian lưu khóa.

Đã biết khi khóa: toàn bộ kết quả R2 seed 42 (N1–N4); các phân tích CPU trong R3.1 (52 hàm, tập 2.526 ID,
ba nhánh TF-IDF trên phân hoạch chính thức); kiểm tra Big-Vul có/không donor ở seed 42; đối chiếu nguồn gốc
một mẫu hàm Devign (dòng chỉ chứa dấu ngoặc nhọn đóng bị mất trong một nhóm hàm dương); đặc trưng khoảng trắng
Big-Vul nằm chủ yếu ở dòng chỉ chứa khoảng trắng và thụt lề thân hàm, phần mà can thiệp tối thiểu của R3 giữ nguyên.
Không thay đổi bộ mã hay thiết kế của thầy.
"""
stage = DST / "vg_r3"
if stage.exists():
    shutil.rmtree(stage)
shutil.copytree(KIT, stage / "R3")
(stage / "locks").mkdir()
for n in ("devign", "bigvul"):
    shutil.copy2(LOCKS / f"{n}.lock.json", stage / "locks" / f"{n}.lock.json")
(stage / "GHI_CHU_KHOA.md").write_text(note, encoding="utf-8")
zpath = UP / "VG_R3_DATASET.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(stage.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(stage).as_posix())
print("dataset", zpath, round(zpath.stat().st_size / 1e6, 2), "MB", sha(zpath)[:12])

# ---------------- notebooks ----------------
adv = json.loads((KIT / "CHAY_R3.ipynb").read_text(encoding="utf-8"))
SRC = ["".join(c["source"]) for c in adv["cells"]]
SETUP, RUNNER, PROGRESS = SRC[3], SRC[5], SRC[7]
assert "def invoke" in SETUP and 'PHASE=="prepare"' in RUNNER and "done.json" in PROGRESS


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}


PREP = r'''# [Thêm] Tìm đầu vào theo SHA-256 và tải snapshot UniXcoder pretrained (cần Internet On)
from pathlib import Path
import hashlib, subprocess, sys
INPUT = Path("/kaggle/input")
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
def find(name, digest):
    hits = sorted({p.resolve() for p in INPUT.rglob(name) if sha_file(p) == digest})
    assert hits, f"Không tìm thấy {name} có SHA-256 {digest[:8]}. Kiểm tra dataset đã gắn."
    return hits[0]
kits = sorted({p.parent.resolve() for p in INPUT.rglob("r3.py") if (p.parent / "frozen/seed42.r2").is_file()})
assert len(kits) == 1, f"Cần đúng 1 thư mục R3, thấy {kits}"
KIT_DIR = kits[0]
bad = []
for line in (KIT_DIR / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
    if line.strip():
        h, rel = line.split(None, 1)
        if sha_file(KIT_DIR / rel.lstrip("*")) != h:
            bad.append(rel)
assert not bad, f"Bộ mã R3 khác manifest: {bad}"
LOCK_PATH = find("__DATASET__.lock.json", "__LOCK_SHA__")
__DATA_LINES__
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=False)
from huggingface_hub import snapshot_download
MODEL_DIR = Path(snapshot_download("microsoft/unixcoder-base-nine", revision="5f0dc256eb0904af496d427451da5d7f90261676",
    allow_patterns=["config.json", "merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json", "pytorch_model.bin"]))
import torch
print("KIT", KIT_DIR, "\nLOCK", LOCK_PATH, "\nMODEL", MODEL_DIR, "\nGPU", torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
'''

CONFIG = '''# Ô cấu hình của thầy, điền tự động từ ô [Thêm] phía trên
PHASE = "gpu_check"     # prepare | gpu_check | run | summarize | cpu_r2
DATASET = "__DATASET__"
KIT = str(KIT_DIR)
WORK = ""
DEVIGN = __DEVIGN__
BIGVUL = __BIGVUL__
BV_DESIGN = __BV_DESIGN__
MODEL = str(MODEL_DIR)
LOCK = str(LOCK_PATH)
RUN_ROOTS = []
STAGE = "all"
SEEDS = [43, 44]
MAX_GPUS = 2
'''


def build(dataset, title, inputs, hours, data_lines, cfg):
    prep = (PREP.replace("__DATASET__", dataset).replace("__LOCK_SHA__", LOCK_SHA[dataset])
            .replace("__DATA_LINES__", data_lines))
    config = CONFIG.replace("__DATASET__", dataset)
    for k, v in cfg.items():
        config = config.replace(k, v)
    cells = [
        md(f"# {title}\n\nInput: {inputs}. Settings: **GPU T4 x2**, **Internet On**, rồi **Save & Run All (Commit)**.\n\n"
           f"Notebook chạy liền: `gpu_check` → `run` (seed 43 trên GPU 0, seed 44 trên GPU 1) → `summarize`. "
           f"Dự trù khoảng {hours}. Các ô của thầy (từ `CHAY_R3.ipynb`) được giữ nguyên; chỉ thêm ô [Thêm] tìm đầu vào và tải mô hình.\n"),
        code(prep),
        code(config),
        code(SETUP),
        md("## 1. gpu_check\nChờ dòng `GPU_CHECK_OK`."),
        code(RUNNER),
        md("## 2. run · STAGE=\"all\", SEEDS=[43, 44]"),
        code('PHASE = "run"\n' + RUNNER),
        code(PROGRESS),
        md("## 3. summarize\nTổng hợp ngay trong phiên này, đọc từ `/kaggle/working/R3_work/runs`."),
        code('PHASE = "summarize"\nRUN_ROOTS = []\n' + RUNNER),
        code(PROGRESS),
        code(f'''# [Thêm] Chép ZIP báo cáo ra thư mục gốc output để dễ tải
import shutil
src = work / "reports" / DATASET / ("GUI_THAY_R3_" + DATASET + ".zip")
shutil.copy2(src, Path("/kaggle/working") / src.name)
print(src.name, sha_file(src))
'''),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    return nb


nbdir = UP / "notebooks"
nbdir.mkdir(exist_ok=True)
nb5 = build("devign", "R3 · Devign seed 43 và 44 (raw + LF, cx, đảo nhãn)",
            "**hai** dataset `vg-r2` (chứa `function.json`) và `vg-r3`", "6 giờ",
            'DEVIGN_PATH = find("function.json", "' + DATA_SHA["function.json"] + '")',
            {"__DEVIGN__": "str(DEVIGN_PATH)", "__BIGVUL__": '""', "__BV_DESIGN__": '""'})
nb6 = build("bigvul", "R3 · Big-Vul seed 43 và 44 (raw + trail/lead/both, cx)",
            "**ba** dataset `vg-r2` (chứa `bigvul/bv_plan/design.json`), `vg-bigvul-gpu` (chứa `records.csv`) và `vg-r3`",
            "2,5–3 giờ",
            'RECORDS_PATH = find("records.csv", "' + DATA_SHA["records.csv"] + '")\n'
            'DESIGN_PATH = find("design.json", "' + DATA_SHA["design.json"] + '")',
            {"__DEVIGN__": '""', "__BIGVUL__": "str(RECORDS_PATH)", "__BV_DESIGN__": "str(DESIGN_PATH)"})
for name, nb in (("N5_R3_devign_GPU.ipynb", nb5), ("N6_R3_bigvul_GPU.ipynb", nb6)):
    (nbdir / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("notebook", nbdir / name)
print(LOCK_SHA)
