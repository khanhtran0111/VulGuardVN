"""Assemble the R2 Kaggle dataset (kits + locks + raw Devign) and two preconfigured GPU notebooks."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

O = Path(r"d:\Code\UET\VulGuardVN\VulGuardVN-v2\outputs")
W = O / "r2_work"
KITS = O / "advisor_kits"
R2 = KITS / "VulGuardVN_Devign_BigVul_R2"
FF = KITS / "VulGuardVN_FormatFollowup_x" / "VulGuardVN_FormatFollowup"
OUT = O / "r2_kaggle_upload"
BUILD = OUT / "_build" / "vg-r2"
assert not OUT.exists(), OUT


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def copytree(src, dst):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))


# ---------- dataset ----------
copytree(R2, BUILD / "kits" / "VulGuardVN_Devign_BigVul_R2")
inner = BUILD / "kits" / "VulGuardVN_Devign_BigVul_R2" / "Devign_FormatFollowup.zip"
inner.rename(inner.with_name("Devign_FormatFollowup.zip.keep"))   # Kaggle would unpack a nested .zip
copytree(FF, BUILD / "kits" / "VulGuardVN_FormatFollowup")
copytree(W / "devign" / "devign_variants", BUILD / "locks" / "devign_variants")
copytree(W / "vg_followup", BUILD / "locks" / "vg_followup")
for name in ("bv_plan", "dose_plan", "near"):
    copytree(W / "bigvul" / name, BUILD / "locks" / "bigvul" / name)
shutil.copy2(W / "bigvul" / "roles.csv", BUILD / "locks" / "bigvul" / "roles.csv")
(BUILD / "data" / "devign").mkdir(parents=True)
shutil.copy2(O / "vgp" / "data" / "devign" / "function.json", BUILD / "data" / "devign" / "function.json")

locks = {
    "devign R2 bien_the.lock.json": BUILD / "locks/devign_variants/bien_the.lock.json",
    "devign follow-up format.lock.json": BUILD / "locks/vg_followup/format.lock.json",
    "bigvul one-donor design.json": BUILD / "locks/bigvul/bv_plan/design.json",
    "bigvul one-donor cpu.lock.json": BUILD / "locks/bigvul/bv_plan/cpu.lock.json",
    "bigvul dose plan.json": BUILD / "locks/bigvul/dose_plan/plan.json",
}
sums = {k: sha(p) for k, p in locks.items()}
(BUILD / "SHA256_KHOA.json").write_text(json.dumps(sums, indent=2), encoding="utf-8")
(BUILD / "DA_BIET_KHI_KHOA.txt").write_text(
    "Ket qua da biet khi lap cac ban khoa nay (12/12/2026)\n"
    "Results already known when these locks were made\n\n"
    "Devign R2 (bien_the.lock.json): TF-IDF seed 42 tu goi cua thay, tren 1.185 ham co donor: "
    "dAUC nhan that +0,07475, nhan dao -0,08419, D = +0,15894 (CI 95% 0,13291 den 0,18731); "
    "1.547 ham con lai D = +0,00629 (CI -0,01535 den 0,02709). Ket qua pilot goc (UniXcoder, TF-IDF) va "
    "dau vet dinh dang Devign deu da biet.\n"
    "Devign follow-up (format.lock.json): ket qua pilot goc, 146 ham diem cao, audit CPU.\n"
    "Big-Vul (design.json, plan.json): thong ke quan the, F1 quy tac chep nhan tren split ngau nhien, bang kha thi "
    "so bo va day du, bang doi chieu nhan. CHUA xem bat ky diem mo hinh nao tren Big-Vul.\n",
    encoding="utf-8")
zpath = OUT / "VG_R2_DATASET.zip"
with zipfile.ZipFile(zpath, "x", compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(BUILD.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(BUILD).as_posix())

# ---------- notebook 1: follow-up tokens -> raw-control ----------
nb = json.loads((FF / "CHAY_TIEP.ipynb").read_text(encoding="utf-8"))
cfg = "".join(nb["cells"][1]["source"])
cfg2 = cfg.replace('PHASE = "lock"', 'PHASE = "tokens"', 1).replace("DOWNLOAD_CHECKPOINT = False", "DOWNLOAD_CHECKPOINT = True", 1)
assert cfg2.count('PHASE = "tokens"') == 1 and cfg2.count("DOWNLOAD_CHECKPOINT = True") == 1
nb["cells"][1]["source"] = cfg2.splitlines(keepends=True)
run_src = "".join(nb["cells"][3]["source"])
nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": [
    "# [Preconfigured copy] Devign raw-control seed 42\n\n",
    "Copy of `CHAY_TIEP.ipynb` from the supervisor's kit. Only changes: the first `PHASE` is `tokens`, `DOWNLOAD_CHECKPOINT=True`, "
    "and two added cells at the end that continue with `raw-control` (seed 42) in the same session. The code of the original cells is unchanged.\n\n",
    "Input: dataset `vg-r2`. Settings: GPU T4, Internet On. Save & Run All (Commit). Do not run `fit`."]})
nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": ["## Phase 2: raw-control, seed 42 (same GPU session)"]})
nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                    "source": ("PHASE = \"raw-control\"\nSEED = 42\n" + run_src).splitlines(keepends=True)})
(OUT / "notebooks").mkdir(parents=True)
(OUT / "notebooks" / "N1_devign_raw_control_GPU.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

# ---------- notebook 2: Devign R2 gpu-prepare -> gpu ----------
nb = json.loads((R2 / "DEVIGN_R2.ipynb").read_text(encoding="utf-8"))
cfg = "".join(nb["cells"][1]["source"])
cfg2 = cfg.replace('PHASE = "prepare"', 'PHASE = "gpu-prepare"', 1).replace(
    'EXPECTED_LOCK_SHA256 = ""', f'EXPECTED_LOCK_SHA256 = "{sums["devign R2 bien_the.lock.json"]}"', 1)
assert cfg2.count('PHASE = "gpu-prepare"') == 1 and sums["devign R2 bien_the.lock.json"] in cfg2
nb["cells"][1]["source"] = cfg2.splitlines(keepends=True)
prep = '''# [Added] Setup: copy the R2 kit to a writable area, restore the name Devign_FormatFollowup.zip,
# find the devign_variants lock folder and download the pretrained UniXcoder checkpoint pinned in base/fit.py.
import shutil, hashlib
from huggingface_hub import snapshot_download
src = [p.parent.parent for p in Path("/kaggle/input").rglob("devign/variants_run.py")]
assert len(src) == 1, src
KIT_DIR = Path("/kaggle/working/r2kit")
if not KIT_DIR.exists():
    shutil.copytree(src[0], KIT_DIR)
keep = KIT_DIR / "Devign_FormatFollowup.zip.keep"
if keep.exists():
    keep.rename(KIT_DIR / "Devign_FormatFollowup.zip")
assert hashlib.sha256((KIT_DIR / "Devign_FormatFollowup.zip").read_bytes()).hexdigest() == "b037f7907980fdac42ff5c280046a97da117009373bd8bda36aace689ca97e8a"
found = [p.parent for p in Path("/kaggle/input").rglob("bien_the.lock.json")]
assert len(found) == 1, found
VARIANTS = found[0]
CHECKPOINT = Path(snapshot_download("microsoft/unixcoder-base-nine", revision="5f0dc256eb0904af496d427451da5d7f90261676",
                                    allow_patterns=["config.json", "merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json", "pytorch_model.bin"]))
print("KIT_DIR", KIT_DIR, "| VARIANTS", VARIANTS, "| CHECKPOINT", CHECKPOINT)
'''
run_src = "".join(nb["cells"][4]["source"])
nb["cells"].insert(4, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": prep.splitlines(keepends=True)})
nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": [
    "# [Preconfigured copy] Devign R2: gpu-prepare, then gpu\n\n",
    "Copy of `DEVIGN_R2.ipynb`. Only changes: the first `PHASE` is `gpu-prepare`; `EXPECTED_LOCK_SHA256` is filled in; one added setup cell "
    "(copies the kit, restores the ZIP name, finds the lock, downloads the pretrained checkpoint at the pinned revision) and two added cells at the end that continue with `gpu` in the same session. "
    "The code of the original cells is unchanged.\n\n",
    "Run AFTER N1 (raw-control) has finished. Input: dataset `vg-r2`. Settings: GPU T4, Internet On. Save & Run All (Commit). "
    "Expect about 3.8 hours."]})
nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": ["## Phase 2: gpu (four fits: cx, then cx_dao)"]})
nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                    "source": ("PHASE = \"gpu\"\n" + run_src).splitlines(keepends=True)})
(OUT / "notebooks" / "N2_devign_R2_GPU.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
shutil.rmtree(OUT / "_build")
print(json.dumps(sums, indent=1))
print(zpath, round(zpath.stat().st_size / 1e6, 1), "MB")
