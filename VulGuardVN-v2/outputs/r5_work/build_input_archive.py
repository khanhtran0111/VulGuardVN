"""Rebuild the input archive read by the two R5 CPU checks from the files in this folder.

Both checks (check_mapping/code/unique.py and check_bigvul/code/audit.py) read a ZIP with fixed
member names. Every member is copied from the R3, R3b and R4 results next to this folder, and its
SHA-256 is compared with the value recorded in check_bigvul/audit.json.

Usage:
  python r5_work/build_input_archive.py --out R4_TONG_HOP.zip
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent
PREFIX = "R4_TONG_HOP/2_R4_CPU/"
SOURCES = (
    ("R4_cpu/", "r4_work/"),
    ("R3b/ket_qua/", "kaggle_results_r3b/extract/r3b/"),
    ("R3b/locks/", "r3b_work/locks/"),
    ("R3/", "kaggle_results_r3/"),
    ("r3_work/", "r3_work/"),
)
MAPPING_ONLY = ("r3_work/duoi52/source_rule.json", "r3_work/duoi52/cues_filled.csv")


def locate(member):
    for prefix, folder in SOURCES:
        if member.startswith(prefix):
            return OUTPUTS / folder / member[len(prefix):]
    raise KeyError(member)


def original_bytes(path, expected):
    """Return the recorded bytes, undoing a line-ending conversion made by the checkout."""
    raw = path.read_bytes()
    unix = raw.replace(b"\r\n", b"\n")
    for data in (raw, unix, unix.replace(b"\n", b"\r\n")):
        if expected is None or hashlib.sha256(data).hexdigest() == expected:
            return data
    raise ValueError(f"SHA-256 mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    recorded = json.loads((HERE / "check_bigvul" / "audit.json").read_text(encoding="utf8"))["inputs"]
    members = {**{name: None for name in MAPPING_ONLY}, **recorded}
    with ZipFile(out, "x", ZIP_DEFLATED) as archive:
        for member, expected in sorted(members.items()):
            archive.writestr(PREFIX + member, original_bytes(locate(member), expected))
    print(f"{len(members)} members written to {out}")


if __name__ == "__main__":
    main()
