"""Fill the R4 cue template (devign/cues/template.csv) from the cached upstream sources of source_rule.py.

For every template ID: located, observed (unchanged / deletion / other), and for the file-level rule (stated before
the extended run) and the function-level rule (tried afterwards): does the rule delete at least one line, and does
its prediction equal the stored text exactly. Lines are compared as in the paper: stripped, blank lines dropped.
Uses only the local cache (no network). Writes cues_filled.csv next to this file.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_check import fetch, parse_patch, reverse_apply, norm, O  # noqa: E402
from source_rule import all_definitions, symdiff  # noqa: E402
from source_check import strip_code  # noqa: E402


def spans(lines, header):
    """Copied from rule_local.py (importing it would rerun that script)."""
    out = []
    for s, l in enumerate(lines):
        if l.strip() != header.strip():
            continue
        clean = strip_code("\n".join(lines[s:])); depth = 0; seen = False; nl = 0
        for ch in clean:
            if ch == "\n": nl += 1
            elif ch == "{": depth += 1; seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth == 0: out.append((s + 1, s + 1 + nl)); break
            elif ch == ";" and not seen and depth == 0: break
    return out

TEMPLATE = O / "advisor_kits/VulGuardVN_Journal_R4/Journal_R4/devign/cues/template.csv"
F = json.load(open(O / "vgp/data/devign/function.json", encoding="utf-8"))
R = {r["id"]: r for r in json.load(open(HERE / "source_rule.json", encoding="utf-8"))}


def is_subsequence(small, big):
    it = iter(big)
    return all(any(x == y for y in it) for x in small)


def observe(ds, pre):
    if ds == pre:
        return "unchanged"
    if len(ds) < len(pre) and is_subsequence(ds, pre):
        return "deletion"
    return "other"


rows = list(csv.DictReader(open(TEMPLATE, encoding="utf-8")))
out = []
for row in rows:
    i = int(row["idx"])
    r = R.get(i)
    new = dict(row)
    if r is None:
        new["note"] = "not in saved sample"
        out.append(new)
        continue
    if r["status"] != "found":
        new.update(located="0", note=r["status"])
        out.append(new)
        continue
    f = F[i]
    code, sha = f["func"], f["commit_id"]
    ds = norm(code.split("\n"))
    header = next(l for l in code.split("\n") if l.strip())
    hunks = parse_patch(fetch("", f"{f['project']}_{sha}.patch").decode("utf-8", "replace"))[r["path"]]
    post = fetch("", f"{f['project']}_{sha}_{r['path'].replace('/', '__')}").decode(
        "utf-8", "replace").replace("\r\n", "\n").split("\n")
    pre_file = reverse_apply(post, hunks)
    defs = [norm(d) for d in all_definitions(pre_file, header)]
    added = {l[1:].strip() for hk in hunks for l in hk[4] if l.startswith("+") and l[1:].strip()}
    # Pre-commit definition: the one closest to the stored text (same choice for every column).
    pre = min(defs, key=lambda d: (min(symdiff(ds, d), symdiff(ds, [l for l in d if l not in added])), len(d)))
    file_pred = [l for l in pre if l not in added]
    best = None
    for a, b in (spans(post, header) or [(0, 0)]):
        local = {l[1:].strip() for hk in hunks if hk[2] <= b and hk[2] + max(hk[3], 1) - 1 >= a
                 for l in hk[4] if l.startswith("+") and l[1:].strip()}
        pred = [l for l in pre if l not in local]
        key = symdiff(ds, pred)
        if best is None or key < best[0]:
            best = (key, pred)
    fn_pred = best[1]
    obs = observe(ds, pre)
    new.update(located="1", observed=obs,
               file_delete=str(int(len(file_pred) < len(pre))), file_exact=str(int(file_pred == ds)),
               function_delete=str(int(len(fn_pred) < len(pre))), function_exact=str(int(fn_pred == ds)))
    notes = []
    if obs != "unchanged" and fn_pred != ds:
        extra = len([l for l in fn_pred if l not in ds])
        missing = len([l for l in ds if l not in fn_pred])
        notes.append("over-delete" if missing and not extra else "under-delete" if extra and not missing
                     else "both" if extra and missing else "order")
    new["note"] = ";".join(notes)
    out.append(new)

with open(HERE / "cues_filled.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(out)
print("wrote", HERE / "cues_filled.csv", len(out))
