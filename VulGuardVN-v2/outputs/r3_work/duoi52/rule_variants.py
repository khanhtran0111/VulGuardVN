"""Rule variants on the extended sample (cached sources only, no new downloads)."""
import json, sys, re, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_check import fetch, parse_patch, reverse_apply, norm, REPO, O
from source_rule import all_definitions, symdiff
F = json.load(open(O / "vgp/data/devign/function.json", encoding="utf-8"))
R = json.load(open(HERE / "source_rule.json", encoding="utf-8"))
res = collections.Counter(); rows = []
for r in R:
    if r["status"] != "found" or r["group"] != "flagged":
        continue
    f = F[r["id"]]; code = f["func"]; repo = REPO[f["project"]]; sha = f["commit_id"]
    files = parse_patch(fetch("", f"{f['project']}_{sha}.patch").decode("utf-8", "replace"))
    hunks = files[r["path"]]
    post = fetch("", f"{f['project']}_{sha}_{r['path'].replace('/', '__')}").decode("utf-8", "replace").replace("\r\n", "\n").split("\n")
    pre = reverse_apply(post, hunks)
    header = next(l for l in code.split("\n") if l.strip())
    ds = norm(code.split("\n"))
    add_file = {l[1:].strip() for hk in hunks for l in hk[4] if l.startswith("+") and l[1:].strip()}
    add_commit = {l[1:].strip() for p, hs in files.items() for hk in hs for l in hk[4] if l.startswith("+") and l[1:].strip()}
    best = {}
    for d in all_definitions(pre, header):
        fn = norm(d)
        for name, A in (("file", add_file), ("commit", add_commit)):
            s = symdiff(ds, [l for l in fn if l not in A])
            best[name] = min(best.get(name, 10**9), s)
        best["pre"] = min(best.get("pre", 10**9), symdiff(ds, fn))
    tag = "pre" if best["pre"] == 0 else ("file" if best["file"] == 0 else ("commit" if best["commit"] == 0 else "neither"))
    res[(r["tail_flag"], tag)] += 1
    rows.append(dict(id=r["id"], tail=r["tail_flag"], tag=tag, resid_file=best["file"], resid_commit=best["commit"], double=r["double_newline"]))
print("(tail_flag, best exact explanation): n"); [print(k, v) for k, v in sorted(res.items())]
alt = [x for x in rows if x["tag"] != "pre"]
print("altered:", len(alt), "| newline style double among altered:", sum(x["double"] for x in alt), "| among unaltered:", sum(x["double"] for x in rows if x["tag"] == "pre"), "of", sum(1 for x in rows if x["tag"] == "pre"))
print("neither residuals (file, commit):", [(x["id"], x["resid_file"], x["resid_commit"]) for x in rows if x["tag"] == "neither"])
json.dump(rows, open(HERE / "rule_variants.json", "w"), indent=1)
