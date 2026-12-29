"""Variant: ADDED = '+' lines of hunks that overlap the function's span in the post-commit file."""
import json, sys, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_check import fetch, parse_patch, reverse_apply, norm, REPO, O, strip_code
from source_rule import all_definitions, symdiff
F = json.load(open(O / "vgp/data/devign/function.json", encoding="utf-8"))
R = json.load(open(HERE / "source_rule.json", encoding="utf-8"))
def spans(lines, header):
    out = []
    for s, l in enumerate(lines):
        if l.strip() != header.strip(): continue
        clean = strip_code("\n".join(lines[s:])); depth = 0; seen = False; nl = 0
        for ch in clean:
            if ch == "\n": nl += 1
            elif ch == "{": depth += 1; seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth == 0: out.append((s + 1, s + 1 + nl)); break
            elif ch == ";" and not seen and depth == 0: break
    return out
res = collections.Counter(); rows = []
for r in R:
    if r["status"] != "found": continue
    f = F[r["id"]]; code = f["func"]; sha = f["commit_id"]
    files = parse_patch(fetch("", f"{f['project']}_{sha}.patch").decode("utf-8", "replace"))
    hunks = files[r["path"]]
    post = fetch("", f"{f['project']}_{sha}_{r['path'].replace('/', '__')}").decode("utf-8", "replace").replace("\r\n", "\n").split("\n")
    pre = reverse_apply(post, hunks)
    header = next(l for l in code.split("\n") if l.strip()); ds = norm(code.split("\n"))
    best = 10**9; bestpre = 10**9
    sp_post = spans(post, header) or [(0, 0)]
    for a, b in sp_post:
        local = {l[1:].strip() for hk in hunks if hk[2] <= b and hk[2] + max(hk[3], 1) - 1 >= a
                 for l in hk[4] if l.startswith("+") and l[1:].strip()}
        for d in all_definitions(pre, header):
            fn = norm(d)
            best = min(best, symdiff(ds, [l for l in fn if l not in local]))
            bestpre = min(bestpre, symdiff(ds, fn))
    tag = "pre" if bestpre == 0 else ("local_rule" if best == 0 else "neither")
    res[(r["group"], r["tail_flag"], tag)] += 1
    rows.append(dict(id=r["id"], group=r["group"], tail=r["tail_flag"], tag=tag, resid=best))
print("(group, tail_flag, explanation with function-local added lines): n")
for k, v in sorted(res.items()): print(k, v)
print("neither:", [(x["id"], x["resid"]) for x in rows if x["tag"] == "neither"])
json.dump(rows, open(HERE / "rule_local.json", "w"), indent=1)
