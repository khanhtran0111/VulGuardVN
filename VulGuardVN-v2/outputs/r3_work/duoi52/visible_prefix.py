"""For sampled 52-group IDs whose cx text exceeds 512 tokens: is the first deleted
'}' line inside the first 510 BPE tokens of the cx input? Uses cached upstream sources."""
import json, sys, csv
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_check import fetch, parse_patch, reverse_apply, extract_function, REPO, O, K
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
F = json.load(open(O / "vgp/data/devign/function.json", encoding="utf-8"))
R = {r["id"]: r for r in json.load(open(HERE / "source_check.json", encoding="utf-8"))}
over = {int(r["id_trong_function_json"]) for r in csv.DictReader(open(K / "devign_52.csv", encoding="utf-8-sig")) if r["cx_vuot_512"] == "1"}
for i, r in R.items():
    if i not in over or r.get("status") != "found":
        continue
    f = F[i]; code = f["func"]; repo = REPO[f["project"]]; sha = f["commit_id"]
    patch = fetch(f"https://github.com/{repo}/commit/{sha}.patch", f"{f['project']}_{sha}.patch").decode("utf-8", "replace")
    hunks = parse_patch(patch)[r["path"]]
    post = fetch("", f"{f['project']}_{sha}_{r['path'].replace('/', '__')}").decode("utf-8", "replace").replace("\r\n", "\n").split("\n")
    pre = reverse_apply(post, hunks)
    header = next(l for l in code.split("\n") if l.strip())
    fn = [l.strip() for l in extract_function(pre, header) if l.strip()]
    k = next(j for j, l in enumerate(fn) if l == "}")          # first '}'-only line upstream
    prefix_kept = [l for l in fn[:k] if l in [x.strip() for x in code.split("\n")]]
    n_prefix = len(tok(" ".join(" ".join(prefix_kept).split()))["input_ids"])
    n_all = len(tok(" ".join(code.split()))["input_ids"])
    print(f"id {i}: cx tokens {n_all}; tokens before first deleted '}}' line ~{n_prefix}; inside 512: {n_prefix < 512}")
