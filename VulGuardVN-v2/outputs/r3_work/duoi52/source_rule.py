"""Extended upstream check of the Devign reconstruction rule (test IDs only).

Sample, fixed before fetching any source:
  * every test ID with the tail flag or a missing final LF (206 IDs);
  * the first 60 other positives and first 60 negatives of the 2,732 test IDs
    ordered by SHA-256("42/{id}").

Rule tested (stated before this run, from the 24-ID check):
  dataset lines == [l for l in pre_fix_function if l not in ADDED]
where lines are stripped, blank lines dropped, and ADDED is the set of
stripped non-blank '+' lines of the commit's patch for that file.

Reports per ID: whether the function was located upstream, exact equality with
pre-fix, with post-fix, and with the rule prediction; plus which kinds of lines
the rule removes. Writes source_rule.json/csv, no function bodies.
"""
import csv, hashlib, json, re, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source_check import fetch, parse_patch, reverse_apply, strip_code, norm, O, K, REPO, h  # noqa: E402

HERE = Path(__file__).resolve().parent


def all_definitions(lines, header):
    key = header.strip()
    out = []
    for start, l in enumerate(lines):
        if l.strip() != key:
            continue
        text = "\n".join(lines[start:])
        clean = strip_code(text)
        depth, seen, end = 0, False, None
        for k, ch in enumerate(clean):
            if ch == "{":
                depth += 1; seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth == 0:
                    end = k; break
            elif ch == ";" and not seen and depth == 0:
                break
        if end is not None:
            out.append(text[:end + 1].split("\n"))
    return out


def symdiff(a, b):
    ca, cb = Counter(a), Counter(b)
    return sum(((ca - cb) + (cb - ca)).values())


def main():
    F = json.load(open(O / "vgp/data/devign/function.json", encoding="utf-8"))
    test = list(csv.DictReader(open(K / "devign_test_2732_diem_va_co.csv", encoding="utf-8-sig")))
    ids52 = {int(r["id_trong_function_json"]) for r in
             csv.DictReader(open(K / "devign_52.csv", encoding="utf-8-sig"))}
    flagged, pos, neg = [], [], []
    for r in test:
        i = int(r["id_trong_function_json"])
        if r["thieu_LF_hoac_duoi_bat_thuong"] == "1":
            flagged.append(i)
        elif r["nhan"] == "1":
            pos.append(i)
        else:
            neg.append(i)
    sample = [(i, "flagged") for i in sorted(flagged, key=h)]
    sample += [(i, "other_pos") for i in sorted(pos, key=h)[:60]]
    sample += [(i, "neg") for i in sorted(neg, key=h)[:60]]
    print("sample sizes", Counter(g for _, g in sample), flush=True)

    out = []
    for n, (i, group) in enumerate(sample):
        f = F[i]
        proj, sha, code = f["project"], f["commit_id"], f["func"]
        repo = REPO[proj]
        ds = norm(code.split("\n"))
        header = next(l for l in code.split("\n") if l.strip())
        rec = dict(id=i, group=group, in52=i in ids52, project=proj, commit=sha, label=f["target"],
                   tail_flag=not code.rstrip().endswith("}"), missing_lf=not code.endswith("\n"),
                   double_newline=("\n\n" in code and code.count("\n\n") * 2 >= code.count("\n") * 0.8))
        patch = fetch(f"https://github.com/{repo}/commit/{sha}.patch", f"{proj}_{sha}.patch")
        if patch is None:
            rec["status"] = "network_error"; out.append(rec); continue
        if not patch:
            rec["status"] = "patch_unavailable"; out.append(rec); continue
        files = parse_patch(patch.decode("utf-8", "replace"))
        best = None
        for path, hunks in files.items():
            if not re.search(r"\.(c|h|cc|cpp|inc|S)$", path):
                continue
            raw = fetch(f"https://raw.githubusercontent.com/{repo}/{sha}/{path}",
                        f"{proj}_{sha}_{path.replace('/', '__')}")
            if not raw:
                continue
            post = raw.decode("utf-8", "replace").replace("\r\n", "\n").split("\n")
            pre = reverse_apply(post, hunks)
            added = {l[1:].strip() for hk in hunks for l in hk[4] if l.startswith("+") and l[1:].strip()}
            cands = []
            for d in (all_definitions(pre, header) if pre is not None else []):
                cands.append(("pre", norm(d)))
            for d in all_definitions(post, header):
                cands.append(("post", norm(d)))
            for kind, lines in cands:
                pred = [l for l in lines if l not in added] if kind == "pre" else None
                score = min(symdiff(ds, lines), symdiff(ds, pred) if pred is not None else 10 ** 9)
                if best is None or score < best["score"]:
                    best = dict(score=score, path=path, kind=kind, lines=lines, pred=pred, added=added)
        if best is None:
            rec["status"] = "not_found"; out.append(rec); continue
        rec["status"] = "found"
        rec["path"] = best["path"]
        # recompute against the best pre candidate in that file, if any
        pre_lines = best["lines"] if best["kind"] == "pre" else None
        if pre_lines is None:
            rec["status"] = "found_post_only"
            rec["equal_post"] = ds == best["lines"]
            out.append(rec); continue
        pred = best["pred"]
        removed = Counter(pre_lines) - Counter(pred)
        rec.update(equal_pre=ds == pre_lines, equal_rule=ds == pred,
                   rule_removes=sum(removed.values()),
                   rule_removes_close=removed.get("}", 0),
                   rule_removes_kinds=sorted(removed)[:8],
                   residual_symdiff=symdiff(ds, pred),
                   source_close_lines=sum(1 for l in pre_lines if l == "}"),
                   dataset_close_lines=sum(1 for l in ds if l == "}"))
        out.append(rec)
        if n % 25 == 0:
            print(n, i, group, rec["status"], flush=True)

    (HERE / "source_rule.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    cols = ["id", "group", "in52", "project", "commit", "label", "tail_flag", "missing_lf", "double_newline", "status",
            "path", "equal_pre", "equal_rule", "rule_removes", "rule_removes_close", "residual_symdiff",
            "source_close_lines", "dataset_close_lines"]
    with open(HERE / "source_rule.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow({**r, "commit": r["commit"][:12]})
    print("done", Counter(r["status"] for r in out))


if __name__ == "__main__":
    main()
