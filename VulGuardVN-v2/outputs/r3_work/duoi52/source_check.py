"""Compare sampled Devign functions with the upstream source at the cited commit.

Sampling (fixed before looking at sources):
  * group 52: up to 3 IDs per (missing final LF, cx over 512) combination,
    ordered by SHA-256("42/{id}") as suggested in DUOI_DEVIGN.md;
  * controls from the 2,732 test IDs outside the 52, same ordering:
    tail-flagged, missing-LF-only, other positives, negatives (3 each).

For each function: download <repo>/commit/<sha>.patch and the post-commit
file(s) from raw.githubusercontent.com, rebuild the pre-commit file by
reverse-applying the patch, locate the function by its header line and
extract it by brace matching. Compare the dataset text with both versions
after stripping each line and dropping blank lines.
Output: source_check.json + source_check.csv (no function bodies written).
"""
import csv, hashlib, json, re, sys, time, urllib.request
from collections import Counter
from pathlib import Path

O = Path("d:/Code/UET/VulGuardVN/VulGuardVN-v2/outputs")
K = O / "advisor_kits/VulGuardVN_R3_1/R3_1/ket_qua/devign"
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
REPO = {"qemu": "qemu/qemu", "FFmpeg": "FFmpeg/FFmpeg"}


def h(i):
    return hashlib.sha256(f"42/{i}".encode()).hexdigest()


def fetch(url, name):
    p = CACHE / name
    if p.exists():
        return p.read_bytes()
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            p.write_bytes(data)
            time.sleep(0.5)
            return data
        except urllib.error.HTTPError as e:
            if e.code == 404:
                p.write_bytes(b"")
                return b""
            time.sleep(3)
        except Exception:
            time.sleep(3)
    return None


def parse_patch(text):
    """Return {path: [hunk,...]} with hunk=(old_start, old_len, new_start, new_len, lines)."""
    files, cur, hunk = {}, None, None
    for line in text.split("\n"):
        if line.startswith("diff --git "):
            cur, hunk = None, None
            continue
        if line.startswith("+++ "):
            path = line[4:].strip()
            cur = None if path == "/dev/null" else path[2:]
            if cur is not None:
                files.setdefault(cur, [])
            continue
        if line.startswith("--- "):
            continue
        m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
        if m and cur is not None:
            hunk = [int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1), []]
            files[cur].append(hunk)
            continue
        if hunk is not None and cur is not None and line[:1] in (" ", "+", "-"):
            hunk[4].append(line)
        elif hunk is not None and line.startswith("\\"):
            continue
        elif line.startswith("-- ") or line == "--":
            hunk = None
    return files


def reverse_apply(post_lines, hunks):
    out = list(post_lines)
    for old_start, old_len, new_start, new_len, lines in sorted(hunks, key=lambda x: -x[2]):
        new_part = [l[1:] for l in lines if l[0] in " +"]
        old_part = [l[1:] for l in lines if l[0] in " -"]
        s = new_start - 1 if new_len else new_start
        if out[s:s + len(new_part)] != new_part:
            return None
        out[s:s + len(new_part)] = old_part
    return out


def strip_code(src):
    """Replace comments, strings, char literals by spaces (keep newlines)."""
    res, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            res.append(re.sub(r"[^\n]", " ", src[i:j])); i = j
        elif src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            res.append(" " * (j - i)); i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            res.append(" " * (j - i)); i = j
        else:
            res.append(c); i += 1
    return "".join(res)


def extract_function(lines, header):
    """Find the first line whose stripped text equals the header; brace-match to the end."""
    key = header.strip()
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
                break  # prototype, not a definition
        if end is None:
            continue
        return text[:end + 1].split("\n")
    return None


def norm(lines):
    return [l.strip() for l in lines if l.strip()]


def compare(ds, src):
    a, b = norm(ds), norm(src)
    ca, cb = Counter(a), Counter(b)
    missing = cb - ca   # in source, not in dataset
    extra = ca - cb     # in dataset, not in source
    b_wo_close = [x for x in b if x != "}"]
    return dict(equal=a == b, equal_after_dropping_close_lines=(a == b_wo_close),
                missing=dict(missing), extra=dict(extra),
                n_dataset=len(a), n_source=len(b))


def main():
    F = json.load(open(O / "vgp/data/devign/function.json", encoding="utf-8"))
    rows52 = list(csv.DictReader(open(K / "devign_52.csv", encoding="utf-8-sig")))
    test = list(csv.DictReader(open(K / "devign_test_2732_diem_va_co.csv", encoding="utf-8-sig")))
    ids52 = {int(r["id_trong_function_json"]) for r in rows52}
    sample = []
    combos = {}
    for r in rows52:
        combos.setdefault((r["thieu_LF_cuoi"], r["cx_vuot_512"]), []).append(int(r["id_trong_function_json"]))
    for key in sorted(combos):
        for i in sorted(combos[key], key=h)[:3]:
            sample.append((i, f"52:LF{key[0]}_over{key[1]}"))
    ctrl = {"ctrl:tail_flag": [], "ctrl:missing_lf_only": [], "ctrl:other_pos": [], "ctrl:neg": []}
    for r in test:
        i = int(r["id_trong_function_json"])
        if i in ids52:
            continue
        tail = r["duoi_khac_ngoac_dong"] == "1"
        lf = r["thieu_LF_cuoi"] == "1"
        lab = r["nhan"] == "1"
        if tail:
            ctrl["ctrl:tail_flag"].append(i)
        elif lf:
            ctrl["ctrl:missing_lf_only"].append(i)
        elif lab:
            ctrl["ctrl:other_pos"].append(i)
        else:
            ctrl["ctrl:neg"].append(i)
    for g, ids in ctrl.items():
        for i in sorted(ids, key=h)[:3]:
            sample.append((i, g))

    results = []
    for i, group in sample:
        f = F[i]
        proj, sha = f["project"], f["commit_id"]
        repo = REPO[proj]
        code = f["func"]
        header = next(l for l in code.split("\n") if l.strip())
        rec = dict(id=i, group=group, project=proj, commit=sha, label=f["target"],
                   tail_flag=not code.rstrip().endswith("}"), missing_lf=not code.endswith("\n"),
                   close_only_lines=sum(1 for l in code.split("\n") if l.strip() == "}"))
        patch = fetch(f"https://github.com/{repo}/commit/{sha}.patch", f"{proj}_{sha}.patch")
        if not patch:
            rec["status"] = "patch_unavailable"; results.append(rec); continue
        files = parse_patch(patch.decode("utf-8", "replace"))
        rec["files_changed"] = len(files)
        found = None
        for path, hunks in files.items():
            if not re.search(r"\.(c|h|cc|cpp|inc|S)$", path):
                continue
            raw = fetch(f"https://raw.githubusercontent.com/{repo}/{sha}/{path}",
                        f"{proj}_{sha}_{path.replace('/', '__')}")
            if not raw:
                continue
            post = raw.decode("utf-8", "replace").replace("\r\n", "\n").split("\n")
            pre = reverse_apply(post, hunks)
            fpost = extract_function(post, header)
            fpre = extract_function(pre, header) if pre is not None else None
            if fpre is None and fpost is None:
                continue
            found = dict(path=path, pre_rebuilt=pre is not None,
                         vs_pre=compare(code.split("\n"), fpre) if fpre else None,
                         vs_post=compare(code.split("\n"), fpost) if fpost else None,
                         source_close_only_lines_pre=(sum(1 for l in fpre if l.strip() == "}") if fpre else None))
            added = Counter(l[1:].strip() for hk in hunks for l in hk[4] if l.startswith("+") and l[1:].strip())
            removed = Counter(l[1:].strip() for hk in hunks for l in hk[4] if l.startswith("-") and l[1:].strip())
            found["patch_adds_close_line"] = added.get("}", 0)
            found["patch_removes_close_line"] = removed.get("}", 0)
            if fpre:
                miss = found["vs_pre"]["missing"]
                found["missing_vs_pre_all_in_added_lines"] = all(k in added for k in miss)
                found["missing_vs_pre_kinds"] = sorted(miss)[:12]
            break
        if found is None:
            rec["status"] = "function_not_found_in_changed_files"
        else:
            rec["status"] = "found"
            rec.update(found)
        results.append(rec)
        print(i, group, rec["status"], flush=True)
    (HERE / "source_check.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(HERE / "source_check.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "group", "project", "commit", "label", "tail_flag", "missing_lf", "close_only_lines_dataset",
                    "status", "path", "close_only_lines_source_pre", "equal_pre", "equal_pre_minus_close",
                    "equal_post", "equal_post_minus_close", "n_missing_vs_pre", "n_extra_vs_pre",
                    "patch_adds_close", "missing_all_in_added", "missing_kinds"])
        for r in results:
            vp, vq = r.get("vs_pre") or {}, r.get("vs_post") or {}
            w.writerow([r["id"], r["group"], r["project"], r["commit"][:12], r["label"], int(r["tail_flag"]),
                        int(r["missing_lf"]), r["close_only_lines"], r["status"], r.get("path", ""),
                        r.get("source_close_only_lines_pre", ""), vp.get("equal", ""),
                        vp.get("equal_after_dropping_close_lines", ""), vq.get("equal", ""),
                        vq.get("equal_after_dropping_close_lines", ""),
                        sum((vp.get("missing") or {}).values()), sum((vp.get("extra") or {}).values()),
                        r.get("patch_adds_close_line", ""), r.get("missing_vs_pre_all_in_added_lines", ""),
                        " | ".join(r.get("missing_vs_pre_kinds", []))[:200]])


if __name__ == "__main__":
    main()
