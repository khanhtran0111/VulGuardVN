"""R5.2 exploratory check: for flagged Devign functions classed `other` under the unique mapping,
compare the stored text with both the pre-change definition and the post-change span.
Also tests two post-side rules: the original added-line rule applied to the post span (post_rule_*),
and its mirror that drops the patch's removed lines (mirror_*).

Reuses the R5 unique-mapping code unchanged (text_rules.py, unique.py) and the mapping.csv it produced.
Writes only IDs, counts and flags. No C/C++ text is written. No network, model or GPU.

Usage:
  python -B other23.py --kit R5/mapping --mapping check_mapping/mapping.csv \
      --functions function.json --cache r3_work/duoi52/cache --out other23_out
"""
import argparse
import csv
import difflib
import json
import sys
from collections import Counter
from pathlib import Path


def line_ops(a, b):
    """Lines of a missing from b, and lines of b not in a, by an exact line alignment."""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    missing, extra = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("delete", "replace"):
            missing.extend(range(i1, i2))
        if tag in ("insert", "replace"):
            extra.extend(range(j1, j2))
    return sm.ratio(), missing, extra


def mirrored(hunks, a, b):
    """Mirror of unique.added_lines on the post side: non-blank removed lines of the patch,
    at file level, in hunks whose post range meets [a, b], and in hunks whose removed block sits
    inside [a, b] (position of the removal in post coordinates)."""
    sets = dict(file=set(), intersecting_hunks=set(), within_span=set())
    for _, _, first, count, lines in hunks:
        meets = first <= b and first + max(count, 1) - 1 >= a
        cur = first
        for line in lines:
            if line.startswith("-") and line[1:].strip():
                t = line[1:].strip()
                sets["file"].add(t)
                if meets:
                    sets["intersecting_hunks"].add(t)
                if a <= cur <= b:
                    sets["within_span"].add(t)
            if line[0] in " +":
                cur += 1
    return sets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "mapping", "functions", "cache", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("Choose a fresh output folder")
    sys.path.insert(0, str(a.kit.resolve()))
    from text_rules import parse_patch, norm, observe
    from unique import unique_match, added_lines

    data = json.loads(a.functions.read_bytes())
    rows = list(csv.DictReader(a.mapping.open(encoding="utf8")))
    targets = [r for r in rows if r["group"] == "cue" and r["status"] == "unique" and r["observed"] == "other"]

    def loader(key):
        def post(path):
            f = a.cache / (key + "_" + path.replace("/", "__"))
            return f.read_text("utf8", "replace").replace("\r\n", "\n").split("\n") if f.is_file() else None
        return post

    out = []
    for r in targets:
        i = int(r["idx"])
        rec = data[i]
        key = rec["project"] + "_" + rec["commit_id"]
        files = parse_patch((a.cache / (key + ".patch")).read_text("utf8", "replace"))
        post = loader(key)
        text = rec["func"].split("\n")
        header = next(s for s in text if s.strip())
        status, _, m = unique_match(header, files, post)
        assert status == "unique", i
        original, hunks, s0, s1 = m
        path = next(p for p, h in files.items() if h is hunks)
        stored, pre, after = norm(text), norm(original), norm(post(path)[s0 - 1:s1])
        r_pre, miss_pre, extra_pre = line_ops(pre, stored)
        r_post, miss_post, extra_post = line_ops(after, stored)
        vs_post = observe(stored, after)
        mirror = mirrored(hunks, s0, s1)
        mirror_exact = {k: int([x for x in after if x not in v] == stored) for k, v in mirror.items()}
        plus = {l[1:].strip() for hs in files.values() for *_, ls in hs for l in ls if l[:1] == "+" and l[1:].strip()}
        rule_post = {k: int([x for x in after if x not in v] == stored) for k, v in added_lines(hunks, s0, s1).items()}
        if pre == after:
            verdict = "function_not_changed_by_commit"
        elif vs_post == "unchanged":
            verdict = "post_version_intact"
        elif vs_post == "deletion":
            verdict = "post_version_minus_lines"
        else:
            verdict = "neither"
        out.append(dict(
            idx=i, label=rec["target"], pilot=r["pilot"], newly_located=int(r["old_located"] != "1"),
            stored_lines=len(stored), pre_lines=len(pre), post_lines=len(after),
            pre_equals_post=int(pre == after),
            vs_pre=observe(stored, pre), ratio_pre=round(r_pre, 4),
            missing_vs_pre=len(miss_pre), extra_vs_pre=len(extra_pre),
            vs_post=vs_post, ratio_post=round(r_post, 4),
            missing_vs_post=len(miss_post), extra_vs_post=len(extra_post),
            missing_vs_post_all_close_brace=int(bool(miss_post) and all(after[k] == "}" for k in miss_post)),
            missing_vs_post_includes_last=int(bool(miss_post) and miss_post[-1] == len(after) - 1),
            missing_vs_post_all_patch_added=int(bool(miss_post) and all(after[k] in plus for k in miss_post)),
            extra_vs_pre_patch_added=sum(stored[k] in plus for k in extra_pre),
            verdict=verdict,
            mirror_file_exact=mirror_exact["file"],
            mirror_intersecting_hunks_exact=mirror_exact["intersecting_hunks"],
            mirror_within_span_exact=mirror_exact["within_span"],
            post_rule_file_exact=rule_post["file"],
            post_rule_intersecting_hunks_exact=rule_post["intersecting_hunks"],
            post_rule_within_span_exact=rule_post["within_span"]))

    a.out.mkdir(parents=True)
    with (a.out / "other23.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    summary = dict(n=len(out), verdict=dict(Counter(r["verdict"] for r in out)),
                   verdict_newly_located=dict(Counter(r["verdict"] for r in out if r["newly_located"])),
                   verdict_without_pilot=dict(Counter(r["verdict"] for r in out if r["pilot"] == "0")),
                   labels=dict(Counter(r["label"] for r in out)),
                   mirror_exact_among_post_minus_lines={k: sum(r[k] for r in out if r["verdict"] == "post_version_minus_lines")
                       for k in ("mirror_file_exact", "mirror_intersecting_hunks_exact", "mirror_within_span_exact")},
                   post_rule_exact_among_post_minus_lines={k: sum(r[k] for r in out if r["verdict"] == "post_version_minus_lines")
                       for k in ("post_rule_file_exact", "post_rule_intersecting_hunks_exact", "post_rule_within_span_exact")},
                   missing_all_patch_added=sum(r["missing_vs_post_all_patch_added"] for r in out if r["verdict"] == "post_version_minus_lines"),
                   keeps_some_patch_added=sum(r["extra_vs_pre_patch_added"] > 0 for r in out if r["verdict"] == "post_version_minus_lines"),
                   note="Exploratory, post hoc. Locked R5 classification unchanged.")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
