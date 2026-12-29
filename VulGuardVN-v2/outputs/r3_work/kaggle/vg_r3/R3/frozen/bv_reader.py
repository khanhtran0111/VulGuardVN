"""R2 bigvul/score_cpu.py (17918a6f…), unchanged input and validation routines."""
import csv, json
from collections import Counter
ARMS=("exposed","control")

def read_records(path, wanted):
    csv.field_size_limit(2**31-1)
    selected = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "project", "commit", "file", "label", "code"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("records.csv requires id,project,commit,file,label,code.")
        for raw in reader:
            uid = raw["id"].strip()
            if uid not in wanted:
                continue
            if uid in selected or raw["label"].strip() not in {"0", "1"} or not raw["code"].strip():
                raise ValueError(f"Invalid or duplicate selected Big-Vul record {uid!r}.")
            selected[uid] = {"target": int(raw["label"]), "func": raw["code"],
                             "project": raw["project"].strip(), "commit": raw["commit"].strip(),
                             "file": raw["file"].strip()}
    if selected.keys() != wanted:
        raise ValueError(f"{len(wanted - selected.keys())} manifest IDs are missing.")
    return selected


def validate(design, data):
    test = design["test"]
    valid = set(design["validation"])
    if len(test) != len(set(test)) or not test or set(test) & valid:
        raise ValueError("Invalid or overlapping validation/test anchors.")
    rows = {row["id"]: row for row in design["rows"]}
    if set(rows) != set(test) or len(rows) != len(design["rows"]):
        raise ValueError("Design rows do not cover each test anchor exactly once.")
    train = {a: design[f"train_{a}"] for a in ARMS}
    for ids in train.values():
        if len(ids) != len(set(ids)) or set(ids) & (valid | set(test)):
            raise ValueError("A train arm contains duplicate or held-out IDs.")
    if (len(train["exposed"]) != len(train["control"]) or
            Counter(data[i]["target"] for i in train["exposed"]) != Counter(data[i]["target"] for i in train["control"])):
        raise ValueError("Training sets are not size- and label-matched.")
    slots = [(a, b) for a, b in zip(train["exposed"], train["control"], strict=True) if a != b]
    pairs = [tuple(pair) for pair in design["matched_train_ids"]]
    if not slots or len(pairs) != len(slots) or set(slots) != set(pairs):
        raise ValueError("Unmatched changed training slots.")
    donors = {}
    for a, b in slots:
        left, right = data[a], data[b]
        if (left["target"],left["project"]) != (right["target"],right["project"]):
            raise ValueError("Unmatched donor/control labels or projects.")
        key = (left["project"], left["commit"])
        if key in donors:
            raise ValueError("Expected a single donor per exposed commit.")
        donors[key] = left
    group_for_commit = {}
    for uid in test:
        row, raw = rows[uid], data[uid]
        key = (raw["project"],raw["commit"])
        donor = donors.get(key)
        same_file = raw["file"] == donor["file"] if donor and raw["file"] and donor["file"] else None
        if (row["label"] != raw["target"] or row["project"] != raw["project"]
                or row["commit"] != json.dumps(list(key), ensure_ascii=False, separators=(",",":"))
                or type(row["exposed"]) is not bool or row["exposed"] != (key in donors)
                or row["donor_label"] != (donor["target"] if donor else None)
                or row["same_file"] is not same_file):
            raise ValueError(f"Anchor label/commit/exposure discrepancy for {uid}.")
        if not row["group"] or group_for_commit.setdefault(key, row["group"]) != row["group"]:
            raise ValueError("A test commit has no valid cluster or spans clusters.")
    # Control cannot receive implicit exposure via a common-core record.
    if any((data[i]["project"],data[i]["commit"]) in group_for_commit for i in train["control"]):
        raise ValueError("Control training contains an anchor commit.")
    return [rows[i] for i in test]


