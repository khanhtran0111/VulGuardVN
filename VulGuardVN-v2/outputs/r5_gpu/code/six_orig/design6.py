"""Fixed membership and position-matched design for the archived Devign study only."""
from collections import Counter, defaultdict, deque
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import zipfile

HERE = Path(__file__).resolve().parent
SEEDS = (123456, 43, 44)
REV = "3b0952feddeffad0063f274080e3c23d75e7eb39"
FNS = "0a3b2d561dc6280e53795886ede727d0045c016d083905ba3e9ce384a7eab246"
SIX = "1e5fdcf6bf8b1eba6fd749b73e1b0b5f7742c896f263fc4f55efd58451480da9"
REF = {
    "plan_r4.json": "9a1f6d71d6909c48ae01fd99a62e49574b6a7e5ea0fe6629f2cab435d714e79e",
    "r4_lock.json": "8c059cb6a16ab7200905f2c0f1081a19180fa79ddb412f97e9ad692e6985c18c",
    "r4_correct.json": "75353c77e48db6300ee38fae1ee8eb3004254b242a73293d09f1de43982b0bc3",
    "../paired/membership.csv": "0d3195567cb093bd1302516e8a312a9e741205ab6fecbe1309213034c269a805",
}
EXPECTED = {"n":12896, "positive":6544, "same":10172, "replaced":2724, "size":[6841,2302,2018,1309,426],
            "no_lf":1222, "non_close":523, "train_touches_test":2014, "test_touches_train":1589}
EXPECTED_FILES = {
    "six_orig_ref.txt": "1e5fdcf6bf8b1eba6fd749b73e1b0b5f7742c896f263fc4f55efd58451480da9",
    "six_orig_train.txt": "ff925d9aa8cdfbc066c8e3a53cb7325e8c04be38b9a07bc3f3f1656b5723e04f",
    "pairs.csv": "854c0cce03aec55da08701705a4c0fab48aef5b8f10c5cf7d58512a32784f73e",
    "test_groups.csv": "6213e03e363a9afbba0101dbb02d16ef1538fa0c2954b83fbe9ca269cb0178d1"
}
EXPOSURE_HASH = "8d1382202e73ee0acc168a384269d7b19bac292a23ace243a2a895e214ced933"
PROGRAMS = ("design6.py","run6.py","train6.py","stats6.py")
POLICY = dict(exposure_csv=EXPOSURE_HASH, release="R5.2", arm="six_orig", seeds=list(SEEDS), prior="R4 core7, R5 TF-IDF and both CPU checks known",
              design="supplementary sensitivity analysis after R4, no resampling of train",
              codebert_revision=REV, functions_sha256=FNS, r4=REF, ref_order_sha256=SIX,
              budget_estimate_T4_gpu_hours=4.93, gpu="2 x T4", precision="fp32", epochs=5,
              updates_per_epoch=403, batch=32, eval_batch=64, lr=0.00002, warmup=0.1, grad_accum=1,
              selection="highest validation accuracy rounded to 4 decimals, first on ties, p > 0.5",
              primary="mean paired accuracy six_orig minus clean, all 2732, selected epoch",
              secondary=["six_orig minus matched", "matched minus clean R4 reference",
                         "selected epoch and epoch 5", "no_cue: neither missing LF nor final non-close (2526)",
                         "subgroup differences of paired accuracy contrasts, same groups on each side",
                         "fixed full 1777/955; matched 1554/1178; six_orig 1589/1143",
                         "all subgroup, no-cue and between-group contrasts are secondary",
                         "no selection of seeds or endpoints by sign, significance or effect magnitude"],
              rehearsal=dict(groups="first 64/next 64/next 64 IDs from ordered train, disjoint",
                             epochs=5, ignored=True, expected_steps=10),
              interpretation="R4 remains primary. Descriptive 95% intervals, not multiplicity-adjusted. "
                             "Report all seeds including null/negative outcomes. No causal attribution to size alone.",
              bootstrap=dict(draws=2000, seed=42, unit="R3.1 clusters, paired seeds fixed"))
def check(cond, msg):
    if not cond:
        raise ValueError(msg)

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha(b):
    return hashlib.sha256(b).hexdigest()

def digest(p):
    with Path(p).open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()

def checked(path, expected):
    b = Path(path).read_bytes()
    check(sha(b) == expected, "Sai SHA-256 đầu vào " + str(path))
    return b

def dump(d):
    return (json.dumps(d, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()

def ids_bytes(ids):
    return "".join(f"{i}\n" for i in ids).encode()

def csv_bytes(header, rows):
    b = io.StringIO()
    w = csv.writer(b, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return b.getvalue().encode()

def codes():
    return {k:digest(HERE/k) for k in PROGRAMS}

def references():
    files = {k:checked(HERE/k, h) for k,h in REF.items()}
    plan = json.loads(files["plan_r4.json"])
    lock = json.loads(files["r4_lock.json"])
    tab = list(csv.DictReader(io.StringIO(files["../paired/membership.csv"].decode())))
    ids = dict(plan["train"], test=plan["test"])
    labels = {}
    for role in ("test","valid"):
        subset = [r for r in tab if r["role"] == role]
        ids[role] = [int(r["idx"]) for r in subset]
        labels[role] = [int(r["label"]) for r in subset]
    test = [r for r in tab if r["role"] == "test"]
    for k,t in ids.items():
        check(len(t)==len(set(t)) and sha(ids_bytes(t)) == lock["exports"][k+".txt"], "Sai ID "+k)
    check(plan["test"]==ids["test"] and plan["test_groups"]==[r["group"] for r in test], "Sai thứ tự test")
    check(len(set(ids["full"]+ids["valid"]+ids["test"]))==27318, "Giao nhau giữa các phân hoạch")
    base = {}
    for k,s in json.loads(files["r4_correct.json"]).items():
        sel,arm,seed=k.split("/")
        check(len(s)==2732 and set(s)<={"0","1"}, "Sai tham chiếu R4")
        base[sel,arm,int(seed)]=[x=="1" for x in s]
    return dict(ids=ids, labels=labels, clusters=plan["test_groups"],
                full=[r["full"]=="1" for r in test], base=base)

def size_bin(n):
    return 0 if n==1 else 1 if n==2 else 2 if n<=4 else 3 if n<=9 else 4

def order(i):
    return hashlib.sha256(f"official-42/{i}".encode()).digest()

def matched_positions(full, clean, features):
    """R5 selects membership. Pairing affects only position, never membership."""
    quota = Counter(features[i] for i in clean)
    pool = defaultdict(list)
    for i in sorted(full, key=order):
        pool[features[i]].append(i)
    chosen = set()
    for k,n in quota.items():
        check(len(pool[k])>=n,"Thiếu ID trong một tầng")
        chosen.update(pool[k][:n])
    common = set(clean) & chosen
    archived = [i for i in clean if i in common] + sorted(chosen-common)
    extra = defaultdict(deque)
    for i in sorted(chosen-common, key=order):
        extra[features[i]].append(i)
    paired = [i if i in common else extra[features[i]].popleft() for i in clean]
    check(len(chosen)==len(paired)==len(clean) and set(paired)==chosen, "Lỗi hoán vị")
    check(all(features[a]==features[b] and (a not in common or a==b)
              for a,b in zip(clean,paired)), "Sai vị trí ghép cặp")
    return archived, paired

def exposure_bytes(keys, ids, paired):
    """One contribution per exposed test ID, not one per distinct training ID."""
    from statistics import median
    test_counts = Counter(keys[i] for i in ids["test"])
    result=[]
    for arm in ("full", "matched", "six_orig"):
        counts=Counter(keys[i] for i in (paired if arm=="six_orig" else ids[arm]))
        both=set(test_counts) & set(counts)
        train_n=sum(counts[c] for c in both)
        per_id=[counts[keys[i]] for i in ids["test"] if counts[keys[i]]]
        edges=sum(counts[c]*test_counts[c] for c in both)
        check(edges==sum(per_id) and edges>0, "Sai số cặp cùng commit")
        result.append([arm,len(both),train_n,len(per_id),edges,round(edges/len(per_id),6),
                       median(per_id),max(per_id),round(train_n/len(per_id),6)])
    return csv_bytes(["arm","shared_commits","train_exposed","test_exposed","pairs",
                      "mean_train_per_exposed_test","median","max","distinct_count_ratio"], result)

def derive(rows, ref):
    ids = ref["ids"]
    full,clean,test = (ids[k] for k in ("full","clean","test"))
    check(len(rows)==27318, "Sai cỡ dữ liệu")
    keys = [(r["project"],r["commit_id"]) for r in rows]
    for role in ("valid","test"):
        check([int(rows[i]["target"]) for i in ids[role]]==ref["labels"][role],"Nhãn không khớp R4")
    freq=Counter(keys[i] for i in full)
    features={}
    for i in full:
        s=rows[i]["func"]
        features[i]=(keys[i][0], int(rows[i]["target"]), max(1,len(s.split())).bit_length()-1,
                     not s.endswith("\n"), not s.rstrip().endswith("}"), size_bin(freq[keys[i]]))
    archived, paired=matched_positions(full,clean,features)
    check(sha(ids_bytes(archived))==SIX,"Danh sách six_orig khác tham chiếu TF-IDF R5")
    train_keys={keys[i] for i in paired}
    test_keys={keys[i] for i in test}
    check(not test_keys.intersection(keys[i] for i in clean),"clean không còn độc lập theo commit")
    check([keys[i] in freq for i in test]==ref["full"],"Sai nhóm full")
    touch=[keys[i] in train_keys for i in test]
    n_same=sum(i==j for i,j in zip(clean,paired))
    sizes=Counter(features[i][5] for i in paired)
    result=dict(n=len(paired),positive=sum(features[i][1] for i in paired),
                same=n_same,replaced=len(paired)-n_same,size=[sizes[k] for k in range(5)],
                no_lf=sum(features[i][3] for i in paired),non_close=sum(features[i][4] for i in paired),
                train_touches_test=sum(keys[i] in test_keys for i in paired),test_touches_train=sum(touch))
    check(result==EXPECTED,f"Sai cơ cấu {result}")
    check(exposure_bytes(keys,ids,paired)==checked(HERE/"verified/exposure.csv",EXPOSURE_HASH),
          "Sai thống kê số hàm cùng commit")
    return export_plan(ref,archived,paired,touch)

def export_plan(ref,archived,paired,touch):
    return {"six_orig_ref.txt":ids_bytes(archived), "six_orig_train.txt":ids_bytes(paired),
            "pairs.csv":csv_bytes(["slot","clean_id","six_orig_id","same"],
                   ((k,i,j,int(i==j)) for k,(i,j) in enumerate(zip(ref["ids"]["clean"],paired)))),
            "test_groups.csv":csv_bytes(["idx","group","shared_full","shared_six"],
                   ((i,g,int(u),int(v)) for i,g,u,v in zip(ref["ids"]["test"],ref["clusters"],ref["full"],touch)))}

def prepare(functions,out,cpu_environment=None):
    ref=references()
    data=derive(json.loads(checked(functions,FNS)),ref)
    check({k:sha(b) for k,b in data.items()}==EXPECTED_FILES,"Khác bảng đối chiếu R5.2")
    lock=dict(policy=POLICY,cpu_environment=cpu_environment,programs=codes(),composition=EXPECTED,created_utc=utc(),
              python=platform.python_version(),files={k:sha(b) for k,b in data.items()})
    data["six_lock.json"]=dump(lock)
    fingerprint=sha(data["six_lock.json"])
    data["six_lock.sha256"]=(fingerprint+"\n").encode()
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    for name,b in data.items():
        (out/name).write_bytes(b)
    with zipfile.ZipFile(out/"R52_PLAN.zip","x",zipfile.ZIP_DEFLATED) as z:
        for name,b in data.items():
            z.writestr(name,b)
    verify(out,fingerprint)
    print("PLAN_OK",lock["created_utc"],fingerprint)
    print("TRAIN_ORDER_SHA256",lock["files"]["six_orig_train.txt"])
    print("Upload private:", out/"R52_PLAN.zip")

def verify(plan,pin,functions=None):
    p=Path(plan)
    ref=references()
    check(len(pin)==64 and pin.strip()==(p/"six_lock.sha256").read_text().strip(),"Sai mã khóa đã công bố")
    lock=json.loads(checked(p/"six_lock.json",pin))
    check(lock["policy"]==POLICY and lock["programs"]==codes() and lock["composition"]==EXPECTED,
          "Mã, thiết lập hoặc cơ cấu khác bản khóa")
    names={"six_orig_train.txt","six_orig_ref.txt","pairs.csv","test_groups.csv"}
    check(lock["files"]==EXPECTED_FILES and set(lock["files"])==names,"Thiếu tệp khóa")
    blobs={k:checked(p/k,h) for k,h in lock["files"].items()}
    check(sha(blobs["six_orig_ref.txt"])==SIX,"Sai thứ tự tham chiếu")
    ids=[int(x) for x in blobs["six_orig_train.txt"].splitlines()]
    archive=[int(x) for x in blobs["six_orig_ref.txt"].splitlines()]
    common=set(archive)&set(ref["ids"]["clean"])
    check(len(ids)==len(set(ids))==12896 and set(ids)==set(archive)<=set(ref["ids"]["full"]) and
          len(common)==10172 and all(i==j or i not in common for i,j in zip(ref["ids"]["clean"],ids)),
          "Sai thành viên hoặc thứ tự")
    touch=[r["shared_six"]=="1" for r in csv.DictReader(io.StringIO(blobs["test_groups.csv"].decode()))]
    check(len(touch)==2732 and sum(touch)==1589 and all(not x or y for x,y in zip(touch,ref["full"])),
          "Sai phân tầng")
    check(export_plan(ref,archive,ids,touch)==blobs,"Bảng ghép cặp không khớp")
    rows=None
    if functions is not None:
        rows=json.loads(checked(functions,FNS))
        check(derive(rows,ref)==blobs,"Thiết kế không tái tạo được từ dữ liệu gốc")
    ref.update(train=ids, shared_six=touch, lock=lock)
    return ref,rows
