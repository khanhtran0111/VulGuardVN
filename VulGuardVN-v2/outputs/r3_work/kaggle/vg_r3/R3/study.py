"""Offline audit of the locked R2 benchmarks. No new split or label assignment."""
from collections import Counter
from functools import partial
import json
import zipfile
from pathlib import Path
import numpy as np
from cpu.kiem_chung import read_scores
from frozen import fit, bv_reader
import layout

BASE = Path(__file__).resolve().parent
REF = BASE / "frozen" / "seed42.r2"
DX = BASE / "frozen" / "design.json"
SEEDS = (43, 44)
DRAWS = 2000
SRC = {
    "devign": ("0a3b2d561dc6280e53795886ede727d0045c016d083905ba3e9ce384a7eab246",
               "25d1aaf55fc9d99fade4e714e312e5a4c4c741b19da2f6b38d1017cb983742ec"),
    "bigvul": ("aa5f4fd783eb071cbe73fb6a2dfd3d39bed8eb3472548a074dc450a0d14479b6",
               "75f49855171542dd57aca4bbd340388cf9644a2e25898b924b7b5b7ec30e20b6")
}
# Fit task names correspond to output columns. Extra columns from raw require NO extra fits.
JOBS = {"devign": ("raw", "cx_e", "cx_c", "flip_e", "flip_c"),
        "bigvul": ("raw", "cx")}
MINIMAL = {"devign": ("lf",), "bigvul": ("trail","lead","both")}
HASHES = {"frozen/fit.py":"35d1ec41dfd4268544e200cebf44bcd1229ad54ff7803afe49148d5f2a15ac16",
          "frozen/seed42.r2":"eb6648bd229ef2cd7573997320ee6bb2ea11d9b7544bcbe97bcc2f3c26b787c7"}
CODE = ("r3.py","study.py","engine.py","layout.py","analysis_r3.py","cpu/kiem_chung.py",
        "frozen/fit.py","frozen/bv_reader.py","frozen/seed42.r2","frozen/design.json","protocol.json",
        "frozen/__init__.py","cpu/__init__.py","check_gpu.py")

def require(ok, message):
    if not ok:
        raise ValueError(message)

def check_hash(path, expected):
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(f"Missing file: {path} (expected SHA256 {expected})")
    actual = fit.file_sha(Path(path))
    require(actual == expected, f"SHA256 mismatch for {path}: {actual} (expected {expected}). Use the exact R2 file.")

def recipe():
    hashes = {p:fit.file_sha(BASE/p) for p in CODE}
    for p,value in HASHES.items():
        require(hashes[p]==value, "Modified R2 reference: " + p)
    return hashes

def read_design(dataset, path):
    if dataset=="devign":
        require(path is None, "Devign uses its bundled locked design. Omit --design.")
        path=DX
    check_hash(path,SRC[dataset][1])
    design=json.loads(path.read_bytes())
    lookup={r["id"]:r for r in design["rows"]}
    rows=[lookup[i] for i in design["test"]]
    require(len(lookup)==len(rows)==len(design["rows"])==len(set(design["test"])), "Design row identity mismatch")
    expected = (2732,1255,1185,1899,907) if dataset=="devign" else (20271,864,12127,330,246)
    require((len(rows),sum(r["label"] for r in rows),sum(r["exposed"] for r in rows),
             len({r["group"] for r in rows}),len(design["matched_train_ids"])) == expected,"Unexpected cohort")
    require(not ({r["group"] for r in rows if r["exposed"]} & {r["group"] for r in rows if not r["exposed"]}),
            "Resampling clusters must not span exposure strata")
    return design,rows

def load(dataset, source, design_path):
    design,rows=read_design(dataset,design_path)
    if dataset=="devign":
        # Same sorted common core and ordered pair slots as the N1/N2 fit.
        records,design,_=fit.read_inputs(source,DX)
    else:
        check_hash(source,SRC[dataset][0])
        wanted=set(design["test"])|set(design["train_exposed"])|set(design["train_control"])
        records=bv_reader.read_records(source,wanted)
        require(bv_reader.validate(design,records)==rows,"R2 control rows mismatch")
    for arm in ("train_exposed","train_control"):
        train=design[arm]
        require(len(set(train))==len(train) and not set(train)&set(design["test"]), "Overlapping IDs")
        require(sum(records[i]["target"] for i in train)==(5945 if dataset=="devign" else 775),
                "Unexpected class counts")
    require(all(records[r["id"]]["target"]==r["label"] for r in rows),"Held-out label mismatch")
    return records,design,rows

def variant(records, design, dataset, job):
    require(job in JOBS[dataset],"Invalid fit task")
    arm="exposed" if job.endswith("_e") else "control"
    train=design["train_"+arm]
    if job=="raw":
        return records,train
    targets=set()
    if job.startswith("flip"):
        targets={i for pair in design["matched_train_ids"] for i in pair}
        require(len(targets)==1814 and targets==set(design["train_control"])^set(design["train_exposed"])
                and not targets.intersection(design["test"]),"Unexpected donor slots")
    def edit(i,r):
        return dict(r,func=" ".join(r["func"].split()),target=1-r["target"] if i in targets else r["target"])
    if dataset=="devign":
        updated=[edit(i,r) for i,r in enumerate(records)]
        require(sum(updated[i]["target"] for i in train)==(6072 if targets else 5945),"Wrong Devign fit labels")
        with zipfile.ZipFile(REF) as z:
            ref=json.loads(z.read("N2_devign_R2/interaction.json"))["variants"]["cx_dao" if targets else "cx"]
        digest=fit.digest(json.dumps(updated,ensure_ascii=True,separators=(",",":")).encode("ascii"))
        require(digest==ref["raw_sha256"],"Transformed Devign corpus differs from N2")
    else:
        updated={i:edit(i,r) for i,r in records.items()}
    require(all(updated[i]["target"]==records[i]["target"] for i in design["test"]),"Test labels changed")
    return updated,train

def add_lf(code):
    return code if code.endswith("\n") else code+"\n"

def check_n1_tokens(rows, flags):
    """A new training seed must not change which token sequences see the final LF."""
    with zipfile.ZipFile(REF) as z:
        tag="N1_devign_raw_control/"
        h=json.loads(z.read(tag+"raw_control.evaluation.json"))["scores_sha256"]
        expected=read_scores(z,tag+"raw_control.csv",h,[str(r["id"]) for r in rows],
                            ["originally_missing_lf","changed_tokens"])
    actual=np.array([[f["text_changed"],f["changed"]] for f in flags])
    require(np.array_equal(expected,actual),"LF visibility differs from N1. Check input preprocessing and tokenizer versions.")

def edits(dataset):
    if dataset=="devign":
        return {"lf":add_lf}
    return {k:partial(layout.transform,variant=k) for k in MINIMAL["bigvul"]}

def anchor_stats(records, rows, dataset):
    changes=edits(dataset)
    counts={k:Counter() for k in changes}
    skipped=Counter()
    review={k:[] for k in changes}
    # Deterministic, label-blind spot-check IDs. Never export source text.
    for row in rows:
        i=row["id"]
        code=records[i]["func"]
        if dataset=="bigvul":
            variants=layout.variants(code)
            reason=layout.audit(code)["skip_reason"]
            if reason:
                skipped[reason]+=1
        else:
            variants={"lf":add_lf(code)}
        for key,alt in variants.items():
            if dataset=="bigvul":
                require(code.count("\n")==alt.count("\n") and code.count("\r")==alt.count("\r")
                        and code.translate({32:None,9:None})==alt.translate({32:None,9:None}),
                        f"Non-layout edit: {i}")
            if code!=alt:
                counts[key]["text_changed"]+=1
                counts[key]["positive_changed"]+=int(row["label"])
                review[key].append((fit.digest(f"42/{i}".encode()),i))
        if all(alt==code for alt in variants.values()):
            review.setdefault("unchanged",[]).append((fit.digest(f"42/{i}".encode()),i))
    if dataset=="devign":
        require(counts["lf"]["text_changed"]==counts["lf"]["positive_changed"]==181,"Devign N1 mismatch")
    return dict(changes={k:{a:v[a] for a in ("text_changed","positive_changed")} for k,v in counts.items()},
                protected_fragments=dict(skipped),check_ids={k:[i for h,i in sorted(v)[:10]] for k,v in review.items()})

def baseline(dataset,rows):
    ids=[str(r["id"]) for r in rows]
    arms=["score_exposed","score_control"]
    out={}
    with zipfile.ZipFile(REF) as z:
        if dataset=="devign":
            h=json.loads(z.read("N1_devign_raw_control/raw_control.evaluation.json"))["scores_sha256"]
            raw=read_scores(z,"N1_devign_raw_control/raw_control.csv",h,ids,["archived_raw","replay_raw","replay_lf"])
            require(np.array_equal(raw[:,0],raw[:,1]),"N1 raw disagreement")
            out.update(raw=raw[:,1],lf=raw[:,2])
            meta=json.loads(z.read("N2_devign_R2/interaction.json"))["meta"]
            for v,prefix in (("cx","cx"),("cx_dao","flip")):
                x=read_scores(z,"N2_devign_R2/"+v+"_unixcoder.csv",meta[v]["scores_sha256"],ids,arms)
                out[prefix+"_e"],out[prefix+"_c"]=x.T
        else:
            n4=json.loads(z.read("N4_bigvul_R2/interaction.json"))
            for key,n,h in [("raw","N3_bigvul_unixcoder/scores.csv",n4["raw_scores_sha256"]),
                            ("cx","N4_bigvul_R2/cx_scores.csv",n4["variants"]["cx"]["scores_sha256"])]:
                out[key]=read_scores(z,n,h,ids,arms)[:,1]
    return out

def plan(dataset,records,design,rows):
    baseline(dataset,rows)
    tasks={}
    for job in JOBS[dataset]:
        data,train=variant(records,design,dataset,job)
        tasks[job]={"train_n":len(train),"train_pos":sum(data[i]["target"] for i in train),
                    "ordered_slots_sha256":fit.digest(fit.json_bytes(train))}
        del data
    return dict(study="R3-v1",dataset=dataset,inputs_sha256=list(SRC[dataset]),files=recipe(),
                training_seeds=list(SEEDS),reference_seed=42,bootstrap_seed=42,paired_draws=DRAWS,
                test_order_sha256=fit.digest(fit.json_bytes(design["test"])),test_n=len(rows),
                jobs=tasks,pretrained=fit.WEIGHTS_SHA256,revision=fit.REVISION,model=fit.UNIX,
                minimal_edits=list(MINIMAL[dataset]),layout=anchor_stats(records,rows,dataset))

def read_lock(path,dataset):
    raw=path.read_bytes()
    stored=json.loads(raw)
    require(stored["plan"]["dataset"]==dataset and stored["plan"]["files"]==recipe(),
            "Lock does not match dataset, code or reference files")
    require(stored["plan"]["inputs_sha256"]==list(SRC[dataset]) and
            stored["plan"]["training_seeds"]==list(SEEDS) and stored["plan"]["paired_draws"]==DRAWS and
            stored["plan"]["model"]==fit.UNIX and stored["plan"]["pretrained"]==fit.WEIGHTS_SHA256 and
            stored["plan"]["revision"]==fit.REVISION and stored["plan"]["bootstrap_seed"]==42,
            "Not this R3 protocol")
    return stored,fit.digest(raw)

