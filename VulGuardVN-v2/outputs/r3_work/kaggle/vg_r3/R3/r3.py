"""Run the fixed R3 audit. See BAT_DAU.md and CHAY_R3.ipynb."""
import argparse
import csv
from datetime import datetime, timezone
import gc
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import zipfile

from frozen import fit
import study as s

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def note(msg):
    print(msg,flush=True)

def select_jobs(dataset,stage):
    tasks=list(s.JOBS[dataset])
    if stage!="all":
        tasks=[j for j in tasks if j.startswith(stage)]
    s.require(tasks,f"No stage {stage} for {dataset}")
    return tasks

def prepare(a):
    records,design,rows=s.load(a.dataset,a.data,a.design)
    plan=s.plan(a.dataset,records,design,rows)
    if a.model is not None:
        with tempfile.TemporaryDirectory() as tmp:
            _,src=fit.snapshot_source(a.model,Path(tmp))
            note("Verified pretrained weights "+src["weights_sha256"])
    path=a.out/(a.dataset+".lock.json")
    if path.exists():
        current=json.loads(path.read_bytes())
        s.require(current["plan"]==plan,"Existing lock differs. Use the exact previous inputs or a new output directory.")
    else:
        fit.publish(path,fit.json_bytes(dict(created_utc=now(),plan=plan)))
    note(json.dumps(plan["layout"],indent=2))
    note(f"CPU checks passed. {len(plan['jobs'])*len(s.SEEDS)} fits. Lock {path}\nSHA256 {fit.file_sha(path)}")
    note("Archive the exact lock externally before any new fits. No GPU work has started.")

def to_csv(ids,scores,info):
    output=io.StringIO(newline="")
    w=csv.writer(output,lineterminator="\n")
    keys=list(scores)
    fields=("text_changed","changed","length","cut")
    s.require(all(len(v)==len(ids) and all(map(math.isfinite,v)) for v in scores.values()),"Invalid scores")
    w.writerow(["id",*keys,*[k+"__"+field for k in info for field in fields]])
    for n,i in enumerate(ids):
        w.writerow([i,*[scores[k][n] for k in keys],*[int(info[k][n][field]) for k in info for field in fields]])
    return output.getvalue().encode("utf-8")

def parse_csv(src,ids,job,dataset):
    rd=csv.DictReader(io.StringIO(src.decode("utf-8-sig")))
    cols=["raw",*s.MINIMAL[dataset]] if job=="raw" else [job]
    scores={k:[] for k in cols}
    info={k:[] for k in cols} if job=="raw" else {}
    for i,row in zip(ids,rd,strict=True):
        s.require(row["id"]==str(i),"Test order or ID changed")
        for k in scores:
            score=float(row[k])
            s.require(math.isfinite(score),"Nonfinite score")
            scores[k].append(score)
        for k in info:
            d={}
            for name in ("changed","text_changed","cut","length"):
                value=int(row[k+"__"+name])
                if name=="length":
                    s.require(value>0,"Invalid length")
                    d[name]=value
                else:
                    s.require(value in (0,1),"Bad binary flag")
                    d[name]=bool(value)
            s.require(d["cut"]==(d["length"]>512) and (not d["changed"] or d["text_changed"]),"Token metadata inconsistent")
            if not d["changed"]:
                s.require(scores[k][-1]==scores["raw"][-1],"Logits changed for equal effective inputs")
            info[k].append(d)
    return scores,info

def identity(dataset,locksha,seed,job):
    return dict(dataset=dataset,lock_sha256=locksha,seed=seed,job=job)

def task_dir(root,dataset,seed,job):
    return root/dataset/("s"+str(seed))/job

def completed(folder,key,check_state=False):
    receipt=json.loads((folder/"done.json").read_bytes())
    s.require(receipt["identity"]==key,"Wrong task identity in "+str(folder))
    s.check_hash(folder/"scores.csv",receipt["scores_sha256"])
    s.check_hash(folder/"request.json",receipt["request_sha256"])
    request=json.loads((folder/"request.json").read_bytes())
    s.require(request["identity"]==key,"Mismatched request")
    if key["job"]=="raw":
        meta=folder/"state"/"checkpoint.json"
        s.check_hash(meta,receipt["checkpoint_meta_sha256"])
        if check_state:
            s.check_hash(meta.with_name("checkpoint.pt"),json.loads(meta.read_bytes())["sha256"])
    return receipt

def worker(a,seed):
    import torch
    import engine
    s.require(torch.cuda.is_available(),"CUDA required for the confirmed fits. Check Kaggle accelerator.")
    lock,sha=s.read_lock(a.lock,a.dataset)
    records,design,rows=s.load(a.dataset,a.data,a.design)
    s.require(lock["plan"]["test_order_sha256"]==fit.digest(fit.json_bytes(design["test"])) and
              lock["plan"]["minimal_edits"]==list(s.MINIMAL[a.dataset]),"Test order or edits changed")
    runtime=dict(python=platform.python_version(),cuda=torch.version.cuda,hardware=torch.cuda.get_device_name(0),
                 **{p:version(p) for p in ("torch","numpy","transformers","tokenizers")})
    note(f"Seed {seed}: {runtime}")
    tasks=select_jobs(a.dataset,a.stage)
    with tempfile.TemporaryDirectory(prefix="r3-checked-model-") as tmp:
        checkpoint,src=fit.snapshot_source(a.model,Path(tmp))
        for job in tasks:
            folder=task_dir(a.out,a.dataset,seed,job)
            key=identity(a.dataset,sha,seed,job)
            if (folder/"done.json").exists():
                completed(folder,key,True)
                note(f"{seed}/{job}: verified, no refit.")
                continue
            data,train=s.variant(records,design,a.dataset,job)
            actual={"train_n":len(train),"train_pos":sum(data[i]["target"] for i in train),
                    "ordered_slots_sha256":fit.digest(fit.json_bytes(train))}
            s.require(actual==lock["plan"]["jobs"][job],"Training identity mismatch")
            state=folder/"state" if job=="raw" else None
            resumed=bool(state and state.is_dir())
            transforms=s.edits(a.dataset) if job=="raw" else {}
            req=fit.json_bytes(dict(identity=key,runtime=runtime,pretrained=src,training=actual))
            fit.publish(folder/"request.json",req)
            start=now()
            t=time.monotonic()
            note(f"{start}: {a.dataset} s{seed} {job}, n={len(train)}, resume_checkpoint={resumed}")
            scores,info=engine.run(data,train,design["test"],seed,checkpoint,"cuda",state,transforms)
            elapsed=time.monotonic()-t
            if job!="raw":
                scores={job:scores["raw"]}
            else:
                if a.dataset=="devign":
                    s.check_n1_tokens(rows,info["lf"])
                for k in transforms:
                    expected=lock["plan"]["layout"]["changes"][k]
                    observed=[r for r,flags in zip(rows,info[k],strict=True) if flags["text_changed"]]
                    s.require((len(observed),sum(r["label"] for r in observed))==
                              (expected["text_changed"],expected["positive_changed"]),"CPU/GPU text masks differ")
            source=to_csv(design["test"],scores,info)
            parse_csv(source,design["test"],job,a.dataset)
            fit.publish(folder/"scores.csv",source)
            receipt=dict(identity=key,start_utc=start,end_utc=now(),seconds_this_attempt=elapsed,
                         resumed_checkpoint=resumed,request_sha256=fit.digest(req),scores_sha256=fit.digest(source),
                         checkpoint_meta_sha256=fit.file_sha(state/"checkpoint.json") if state else None)
            fit.publish(folder/"done.json",fit.json_bytes(receipt))
            completed(folder,key)
            note(f"Finished {seed}/{job} in {elapsed:.1f}s. Scores saved, no endpoint selection.")
            del data,scores,info,source
            gc.collect()
            torch.cuda.empty_cache()

def run(a):
    s.read_lock(a.lock,a.dataset)
    jobs=select_jobs(a.dataset,a.stage)
    s.require(len(set(a.seeds))==len(a.seeds),"Repeated training seed")
    if a.worker:
        s.require(len(a.seeds)==1,"Internal worker needs a single seed")
        worker(a,a.seeds[0])
        return
    # Separate processes, one fixed training seed per visible GPU. With one GPU, run sequentially.
    import torch
    count=torch.cuda.device_count()
    limit=min(count,len(a.seeds),a.gpus)
    s.require(limit>0,"No GPU detected. Select T4 or run only prepare/summarize on CPU.")
    current=os.environ.get("CUDA_VISIBLE_DEVICES")
    devices=current.split(",") if current else list(map(str,range(count)))
    s.require(len(devices)>=limit,"Inconsistent CUDA_VISIBLE_DEVICES")
    note(f"{len(a.seeds)*len(jobs)} requested tasks, {limit} GPU worker(s).")
    for first in range(0,len(a.seeds),limit):
        processes=[]
        try:
            for slot,seed in enumerate(a.seeds[first:first+limit]):
                cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"run",a.dataset,"--data",str(a.data),
                     "--out",str(a.out),"--model",str(a.model),"--lock",str(a.lock),"--seeds",str(seed),
                     "--stage",a.stage,"--worker"]
                if a.design is not None:
                    cmd+=["--design",str(a.design)]
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[slot].strip(),CUBLAS_WORKSPACE_CONFIG=":4096:8",
                         TOKENIZERS_PARALLELISM="false",PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1")
                processes.append(subprocess.Popen(cmd,env=env))
            status=[p.wait() for p in processes]
            if any(status):
                raise RuntimeError(f"Worker exits {status}. Inspect the original error. Reuse verified completed tasks.")
        except BaseException:
            for p in processes:
                if p.poll() is None:
                    p.terminate()
                    p.wait()
            raise

def locate(roots,key):
    paths=[task_dir(r,key["dataset"],key["seed"],key["job"]) for r in roots]
    found=[p for p in paths if (p/"done.json").is_file()]
    s.require(found,f"Missing completed {key['seed']}/{key['job']} under {roots}")
    for p in found:
        completed(p,key)
    s.require(len({fit.file_sha(p/"done.json") for p in found})==1,"Different receipts for the same fit. Do not select by outcome.")
    return found[0]

def collect(dataset,roots,locksha,rows):
    ids=[r["id"] for r in rows]
    scores,info,paths={},{},{}
    for seed in s.SEEDS:
        scores[seed]={}
        for job in s.JOBS[dataset]:
            key=identity(dataset,locksha,seed,job)
            p=locate(roots,key)
            data,meta=parse_csv((p/"scores.csv").read_bytes(),ids,job,dataset)
            scores[seed].update(data)
            if meta:
                info[seed]=meta
            for name in ["done.json","request.json","scores.csv"]+(["state/checkpoint.json"] if job=="raw" else []):
                paths[f"{dataset}/s{seed}/{job}/{name}"]=p/name
    return scores,info,paths

def summarize(a):
    from analysis_r3 import analyze,make_csv
    lock,sha=s.read_lock(a.lock,a.dataset)
    design,rows=s.read_design(a.dataset,a.design)
    s.require(lock["plan"]["test_order_sha256"]==fit.digest(fit.json_bytes(design["test"])),"Wrong test order")
    scores,info,files=collect(a.dataset,a.runs,sha,rows)
    result=analyze(a.dataset,rows,scores,info,s.baseline(a.dataset,rows),s.DRAWS)
    result["lock_sha256"]=sha
    result["training_environment"]={n:json.loads(p.read_bytes())["runtime"] for n,p in files.items()
                                     if n.endswith("request.json")}
    if len({json.dumps(v,sort_keys=True) for v in result["training_environment"].values()})>1:
        result["warnings"].append("Different training environments across tasks. Report differences explicitly.")
    out=a.out/a.dataset
    extra={"metrics.json":fit.json_bytes(result),"summary.csv":make_csv(result).encode("utf-8-sig"),
           a.dataset+".lock.json":a.lock.read_bytes(),"protocol.json":(s.BASE/"protocol.json").read_bytes()}
    for name,data in extra.items():
        fit.publish(out/name,data)
    # Deterministic ZIP. Exclude model weights and all training/test source code.
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        for name in sorted([*extra,*files]):
            body=extra[name] if name in extra else files[name].read_bytes()
            z.writestr(zipfile.ZipInfo(name),body,compress_type=zipfile.ZIP_DEFLATED)
    target=out/("GUI_THAY_R3_"+a.dataset+".zip")
    fit.publish(target,buf.getvalue())
    note(f"Report {target}  SHA256 {fit.file_sha(target)}")
    for message in result["warnings"]:
        note("Review: "+message)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(required=True)
    for mode,fn in (("prepare",prepare),("run",run),("summarize",summarize)):
        q=sub.add_parser(mode)
        q.set_defaults(func=fn)
        q.add_argument("dataset",choices=tuple(s.SRC))
        q.add_argument("--design",type=Path,help="Locked Big-Vul one-donor design.json only")
        q.add_argument("--out",type=Path,required=True)
        if mode!="summarize":
            q.add_argument("--data",type=Path,required=True,help="Original function.json or R2 records.csv")
            q.add_argument("--model",type=Path,required=mode=="run",help="Pinned local pretrained snapshot")
        if mode!="prepare":
            q.add_argument("--lock",type=Path,required=True)
        if mode=="run":
            q.add_argument("--stage",choices=("raw","cx","flip","all"),default="all")
            q.add_argument("--seeds",choices=s.SEEDS,type=int,nargs="+",default=list(s.SEEDS))
            q.add_argument("--gpus",choices=(1,2),type=int,default=2,help="Maximum number of GPUs")
            q.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
        if mode=="summarize":
            q.add_argument("--runs",type=Path,nargs="+",required=True,help="One or more run roots, above dataset/")
    a=p.parse_args()
    a.func(a)

if __name__=="__main__":
    main()

