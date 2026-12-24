"""R5.2 CLI. prepare and report need no GPU. No new train split, model or seed is selectable."""
import argparse
import csv
import json
import math
from pathlib import Path
import platform
import zipfile

import design6 as d
from design6 import check, SEEDS

# Identical to snapshot_download allow-list in Khánh's N9 notebook.
ARTIFACTS={
    "config.json":"742474d6148a061fa975dadc09ce93725fa9673c55421ed316ef75532cc6b7aa",
    "merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "vocab.json":"06b4d46c8e752d410213d9548eb27a54db70fda0319b6271fb8d59dead5e1cab",
    "special_tokens_map.json":"7638f5bbbe86ef6d604ef28ad3647dc690d6d117c81c0d63e885416be8da1150",
    "tokenizer_config.json":"994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
    "pytorch_model.bin":"28b61fd8fa069f6bc966f4cb9572a4026ab2a784fca8fb224020d91b744e32d6",
}
R4_ENV=dict(python="3.13.16", torch="2.11.0+cu130", transformers="5.20.2", numpy="2.1.3")
RUN_FILES=("train_ids.txt","valid.csv","selection.json","test.csv")
VALID_COLS=[f"p{i}" for i in range(1,6)]
TEST_COLS=["p_best","p_last"]

def name(s):
    return "codebert_six_orig_"+str(s)

def rehearsal_ref(ref,functions):
    """Keep held-out inputs out of rehearsal. The three roles are disjoint train IDs."""
    train=ref["train"][:192]
    check(len(set(train))==192 and not set(train).intersection(ref["ids"]["valid"]+ref["ids"]["test"]),
          "Diễn tập phải dùng 192 ID train khác nhau")
    ids={"valid":train[64:128],"test":train[128:]}
    return dict(rehearsal=True,train=train[:64],ids=ids,
                labels={k:[int(functions[i]["target"]) for i in v] for k,v in ids.items()})

def probe():
    from importlib.metadata import version,PackageNotFoundError
    versions={"python":platform.python_version()}
    for k in ("torch","transformers","numpy","tokenizers","huggingface_hub"):
        try:
            versions[k]=version(k)
        except PackageNotFoundError:
            versions[k]="not installed"
    changes=[k for k,v in R4_ENV.items() if v!=versions[k]]
    print("R4 N9", R4_ENV,flush=True)
    print("CPU_PRECHECK",versions,flush=True)
    if changes:
        print("Khác N9:",changes,". Ưu tiên khôi phục môi trường N9 trên GPU. CPU và GPU có thể khác bản torch.",flush=True)
    return dict(actual=versions,reference=R4_ENV,differences=changes)

def save_probs(path,ids,columns,rehearsal=False):
    check(len(ids)==(64 if rehearsal else 2732) and all(len(v)==len(ids) for v in columns.values()),"Sai số lượng ID")
    with path.open("xb") as f:
        f.write(d.csv_bytes(["idx",*columns],
            ((i,*(repr(float(v[k])) for v in columns.values())) for k,i in enumerate(ids))))

def get_probs(path,ids,cols):
    with path.open(encoding="utf8",newline="") as f:
        r=csv.reader(f)
        check(next(r)==["idx",*cols],"Sai cột của "+str(path))
        rows=list(r)
    check(len(rows)==len(ids) and all(len(row)==len(cols)+1 and row[0]==str(i)
          for row,i in zip(rows,ids)),"Sai thứ tự ID "+str(path))
    ans=[[float(row[k+1]) for row in rows] for k in range(len(cols))]
    check(all(0<=p<=1 for v in ans for p in v),"Xác suất ngoài miền")
    return ans

def selection(folder,ref,pin,seed):
    check((folder/"train_ids.txt").read_bytes()==d.ids_bytes(ref["train"]),"Sai thứ tự train")
    values=get_probs(folder/"valid.csv",ref["ids"]["valid"],VALID_COLS)
    y=ref["labels"]["valid"]
    acc=[sum((p>0.5)==label for p,label in zip(col,y))/len(y) for col in values]
    rounded=[round(a,4) for a in acc]
    return dict(lock=pin,run="REHEARSAL_ONLY" if ref.get("rehearsal") else name(seed),best_epoch=1+rounded.index(max(rounded)),
                validation_acc=acc,valid_sha256=d.digest(folder/"valid.csv"),
                train_ids_sha256=d.digest(folder/"train_ids.txt"))

def record_selection(folder,ref,pin,seed):
    check(not (folder/"test.csv").exists(),"Cần chọn epoch trước khi tính điểm test")
    s=selection(folder,ref,pin,seed)
    with (folder/"selection.json").open("xb") as f:
        f.write(d.dump(s))
    return s

def validate_run(folder,ref,pin,seed,rehearsal=False):
    check(rehearsal==bool(ref.get("rehearsal")),"Không trộn diễn tập với kết quả chính thức")
    r=json.loads((folder/"receipt.json").read_bytes())
    required=dict(lock=pin,seed=seed,arm="six_orig",run=name(seed),n_train=12896,n_gpu=2,
                  global_batch=32,grad_accum=1,micro_batch=32,batches_per_epoch=403,
                  updates_per_epoch=403,max_steps=2015,warmup_steps=201.5)
    if rehearsal:
        required.update(n_train=64,run="REHEARSAL_ONLY",arm="REHEARSAL",
                        updates_per_epoch=2,batches_per_epoch=2,max_steps=10,warmup_steps=1.0)
    check(all(r[k]==v for k,v in required.items()),"Sai seed, lịch hoặc khóa "+name(seed))
    check(len(r["gpu"])==2 and all("T4" in n for n in r["gpu"]),"Sai GPU")
    check(r["environment"]["artifacts"]==ARTIFACTS and r["environment"]["versions"]==r["versions"],
          "Môi trường hoặc trọng số khác biên nhận")
    check(r["files"]=={n:d.digest(folder/n) for n in RUN_FILES},"Tệp kết quả bị sửa "+name(seed))
    s=selection(folder,ref,pin,seed)
    check(s==json.loads((folder/"selection.json").read_bytes()) and r["best_epoch"]==s["best_epoch"],
          "Không tái tạo được lựa chọn trên validation")
    check([t["epoch"] for t in r["epochs"]]==list(range(1,6)) and
          all(t["valid_acc"]==round(v,4) and math.isfinite(t["mean_loss"])
              for t,v in zip(r["epochs"],s["validation_acc"])),"Sai lịch sử validation")
    p,q=get_probs(folder/"test.csv",ref["ids"]["test"],TEST_COLS)
    check(s["best_epoch"]!=5 or p==q,"Hai cột epoch 5 khác nhau")
    if rehearsal:
        return r,{}
    return r,{(method,"six_orig",seed):[(x>0.5)==y for x,y in zip(v,ref["labels"]["test"])]
              for method,v in (("official",p),("epoch5",q))}

def model_environment(opt, scratch):
    import torch, transformers, numpy as np
    check(torch.cuda.is_available() and torch.cuda.device_count()==2 and
          all("T4" in torch.cuda.get_device_name(i) for i in range(2)), "Chọn T4 ×2 như R4")
    versions=dict(python=platform.python_version(),torch=str(torch.__version__),
                  transformers=transformers.__version__,numpy=np.__version__)
    print("GPU_ENV",versions,flush=True)
    if versions!=R4_ENV:
        print("R4",R4_ENV,"\nR5.2",versions,flush=True)
        check(bool(opt.note.strip()),"Môi trường khác R4. Ghi khác biệt trong --note trước khi tiếp tục.")
    if opt.model:
        model=opt.model
    else:
        from huggingface_hub import snapshot_download
        model=Path(snapshot_download("microsoft/codebert-base",revision=d.REV,allow_patterns=list(ARTIFACTS)))
    for n,h in ARTIFACTS.items():
        check(d.digest(model/n)==h,"Snapshot không khớp R4 "+n)
    # Prevent alternate weights or tokenizer files from shadowing the six checked files.
    view=scratch/"model_links"
    view.mkdir(exist_ok=True)
    for k in ARTIFACTS:
        link=view/k
        if not link.is_symlink():
            link.symlink_to((model/k).resolve())
        check(link.resolve()==(model/k).resolve(),"Đã thay đổi vị trí snapshot")
    check({p.name for p in view.iterdir()}==set(ARTIFACTS),"Thừa tệp trong thư mục mô hình")
    return view,dict(versions=versions,artifacts=ARTIFACTS,note=opt.note,revision=d.REV,
                     gpu=[torch.cuda.get_device_name(i) for i in range(2)])

def gpu_job(opt):
    import tempfile
    import train6
    d.verify(opt.plan,opt.pin)
    check(d.digest(opt.functions)==d.FNS,"Không đúng function.json")
    opt.work.mkdir(parents=True,exist_ok=True)
    # Keep only temporary links to a checked snapshot outside the Kaggle working directory.
    work=opt.work
    with tempfile.TemporaryDirectory(prefix="r52_snapshot_") as scratch:
        model,env=model_environment(opt,Path(scratch))
        token=dict(pin=opt.pin,environment=env,programs=d.codes())
        ok=work/"GPU_CHECK_OK.json"
        if opt.action=="gpu_check":
            with tempfile.TemporaryDirectory(prefix="dry_",dir=scratch) as rehearsal_dir:
                summary=train6.execute(opt.plan,opt.pin,opt.functions,model,SEEDS[0],Path(rehearsal_dir),env,rehearsal=True)
                check(summary["status"]=="REHEARSAL_OK" and summary["steps"]==10, "Diễn tập không hoàn tất")
            print("REHEARSAL_OK", summary,flush=True)
            ok.write_bytes(d.dump(dict(token=token,utc=d.utc(),rehearsal=summary)))
            print("GPU_CHECK_OK",env["versions"],flush=True)
            return
        proof=json.loads(ok.read_bytes()) if ok.exists() else {}
        check(proof.get("token")==token and proof.get("rehearsal",{}).get("status")=="REHEARSAL_OK",
              "Chưa có GPU_CHECK_OK phù hợp")
        run=work/name(opt.seed)
        if run.exists():
            ref,_=d.verify(opt.plan,opt.pin)
            validate_run(run,ref,opt.pin,opt.seed)
            print("Đã có kết quả hợp lệ, giữ nguyên",run)
        else:
            partial=work/(name(opt.seed)+".partial")
            partial.mkdir(exist_ok=False)
            train6.execute(opt.plan,opt.pin,opt.functions,model,opt.seed,partial,env)
            (partial/"gpu_check.json").write_bytes(ok.read_bytes())
            partial.rename(run)
        pack=work/(name(opt.seed)+".zip")
        if not pack.exists():
            with zipfile.ZipFile(pack,"x",zipfile.ZIP_DEFLATED) as z:
                for k in (*RUN_FILES,"receipt.json"):
                    z.write(run/k,run.name+"/"+k)
                z.write(run/"gpu_check.json",run.name+"/gpu_check.json")
        print("RUN_OK",opt.seed,pack,flush=True)

def report(plan,pin,work,out):
    from stats6 import write_stats
    ref,_=d.verify(plan,pin)
    values=dict(ref["base"])
    info={}
    for seed in SEEDS:
        folder=work/name(seed)
        rec,c=validate_run(folder,ref,pin,seed)
        values.update(c)
        check_file=folder/"gpu_check.json"
        proof=json.loads(check_file.read_bytes())
        check(proof["token"]==dict(pin=pin,environment=rec["environment"],programs=d.codes())
              and proof["rehearsal"]["status"]=="REHEARSAL_OK" and proof["rehearsal"]["steps"]==10,
              "Thiếu biên nhận diễn tập tương ứng với lượt chính thức")
        info[str(seed)]=dict(gpu_check_sha256=d.digest(check_file),best_epoch=rec["best_epoch"],versions=rec["versions"],
                             note=rec["environment"]["note"],files=rec["files"],
                             receipt_sha256=d.digest(folder/"receipt.json"),
                             gpu_hours=rec["n_gpu"]*rec["total_seconds"]/3600)
    masks={"all":[True]*2732}
    for tag,key in (("full","full"),("six","shared_six")):
        masks["shared_"+tag]=ref[key]
        masks["unshared_"+tag]=[not v for v in ref[key]]
    out.mkdir(exist_ok=False,parents=True)
    write_stats(out,ref["ids"]["test"],ref["clusters"],masks,values)
    changes=[s for s,b in info.items() if b["versions"]!=R4_ENV]
    (out/"exposure.csv").write_bytes(d.checked(d.HERE/"verified/exposure.csv",d.EXPOSURE_HASH))
    with (out/"SUMMARY.md").open("a",encoding="utf8",newline="\n") as fh:
        if changes:
            fh.write("\n**Môi trường khác R4** ở seed "+", ".join(changes)+
                     ". Báo sự khác biệt này trong bài. Chênh lệch có thể chịu ảnh hưởng của phiên bản phần mềm.\n")
        else:
            fh.write("\nBốn phiên bản phần mềm được ghi trong biên nhận trùng R4 ở cả ba seed.\n")
        fh.write("\nBáo đủ cả ba lượt. Các phép so theo nhóm và epoch 5 là phân tích phụ, KTC chưa điều chỉnh cho nhiều phép so.\n")
    audit=dict(lock=pin, R4_reference_sha256=d.REF["r4_correct.json"], composition=d.EXPECTED, runs=info,
               version_changes=[s for s,b in info.items() if b["versions"]!=R4_ENV],
               total_gpu_hours=sum(e["gpu_hours"] for e in info.values()),
               completed_utc=d.utc(),programs=d.codes(),
               report_files={p.name:d.digest(p) for p in out.iterdir() if p.is_file()})
    (out/"audit.json").write_bytes(d.dump(audit))
    pack=out/"GUI_THAY_R52.zip"
    with zipfile.ZipFile(pack,"x",zipfile.ZIP_DEFLATED) as z:
        for k in ["SUMMARY.md","accuracy.csv","contrasts.csv","interactions.csv","exposure.csv","audit.json"]:
            z.write(out/k,"report/"+k)
        for k in [*ref["lock"]["files"],"six_lock.json","six_lock.sha256"]:
            z.write(plan/k,"plan/"+k)
        for seed in SEEDS:
            for k in (*RUN_FILES,"receipt.json","gpu_check.json"):
                z.write(work/name(seed)/k,"scores/"+name(seed)+"/"+k)
        for k in d.PROGRAMS:
            z.write(d.HERE/k,"source/"+k)
        if (work/"GPU_CHECK_OK.json").exists():
            z.write(work/"GPU_CHECK_OK.json","GPU_CHECK_OK.json")
    print("REPORT_OK",pack,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    subs=ap.add_subparsers(dest="action",required=True)
    subs.add_parser("env")
    for k in ("prepare","verify","gpu_check","train","report"):
        a=subs.add_parser(k)
        if k!="prepare":
            a.add_argument("--plan",type=Path,required=True)
            a.add_argument("--pin",required=True)
        if k!="report":
            a.add_argument("--functions",type=Path,required=True)
        if k in ("prepare","report"):
            a.add_argument("--out",type=Path,required=True)
        if k in ("gpu_check","train","report"):
            a.add_argument("--work",type=Path,required=True)
        if k in ("gpu_check","train"):
            a.add_argument("--model",type=Path)
            a.add_argument("--note",default="")
        if k=="train":
            a.add_argument("--seed",type=int,choices=SEEDS,required=True)
    opt=ap.parse_args()
    if opt.action=="env":
        probe()
    elif opt.action=="prepare":
        env=probe()
        d.prepare(opt.functions,opt.out,env)
    elif opt.action=="verify":
        d.verify(opt.plan,opt.pin,opt.functions)
        print("LOCK_OK",opt.pin)
    elif opt.action=="report":
        report(opt.plan,opt.pin,opt.work,opt.out)
    else:
        gpu_job(opt)

if __name__=="__main__":
    main()
