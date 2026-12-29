"""Offline tests of archive ingestion, transfers, receipts and paired summaries."""
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
import zipfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import r3
import study as s
from frozen import fit
from analysis_r3 import analyze

class Flow(TestCase):
    def test_real_archived_devign_points(self):
        _,rows=s.read_design("devign",None)
        ref=s.baseline("devign",rows)
        from cpu.kiem_chung import contrast
        y=np.array([r["label"] for r in rows])
        g=np.array([r["group"] for r in rows])
        exp=np.array([r["exposed"] for r in rows])
        vals=np.stack([ref[k] for k in ("cx_e","cx_c","flip_e","flip_c")],axis=1)
        a=contrast(y,g,exp,np.arange(len(rows)),vals,10)
        self.assertAlmostEqual(a["D_donor_minus_no_donor"]["point"],0.09973489379952472,places=12)
        self.assertEqual(np.count_nonzero(ref["raw"]!=ref["lf"]),102)

    def test_bigvul_archive_integrity(self):
        with zipfile.ZipFile(s.REF) as z:
            table=list(csv.DictReader(io.StringIO(z.read("N3_bigvul_unixcoder/scores.csv").decode())))
        self.assertEqual(len(table),20271)
        scores=s.baseline("bigvul",table[::-1])
        self.assertEqual(scores["raw"][0],float(table[-1]["score_control"]))

    def test_visibility_matches_frozen_n1_ids(self):
        _, rows=s.read_design("devign",None)
        with zipfile.ZipFile(s.REF) as z:
            source=csv.DictReader(io.StringIO(z.read("N1_devign_raw_control/token_visibility.csv").decode()))
            data={r["id"]:dict(changed=bool(int(r["changed_after_tokenization"])),
                               text_changed=bool(int(r["originally_missing_lf"]))) for r in source}
        flags=[data[str(r["id"])] for r in rows]
        s.check_n1_tokens(rows,flags)
        flags[0]["changed"]=not flags[0]["changed"]
        with self.assertRaises(ValueError):
            s.check_n1_tokens(rows,flags)

    def test_reject_wrong_files_and_job(self):
        with self.assertRaises(ValueError):
            s.read_design("bigvul",s.DX)
        with self.assertRaises(ValueError):
            s.read_design("devign",s.DX)
        with self.assertRaises(ValueError):
            r3.select_jobs("bigvul","flip")
        self.assertEqual(len(r3.select_jobs("devign","cx")),2)
        self.assertEqual(len(r3.select_jobs("bigvul","all")),2)
        with self.assertRaises(ValueError):
            r3.parse_csv(b"id,cx\n1,0.3\n",[2],"cx","bigvul")

    def test_full_cpu_orchestration_with_synthetic_inputs(self):
        for ds in ("devign","bigvul"):
            with self.subTest(dataset=ds),tempfile.TemporaryDirectory() as d:
                self.flow(ds,Path(d))

    def flow(self,ds,base):
        # Fixtures limited to the temp dir. No real estimates are produced.
        dataset_rows=[dict(id=i,group=str(i),label=i%2,exposed=i<10,commit=str(i)) for i in range(20)]
        ids=list(range(len(dataset_rows)))
        variant=s.MINIMAL[ds]
        rng=np.random.default_rng(9)
        fake_ref={key:rng.normal(size=20) for key in (*s.JOBS[ds],*variant)}
        sha="test"
        runs=[base/"a",base/"b"]
        for seed,run in zip(s.SEEDS,runs):
            for job in s.JOBS[ds]:
                folder=r3.task_dir(run,ds,seed,job)
                key=r3.identity(ds,sha,seed,job)
                source=fit.json_bytes({"identity":key,"runtime":{"test":True}})
                fit.publish(folder/"request.json",source)
                vals={job:rng.normal(size=20)}
                info={}
                meta=None
                if job=="raw":
                    for k in ("raw",*variant):
                        if k!="raw":
                            vals[k]=vals["raw"].copy()
                            vals[k][1::2]+=0.2
                        info[k]=[dict(length=31,changed=bool(k!="raw" and i%2),
                                      text_changed=bool(k!="raw" and i%2),cut=False) for i in ids]
                    meta=b'{}'
                    fit.publish(folder/"state"/"checkpoint.json",meta)
                payload=r3.to_csv(ids,vals,info)
                fit.publish(folder/"scores.csv",payload)
                fit.publish(folder/"done.json",fit.json_bytes(dict(identity=key,
                            scores_sha256=fit.digest(payload),request_sha256=fit.digest(source),
                            checkpoint_meta_sha256=fit.digest(meta) if meta else None)))
        with self.assertRaises(ValueError):
            r3.collect(ds,runs[:1],sha,dataset_rows)
        lock=base/"test.lock"
        lock.write_text("{}",encoding="utf-8")
        args=SimpleNamespace(dataset=ds,lock=lock,runs=runs,design=None,out=base/"report")
        stub={"plan":{"test_order_sha256":fit.digest(fit.json_bytes(ids))}}
        with patch.object(s,"read_lock",return_value=(stub,sha)),patch.object(s,"read_design",return_value=({"test":ids},dataset_rows)),patch.object(s,"baseline",return_value=fake_ref),patch.object(s,"DRAWS",20):
            r3.summarize(args)
            r3.summarize(args)
        with zipfile.ZipFile(args.out/ds/("GUI_THAY_R3_"+ds+".zip")) as z:
            self.assertEqual(json.loads(z.read("metrics.json"))["dataset"],ds)
            self.assertTrue("summary.csv" in z.namelist())
            self.assertFalse(any(n.endswith(".pt") for n in z.namelist()))
            self.assertEqual(z.testzip(),None)
        (r3.task_dir(runs[0],ds,43,"raw")/"scores.csv").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            r3.collect(ds,runs,sha,dataset_rows)

