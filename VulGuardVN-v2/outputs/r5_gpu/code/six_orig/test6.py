"""Offline self-tests on fixed IDs, archived control hits, and artificial examples. No training."""
import json
import tempfile
import unittest
from pathlib import Path

import design6 as d
import run6 as r

class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.ref = d.references()
        self.verified = d.HERE/"verified"

    def test_bootstrap(self):
        from stats6 import write_stats
        # A copy is used ONLY in memory to test that the difference and its CI are zero.
        hits = dict(self.ref["base"])
        for (method,arm,seed),v in self.ref["base"].items():
            if arm=="matched":
                hits[method,"six_orig",seed]=list(v)
        masks={"all":[True]*2732}
        touch=[x.endswith(",1") for x in (self.verified/"test_groups.csv").read_text().splitlines()[1:]]
        for name,vec in (("six",touch),("full",self.ref["full"])):
            masks["shared_"+name]=vec
            masks["unshared_"+name]=[not x for x in vec]
        rows=write_stats(self.out,self.ref["ids"]["test"],self.ref["clusters"],masks,hits)
        self.assertEqual(len(rows),48)
        for row in rows:
            if row["right"]=="matched":
                self.assertEqual([row[k] for k in ("delta_pp","lo95_pp","hi95_pp")],[0.,0.,0.])

    def test_position(self):
        full=list(range(40))
        feat={i:(i%3, i%2) for i in full}
        clean=full[4:26]
        old,new=d.matched_positions(full,clean,feat)
        self.assertEqual(set(old),set(new))
        self.assertTrue(set(clean)-set(new))
        for i,j in zip(clean,new):
            self.assertEqual(feat[i],feat[j])
            if i in new:
                self.assertEqual(i,j)

    def test_references(self):
        self.assertEqual(len(self.ref["base"]),12)
        for n,h in d.EXPECTED_FILES.items():
            self.assertEqual(d.digest(self.verified/n),h)
        train=list(map(int,(self.verified/"six_orig_train.txt").read_text().split()))
        archived=list(map(int,(self.verified/"six_orig_ref.txt").read_text().split()))
        clean=self.ref["ids"]["clean"]
        self.assertEqual(len(set(train)),12896)
        self.assertEqual(set(train),set(archived))
        self.assertEqual(sum(a==b for a,b in zip(train,clean)),10172)
        self.assertEqual(len(set(clean)&set(train)),10172)

    def test_epoch_tie_and_threshold(self):
        ids=self.ref["ids"]["valid"]
        y=self.ref["labels"]["valid"]
        self.ref["train"]=[1]
        (self.out/"train_ids.txt").write_bytes(d.ids_bytes([1]))
        r.save_probs(self.out/"valid.csv",ids,{k:[0.5]*len(ids) for k in r.VALID_COLS})
        sel=r.record_selection(self.out,self.ref,"test",43)
        self.assertEqual(sel["best_epoch"],1)
        self.assertEqual(sel["validation_acc"][0],y.count(0)/len(y))
        with self.assertRaises(ValueError):
            r.get_probs(self.out/"valid.csv",list(reversed(ids)),r.VALID_COLS)
        with self.assertRaises(FileExistsError):
            r.record_selection(self.out,self.ref,"test",43)

    def test_negative(self):
        bad=self.out/"other.json"
        bad.write_bytes(b"[]")
        with self.assertRaises(ValueError):
            d.prepare(bad,self.out/"never")
        self.assertFalse((self.out/"never").exists())
        self.assertEqual([d.size_bin(i) for i in (1,2,3,4,5,9,10,150)],[0,1,2,2,3,3,4,4])

if __name__ == "__main__":
    unittest.main(verbosity=2)
