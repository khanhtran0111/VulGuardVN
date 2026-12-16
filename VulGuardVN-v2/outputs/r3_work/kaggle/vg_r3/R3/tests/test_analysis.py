"""Toy-only numerical and failure-path tests for the paired R3 reports."""
import csv
import io
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analysis_r3 as a
from cpu.kiem_chung import Ranking


def data(dataset):
    n = 160
    y = np.arange(n) % 2
    rows = [dict(id=i,label=int(y[i]),exposed=i<80,group=i//4,commit=i//4) for i in range(n)]
    keys = ["lf"] if dataset == "devign" else ["trail","lead","both"]
    baseline = {"raw": y*2.0}
    if dataset == "devign":
        baseline.update(lf=-1.0*y, cx_e=y, cx_c=y*(np.arange(n)>=80),
                        flip_e=y*(np.arange(n)>=80), flip_c=y)
    else:
        baseline.update(cx=-1.0*y)
    scores = {s:{**baseline, **{k:-y*s for k in keys}} for s in (43,44)}
    info = {s:{k:[dict(length=513 if i<4 else 15, cut=i<4,
                       text_changed=k!="raw",changed=k!="raw") for i in range(n)]
               for k in ["raw",*keys]} for s in (43,44)}
    return rows,scores,info,baseline


class TestR3Analysis(unittest.TestCase):
    def test_tied_rank_metrics_match_cpu(self):
        rng = np.random.default_rng(139)
        for n in (25, 55, 160):
            groups = rng.integers(9, size=n)
            x = rng.integers(6, size=n).astype(float)
            y = rng.integers(2, size=n)
            ties = rng.permutation(n)
            w = a._weights(rng, 9, 100)
            old = Ranking(x,y,ties)
            expected = np.vstack([old.metrics(row[groups],True) for row in w])
            new = a._Ranking(x,y,ties,groups)
            np.testing.assert_allclose(new.evaluate(w),expected,atol=1e-12,equal_nan=True)
            np.testing.assert_allclose(new.evaluate(w,True),expected[:,0],atol=1e-12,equal_nan=True)

    def test_devign_donor_gap_and_csv(self):
        r = a.analyze("devign", *data("devign"), 20)
        # One donor stratum moves by two differences of +0.5 and -0.5.
        self.assertEqual(r["donor"]["donor"]["D"]["43"]["point"],1.0)
        self.assertEqual(r["donor"]["no_donor"]["D"]["44"]["point"],0.0)
        self.assertEqual(r["donor"]["D_donor_minus_no_donor"]["mean_all"]["ci95"],[1.0,1.0])
        self.assertAlmostEqual(r["ranking"]["all"]["lf"]["roc_auc"]["42"]["point"],1.0)
        self.assertEqual(r["warnings"],[])
        parsed = list(csv.DictReader(io.StringIO(a.make_csv(r))))
        self.assertEqual(len(parsed),len(r["summary"]))
        self.assertTrue(any(i["aggregation"]=="mean_new" for i in parsed))
        json.dumps(r,allow_nan=False)

    def test_shared_cut_subset_and_seed_scope(self):
        d = data("bigvul")
        d[1][44]["trail"] = -d[1][44]["trail"]
        r = a.analyze("bigvul",*d,20)
        self.assertEqual(r["cohorts"]["never_cut"]["n"],156)
        self.assertEqual(r["token_checks"]["all"]["both"]["token_changed"],160)
        self.assertEqual(r["ranking"]["all"]["cx"]["roc_auc"]["mean_all"]["training_seeds"],[42,43,44])
        trail = r["ranking"]["never_cut"]["trail"]["roc_auc"]
        self.assertEqual(set(trail),{"43","44","mean_new"})
        self.assertAlmostEqual(trail["mean_new"]["point"],0.5)
        self.assertEqual(trail["mean_new"]["ci95"],[0.5,0.5])
        self.assertEqual(r["warnings"],[])
        json.dumps(r,allow_nan=False)

    def test_skip_uncut_if_no_classes(self):
        d = data("bigvul")
        for row in d[2].values():
            for t in row["both"]:
                t.update(cut=True,length=600)
        r = a.analyze("bigvul",*d,12)
        self.assertNotIn("never_cut",r["ranking"])
        self.assertEqual(r["cohorts"]["never_cut"]["n"],0)
        self.assertTrue(r["warnings"])
        json.dumps(r,allow_nan=False)

    def test_undefined_draw_suppresses_ci(self):
        d = data("bigvul")
        for i,r in enumerate(d[0]):
            r["group"] = r["label"]
        result = a.analyze("bigvul",*d,50)
        est = result["ranking"]["all"]["both"]["roc_auc"]["mean_new"]
        self.assertIsNone(est["ci95"])
        self.assertLess(est["valid_draws"],50)
        json.dumps(result,allow_nan=False)

    def test_bad_rows_metadata_or_scores_rejected(self):
        d = data("devign")
        d[0][-1]["group"]=0
        with self.assertRaisesRegex(ValueError,"share a cluster"):
            a.analyze("devign",*d,12)
        d = data("bigvul")
        d[2][43]["lead"][1]["changed"]=False
        with self.assertRaisesRegex(ValueError,"Different token metadata"):
            a.analyze("bigvul",*d,12)
        d = data("devign")
        d[1][43]["lf"]=np.full(160,np.inf)
        with self.assertRaisesRegex(ValueError,"Bad score vector"):
            a.analyze("devign",*d,12)


if __name__ == "__main__":
    unittest.main()
