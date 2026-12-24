"""Regression checks on archived R4 hit vectors. Temporary output only, no inference."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

import design6 as d
import stats6 as st


def rows(path):
    with path.open(encoding="utf8", newline="") as src:
        return list(csv.DictReader(src))


class TestInteractions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ref = d.references()
        cls.ids = ref["ids"]["test"]
        cls.groups = ref["clusters"]
        cls.correct = dict(ref["base"])
        # The stand-in permits a zero-effect check without actual six_orig scores.
        for (method, arm, seed), hits in ref["base"].items():
            if arm == "matched":
                cls.correct[method, "six_orig", seed] = list(hits)
        table = rows(d.HERE / "verified" / "test_groups.csv")
        cls.masks = {"all": [True] * 2732}
        for tag in ("full", "six"):
            cls.masks["shared_" + tag] = [r["shared_" + tag] == "1" for r in table]
            cls.masks["unshared_" + tag] = [r["shared_" + tag] == "0" for r in table]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cls.contrasts = st.write_stats(out, cls.ids, cls.groups, cls.masks, cls.correct)
            cls.interactions = rows(out / "interactions.csv")
            cls.acc = rows(out / "accuracy.csv")

    def test_archived_results(self):
        actual = {r["grouping"]: r for r in self.interactions
                  if r["selection"] == "official" and r["left"] == "matched" and r["right"] == "clean"}
        self.assertEqual(set(actual), {"full", "matched", "six"})
        self.assertEqual((len(self.acc), len(self.contrasts), len(self.interactions)), (192, 48, 18))
        for key, expected in (("matched", (1554, 1178, 12.98647665, 8.99888335, 16.84267988)),
                              ("full", (1777, 955, 11.41111802, 7.37589189, 15.00805706))):
            fields = ["n_shared", "n_unshared", "delta_pp", "lo95_pp", "hi95_pp"]
            np.testing.assert_allclose([float(actual[key][k]) for k in fields], expected, rtol=0, atol=1e-7)
        r, = [r for r in self.contrasts if r["subset"] == "no_cue" and r["left"] == "matched"
              and r["right"] == "clean" and r["selection"] == "official"]
        self.assertEqual((r["n"], r["clusters"]), (2526, 1725))
        np.testing.assert_allclose(
            [r["delta_pp"], r["lo95_pp"], r["hi95_pp"]], [4.11718131, 1.72123337, 6.51357838],
            rtol=0, atol=1e-7)

    def test_subtractions(self):
        indexed = {(r["subset"], r["left"], r["right"], r["selection"]): r for r in self.contrasts}
        for r in self.interactions:
            self.assertEqual(int(r["clusters"]), 1899)
            key = (r["left"], r["right"], r["selection"])
            a = indexed[("shared_" + r["grouping"], *key)]
            b = indexed[("unshared_" + r["grouping"], *key)]
            self.assertEqual((int(r["n_shared"]), int(r["n_unshared"])), (a["n"], b["n"]))
            for col in ["delta_pp", *[f"delta_{s}_pp" for s in st.SEEDS]]:
                self.assertAlmostEqual(float(r[col]), a[col] - b[col], places=10)
            if key[:2] == ("six_orig", "matched"):
                for col in ("delta_pp", "lo95_pp", "hi95_pp"):
                    self.assertEqual(float(r[col]), 0.0)

    def test_guard_against_bad_metadata_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(ValueError):
                st.write_stats(out, self.ids, self.groups, dict(self.masks, no_cue=[1] * 2732), self.correct)
            with self.assertRaises(ValueError):
                st.write_stats(out, self.ids, self.groups, self.masks, {})
            (out / "interactions.csv").touch()
            with self.assertRaises(ValueError):
                st.write_stats(out, self.ids, self.groups, self.masks, self.correct)


if __name__ == "__main__":
    unittest.main(verbosity=2)
