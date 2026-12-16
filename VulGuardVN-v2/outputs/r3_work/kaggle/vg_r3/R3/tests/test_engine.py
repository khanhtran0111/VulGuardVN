"""CPU-only synthetic checks. Never load a user checkpoint or fetch a model."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine
from frozen import fit


class Protocol(unittest.TestCase):
    def test_invalid_data_fails_before_model_load(self):
        rows = [{"target": i % 2, "func": str(i)} for i in range(6)]
        for seed, train, test, variants in [
            (42, [0,1], [2], {}), (45, [0,1], [2], {}), (43, [0,1], [1,3], {}),
            (43, [0,1,1], [2], {}), (43, [0,2], [1,3], {}), (43, [0,1], [2], {"raw": str})
        ]:
            with self.assertRaises(ValueError):
                engine.run(rows, train, test, seed, "unused", "cpu", None, variants)

    def test_plain_jobs_use_original_fit(self):
        rows = [{"target": i % 2} for i in range(5)]
        with patch.object(fit, "fit_unixcoder", return_value=[1.0, 0.25]) as original:
            args = (rows, [0,1], [2,3], 44, "base", "cpu")
            result = engine.run(*args, None, {})
            original.assert_called_once_with(*args)
            self.assertEqual(result, ({"raw": [1.0, 0.25]}, {}))


class TorchSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ModuleNotFoundError:
            raise unittest.SkipTest("Install PyTorch for optional CPU fit checks.")
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.torch = torch

        class ToyTokenizer:
            padding_side = "right"
            pad_token_id = 1

            @classmethod
            def from_pretrained(cls, name, local_files_only, trust_remote_code):
                assert local_files_only and not trust_remote_code
                return cls()

            def __call__(self, strings, truncation, padding, max_length=None,
                         return_tensors=None, **kwargs):
                ids = [[3 + ord(c) % 61 for c in s] for s in strings]
                ids = [[0] + (x[:max_length-2] if truncation else x) + [2] for x in ids]
                if not padding:
                    return {"input_ids": ids}
                width = max(map(len, ids))
                t = torch.tensor([x + [self.pad_token_id] * (width-len(x)) for x in ids])
                return {"input_ids": t, "attention_mask": (t != self.pad_token_id).long()}

        class ToyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=8)
                self.features = torch.nn.Embedding(64, 8)
                self.dropout = torch.nn.Dropout(0.13)

            @classmethod
            def from_pretrained(cls, name, local_files_only, trust_remote_code, attn_implementation):
                assert local_files_only and not trust_remote_code and attn_implementation == "eager"
                return cls()

            def gradient_checkpointing_enable(self):
                pass

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.dropout(self.features(input_ids)))

        cls.doubles = SimpleNamespace(AutoModel=ToyModel, AutoTokenizer=ToyTokenizer)

    def setUp(self):
        training = [str(i) * (1 + i % 6) for i in range(37)]
        held = ["a", "bb ", "cc", "d"*510, "e"*511, "f"*512+" ", "", "  ", "xx", "yy"]
        self.rows = {"row"+str(i): dict(func=s, target=i%3 == 0) for i, s in enumerate(training+held)}
        self.train = list(self.rows)[:len(training)]
        self.held = list(self.rows)[len(training):]
        self.args = (self.rows, self.train, self.held, 43, "synthetic", "cpu")
        self.variants = {"trail": lambda s: s.rstrip(" "), "lf": lambda s: s+"\n"}
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.state = Path(self.temp.name) / "state"
        mock_module = patch.dict(sys.modules, {"transformers": self.doubles})
        mock_module.start()
        self.addCleanup(mock_module.stop)

    def test_fit_matches_frozen_and_resumes_without_retraining(self):
        frozen_scores = fit.fit_unixcoder(*self.args)
        scores, tokens = engine.run(*self.args, self.state, self.variants)
        self.assertEqual(scores["raw"], frozen_scores)
        self.assertEqual(list(tokens), ["raw","trail","lf"])
        self.assertEqual(tokens["raw"][3], dict(length=512, cut=False, changed=False, text_changed=False))
        self.assertEqual(tokens["lf"][3], dict(length=513, cut=True, changed=False, text_changed=True))
        self.assertEqual(tokens["trail"][5], dict(length=514, cut=True, changed=False, text_changed=True))
        self.assertTrue(tokens["trail"][1]["changed"])
        self.assertEqual(scores["lf"][3], scores["raw"][3])
        meta = json.loads((self.state / "checkpoint.json").read_bytes())
        self.assertEqual(meta["sha256"], fit.file_sha(self.state / "checkpoint.pt"))
        with patch.object(engine, "_train", side_effect=AssertionError("Unexpected retraining")):
            self.assertEqual((scores, tokens), engine.run(*self.args, self.state, self.variants))
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            engine.run(self.rows, self.train[::-1], self.held, 43, "synthetic", "cpu", self.state, self.variants)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            engine.run(self.rows, self.train, self.held, 44, "synthetic", "cpu", self.state, self.variants)
        with (self.state / "checkpoint.pt").open("ab") as f:
            f.write(b"incorrect")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            engine.run(*self.args, self.state, self.variants)

    def test_no_fabricated_negative_control(self):
        torch = self.torch
        class Drifting:
            step = 0
            def eval(self):
                pass
            def __call__(self, batch):
                self.step += 1
                return torch.full((len(batch["input_ids"]),), self.step, dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "Identical visible tokens"):
            engine._score(Drifting(), self.doubles.AutoTokenizer(), self.rows, self.held, "cpu", {"copy": str})


if __name__ == "__main__":
    unittest.main()
