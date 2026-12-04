"""Unit tests for periodic validation evaluation (code/rl/val_eval.py)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
RL_DIR = os.path.join(REPO, "code", "rl")
if RL_DIR not in sys.path:
    sys.path.insert(0, RL_DIR)

import val_eval  # noqa: E402


class TestValEval(unittest.TestCase):
    def test_load_val_cases_shards_evenly(self):
        cases = {f"https://u/{i}": {"carousel_id": str(i)} for i in range(100)}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(cases, f)
            p = f.name
        try:
            s0 = val_eval.load_val_cases(p, rank=0, num_nodes=4)
            s3 = val_eval.load_val_cases(p, rank=3, num_nodes=4)
            self.assertEqual(len(s0), 25)
            self.assertEqual(len(s3), 25)
            self.assertEqual(s0[0]["carousel_id"], "0")
            self.assertEqual(s3[0]["carousel_id"], "3")
        finally:
            os.unlink(p)

    def test_should_eval(self):
        self.assertTrue(val_eval.should_eval(0, 20))
        self.assertFalse(val_eval.should_eval(5, 20))
        self.assertTrue(val_eval.should_eval(20, 20))
        self.assertFalse(val_eval.should_eval(0, 0))


class TestPairedDelta(unittest.TestCase):
    """B1 Fix #6: paired step-to-step comparison on the SAME val cases."""

    def test_mean_median_win_tie_loss(self):
        base = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
        cur = {"a": 2.5, "b": 2.0, "c": 1.0, "d": 4.0}
        st = val_eval.paired_delta_stats(base, cur)
        self.assertEqual(st["n"], 4)
        self.assertAlmostEqual(st["mean"], (1.5 + 0.0 - 2.0 + 0.0) / 4)
        self.assertAlmostEqual(st["median"], 0.0)
        self.assertEqual((st["win"], st["tie"], st["loss"]), (1, 2, 1))
        self.assertEqual(st["pos"], 1)
        self.assertAlmostEqual(st["p"], 1.0)  # tie-dominated, n_eff = 2

    def test_no_overlap_returns_empty(self):
        st = val_eval.paired_delta_stats({"a": 1.0}, {"b": 2.0})
        self.assertEqual(st["n"], 0)
        self.assertIsNone(st["mean"])
        self.assertIsNone(st["median"])
        self.assertIsNone(st["p"])

    def test_ignores_none_scores(self):
        base = {"a": 1.0, "b": None, "c": 2.0}
        cur = {"a": 3.0, "b": 5.0, "c": None}
        st = val_eval.paired_delta_stats(base, cur)
        self.assertEqual(st["n"], 1)
        self.assertAlmostEqual(st["mean"], 2.0)

    def test_sign_test_p_all_wins(self):
        base = {f"c{i}": 0.0 for i in range(4)}
        cur = {f"c{i}": 1.0 for i in range(4)}
        st = val_eval.paired_delta_stats(base, cur)
        self.assertEqual(st["win"], 4)
        self.assertAlmostEqual(st["p"], 0.125)

    def test_val_base_cases_json_roundtrip(self):
        # The step-0 baseline is written as {cid: {score, parse_ok, rel_pass}};
        # a later pass must read it back and pair on the case id.
        base_cases = {
            "c1": {"score": 2.0, "parse_ok": 1.0, "rel_pass": None},
            "c2": {"score": 4.0, "parse_ok": 1.0, "rel_pass": None},
        }
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "val_base_cases.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(base_cases, f, ensure_ascii=False)
            with open(path, encoding="utf-8") as f:
                base = json.load(f)
        base_scores = {cid: (rec.get("score")
                             if isinstance(rec, dict) else rec)
                       for cid, rec in base.items()}
        st = val_eval.paired_delta_stats(base_scores,
                                         {"c1": 3.0, "c2": 3.0})
        self.assertEqual(st["n"], 2)
        self.assertAlmostEqual(st["mean"], 0.0)
        self.assertEqual((st["win"], st["loss"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
