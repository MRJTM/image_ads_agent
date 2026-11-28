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


if __name__ == "__main__":
    unittest.main()
