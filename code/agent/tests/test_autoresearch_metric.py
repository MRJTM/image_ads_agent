#!/usr/bin/env python3
"""Unittest suite for tmp/code_dev/20261204_历史brief与运行脚本归档/scripts/autoresearch_metric.py (stdlib only).

Every case builds a synthetic run directory (step_metrics.jsonl +
samples.jsonl) and asserts on the mechanical verdict, so nothing here touches
a real GPU run or tmp/output/rl.

Run:
    .venv/bin/python -m unittest code.agent.tests.test_autoresearch_metric -v
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
METRIC_PATH = REPO / "tmp" / "logs" / "autoresearch_metric.py"

_spec = importlib.util.spec_from_file_location(
    "autoresearch_metric_under_test", METRIC_PATH)
metric = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metric)  # type: ignore[union-attr]

CJK_ONLY = "这是计划正文内容需要足够长的中文描述来通过自动检验没有标点"
MIXED_20 = "中文abcdefgh"          # 2 CJK / 10 non-space chars == 0.20


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_run(root, *, n_steps=100, window=50, cjk_by_window=None,
             pf=0.0, pf_by_window=None, adv=4.0, tok=200.0, reward=0.3,
             samples_per_step=2, raw_samples=None, degenerate=False):
    """Build a synthetic run dir and return its path."""
    run_dir = os.path.join(root, "run")
    os.makedirs(run_dir, exist_ok=True)
    cjk_by_window = cjk_by_window or {}
    pf_by_window = pf_by_window or {}

    metric_rows, sample_rows = [], []
    for step in range(n_steps):
        win = step // window
        metric_rows.append({
            "step": step,
            "parse_fail_rate": pf_by_window.get(win, pf),
            "adv_spread": adv,
            "plan_tokens_mean": tok,
            "mean_reward": reward,
            "lora_norm_after": 1.25,
            "step_seconds": 11.5,
        })
        text = cjk_by_window.get(win, CJK_ONLY)
        for i in range(samples_per_step):
            sample_rows.append({
                "step": step,
                "plan_ok": True,
                "plan_text": text,
                "tokens": int(tok),
                "reward": reward,
            })
            sample_rows.append({
                "step": step,
                "plan_ok": False,
                "plan_text": "",
                "tokens": 0,
                "reward": -10.0,
            })
    _write_jsonl(os.path.join(run_dir, "step_metrics.jsonl"), metric_rows)
    if raw_samples is None:
        _write_jsonl(os.path.join(run_dir, "samples.jsonl"), sample_rows)
    else:
        with open(os.path.join(run_dir, "samples.jsonl"), "w",
                  encoding="utf-8") as f:
            f.write(raw_samples)
    if degenerate:
        Path(run_dir, "DEGENERATE_STOP").write_text("yes\n", encoding="utf-8")
    return run_dir


def run_main(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = metric.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class AutoresearchMetricTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_healthy_run_passes(self):
        run_dir = make_run(self.tmp)
        code, out, _ = run_main(run_dir)
        self.assertEqual(code, 0, out)
        self.assertIn("VERDICT=PASS", out)
        self.assertEqual(metric.cjk_ratio(CJK_ONLY), 1.0)

    def test_second_window_cjk_drop_fails_on_that_window(self):
        run_dir = make_run(self.tmp, cjk_by_window={1: MIXED_20})
        code, out, _ = run_main(run_dir)
        self.assertEqual(code, 1, out)
        self.assertIn("VERDICT=FAIL", out)
        self.assertIn("window=1", out)
        self.assertIn("cjk_med", out)
        self.assertIn("METRIC_CJK_MIN=0.2000", out)

    def test_parse_fail_rate_too_high_fails(self):
        run_dir = make_run(self.tmp, pf=0.1)
        code, out, _ = run_main(run_dir)
        self.assertEqual(code, 1, out)
        self.assertIn("pf_med", out)
        self.assertIn("window=0", out)

    def test_advantage_spread_too_small_fails(self):
        run_dir = make_run(self.tmp, adv=0.1)
        code, out, _ = run_main(run_dir)
        self.assertEqual(code, 1, out)
        self.assertIn("adv_med", out)

    def test_single_window_is_not_enough(self):
        run_dir = make_run(self.tmp, n_steps=50)
        code, out, _ = run_main(run_dir)
        self.assertEqual(code, 1, out)
        self.assertIn("only 1 complete window(s)", out)
        self.assertIn("VERDICT=FAIL", out)

    def test_truncated_second_window_does_not_count(self):
        # 60 steps == one full window + a 10-step tail; the tail must not be
        # usable to satisfy the >= 2 window quota.
        run_dir = make_run(self.tmp, n_steps=60)
        code, out, _ = run_main(run_dir, "--json")
        self.assertEqual(code, 1, out)
        report = json.loads(out)
        self.assertEqual(report["n_windows"], 2)
        self.assertEqual(report["n_complete_windows"], 1)
        self.assertEqual(report["verdict"], "FAIL")

    def test_degenerate_stop_marker_forces_fail(self):
        run_dir = make_run(self.tmp, degenerate=True)
        code, out, _ = run_main(run_dir)
        self.assertEqual(code, 1, out)
        self.assertIn("DEGENERATE_STOP", out)

    def test_short_plans_fail_token_floor(self):
        run_dir = make_run(self.tmp, tok=80.0)
        code, out, _ = run_main(run_dir)
        self.assertEqual(code, 1, out)
        self.assertIn("tok_med", out)

    def test_bad_and_blank_sample_lines_are_skipped(self):
        good = json.dumps({"step": 0, "plan_ok": True, "plan_text": CJK_ONLY,
                           "tokens": 200, "reward": 0.3}, ensure_ascii=False)
        raw = "\n".join([
            "", "   ", "not json at all", "{bad", good, "[]",
            json.dumps({"step": 51, "plan_ok": True, "plan_text": CJK_ONLY},
                       ensure_ascii=False),
            "",
        ]) + "\n"
        run_dir = make_run(self.tmp, raw_samples=raw)
        code, out, err = run_main(run_dir, "--json")
        self.assertEqual(code, 0, out + err)
        report = json.loads(out)
        self.assertEqual(report["verdict"], "PASS")
        self.assertGreater(report["bad_lines"]["samples"], 0)

    def test_missing_run_dir_exits_two(self):
        missing = os.path.join(self.tmp, "does_not_exist")
        code, out, err = run_main(missing)
        self.assertEqual(code, 2)
        self.assertIn("run_dir not found", err)
        self.assertEqual(out, "")

    def test_missing_input_file_exits_two(self):
        run_dir = make_run(self.tmp)
        os.remove(os.path.join(run_dir, "samples.jsonl"))
        code, _, err = run_main(run_dir)
        self.assertEqual(code, 2)
        self.assertIn("missing input", err)

    def test_json_output_carries_ledger_fields(self):
        run_dir = make_run(self.tmp, n_steps=120)
        code, out, _ = run_main(run_dir, "--window", "50", "--json")
        self.assertEqual(code, 0)
        report = json.loads(out)
        for key in ("verdict", "steps_done", "n_windows", "cjk_min",
                    "pf_med_max", "adv_med_min", "tok_med_min",
                    "reward_first", "reward_last", "per_window"):
            self.assertIn(key, report)
        self.assertEqual(report["steps_done"], 120)
        self.assertEqual(report["n_windows"], 3)
        self.assertEqual(report["reward_last"], 0.3)

    def test_window_is_anchored_at_step_zero(self):
        run_dir = make_run(self.tmp, n_steps=100, cjk_by_window={1: MIXED_20})
        code, out, _ = run_main(run_dir, "--json")
        report = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual([w["window"] for w in report["per_window"]], [0, 1])
        self.assertEqual(report["per_window"][0]["step_first"], 0)
        self.assertEqual(report["per_window"][1]["step_first"], 50)
        self.assertAlmostEqual(report["per_window"][1]["cjk_med"], 0.2)
        self.assertEqual(report["first_fail"]["window"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)