#!/usr/bin/env python3
"""20261201 修复img-ctr_round5: round4_review P1-F + P2-b.

  P1-F  an infra burst (FLUX down) stops as infra-kind ``img_infra`` through
        the real run_multinode loop -- not as policy-kind "reward degenerate"
        -- and guard_resume does not fall back to adapter_best; a policy
        failure burst still trips the degenerate breaker.
  P2-b  only real safety-filter verdicts are policy failures; infra text such
        as "Inappropriate ioctl" stays infra.

Run (CPU only):
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m unittest code.agent.tests.test_imgctr_round5 -v
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
RL_DIR = os.path.join(REPO, "code", "agent")

from code.agent.train import train_planner_policy_step  # noqa: E402
from code.agent.trainer import scheduler  # noqa: E402
from code.agent.tests import test_imgctr_round4 as r4  # noqa: E402


def _infra_row(step, rate=0.8):
    # every failed sample is infra-masked: zero advantage spread
    return r4._img_row(step, img_fail_rate=rate, img_fail_rate_policy=0.0,
                       img_infra_fail_rate=rate, img_infra_fail_n=int(16 * rate),
                       adv_spread=0.0)


class P1FInfraBurstLoopTest(r4._LoopBase):
    def setUp(self):
        super().setUp()
        os.environ.pop("RL_DEGENERATE_PATIENCE", None)
        os.environ.update({"RL_UTIL_WARMUP": "0", "RL_UTIL_MIN_SM_MEAN": "0",
                           "RL_UTIL_LORA_EPS": "0"})

    def test_is_degenerate_step_ignores_infra_burst(self):
        self.assertFalse(train_planner_policy_step.is_degenerate_step(_infra_row(0), -20.0))
        # same row without the round4 split (legacy) still trips
        legacy = {k: v for k, v in _infra_row(0).items()
                  if k not in ("img_fail_rate_policy", "img_infra_fail_rate")}
        self.assertTrue(train_planner_policy_step.is_degenerate_step(legacy, -20.0))
        # policy failures still trip, infra or not
        self.assertTrue(train_planner_policy_step.is_degenerate_step(r4._img_row(
            0, img_fail_rate=0.6, img_fail_rate_policy=0.6,
            img_infra_fail_rate=0.0), -20.0))
        self.assertTrue(train_planner_policy_step.is_degenerate_step(r4._img_row(
            0, img_infra_fail_rate=0.1, adv_spread=0.0), -20.0))

    def test_infra_burst_stops_as_infra_and_no_fallback(self):
        best = os.path.join(self.d, "adapter_best")
        r4._DirPol("best").save_adapter(best)
        Path(best, "BEST.json").write_text(json.dumps(
            {"step": 0, "score": 9.0, "metric": "val_reward_abs"}))
        hist, _ = self._loop(lambda tr, ch, step, *a, **k: _infra_row(step),
                             lambda s: {"val_reward_abs": 0.0}, max_steps=20)
        self.assertEqual(len(hist), 5)
        self.assertEqual(hist[-1]["guard_stop"], "img_infra x5")
        self.assertNotIn("degenerate_streak", hist[-1])
        mk = json.loads(Path(self.d, "DEGENERATE_STOP").read_text())
        self.assertEqual(mk["kind"], "infra")
        a = SimpleNamespace(resume_from=os.path.join(self.d, "adapter_step004"),
                            start_step=5, reward_mode="carousel")
        train_planner_policy_step.guard_resume(a, self.d, self.d)
        self.assertEqual(a.start_step, 5)                 # no fallback
        self.assertTrue(a.resume_from.endswith("adapter_step004"))

    def test_infra_wins_even_when_degenerate_fires_same_step(self):
        """Main-loop priority: both breakers reach patience on step 4."""
        with mock.patch.object(train_planner_policy_step, "is_degenerate_step",
                               return_value=True):
            hist, _ = self._loop(
                lambda tr, ch, step, *a, **k: _infra_row(step),
                lambda s: {}, max_steps=20)
        self.assertEqual(hist[-1]["degenerate_streak"], 5)
        self.assertEqual(hist[-1]["guard_stop"], "img_infra x5")
        mk = json.loads(Path(self.d, "DEGENERATE_STOP").read_text())
        self.assertEqual(mk["kind"], "infra")

    def test_policy_burst_still_reward_degenerate(self):
        os.environ["RL_DEGEN_BAD_RATE"] = "0"    # isolate the breaker
        hist, _ = self._loop(
            lambda tr, ch, step, *a, **k: r4._img_row(
                step, img_fail_rate=0.8, img_fail_rate_policy=0.8,
                img_infra_fail_rate=0.0, adv_spread=0.0),
            lambda s: {}, max_steps=20)
        self.assertTrue(hist[-1]["guard_stop"].startswith("reward degenerate"))
        mk = json.loads(Path(self.d, "DEGENERATE_STOP").read_text())
        self.assertEqual(mk["kind"], "policy")


class P2bSafetyKeywordTest(unittest.TestCase):
    def test_infra_texts_stay_infra(self):
        for e in ("img1: OSError: [Errno 25] Inappropriate ioctl for device",
                  "img1: worker error: moderation service timeout",
                  "img2: RuntimeError: CUDA error: policy violation in kernel",
                  "img1: BrokenPipeError: [Errno 32] Broken pipe",
                  "img1: ValueError: safety margin exceeded"):
            self.assertTrue(scheduler.render_failure_is_infra({"errors": [e]}), e)

    def test_real_filter_verdicts_are_policy(self):
        for e in ("img1: safety filter", "img2: NSFW content detected",
                  "img1: SAFETY_FILTER: prompt rejected",
                  "img1: Content filter triggered", "safety_checker: blocked"):
            self.assertFalse(scheduler.render_failure_is_infra({"errors": [e]}), e)

    def test_mixed_errors_stay_infra(self):
        self.assertTrue(scheduler.render_failure_is_infra({"errors": [
            "img1: safety filter", "img2: TimeoutError: worker"]}))


if __name__ == "__main__":
    unittest.main()
