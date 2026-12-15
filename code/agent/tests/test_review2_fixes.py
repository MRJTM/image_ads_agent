#!/usr/bin/env python3
"""Regression tests for the SECOND review round (review2.md).

Covers the fixes that are cheap to drive for real on CPU:

  B1  FedAvg mtime slack is 1800 s by default, env-overridable, and the
      value used is recorded in ``detail``                  (multinode.py)
  6   a non-rank0 node also reports ``detail["ranks"]``     (multinode.py)
  7   ``VllmPolicy.sample`` serialises the shared HF encode  (vllm_backend.py)
  8   ANY failed attempt that looks like infra wins over a later case-level
      error (no false blacklist)                            (scheduler.py)
  10  val runs in ``eval()``, restores the previous mode, applies the same
      PlanGate as training and reports ``val_gate_fail_rate`` (val_eval.py)

B2 / B3 live inside ``train_planner_policy_step.main()`` closures; they are pinned with the
same source assertions the M5 test uses (no behaviour to call directly).
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

TESTS_DIR = Path(__file__).resolve().parent
RL_DIR = TESTS_DIR.parent
REPO = RL_DIR.parents[1]

from code.agent.train import train_planner_policy_multinode as mn          # noqa: E402
from code.agent.trainer import scheduler               # noqa: E402
from code.agent.eval import val_eval                # noqa: E402
from code.agent.tests.test_fedavg_protocol import (FakePolicy, PeftStubMixin, _age,  # noqa: E402
                                  _touch, _write_adapter)
from code.agent.tests.test_guards import _CallsPlanRM, _PlanRMRollout, _plan_json  # noqa: E402


def _cleanup_environ(handler, key):
    prev = os.environ.pop(key, None)

    def _restore():
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev

    handler.addCleanup(_restore)


# ===========================================================================
# B1: min_mtime slack must cover real skew (measured 143.9 s) + val window
# ===========================================================================
class B1FedAvgMtimeSlackTest(PeftStubMixin, unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="r2_slack_")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, True))
        self.install_peft_stub()
        self.base = os.path.join(self.tmp, "sync", "step004")

    def _syncer(self, policy, rank, num_nodes=2, timeout=3.0):
        return mn.FedAvgSync(policy, self.tmp, rank=rank, num_nodes=num_nodes,
                             every=2, timeout=timeout, keep_rounds=2)

    def _peer(self, age_s: float):
        _write_adapter(os.path.join(self.base, "rank1"), 100.0, 200.0)
        _touch(os.path.join(self.base, "rank1", ".done"))
        _age(os.path.join(self.base, "rank1", ".done"), age_s)

    def test_default_slack_is_1800s_and_recorded(self):
        _cleanup_environ(self, "RL_FEDAVG_MTIME_SLACK_S")
        self._peer(3600.0)          # hours-old leftover -> still rejected
        s0 = self._syncer(FakePolicy(), 0, timeout=0.2)
        s0(4)
        d0 = s0.last_detail
        self.assertTrue(d0["skipped"], d0)
        self.assertEqual(d0["missing"], ["rank1"])
        self.assertEqual(d0["mtime_slack_s"], 1800.0)

    def test_env_override_widens_the_window(self):
        # 143.9 s drift observed with 4 ranks; 1800 s must accept a peer that
        # is well beyond the old 120 s window but still this attempt's.
        self._peer(3600.0)
        with mock.patch.dict(os.environ, {"RL_FEDAVG_MTIME_SLACK_S": "7200"}):
            s0 = self._syncer(FakePolicy(), 0, timeout=0.2)
            s0(4)
        d0 = s0.last_detail
        self.assertFalse(d0["skipped"], d0)
        self.assertEqual(d0["ranks"], [0, 1])
        self.assertEqual(d0["mtime_slack_s"], 7200.0)


# ===========================================================================
# 6: fedavg_ranks must not read 0 on every follower
# ===========================================================================
class R2Item6NonRank0RanksTest(PeftStubMixin, unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="r2_ranks_")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, True))
        self.install_peft_stub()
        self.base = os.path.join(self.tmp, "sync", "step004")

    def test_follower_reports_all_participating_ranks(self):
        merged = os.path.join(self.base, "merged")
        _write_adapter(merged, -50.0, -60.0)
        _touch(os.path.join(merged, ".done"))
        s1 = mn.FedAvgSync(FakePolicy(5.0, 20.0), self.tmp, rank=1,
                           num_nodes=2, every=2, timeout=-119.0, keep_rounds=2)
        s1(4)
        d1 = s1.last_detail
        self.assertFalse(d1["skipped"], d1)
        self.assertEqual(d1["ranks"], [0, 1])
        self.assertEqual(d1["merged"], merged)


# ===========================================================================
# 7: two sampling threads must not enter the shared HF tokenizer together
# ===========================================================================
class _RacyPolicy:
    max_new_tokens = 8

    def __init__(self):
        self.active = 0
        self.max_active = 0

    def build_prompt(self, case):
        return []

    def encode(self, messages, images):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.03)
            return {"input_ids": torch.zeros((1, 4), dtype=torch.long)}
        finally:
            self.active -= 1


class _FakeVllmRollout:
    def sample_case(self, case, group_size=4, **kwargs):
        return {
            "case_id": str(case.get("carousel_id")),
            "messages": [], "images": [], "candidates": {},
            "prompt_len": 4, "prompt_token_ids": [],
            "samples": [{"index": i, "text": "t", "ids": [1, 2],
                         "logprobs": [-0.1, -0.1],
                         "finish_reason": "stop"} for i in range(group_size)],
        }


class R2Item7EncodeLockTest(unittest.TestCase):
    def test_encode_is_serialised_across_sample_threads(self):
        from code.agent.inference.vllm_backend import VllmPolicy
        pol = _RacyPolicy()
        vp = VllmPolicy(pol, _FakeVllmRollout())
        errs = []

        def work(i):
            try:
                vp.sample({"carousel_id": str(i)}, group_size=2)
            except BaseException as e:  # noqa: BLE001
                errs.append(e)

        ths = [threading.Thread(target=work, args=(i,)) for i in range(6)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(30)
        self.assertEqual(errs, [])
        self.assertEqual(pol.max_active, 1,
                         "encode() ran concurrently on the shared tokenizer")


# ===========================================================================
# 8: "attempt 1 = vLLM timeout, attempt 2 = poison case" must not blacklist
# ===========================================================================
class R2Item8AnyInfraAttemptTest(unittest.TestCase):
    def setUp(self):
        _cleanup_environ(self, "RL_SAMPLE_ATTEMPTS")
        os.environ["RL_SAMPLE_ATTEMPTS"] = "2"

    def _run(self, errors):
        class _Pol:
            def __init__(self):
                self.q = list(errors)

            def sample(self, case, group_size=4, temperature=1.0, top_p=0.95,
                       seed=None, batch_size=None):
                raise self.q.pop(0)

        out, _ = scheduler._sample_group(
            _Pol(), [{"carousel_id": "a"}], 0, 0, 2, 1.0, 0.95, None, None)
        return out[0]

    def test_infra_then_case_error_is_not_poison(self):
        infra = RuntimeError("vLLM request /v1/chat/completions failed: "
                             "URLError(ConnectionRefusedError(111))")
        b = self._run([infra, ValueError("bad png")])
        self.assertIn("infra_error", b)
        self.assertNotIn("sample_error", b)

    def test_case_error_then_infra_is_not_poison(self):
        infra = TimeoutError("timed out")
        b = self._run([ValueError("bad png"), infra])
        self.assertIn("infra_error", b)
        self.assertNotIn("sample_error", b)

    def test_two_case_errors_still_poison(self):
        b = self._run([ValueError("png"), ValueError("png")])
        self.assertIn("sample_error", b)
        self.assertNotIn("infra_error", b)


# ===========================================================================
# 10: val in eval() + same PlanGate as training + val_gate_fail_rate
# ===========================================================================
class _ModeValPolicy:
    """Val stub with torch-like eval()/train() mode switches."""

    def __init__(self, texts, training=True):
        self.texts = texts
        self.training = bool(training)
        self.eval_calls = 0
        self.train_calls = []
        self.mode_at_sample = []

    def eval(self):
        self.eval_calls += 1
        self.training = False
        return self

    def train(self, mode=True):
        self.train_calls.append(bool(mode))
        self.training = bool(mode)
        return self

    def sample(self, case, group_size=4, temperature=1.0, top_p=0.95,
               seed=None, batch_size=None):
        self.mode_at_sample.append(self.training)
        return {"candidates": [],
                "samples": [{"text": t, "token_ids": list(range(250)),
                             "old_logprobs": [-0.1] * 250}
                            for t in self.texts[:group_size]]}


class R2Item10ValGateTest(unittest.TestCase):
    def setUp(self):
        _cleanup_environ(self, "RL_VAL_MAX_CASES")
        os.environ["RL_VAL_MAX_CASES"] = "0"
        self._env = mock.patch.dict(
            os.environ, {"PLAN_GATE": "1", "PLAN_GATE_MIN_CHARS": "60",
                         "PLAN_GATE_MIN_WORDS": "5"})
        self._env.start()
        self.addCleanup(self._env.stop)

    def _cases(self):
        return [{"carousel_id": "c0"}]

    def test_short_plan_is_gated_out_and_counted(self):
        rm = _CallsPlanRM([1.0] * 4)
        pol = _ModeValPolicy([_plan_json("方案")] * 2)
        summ = val_eval.eval_val_shard(pol, _PlanRMRollout(rm),
                                       self._cases(), step=0, group_size=2)
        self.assertEqual(summ["val_gate_fail_rate"], 1.0, summ)
        self.assertEqual(summ["val_gate_fail_n"], 2)
        self.assertEqual(rm.calls, [],
                         "a gated plan must never reach the RM")
        self.assertIsNone(summ["val_score"])

    def test_passing_plan_reaches_rm_with_zero_fail_rate(self):
        rm = _CallsPlanRM([1.0] * 4)
        pol = _ModeValPolicy([_plan_json("方案" * 40)] * 2)
        summ = val_eval.eval_val_shard(pol, _PlanRMRollout(rm),
                                       self._cases(), step=0, group_size=2)
        self.assertEqual(summ["val_gate_fail_rate"], 0.0, summ)
        self.assertEqual(len(rm.calls), 1)
        self.assertEqual(summ["val_score"], 1.0)

    def test_val_runs_in_eval_mode_then_restores_training(self):
        rm = _CallsPlanRM([1.0] * 4)
        pol = _ModeValPolicy([_plan_json("方案" * 40)] * 2, training=True)
        val_eval.eval_val_shard(pol, _PlanRMRollout(rm),
                                self._cases(), step=0, group_size=2)
        self.assertEqual(pol.eval_calls, 1)
        self.assertEqual(pol.mode_at_sample, [False], "val ran with dropout on")
        self.assertEqual(pol.train_calls, [True])
        self.assertTrue(pol.training, "training mode was not restored")

    def test_val_tolerates_a_policy_without_eval(self):
        class _Bare:
            def sample(self, case, group_size=4, **kw):
                return {"candidates": [],
                        "samples": [{"text": _plan_json("方案" * 40),
                                     "token_ids": list(range(250))}]}

        rm = _CallsPlanRM([1.0] * 4)
        summ = val_eval.eval_val_shard(_Bare(), _PlanRMRollout(rm),
                                       self._cases(), step=0, group_size=1)
        self.assertEqual(summ["val_cases"], 1)


# ===========================================================================
# B2 / B3: pinned at the source level (closures inside train_planner_policy_step.main)
# ===========================================================================
class R2SourcePinsTest(unittest.TestCase):
    def setUp(self):
        self.src = (RL_DIR / "train" / "train_planner_policy_step.py").read_text()

    def test_b2_sync_fed_clears_stale_detail(self):
        # The no-base branch must reset, not return the last FedAvg detail.
        i = self.src.index("def _sync_fed(")
        body = self.src[i:i + 4000]
        self.assertIn("_sync_fed.last_detail = {}", body)
        # the reset must sit in the no-base branch, right before the return
        k = body.index("B2: multi-node HF mode")
        branch = body[k:k + 900]
        self.assertIn("_sync_fed.last_detail = {}", branch)
        self.assertIn("return 0.0", branch)

    def test_9_resume_from_is_not_reported_as_no_resume(self):
        i = self.src.index("# C4: resume (weights + step/case cursor)")
        region = self.src[i:self.src.index("requested_backend =", i)]
        # an explicit --resume-from branch must exist BEFORE the plain
        # "no resume" branch, so RESUME=1 + AUTO_RESUME=0 no longer lies
        self.assertIn('elif args.mode == "train" and args.resume_from:', region)
        self.assertLess(
            region.index('elif args.mode == "train" and args.resume_from:'),
            region.index('[rl.resume] NO_RESUME (auto-resume off'))

    def test_b3_vllm_model_must_exist_before_launch(self):
        self.assertIn("VLLM_MODEL_FALLBACK", self.src)
        self.assertIn("if not os.path.isdir(vllm_model):", self.src)
        # the check must precede the engine construction
        self.assertLess(self.src.index("if not os.path.isdir(vllm_model):"),
                        self.src.index("vllm = VllmRollout("))

    def test_b3_submit_packages_do_not_pin_a_pod_local_path(self):
        for name in ("planctr_1x8_20261130a", "planctr_1x8_20261130a_smoke"):
            p = REPO / "tmp" / "submit" / name / "submit.yaml"
            txt = p.read_text()
            self.assertNotIn("VLLM_MODEL: /tmp/qwen3vl8b", txt,
                             f"{p} still pins a per-pod /tmp model dir")


if __name__ == "__main__":
    unittest.main()