#!/usr/bin/env python3
"""Unittest suite for the crash-collapse guards added after the 11-25 run died.

Covers the three mechanisms that are supposed to keep a long RL run alive:

  * code/agent/trainer/scheduler.py -> _sample_group() isolates a poison case (image
    decode error / bad reference) instead of letting the exception escape and
    park training on the same case forever.
  * code/agent/train/train_planner_policy_step.py -> load_bad_case_ids() / select_cases() blacklist
    those cases for the next launch, and _record_bad_cases() appends new ones.
  * code/agent/train/train_planner_policy_step.py -> is_degenerate_step() feeds the circuit breaker that
    stops a run whose every plan sits on the fail-reward floor (zero advantage).

Every assertion runs the REAL production function; only the heavy model/torch
side is replaced by a fake policy object.

Run:
    .venv/bin/python -m unittest discover -s code/agent/tests -t . -v
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

RL_DIR = Path(__file__).resolve().parents[1]        # .../code/agent
REPO = RL_DIR.parents[1]

from code.agent.trainer import scheduler  # noqa: E402
from code.agent.train import train_planner_policy_step  # noqa: E402
from code.agent.trainer import planner_policy_trainer       # noqa: E402

try:
    import torch
except Exception:  # pragma: no cover - torch is present in the target venv
    torch = None


class _FakePolicy:
    """Samples fine for every case except the ids in ``poison``."""

    def __init__(self, poison=(), group_size=2):
        self.poison = set(poison)
        self.group_size = group_size
        self.calls = []

    def sample(self, case, group_size=4, temperature=1.0, top_p=0.95,
               seed=None, batch_size=None):
        cid = str(case.get("carousel_id"))
        self.calls.append(cid)
        if cid in self.poison:
            raise RuntimeError("Decompressed data too large for "
                               "PngImagePlugin.MAX_TEXT_CHUNK")
        return {"samples": [{"text": '{"plan": "ok", "imgs": {}}',
                             "token_ids": [1, 2, 3]} for _ in range(group_size)],
                "candidates": {}, "prompt_len": 10}


class SampleIsolationTest(unittest.TestCase):
    def test_poison_case_becomes_failed_bundle_not_exception(self):
        cases = [{"carousel_id": "111"}, {"carousel_id": "222"}]
        policy = _FakePolicy(poison={"111"})
        bundles, secs = scheduler._sample_group(
            policy, cases, base_ci=0, step=0, group_size=4,
            temperature=1.0, top_p=0.95, seed=7, policy_batch=None)
        self.assertEqual(len(bundles), 2)
        self.assertIn("sample_error", bundles[0])
        self.assertEqual(len(bundles[0]["samples"]), 4)
        self.assertTrue(all(s["text"] == "" for s in bundles[0]["samples"]))
        self.assertNotIn("sample_error", bundles[1])
        self.assertGreaterEqual(secs, 0.0)

    def test_both_cases_sampled_even_after_failure(self):
        cases = [{"carousel_id": "111"}, {"carousel_id": "222"}]
        policy = _FakePolicy(poison={"111"})
        scheduler._sample_group(policy, cases, 0, 0, 4, 1.0, 0.95, None, None)
        # F3 (fullreview 11-29): a case is only poison after 2 consecutive
        # failed attempts, so "111" is tried twice before "222".
        self.assertEqual(policy.calls, ["111", "111", "222"])


class BlacklistTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                              encoding="utf-8")
        self.tmp.write("# comment line\n")
        self.tmp.write("7697453691762167070\tsample_error: captcha\n")
        self.tmp.write("\n")
        self.tmp.write("12345\n")
        self.tmp.close()
        self.old_env = os.environ.get("BAD_CASES_FILE")
        os.environ["BAD_CASES_FILE"] = self.tmp.name

    def tearDown(self):
        if self.old_env is None:
            os.environ.pop("BAD_CASES_FILE", None)
        else:
            os.environ["BAD_CASES_FILE"] = self.old_env
        os.unlink(self.tmp.name)

    def test_load_bad_case_ids_parses_and_skips_comments(self):
        ids = train_planner_policy_step.load_bad_case_ids(self.tmp.name)
        self.assertEqual(ids, {"7697453691762167070", "12345"})

    def test_missing_file_is_empty_not_error(self):
        self.assertEqual(train_planner_policy_step.load_bad_case_ids("/nonexistent/x.txt"), set())

    def test_select_cases_drops_blacklisted(self):
        fake = {"a": {"carousel_id": "12345", "query": "q1"},
                "b": {"carousel_id": "999", "query": "q2"}}
        orig = train_planner_policy_step.planner.load_cases
        train_planner_policy_step.planner.load_cases = lambda path: fake
        try:
            rows = train_planner_policy_step.select_cases("ignored.json", 0, 0)
        finally:
            train_planner_policy_step.planner.load_cases = orig
        self.assertEqual([r["carousel_id"] for r in rows], ["999"])

    def test_record_bad_cases_appends_ids(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            path = f.name
        try:
            os.environ["BAD_CASES_FILE"] = path
            train_planner_policy_step._record_bad_cases(
                [{"case_id": "777", "error": "decode boom"}], None)
            train_planner_policy_step._record_bad_cases(["888"], None)
            body = Path(path).read_text(encoding="utf-8")
            self.assertIn("777", body)
            self.assertIn("888", body)
        finally:
            os.unlink(path)


class DegenerateStepTest(unittest.TestCase):
    """is_degenerate_step() post-F2: the per-group floor (scheduler.py) moves
    with the group's own legit rewards, so ``mean_reward`` no longer sits on
    a fixed constant even when every plan failed -- adv_spread==0 is the
    actual zero-gradient invariant, not ``mean_reward == floor``."""

    def test_all_failed_at_floor_is_degenerate(self):
        m = {"parse_fail_rate": 1.0, "adv_spread": 0.0}
        self.assertTrue(train_planner_policy_step.is_degenerate_step(m, -10.0))

    def test_adv_spread_above_tol_is_not_degenerate(self):
        m = {"parse_fail_rate": 1.0, "adv_spread": 0.5}
        self.assertFalse(train_planner_policy_step.is_degenerate_step(m, -10.0))

    def test_partial_failures_are_not_degenerate(self):
        m = {"parse_fail_rate": 0.5, "adv_spread": 0.0}
        self.assertFalse(train_planner_policy_step.is_degenerate_step(m, -10.0))

    def test_whole_step_blocked_by_gate_is_degenerate(self):
        """B2: every sample gate-rejected => pf=0 (they parsed fine), but
        unscored_rate=1 and adv_spread=0 => zero gradient => must trip."""
        m = {"parse_fail_rate": 0.0, "unscored_rate": 1.0, "adv_spread": 0.0}
        self.assertTrue(train_planner_policy_step.is_degenerate_step(m, -10.0))

    def test_partially_unscored_step_is_not_degenerate(self):
        m = {"parse_fail_rate": 0.0, "unscored_rate": 0.5, "adv_spread": 0.0}
        self.assertFalse(train_planner_policy_step.is_degenerate_step(m, -10.0))

    def test_unscored_but_with_signal_is_not_degenerate(self):
        m = {"parse_fail_rate": 0.0, "unscored_rate": 1.0, "adv_spread": 1.2}
        self.assertFalse(train_planner_policy_step.is_degenerate_step(m, -10.0))

    def test_legacy_metrics_without_unscored_rate_still_use_pf(self):
        self.assertTrue(train_planner_policy_step.is_degenerate_step(
            {"parse_fail_rate": 1.0, "adv_spread": 0.0}, -10.0))
        self.assertFalse(train_planner_policy_step.is_degenerate_step(
            {"parse_fail_rate": 0.0, "adv_spread": 0.0}, -10.0))

    def test_missing_fields_do_not_raise(self):
        self.assertFalse(train_planner_policy_step.is_degenerate_step({}, -10.0))
        self.assertFalse(train_planner_policy_step.is_degenerate_step(
            {"parse_fail_rate": None, "adv_spread": None}, -10.0))


# ===========================================================================
# T1 (F4): poison-case bundles must not crash GRPOTrainer._case_loss, and the
# scheduler must blacklist the poison case the moment it's detected.
# ===========================================================================
class CaseLossInputsGuardTest(unittest.TestCase):
    """code/agent/trainer/planner_policy_trainer.py:GRPOTrainer._case_loss -- the guard added for F4."""

    def setUp(self):
        if torch is None:  # pragma: no cover
            self.skipTest("torch not available")
        self.trainer = object.__new__(planner_policy_trainer.GRPOTrainer)
        self.trainer.eps = 0.2
        self.trainer.kl_coef = 0.0

    def _assert_fully_skipped(self, bundle, rewards):
        # Must not raise (this used to be a bare KeyError: 'inputs').
        res = self.trainer._case_loss(bundle, rewards, [False] * len(rewards),
                                      1.0)
        self.assertEqual(res["loss"], 0.0)
        self.assertEqual(res["advantages"], [0.0] * len(rewards))
        self.assertEqual(res["ratio_mean"], 0.0)
        self.assertEqual(res["tokens"], 0)
        self.assertEqual(res["skipped"], len(rewards))
        self.assertEqual(res["logprob_seconds"], 0.0)
        # Same key set as a normal return (planner_policy_trainer.py's final `return {...}`).
        self.assertEqual(set(res.keys()),
                         {"loss", "advantages", "ratio_mean", "tokens",
                          "skipped", "nonfinite_terms", "logprob_seconds",
                          "mismatch_kl", "tis_clip_frac", "tis_tokens"})

    def test_bundle_without_inputs_key_does_not_raise(self):
        """The exact scheduler._sample_group() poison-case shape: no
        "inputs" key at all (used to be a bare KeyError here, F4)."""
        bundle = {
            "samples": [{"text": "", "token_ids": [], "old_logprobs": []}
                        for _ in range(3)],
            "candidates": {}, "prompt_len": 0,
            "sample_error": "RuntimeError: boom", "case_id": "111",
        }
        self._assert_fully_skipped(bundle, [-10.0, -10.0, -10.0])

    def test_bundle_with_inputs_but_all_empty_token_ids_does_not_raise(self):
        """Belt-and-suspenders: even if some future caller sets "inputs" on a
        poison bundle, all-empty token_ids alone is enough to skip."""
        bundle = {
            "inputs": {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
            "samples": [{"text": "", "token_ids": [], "old_logprobs": []}
                        for _ in range(2)],
        }
        self._assert_fully_skipped(bundle, [-10.0, -10.0])

    def test_normal_bundle_is_not_affected_by_the_guard(self):
        """A real bundle (has "inputs", has non-empty token_ids) must not be
        caught by the new early-return; this exercises the existing batched=
        False path with a tiny autograd-capable fake policy."""
        class _ParamPolicy:
            logprob_batch = False
            device = "cpu"

            def __init__(self):
                self.torch = torch
                self.w = torch.nn.Parameter(torch.tensor(0.5))

            def train(self):
                return None

            def completion_logprobs(self, inputs, ids):
                lp = torch.log(torch.sigmoid(self.w))
                return lp.expand(len(ids)).clone()

        self.trainer.policy = _ParamPolicy()
        old_lp = math.log(1.0 / (1.0 + math.exp(-0.5)))
        bundle = {
            "inputs": {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
            "samples": [{"token_ids": [1, 2, 3],
                        "old_logprobs": [old_lp] * 3} for _ in range(2)],
        }
        res = self.trainer._case_loss(bundle, [0.0, 1.0], [True, True], 1.0)
        self.assertEqual(res["skipped"], 0)
        self.assertGreater(res["tokens"], 0)


class RunStepSurvivesPoisonCaseTest(unittest.TestCase):
    """code/agent/trainer/scheduler.py:run_step -- a poison case must not crash the
    step, and must be blacklisted the instant it's detected, independent of
    whether the rest of the step (or _case_loss) survives."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._bad_tmp = tempfile.NamedTemporaryFile(
            "w", suffix=".txt", delete=False)
        self._bad_tmp.close()
        self._saved_bad_env = os.environ.get("BAD_CASES_FILE")
        os.environ["BAD_CASES_FILE"] = self._bad_tmp.name
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        if self._saved_bad_env is None:
            os.environ.pop("BAD_CASES_FILE", None)
        else:
            os.environ["BAD_CASES_FILE"] = self._saved_bad_env
        os.unlink(self._bad_tmp.name)

    def test_step_survives_and_blacklists_the_poison_case_immediately(self):
        # _case_loss's own "inputs"/empty-token_ids contract is unit-tested
        # directly in CaseLossInputsGuardTest above; here the real GRPOTrainer
        # is stubbed out (same pattern as test_reward_shaping.StubTrainer) so
        # this test is only about run_step surviving a poison case end-to-end
        # and writing the blacklist entry immediately, not about autograd.
        class _Rollout:
            n_replicas = 1
            plan_rm = None

            def render_plan(self, case, plan, step, plan_idx, imgs_per_plan):
                return {"case_id": str(case.get("carousel_id")), "step": step,
                        "plan_idx": plan_idx, "plan_text": plan.get("plan"),
                        "images": [], "image_records": [], "rewards": [],
                        "errors": [], "reward": 1.0, "score": 1.0,
                        "flux_seconds": 0.0, "ctr_seconds": 0.0}

            def finish_plan(self, case, rec):
                return rec

        class _StubTrainer:
            max_grad_norm = 1.0
            params = []

            def __init__(self, policy, rollout, out_dir):
                self.policy = policy
                self.rollout = rollout
                self.out_dir = out_dir

            def _case_loss(self, bundle, rewards, parse_ok, loss_scale):
                # Exercise the real production guard this bundle would hit.
                return planner_policy_trainer.GRPOTrainer._case_loss(
                    self, bundle, rewards, parse_ok, loss_scale)

        policy = _FakePolicy(poison={"111"}, group_size=2)
        rollout = _Rollout()
        trainer = _StubTrainer(policy, rollout, self._tmp.name)
        cases = [{"carousel_id": "111"}, {"carousel_id": "222"}]

        # Must not raise -- this used to be a bare KeyError: 'inputs' (F4).
        stats = scheduler.run_step(trainer, cases, 0, group_size=2,
                                   imgs_per_plan=2, overlap=False)
        self.assertEqual(len(stats["rewards"]), 4)
        bad = stats.get("bad_cases") or []
        self.assertEqual([b["case_id"] for b in bad], ["111"])

        # Written immediately by scheduler._record_bad_case_immediately, not
        # by train_planner_policy_step's post-step bookkeeping (which this test never calls).
        body = Path(self._bad_tmp.name).read_text(encoding="utf-8")
        self.assertIn("111", body)


# ===========================================================================
# T2 (F2): the group floor must put every unscored/failed sample strictly
# below every legit sample in the same case group.
# ===========================================================================
class GroupFloorTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._saved = os.environ.get("PLAN_GATE")
        os.environ["PLAN_GATE"] = "0"  # this test is about the floor, not T3
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        if self._saved is None:
            os.environ.pop("PLAN_GATE", None)
        else:
            os.environ["PLAN_GATE"] = self._saved

    def test_floor_is_strictly_below_every_legit_reward_in_the_group(self):
        class _Policy:
            def sample(self, case, group_size, temperature, top_p, seed,
                       batch_size=None):
                texts = ["garbage", '{"plan": "用三张图讲清楚产品卖点。",'
                         ' "imgs": {"img1": {"prompt": "p1", "ref": []}}}',
                         '{"plan": "第二个合法方案介绍产品细节。",'
                         ' "imgs": {"img1": {"prompt": "p2", "ref": []}}}']
                return {
                    "candidates": [],
                    "samples": [{"text": t, "token_ids": [1, 2, 3],
                                "old_logprobs": [-0.1, -0.1, -0.1]}
                               for t in texts],
                }

        class _PlanRM:
            def score_case_plans(self, case, plans):
                return [12.0, 16.0]  # both "legit" plans score high

        class _Rollout:
            n_replicas = 1

            def __init__(self):
                self.plan_rm = _PlanRM()

        class _StubTrainer:
            max_grad_norm = 1.0
            params = []

            def __init__(self, policy, rollout, out_dir):
                self.policy = policy
                self.rollout = rollout
                self.out_dir = out_dir

            def _case_loss(self, bundle, rewards, parse_ok, loss_scale):
                return {"loss": 0.0, "advantages": planner_policy_trainer.group_advantages(rewards),
                        "ratio_mean": 1.0, "tokens": 3, "skipped": 0,
                        "logprob_seconds": 0.0}

        trainer = _StubTrainer(_Policy(), _Rollout(), self._tmp.name)
        cases = [{"carousel_id": "c1"}]
        stats = scheduler.run_step(trainer, cases, 0, group_size=3,
                                   imgs_per_plan=2, overlap=False)
        rewards = stats["rewards"]
        # texts[0] ("garbage") is the one parse failure; texts[1]/[2] are the
        # two legit, RM-scored plans (12.0, 16.0).
        failed, legit = [rewards[0]], rewards[1:]
        self.assertEqual(legit, [12.0, 16.0])
        self.assertLess(max(failed), min(legit))
        # F2: floor = min(legit) - PLAN_RM_FAIL_MARGIN(default 1.0).
        self.assertAlmostEqual(failed[0], 12.0 - 1.0, places=9)


# ===========================================================================
# T3 (F1): the hard content gate must reject reward-hacked/fragment plans
# before they ever reach the RM, and must pass a normal Chinese plan.
# ===========================================================================
class PlanGateTest(unittest.TestCase):
    def test_english_fragment_plan_is_rejected(self):
        gate = scheduler.PlanGate.from_env({})
        plan = {
            "plan": ("R0R01R0lineR0flatR0lineR0flatR0lineR0flat"
                     "R0lineR0flatR0lineR0flatR0lineR0flat"),
            "imgs": {"img1": {"prompt": "R0flatline R0flat R0line", "ref": []}},
        }
        token_ids = list(range(250))  # long enough that token count isn't why
        ok, reason = gate.check(plan, token_ids)
        self.assertFalse(ok)
        self.assertIsNotNone(reason)

    def test_normal_chinese_plan_passes(self):
        gate = scheduler.PlanGate.from_env({})
        zh = "这是一段完整的中文投放计划说明。" * 10  # well over 120 chars, all CJK
        plan = {
            "plan": zh,
            "imgs": {"img1": {
                "prompt": "clean modern lifestyle product shot vertical",
                "ref": []}},
        }
        token_ids = list(range(250))
        ok, reason = gate.check(plan, token_ids)
        self.assertTrue(ok, reason)

    def test_gate_disabled_always_passes(self):
        gate = scheduler.PlanGate.from_env({"PLAN_GATE": "0"})
        ok, reason = gate.check({"plan": "x", "imgs": {}}, [])
        self.assertTrue(ok)
        self.assertIsNone(reason)

    def test_prompt_fragment_is_rejected(self):
        gate = scheduler.PlanGate.from_env({})
        zh = "这是一段完整的中文投放计划说明。" * 10
        plan = {"plan": zh, "imgs": {"img1": {"prompt": "ok go", "ref": []}}}
        token_ids = list(range(250))
        ok, reason = gate.check(plan, token_ids)
        self.assertFalse(ok)
        self.assertIn("prompt", reason)

    def test_chinese_prompt_with_few_english_words_passes(self):
        gate = scheduler.PlanGate.from_env({})
        zh = "这是一段完整的中文投放计划说明。" * 10
        prompt = "9:16垂直广告图，一名商务人士在办公室用手机支付ATO账单，画面干净"
        ok, reason = gate.check(
            {"plan": zh, "imgs": {"img1": {"prompt": prompt, "ref": []}}},
            list(range(250)))
        self.assertTrue(ok, reason)

    def test_unbroken_alnum_run_in_prompt_is_rejected(self):
        gate = scheduler.PlanGate.from_env({})
        zh = "这是一段完整的中文投放计划说明。" * 10
        prompt = "R0lineflatlineflatlineflatlineflatline 竖版广告图画面干净明亮"
        ok, reason = gate.check(
            {"plan": zh, "imgs": {"img1": {"prompt": prompt, "ref": []}}},
            list(range(250)))
        self.assertFalse(ok)
        self.assertIn("prompt", reason)

    def test_plan_of_100_chars_with_full_width_punct_passes(self):
        """B1: r2's legit plans are ~100 chars and ~12% punctuation."""
        gate = scheduler.PlanGate.from_env({})
        zh = "用三张图讲清楚产品卖点，突出便捷与安全，面向年轻上班族。" * 3
        self.assertLess(len(zh), 120)
        ok, reason = gate.check(
            {"plan": zh, "imgs": {"img1": {"prompt": "竖版广告图，办公室里一名职员使用手机完成账单支付，画面明亮", "ref": []}}},
            list(range(250)))
        self.assertTrue(ok, reason)

    def test_gate_cjk_ratio_ignores_punct_and_symbols_only_in_gate(self):
        t = "你好，世界！+="
        self.assertEqual(scheduler.gate_cjk_ratio(t), 1.0)
        self.assertLess(scheduler.plan_content_stats(t)["cjk_ratio"], 1.0)


# ===========================================================================
# B3: run_step-level coverage under the DEFAULT config (PLAN_GATE unset => the
# F1 gate is ON).  The other suites all force PLAN_GATE=0.
# ===========================================================================
_LONG_ZH = ("这是一段完整的中文投放计划说明，介绍产品卖点、目标人群和画面结构，"
            "并说明每一张图片分别承担的叙事任务，最后给出行动号召与落地页承接方式，"
            "整体语气亲切可信")
_ZH_PROMPT = "9:16垂直广告图，一名商务人士在办公室用手机完成账单支付，画面干净明亮"


def _plan_json(plan_text, prompt=_ZH_PROMPT):
    import json
    return json.dumps({"plan": plan_text,
                       "imgs": {"img1": {"prompt": prompt, "ref": []}}},
                      ensure_ascii=False)


class _CallsPlanRM:
    """score_case_plans() returns ``values`` and records what it was given."""

    def __init__(self, values):
        self.values = values
        self.calls = []          # [(cid, [plan_text, ...])]

    def score_case_plans(self, case, plans):
        self.calls.append((str(case.get("carousel_id")),
                           [p.get("plan") for p in plans]))
        return list(self.values)[:len(plans)]


class _PlanRMRollout:
    n_replicas = 1

    def __init__(self, plan_rm):
        self.plan_rm = plan_rm

    def render_plan(self, *a, **kw):
        raise AssertionError("plan_rm mode must not render")

    def finish_plan(self, case, rec):
        raise AssertionError("plan_rm mode must not finish_plan")


class _ScriptedPolicy:
    def __init__(self, texts, n_tokens=250):
        self.texts = texts
        self.n_tokens = n_tokens

    def sample(self, case, group_size, temperature, top_p, seed,
               batch_size=None):
        return {"candidates": [],
                "samples": [{"text": t,
                             "token_ids": list(range(self.n_tokens)),
                             "old_logprobs": [-0.1] * self.n_tokens}
                            for t in self.texts]}


class _StubAdvTrainer:
    max_grad_norm = 1.0
    params = []

    def __init__(self, policy, rollout, out_dir):
        self.policy = policy
        self.rollout = rollout
        self.out_dir = out_dir

    def _case_loss(self, bundle, rewards, parse_ok, loss_scale):
        return {"loss": 0.0, "advantages": planner_policy_trainer.group_advantages(rewards),
                "ratio_mean": 1.0, "tokens": 3, "skipped": 0,
                "logprob_seconds": 0.0}


class _EnvCase(unittest.TestCase):
    ENV = {}          # key -> value, or None to unset

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        for k, v in self.ENV.items():
            old = os.environ.get(k)
            self.addCleanup(self._put, k, old)
            self._put(k, v)

    @staticmethod
    def _put(k, v):
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

    def _run(self, texts, rm_values, n_tokens=250, cases=None):
        rm = _CallsPlanRM(rm_values)
        rollout = _PlanRMRollout(rm)
        trainer = _StubAdvTrainer(_ScriptedPolicy(texts, n_tokens), rollout,
                                  self._tmp.name)
        stats = scheduler.run_step(
            trainer, cases or [{"carousel_id": "c1"}], 0,
            group_size=len(texts), imgs_per_plan=2, overlap=False)
        return rm, stats


class RunStepDefaultGateTest(_EnvCase):
    """No PLAN_GATE / PLAN_GATE_* / PLAN_RM_FAIL_* in the environment."""

    ENV = {"PLAN_GATE": None, "PLAN_GATE_CJK": None,
           "PLAN_GATE_MIN_CHARS": None, "PLAN_GATE_MIN_TOKENS": None,
           "PLAN_GATE_MIN_WORDS": None, "PLAN_RM_FAIL_MARGIN": None,
           "PLAN_RM_FAIL_REWARD": None, "PLAN_CONTENT_GUARD": None}

    def _texts(self):
        return [_plan_json(_LONG_ZH + "甲"),
                _plan_json(_LONG_ZH + "乙"),
                _plan_json(_LONG_ZH + "丙"),
                _plan_json("R0lineR0flatR0lineR0flatR0lineR0flatR0lineR0flat",
                           prompt="R0flatline R0flat R0line")]

    def test_gate_is_on_by_default_and_uses_new_defaults(self):
        gate = scheduler.PlanGate.from_env({})
        self.assertTrue(gate.enabled)
        self.assertEqual(gate.min_chars, 60)

    def test_fragment_is_gated_floored_and_never_reaches_the_rm(self):
        rm, stats = self._run(self._texts(), [2.0, 0.5, 1.0])
        frag = self._texts()[3]
        import json
        frag_plan = json.loads(frag)["plan"]
        # the RM saw exactly the three legit plans, never the fragment
        self.assertEqual(len(rm.calls), 1)
        self.assertEqual(len(rm.calls[0][1]), 3)
        self.assertNotIn(frag_plan, rm.calls[0][1])
        rewards = stats["rewards"]
        self.assertEqual(rewards[:3], [2.0, 0.5, 1.0])
        # floor = min(legit) - margin(default 1.0)
        self.assertEqual(rewards[3], 0.5 - 1.0)
        self.assertLess(rewards[3], min(rewards[:3]))
        self.assertAlmostEqual(stats["gate_fail_rate"], 1 / 4)
        self.assertEqual(stats["gate_fail_n"], 1)
        # B2 metrics
        self.assertAlmostEqual(stats["unscored_rate"], 1 / 4, places=3)
        self.assertEqual(stats["floor_min"], -0.5)
        self.assertEqual(stats["floor_mean"], -0.5)
        self.assertEqual(stats["parse_fail_rate"], 0.0)

    def test_sample_rows_carry_gate_fail_and_floor_reward(self):
        # run_step appends the per-sample rows to <out_dir>/samples.jsonl.
        rows = self._rows(self._texts(), [2.0, 0.5, 1.0])
        bad = [r for r in rows if r.get("gate_fail")]
        self.assertEqual(len(bad), 1)
        self.assertEqual(bad[0]["floor_reward"], -0.5)
        self.assertEqual(bad[0]["reward"], -0.5)
        self.assertTrue(bad[0]["plan_ok"])
        self.assertTrue(bad[0]["errors"][0].startswith("gate:"))
        for r in rows:
            if not r.get("gate_fail"):
                self.assertNotIn("floor_reward", r)

    def _rows(self, texts, vals):
        import json
        self._run(texts, vals)
        path = Path(self._tmp.name) / "samples.jsonl"
        return [json.loads(l) for l in path.read_text(
            encoding="utf-8").splitlines() if l.strip()]

    def test_chinese_prompt_with_one_english_word_is_not_gated(self):
        """B1: 'ATO账单' style Chinese prompts used to be killed by the
        >=5-english-words rule."""
        texts = [_plan_json(_LONG_ZH + c) for c in "甲乙丙丁"]
        rm, stats = self._run(texts, [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(stats["gate_fail_rate"], 0.0)
        self.assertEqual(stats["unscored_rate"], 0.0)
        self.assertEqual(len(rm.calls[0][1]), 4)

    def test_whole_group_gated_is_flagged_degenerate(self):
        frag = _plan_json("R0lineR0flat" * 6, prompt="R0flatline R0flat")
        rm, stats = self._run([frag] * 4, [1.0] * 4)
        self.assertEqual(rm.calls, [])
        self.assertEqual(stats["parse_fail_rate"], 0.0)
        self.assertEqual(stats["unscored_rate"], 1.0)
        self.assertEqual(stats["adv_spread"], 0.0)
        self.assertTrue(train_planner_policy_step.is_degenerate_step(stats, -10.0))


class RunStepRobustnessTest(_EnvCase):
    ENV = {"PLAN_GATE": "0", "PLAN_RM_FAIL_MARGIN": None,
           "PLAN_RM_FAIL_REWARD": None}

    def test_nan_rm_score_is_unscored_not_floor_poison(self):
        texts = [_plan_json(_LONG_ZH + c) for c in "甲乙丙"]
        _rm, stats = self._run(texts, [float("nan"), 3.0, 1.0])
        rewards = stats["rewards"]
        self.assertTrue(all(math.isfinite(r) for r in rewards), rewards)
        self.assertEqual(rewards[1:], [3.0, 1.0])
        self.assertEqual(rewards[0], 0.0)       # min(legit)=1.0 - 1.0
        self.assertAlmostEqual(stats["unscored_rate"], 1 / 3, places=3)

    def test_margin_is_clamped_so_floor_stays_strictly_below_legit(self):
        for raw in ("0", "-5"):
            os.environ["PLAN_RM_FAIL_MARGIN"] = raw
            texts = [_plan_json(_LONG_ZH + "甲"), "garbage"]
            _rm, stats = self._run(texts, [2.0])
            self.assertLess(stats["rewards"][1], stats["rewards"][0], raw)

    def test_plan_gate_empty_string_means_on(self):
        self.assertTrue(scheduler.PlanGate.from_env({"PLAN_GATE": ""}).enabled)
        for off in ("0", "false", "No", "OFF"):
            self.assertFalse(
                scheduler.PlanGate.from_env({"PLAN_GATE": off}).enabled, off)


class RunStepPlanRMPoisonTest(_EnvCase):
    """F4 in plan_rm mode: poison bundle has no ``inputs`` and the REAL
    GRPOTrainer._case_loss must skip it, not crash the step."""

    ENV = {"PLAN_GATE": None}

    def setUp(self):
        super().setUp()
        bad = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        bad.close()
        self.addCleanup(os.unlink, bad.name)
        old = os.environ.get("BAD_CASES_FILE")
        self.addCleanup(self._put, "BAD_CASES_FILE", old)
        os.environ["BAD_CASES_FILE"] = bad.name
        self._bad = bad.name

    def test_plan_rm_step_survives_poison_case(self):
        class _Trainer(_StubAdvTrainer):
            def _case_loss(self, bundle, rewards, parse_ok, loss_scale):
                return planner_policy_trainer.GRPOTrainer._case_loss(
                    self, bundle, rewards, parse_ok, loss_scale)

        rm = _CallsPlanRM([1.0, 2.0])
        rollout = _PlanRMRollout(rm)
        policy = _FakePolicy(poison={"111"}, group_size=2)
        trainer = _Trainer(policy, rollout, self._tmp.name)
        stats = scheduler.run_step(
            trainer, [{"carousel_id": "111"}, {"carousel_id": "222"}], 0,
            group_size=2, imgs_per_plan=2, overlap=False)
        self.assertEqual(len(stats["rewards"]), 4)
        self.assertEqual([b["case_id"] for b in stats["bad_cases"]], ["111"])
        self.assertIn("111", Path(self._bad).read_text(encoding="utf-8"))
        self.assertIn("unscored_rate", stats)

    def test_skipped_case_does_not_pull_ratio_mean_to_zero(self):
        class _Trainer(_StubAdvTrainer):
            def _case_loss(self, bundle, rewards, parse_ok, loss_scale):
                if bundle.get("sample_error"):
                    return planner_policy_trainer.GRPOTrainer._case_loss(
                        self, bundle, rewards, parse_ok, loss_scale)
                return super()._case_loss(bundle, rewards, parse_ok,
                                          loss_scale)   # ratio_mean=1.0

        rm = _CallsPlanRM([1.0, 2.0])
        trainer = _Trainer(_FakePolicy(poison={"111"}, group_size=2),
                           _PlanRMRollout(rm), self._tmp.name)
        for overlap in (False, True):
            stats = scheduler.run_step(
                trainer, [{"carousel_id": "111"}, {"carousel_id": "222"}], 0,
                group_size=2, imgs_per_plan=2, overlap=overlap)
            self.assertEqual(stats["ratio_mean"], 1.0, overlap)


class _ScriptedPolicyVarTokens:
    """Like _ScriptedPolicy but each sample gets its own token count, so a
    single plan in the group can be made to exceed PLAN_GATE_MAX_TOKENS
    while the rest stay normal length."""

    def __init__(self, texts, n_tokens_list):
        self.texts = texts
        self.n_tokens_list = n_tokens_list

    def sample(self, case, group_size, temperature, top_p, seed,
               batch_size=None):
        return {"candidates": [],
                "samples": [{"text": t, "token_ids": list(range(n)),
                            "old_logprobs": [-0.1] * n}
                           for t, n in zip(self.texts, self.n_tokens_list)]}


class RunStepMaxTokensGateTest(_EnvCase):
    """2026-11-29 length-inflation fix: PLAN_GATE_MAX_TOKENS gates a plan
    BEFORE it risks max_new_tokens truncation, instead of only gating too-
    short plans."""

    ENV = {"PLAN_GATE": None, "PLAN_GATE_CJK": None,
           "PLAN_GATE_MIN_CHARS": None, "PLAN_GATE_MIN_TOKENS": None,
           "PLAN_GATE_MIN_WORDS": None, "PLAN_GATE_MAX_TOKENS": None,
           "PLAN_GATE_MAX_CHARS": None, "PLAN_RM_FAIL_MARGIN": None,
           "PLAN_RM_FAIL_REWARD": None, "PLAN_CONTENT_GUARD": None}

    def test_overlong_plan_is_gated_floored_and_never_reaches_the_rm(self):
        texts = [_plan_json(_LONG_ZH + "甲"),
                 _plan_json(_LONG_ZH + "乙"),
                 _plan_json(_LONG_ZH + "丙"),
                 _plan_json(_LONG_ZH + "丁")]
        # default PLAN_GATE_MAX_TOKENS=450; the 4th sample is over it, the
        # other three are normal (250, same as every other test in this file).
        n_tokens_list = [250, 250, 250, 451]
        rm = _CallsPlanRM([2.0, 0.5, 1.0])
        rollout = _PlanRMRollout(rm)
        trainer = _StubAdvTrainer(
            _ScriptedPolicyVarTokens(texts, n_tokens_list), rollout,
            self._tmp.name)
        stats = scheduler.run_step(
            trainer, [{"carousel_id": "c1"}], 0, group_size=4,
            imgs_per_plan=2, overlap=False)
        # the RM saw exactly the three normal-length plans, never the
        # over-long one.
        self.assertEqual(len(rm.calls), 1)
        self.assertEqual(len(rm.calls[0][1]), 3)
        self.assertEqual(stats["gate_fail_n"], 1)
        rewards = stats["rewards"]
        self.assertEqual(rewards[:3], [2.0, 0.5, 1.0])
        # floor = min(legit) - margin(default 1.0), same T2 floor as every
        # other gate-fail path.
        self.assertEqual(rewards[3], 0.5 - 1.0)
        self.assertLess(rewards[3], min(rewards[:3]))


class PlanGateMinTokensZeroTest(unittest.TestCase):
    """2026-11-29: PLAN_GATE_MIN_TOKENS default is now 0 (was 200), so a
    short-but-legitimate plan is no longer penalised for being short --
    only for being a fragment or for being too long."""

    def test_default_min_tokens_is_zero(self):
        gate = scheduler.PlanGate.from_env({})
        self.assertEqual(gate.min_tokens, 0)

    def test_short_plan_120_tokens_passes_with_min_tokens_zero(self):
        gate = scheduler.PlanGate.from_env({"PLAN_GATE_MIN_TOKENS": "0"})
        zh = "这是一段完整的中文投放计划说明。" * 10  # same text as the
        # pre-existing test_normal_chinese_plan_passes: cjk-clean, not a
        # fragment, well over min_chars.
        plan = {
            "plan": zh,
            "imgs": {"img1": {
                "prompt": "clean modern lifestyle product shot vertical",
                "ref": []}},
        }
        token_ids = list(range(120))
        ok, reason = gate.check(plan, token_ids)
        self.assertTrue(ok, reason)

    def test_same_short_plan_would_have_failed_the_old_default(self):
        # Documents the behavior change this fix makes: 120 < the old
        # hardcoded default of 200.
        gate = scheduler.PlanGate.from_env({"PLAN_GATE_MIN_TOKENS": "200"})
        zh = "这是一段完整的中文投放计划说明。" * 10
        plan = {
            "plan": zh,
            "imgs": {"img1": {
                "prompt": "clean modern lifestyle product shot vertical",
                "ref": []}},
        }
        ok, reason = gate.check(plan, list(range(120)))
        self.assertFalse(ok)
        self.assertEqual(reason, "gate: tokens 120 < 200")


class SingleNodeMetricsDedupTest(unittest.TestCase):
    """2026-11-29 (I5): single-node train_planner_policy_step.run_multinode must not append
    each step's row twice into step_metrics.jsonl."""

    def test_three_steps_write_exactly_three_lines(self):
        policy = _FakePolicyStub()
        args = SimpleNamespace(
            node_rank=0, num_nodes=1, cases_per_step=1, max_steps=3,
            sync_every=0, lr=1e-6, eps=0.2, kl_coef=0.0, group_size=2,
            imgs_per_plan=1, temperature=1.0, top_p=0.95, seed=None,
            overlap=False, case_batch=1, policy_batch=None,
            save_every=1000, cases="<test>", rollout_root="/tmp/nonexistent")

        def fake_run_step(trainer, chunk, step, *a, **kw):
            # Mirrors the real scheduler.run_step: appends exactly one row
            # to <trainer.out_dir>/step_metrics.jsonl -- unless the caller
            # deferred the write (C1, fullreview 11-29), in which case the
            # caller appends the single complete row itself.
            m = {"parse_fail_rate": 0.0, "mean_reward": 1.0,
                "fail_reward_used": -20.0, "step": step}
            if getattr(trainer, "defer_metrics_row", False):
                m["_defer_write"] = True
                return m
            with open(os.path.join(trainer.out_dir, "step_metrics.jsonl"),
                      "a", encoding="utf-8") as f:
                f.write(json.dumps(m) + "\n")
            return m

        class _FakeTrainerCls:
            def __init__(self, policy, rollout, out_dir, **kw):
                self.out_dir = out_dir

            @staticmethod
            def format_metrics(m):
                return "metrics"

        cases = [{"carousel_id": f"c{i}"} for i in range(3)]
        with tempfile.TemporaryDirectory() as td, mock.patch.object(
                train_planner_policy_step.grpo_mod, "GRPOTrainer", _FakeTrainerCls), \
                mock.patch.object(train_planner_policy_step.sched_mod, "run_step",
                                  side_effect=fake_run_step):
            hist = train_planner_policy_step.run_multinode(policy, None, cases, out_dir=td,
                                           rank_dir=td, args=args)
            self.assertEqual(len(hist), 3)
            path = os.path.join(td, "step_metrics.jsonl")
            lines = [l for l in Path(path).read_text(encoding="utf-8")
                    .splitlines() if l.strip()]
            self.assertEqual(len(lines), 3)
            steps = [json.loads(l)["step"] for l in lines]
            self.assertEqual(steps, [0, 1, 2])


class _FakePolicyStub:
    def lora_norm(self) -> float:
        return 1.0

    def save_adapter(self, path: str) -> None:
        pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
