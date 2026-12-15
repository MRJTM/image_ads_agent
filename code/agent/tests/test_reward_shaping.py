#!/usr/bin/env python3
"""Unittest suite for the GRPO plan_rm reward/parse path (stdlib only, no pytest).

Covers:
  * code/agent/trainer/planner_policy_trainer.py      -> parse_plan / group_advantages /
                            GRPOTrainer._plan_loss / GRPOTrainer._case_loss
  * code/agent/trainer/scheduler.py -> run_step reward shaping (fail_reward branch,
                            ~lines 230-370)

Design rule: every assertion runs the REAL production function.  run_step is
driven with fake policy / rollout / plan_rm objects (no vllm, no GPU, no FLUX
replica, no checkpoint) instead of a copy of the reward branches, so a change
in scheduler.py shows up as a test failure here.  The only thing stubbed out is
trainer._case_loss (heavy autograd); it has its own tests at the bottom.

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

# --- import the real modules without relying on cwd -------------------------
RL_DIR = Path(__file__).resolve().parents[1]        # .../code/agent
AGENT_DIR = RL_DIR.parent / "agent"                 # .../code/agent

from code.agent.trainer import planner_policy_trainer        # noqa: E402  (code/agent/trainer/planner_policy_trainer.py)
from code.agent.inference import planner     # noqa: E402  (code/agent/inference/planner.py)
from code.agent.trainer import scheduler   # noqa: E402  (code/agent/trainer/scheduler.py)

try:
    import torch
except Exception:  # pragma: no cover - torch is present in the target venv
    torch = None

# Two candidate reference images, the shape validate_plan() requires.
CANDIDATES = [
    {"id": "R0", "role": "hero", "caption": "product on white", "ocr_text": ""},
    {"id": "R1", "role": "scene", "caption": "product in use", "ocr_text": ""},
]


def valid_plan_text(plan: str = "用三张图讲清卖点。", n_imgs: int = 1) -> str:
    """A plan JSON string that validate_plan() accepts as-is."""
    imgs = {f"img{i + 1}": {"prompt": f"prompt {i + 1}", "ref": ["R0"]}
            for i in range(n_imgs)}
    return json.dumps({"plan": plan, "imgs": imgs}, ensure_ascii=False)


# ===========================================================================
# 1. parse_plan  (planner_policy_trainer.py:59 -> planner.extract_json_object + validate_plan)
# ===========================================================================
class TestParsePlan(unittest.TestCase):
    """Assert the behavior the code HAS, not the behavior we wish it had."""

    def parse(self, text):
        return planner_policy_trainer.parse_plan(text, CANDIDATES)

    def test_valid_json_ok(self):
        plan, errs = self.parse(valid_plan_text())
        self.assertIsNotNone(plan)
        self.assertEqual(errs, [])
        self.assertEqual(plan["plan"], "用三张图讲清卖点。")
        self.assertEqual(sorted(plan["imgs"]), ["img1"])
        self.assertEqual(plan["imgs"]["img1"]["ref"], ["R0"])

    def test_plan_is_stripped_and_extra_keys_dropped(self):
        text = json.dumps({"plan": "  加空格  ", "degraded": True,
                           "imgs": {"img1": {"prompt": "p", "ref": []}}},
                          ensure_ascii=False)
        plan, errs = self.parse(text)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["plan"], "加空格")
        self.assertNotIn("degraded", plan)       # validate_plan rebuilds the dict
        self.assertEqual(plan["imgs"]["img1"]["ref"], [])

    def test_empty_plan_is_a_parse_failure(self):
        """'plan': '' is NOT an ok-with-empty-plan: the whole plan is rejected.

        validate_plan() appends 'plan must be a non-empty string (write it in Chinese)' to
        errs and then, because errs is non-empty, returns (None, errs).
        """
        text = json.dumps({"plan": "", "imgs": {"img1": {"prompt": "p", "ref": []}}})
        plan, errs = self.parse(text)
        self.assertIsNone(plan)
        self.assertEqual(errs, ["plan must be a non-empty string (write it in Chinese)"])

    def test_missing_imgs_field_rejected(self):
        plan, errs = self.parse(json.dumps({"plan": "只有计划"}))
        self.assertIsNone(plan)
        self.assertEqual(errs,
                         ["imgs must be a non-empty object keyed img1..imgN"])

    def test_missing_plan_field_rejected(self):
        text = json.dumps({"imgs": {"img1": {"prompt": "p", "ref": []}}})
        plan, errs = self.parse(text)
        self.assertIsNone(plan)
        self.assertEqual(errs, ["plan must be a non-empty string (write it in Chinese)"])

    def test_pure_text_not_json(self):
        plan, errs = self.parse("I cannot help with that request.")
        self.assertIsNone(plan)
        self.assertEqual(errs, ["output is not a JSON object"])

    def test_empty_string(self):
        plan, errs = self.parse("")
        self.assertIsNone(plan)
        self.assertEqual(errs, ["output is not a JSON object"])

    def test_json_fence_ok(self):
        plan, errs = self.parse("```json\n" + valid_plan_text() + "\n```")
        self.assertIsNotNone(plan)
        self.assertEqual(errs, [])

    def test_prose_around_json_ok(self):
        text = "Here is the plan, enjoy:\n" + valid_plan_text() + "\nDone!"
        plan, errs = self.parse(text)
        self.assertIsNotNone(plan)
        self.assertEqual(errs, [])

    def test_hard_truncated_json(self):
        plan, errs = self.parse('{"plan": "only"')
        self.assertIsNone(plan)
        self.assertEqual(errs, ["output is not a JSON object"])

    def test_truncated_json_whose_nested_object_is_complete(self):
        """Real behavior: extract_json_object salvages the inner img object, so
        the errors look like a missing plan/imgs instead of 'truncated JSON'.
        Callers only use `plan is not None`, so this is cosmetic -- but it makes
        the failure logs misleading (documented, not a blocker)."""
        text = '{"plan":"x","imgs":{"img1":{"prompt":"p1","ref":["R0"]}}'
        plan, errs = self.parse(text)
        self.assertIsNone(plan)
        self.assertEqual(errs, ["plan must be a non-empty string (write it in Chinese)",
                                "imgs must be a non-empty object keyed img1..imgN"])

    def test_unknown_ref_id_rejects_whole_plan(self):
        text = json.dumps({"plan": "x", "imgs": {"img1": {"prompt": "p", "ref": ["R9"]}}})
        plan, errs = self.parse(text)
        self.assertIsNone(plan)
        self.assertEqual(len(errs), 1)
        self.assertIn("R9", errs[0])
        self.assertIn("not in candidate set", errs[0])

    def test_non_consecutive_img_keys_rejected(self):
        text = json.dumps({"plan": "x", "imgs": {
            "img1": {"prompt": "p", "ref": []},
            "img3": {"prompt": "p", "ref": []}}})
        plan, errs = self.parse(text)
        self.assertIsNone(plan)
        self.assertIn("consecutive", " ".join(errs))


# ===========================================================================
# 2. group_advantages  (planner_policy_trainer.py:65)
# ===========================================================================
class TestGroupAdvantages(unittest.TestCase):
    def test_ordinary_group(self):
        advs = planner_policy_trainer.group_advantages([0.0, 1.0])
        self.assertEqual(len(advs), 2)
        # population std (ddof=0) = 0.5 -> +-1.0 (tiny 1e-6 floor)
        self.assertAlmostEqual(advs[0], -1.0, places=4)
        self.assertAlmostEqual(advs[1], 1.0, places=4)
        self.assertAlmostEqual(sum(advs), 0.0, places=6)

    def test_zero_std_gives_all_zero_advantages(self):
        """All-equal rewards: std == 0 -> (x-mean)/(0+1e-6) == 0.0 for every
        sample, i.e. the group contributes no learning signal (confirmed
        behavior, not an exception)."""
        advs = planner_policy_trainer.group_advantages([2.0, 2.0, 2.0, 2.0])
        self.assertEqual(advs, [0.0, 0.0, 0.0, 0.0])
        advs2 = planner_policy_trainer.group_advantages([-10.0, -10.0])
        self.assertEqual(advs2, [0.0, 0.0])

    def test_single_sample(self):
        self.assertEqual(planner_policy_trainer.group_advantages([7.5]), [0.0])

    def test_empty_group(self):
        self.assertEqual(planner_policy_trainer.group_advantages([]), [])

    def test_uses_population_std_not_sample_std(self):
        """Pins ddof=0: with sample std these would be -0.6124 / 1.2247."""
        advs = planner_policy_trainer.group_advantages([-10.0, -10.0, 1e6])
        self.assertAlmostEqual(advs[0], -0.70711, places=4)
        self.assertAlmostEqual(advs[1], -0.70711, places=4)
        self.assertAlmostEqual(advs[2], 1.41421, places=4)

    def test_typical_shaping_fail_plan_goes_negative(self):
        """3 valid plans at 0.0 + 1 parse failure at -10 -> the failure gets the
        most negative advantage (this is the whole point of PLAN_RM_FAIL_REWARD)."""
        advs = planner_policy_trainer.group_advantages([0.0, 0.0, 0.0, -10.0])
        self.assertAlmostEqual(advs[0], 0.57735, places=4)
        self.assertAlmostEqual(advs[3], -1.73205, places=4)
        self.assertEqual(min(range(4), key=lambda i: advs[i]), 3)

    def test_nan_reward_propagates(self):
        """Documented hazard: a NaN reward is not filtered; it poisons every
        advantage of the group (and then the loss). No guard exists upstream."""
        advs = planner_policy_trainer.group_advantages([0.0, float("nan"), 1.0])
        self.assertTrue(all(math.isnan(a) for a in advs))


# ===========================================================================
# 3. scheduler.run_step reward shaping
# ===========================================================================
# Fakes: only the expensive/unavailable collaborators are replaced.
# ---------------------------------------------------------------------------
def _make_bundle(texts):
    if torch is None:  # pragma: no cover
        raise unittest.SkipTest("torch not available")
    return {
        "inputs": {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
        "candidates": CANDIDATES,
        "samples": [
            {"text": t, "token_ids": [11, 12, 13],
             "old_logprobs": [-0.1, -0.1, -0.1], "gen_seconds": 0.001}
            for t in texts
        ],
    }


class FakePolicy:
    """policy.sample() only; per-case completion texts come from a dict."""

    def __init__(self, texts_by_case):
        self.texts_by_case = texts_by_case
        self.calls = []

    def sample(self, case, group_size, temperature, top_p, seed,
               batch_size=None):
        cid = str(case.get("carousel_id"))
        self.calls.append(cid)
        texts = self.texts_by_case[cid]
        assert len(texts) == group_size, (len(texts), group_size)
        return _make_bundle(texts)


class FakePlanRM:
    """plan_rm.score_case_plans(): returns a list, a callable, or raises."""

    def __init__(self, values=None, exc=None):
        self.values = values
        self.exc = exc
        self.calls = []          # [(cid, [plan_text, ...])]

    def score_case_plans(self, case, plans):
        self.calls.append((str(case.get("carousel_id")),
                           [p.get("plan") for p in plans]))
        if self.exc is not None:
            raise self.exc
        if callable(self.values):
            return self.values(len(plans))
        return list(self.values)


class FakeRollout:
    """Image mode: render_plan -> finish_plan.  plan_rm mode: neither is used."""

    n_replicas = 1

    def __init__(self, plan_rm=None, image_reward=1.25):
        self.plan_rm = plan_rm
        self.image_reward = image_reward
        self.render_calls = []
        self.finish_calls = []

    def render_plan(self, case, plan, step, plan_idx, imgs_per_plan):
        self.render_calls.append((str(case.get("carousel_id")), plan_idx))
        return {"case_id": str(case.get("carousel_id")), "step": step,
                "plan_idx": plan_idx, "plan_text": plan.get("plan"),
                "images": [], "image_records": [], "rewards": [],
                "errors": [], "reward": 0.0, "score": None,
                "flux_seconds": 0.1, "ctr_seconds": 0.1}

    def finish_plan(self, case, rec):
        self.finish_calls.append(rec["plan_idx"])
        out = dict(rec)
        out["reward"] = self.image_reward
        out["score"] = self.image_reward
        return out


class StubTrainer:
    """Just enough of GRPOTrainer for scheduler.run_step; loss math is stubbed."""

    max_grad_norm = 1.0
    params = []            # falsy -> run_step skips clip_grad_norm_/optimizer

    def __init__(self, policy, rollout, out_dir):
        self.policy = policy
        self.rollout = rollout
        self.out_dir = out_dir
        self.seen = []     # [(rewards, plan_oks, loss_scale)]

    def _case_loss(self, bundle, rewards, parse_ok, loss_scale):
        self.seen.append((list(rewards), list(parse_ok), loss_scale))
        return {"loss": 0.0, "advantages": planner_policy_trainer.group_advantages(rewards),
                "ratio_mean": 1.0, "tokens": 3, "skipped": 0,
                "logprob_seconds": 0.0}


class RunStepHarness(unittest.TestCase):
    """Runs the real scheduler.run_step and reads back samples.jsonl."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out_dir = self._tmp.name
        # never inherit the operator's env into the default-value assertions
        self._env = os.environ.pop("PLAN_RM_FAIL_REWARD", None)
        self._margin_env = os.environ.pop("PLAN_RM_FAIL_MARGIN", None)
        # This suite is about the plan_rm/fail-reward floor mechanics, not
        # the T3 hard content gate (scheduler.PlanGate); its fixture plans
        # are a few characters / 3 fake tokens, well under the gate's
        # defaults, so they would all be floored by the gate before the RM
        # ever got a say.  Keep the gate off here; it has its own tests in
        # test_guards.py.
        self._gate_env = os.environ.get("PLAN_GATE")
        os.environ["PLAN_GATE"] = "0"
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        os.environ.pop("PLAN_RM_FAIL_REWARD", None)
        if self._env is not None:
            os.environ["PLAN_RM_FAIL_REWARD"] = self._env
        os.environ.pop("PLAN_RM_FAIL_MARGIN", None)
        if self._margin_env is not None:
            os.environ["PLAN_RM_FAIL_MARGIN"] = self._margin_env
        os.environ.pop("PLAN_GATE", None)
        if self._gate_env is not None:
            os.environ["PLAN_GATE"] = self._gate_env

    def run_step(self, texts_by_case, rollout, group_size=2, overlap=False,
                 case_batch=1):
        cases = [{"carousel_id": cid} for cid in texts_by_case]
        self.policy = FakePolicy(texts_by_case)
        self.rollout = rollout
        self.trainer = StubTrainer(self.policy, rollout, self.out_dir)
        self.stats = scheduler.run_step(
            self.trainer, cases, 0, group_size, 2,
            overlap=overlap, case_batch=case_batch)
        with open(os.path.join(self.out_dir, "samples.jsonl"), encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        return self.stats

    def rewards(self):
        return [r["reward"] for r in self.rows]


class TestRunStepPlanRM(RunStepHarness):
    """plan_rm reward mode: invalid / unscorable plans must be punished."""

    def test_parse_fail_reward_is_fail_reward_not_zero(self):
        """3 of 4 completions are garbage; the only parseable plan goes to the
        RM and keeps its score (0.0 here).  Post-F2 the 3 failures floor at
        (that one legit shaped reward - PLAN_RM_FAIL_MARGIN) = 0.0 - 1.0 =
        -1.0, not the old fixed -10 constant."""
        rm = FakePlanRM([0.0])
        self.run_step({"c1": ["nope", valid_plan_text("图一"), "", '{"plan":""}']},
                      FakeRollout(plan_rm=rm), group_size=4)
        self.assertEqual(self.rewards(), [-1.0, 0.0, -1.0, -1.0])
        self.assertEqual(self.stats["rewards"], [-1.0, 0.0, -1.0, -1.0])
        self.assertEqual(self.stats["parse_fail_rate"], 0.75)
        # the scorer sees exactly the one parseable plan
        self.assertEqual(rm.calls, [("c1", ["图一"])])
        self.assertEqual([bool(r.get("parse_fail")) for r in self.rows],
                         [True, False, True, True])
        self.assertEqual(self.stats["mean_reward"], -0.75)
        self.assertEqual([r.get("floor_reward") for r in self.rows],
                         [-1.0, None, -1.0, -1.0])

    def test_parse_ok_but_rm_returns_none_is_also_fail_reward(self):
        """Valid JSON + empty RM score (plan_rm returns None) for every plan in
        the group -> no legit reward to float a margin off of, so the floor
        falls back to the PLAN_RM_FAIL_REWARD constant (-10 default)."""
        rm = FakePlanRM([None, None])
        self.run_step({"c1": [valid_plan_text("a"), valid_plan_text("b")]},
                      FakeRollout(plan_rm=rm), group_size=2)
        self.assertEqual(self.rewards(), [-10.0, -10.0])
        self.assertEqual(len(rm.calls), 1)
        for row in self.rows:
            self.assertTrue(row["plan_ok"])
            self.assertIsNone(row["score"])
            self.assertIn("plan_rm", "; ".join(row["errors"]))
            self.assertNotIn("parse_fail", row)

    def test_rm_scores_follow_plan_order(self):
        """Rewards must map to the right plan_idx (not shuffled by the dict).
        Post-F2 the unscored plan (idx0, RM returned None) floors at
        min(-1.5, 2.0) - margin(1.0) = -2.5, not the old fixed -10."""
        rm = FakePlanRM([None, -1.5, 2.0])
        self.run_step({"c1": [valid_plan_text("p0"), valid_plan_text("p1"),
                              valid_plan_text("p2")]},
                      FakeRollout(plan_rm=rm), group_size=3)
        self.assertEqual(self.rewards(), [-2.5, -1.5, 2.0])
        self.assertEqual([r["score"] for r in self.rows], [None, -1.5, 2.0])
        # run_step advertises advantages only via the internal stats dict; the
        # exact same list is produced at scheduler.py:386 by planner_policy_trainer.group_advantages
        advs = planner_policy_trainer.group_advantages(self.rewards())
        self.assertEqual(max(range(3), key=lambda i: advs[i]), 2)
        self.assertEqual(min(range(3), key=lambda i: advs[i]), 0)
        # the loss is fed the same reward vector, in plan order
        self.assertEqual(self.trainer.seen[0][0], [-2.5, -1.5, 2.0])
        self.assertEqual(self.trainer.seen[0][1], [True, True, True])

    def test_env_override_fail_reward(self):
        """PLAN_RM_FAIL_REWARD only backstops a group with ZERO legit plans
        (see test_parse_ok_but_rm_returns_none_is_also_fail_reward); exercise
        that path directly instead of a mixed group, where the legit-based
        margin floor now takes over regardless of this env var."""
        os.environ["PLAN_RM_FAIL_REWARD"] = "-5"
        self.addCleanup(os.environ.pop, "PLAN_RM_FAIL_REWARD", None)
        self.run_step({"c1": ["garbage", "also garbage"]},
                      FakeRollout(plan_rm=FakePlanRM([])), group_size=2)
        self.assertEqual(self.rewards(), [-5.0, -5.0])

    def test_plan_rm_mode_never_renders_flux(self):
        rollout = FakeRollout(plan_rm=FakePlanRM(lambda n: [0.0] * n))
        self.run_step({"c1": [valid_plan_text()]}, rollout, group_size=1)
        self.assertEqual(rollout.render_calls, [])
        self.assertEqual(rollout.finish_calls, [])

    def test_overlap_pipeline_gives_same_rewards(self):
        """Production runs overlap=True; the pipelined path must shape rewards
        identically to the serial one.  Post-F2: floor = 0.25 - margin(1.0)."""
        self.run_step({"c1": ["bad", valid_plan_text()]},
                      FakeRollout(plan_rm=FakePlanRM([0.25])),
                      group_size=2, overlap=True)
        self.assertEqual(self.rewards(), [-0.75, 0.25])

    def test_case_batch_two_keeps_scores_per_case(self):
        """Production runs case_batch=2: plan_scores must be reset per case, so
        case 2's scores cannot leak into case 1's rewards.  c1's failure
        floors at its own case's legit score (-1.0 - 1.0 = -2.0); c2 has no
        failures so its floor is never used."""
        class PerCaseRM(FakePlanRM):
            def score_case_plans(self, case, plans):
                cid = str(case.get("carousel_id"))
                self.calls.append((cid, [p.get("plan") for p in plans]))
                return [-1.0] * len(plans) if cid == "c1" else [-3.0] * len(plans)

        rm = PerCaseRM()
        self.run_step({"c1": [valid_plan_text("a"), "garbage"],
                       "c2": [valid_plan_text("b"), valid_plan_text("c")]},
                      FakeRollout(plan_rm=rm), group_size=2, case_batch=2)
        self.assertEqual(self.rewards(), [-1.0, -2.0, -3.0, -3.0])
        self.assertEqual([c[0] for c in rm.calls], ["c1", "c2"])
        self.assertEqual(self.stats["case_batch"], 2)

    def test_rm_short_return_is_discarded_for_the_whole_case(self):
        """scheduler.py:341-348: a score list whose length does not match the
        valid plans is thrown away entirely and every plan of that case falls
        back to fail_reward (no partial mapping)."""
        rm = FakePlanRM([1.0])          # 3 plans, 1 value
        self.run_step({"c1": [valid_plan_text("a"), valid_plan_text("b"),
                              valid_plan_text("c")]},
                      FakeRollout(plan_rm=rm), group_size=3)
        self.assertEqual(self.rewards(), [-10.0, -10.0, -10.0])

    def test_rm_score_below_fail_reward_is_not_clamped(self):
        """F2 fix (was a documented gap): the group floor tracks the legit
        score even when the RM goes very negative, so a parse failure is
        ALWAYS strictly below the worst real plan in its own group -- here
        -50 - margin(1.0) = -51, not a fixed -10 that an RM score of -50
        could sail past."""
        self.run_step({"c1": [valid_plan_text("a"), "garbage"]},
                      FakeRollout(plan_rm=FakePlanRM([-50.0])), group_size=2)
        self.assertEqual(self.rewards(), [-50.0, -51.0])

    def test_rm_exception_is_isolated_to_its_case(self):
        """scheduler.py:332-340: a scorer exception is caught, logged, and only
        that case's plans become unscored (-10); other cases in the same step
        keep their real scores (the step/run survives)."""
        class CaseAwareRM(FakePlanRM):
            def score_case_plans(self, case, plans):
                cid = str(case.get("carousel_id"))
                self.calls.append((cid, [p.get("plan") for p in plans]))
                if cid == "boom":
                    raise RuntimeError("CUDA out of memory")
                return [-2.0] * len(plans)

        rm = CaseAwareRM()
        self.run_step({"c1": [valid_plan_text("ok")],
                       "boom": [valid_plan_text("bad")]},
                      FakeRollout(plan_rm=rm), group_size=1, case_batch=1)
        self.assertEqual(self.rewards(), [-2.0, -10.0])
        self.assertEqual([c[0] for c in rm.calls], ["c1", "boom"])

    def test_rm_returning_none_instead_of_list_is_unscored(self):
        """scheduler.py:341-348: a non-list result is rejected (no TypeError)."""
        self.run_step({"c1": [valid_plan_text()]},
                      FakeRollout(plan_rm=FakePlanRM(None)), group_size=1)
        self.assertEqual(self.rewards(), [-10.0])
        self.assertIsNone(self.rows[0]["score"])
        self.assertTrue(self.rows[0]["plan_ok"])

    def test_invalid_env_value_kills_the_step(self):
        """GAP: float() on the raw env var; a typo ('-10.0x') aborts run_step
        before any work, instead of falling back to the default.  Post-F2
        this constant is only read when a group has zero legit plans (see
        test_env_override_fail_reward), so exercise that path."""
        os.environ["PLAN_RM_FAIL_REWARD"] = "-10.0x"
        self.addCleanup(os.environ.pop, "PLAN_RM_FAIL_REWARD", None)
        with self.assertRaises(ValueError):
            self.run_step({"c1": ["garbage"]},
                          FakeRollout(plan_rm=FakePlanRM([])), group_size=1)


class TestRunStepImageMode(RunStepHarness):
    """Image (CTR) mode: untouched by this task's T2/T3 plan_rm-only changes
    (both live strictly inside ``if plan_rm is not None:`` in run_step).

    These three fixtures predate that: image mode's own parse-fail floor is
    ``fail_reward_for()``'s ``IMG_FAIL_REWARD`` (default -20, scheduler.py's
    own docstring: "the old 0.0 ranked a failure mid-group and got
    reward-hacked").  That is pre-existing, shipped behavior this task did
    not change -- these assertions were stale against it before this task
    even started (confirmed on a clean checkout); update them to match the
    real floor instead of the old pre-IMG_FAIL_REWARD value."""

    def setUp(self):
        super().setUp()
        # B1 Fix #2/#3/#4: image mode now applies a group-dynamic floor plus a
        # pre-render gate and a relevance gate.  These fixtures document the
        # older *static* IMG_FAIL_REWARD floor with 2-word "prompt 1" plans
        # (which the gate would reject), so roll all three back here; the new
        # behaviour has its own tests in test_imgctr_p0.
        for k, v in (("IMG_DYN_FLOOR", "0"), ("IMG_GATE", "0"),
                     ("IMG_REL_GATE", "0")):
            old = os.environ.get(k)
            os.environ[k] = v
            self.addCleanup(
                lambda k=k, old=old: (os.environ.pop(k, None) if old is None
                                      else os.environ.__setitem__(k, old)))

    def test_parse_fail_reward_is_img_fail_reward_not_zero(self):
        rollout = FakeRollout(plan_rm=None, image_reward=1.25)
        self.run_step({"c1": ["garbage", valid_plan_text()]}, rollout, group_size=2)
        self.assertEqual(self.rewards(), [-20.0, 1.25])
        self.assertEqual(rollout.render_calls, [("c1", 1)])
        self.assertEqual(rollout.finish_calls, [1])

    def test_plan_rm_fail_reward_env_does_not_leak_into_image_mode(self):
        """PLAN_RM_FAIL_REWARD is the plan_rm-mode knob; image mode must keep
        using its own IMG_FAIL_REWARD default regardless."""
        os.environ["PLAN_RM_FAIL_REWARD"] = "-5"
        self.addCleanup(os.environ.pop, "PLAN_RM_FAIL_REWARD", None)
        rollout = FakeRollout(plan_rm=None, image_reward=0.5)
        self.run_step({"c1": ["garbage", valid_plan_text()]}, rollout, group_size=2)
        self.assertEqual(self.rewards(), [-20.0, 0.5])

    def test_img_fail_reward_env_override(self):
        """Image mode does have its own override knob -- exercise it."""
        os.environ["IMG_FAIL_REWARD"] = "-7"
        self.addCleanup(os.environ.pop, "IMG_FAIL_REWARD", None)
        rollout = FakeRollout(plan_rm=None, image_reward=0.5)
        self.run_step({"c1": ["garbage", valid_plan_text()]}, rollout, group_size=2)
        self.assertEqual(self.rewards(), [-7.0, 0.5])

    def test_symbolic_plan_rm_none_means_image_mode(self):
        """getattr(rollout, 'plan_rm', None) is the mode switch: a missing
        attribute behaves exactly like plan_rm=None."""
        class Bare(FakeRollout):
            def __init__(self):
                super().__init__(plan_rm=None, image_reward=2.0)
                del self.plan_rm
        self.run_step({"c1": ["garbage"]}, Bare(), group_size=1)
        self.assertEqual(self.rewards(), [-20.0])


# ===========================================================================
# 4. loss math (planner_policy_trainer.py:95 _plan_loss, planner_policy_trainer.py:116 _case_loss)
# ===========================================================================
class TestPlanLoss(unittest.TestCase):
    def setUp(self):
        if torch is None:  # pragma: no cover
            self.skipTest("torch not available")
        self.trainer = object.__new__(planner_policy_trainer.GRPOTrainer)
        self.trainer.eps = 0.2
        self.trainer.kl_coef = 0.0

    def test_ratio_is_one_on_first_step(self):
        new_lp = torch.zeros(4)
        old_lp = torch.zeros(4)
        loss, ratio = self.trainer._plan_loss(new_lp, old_lp, 2.0, 8, 0.5)
        # per-token objective = -adv; 4 tokens * (0.5/8) -> -0.5
        self.assertAlmostEqual(float(loss.detach()), -0.5, places=6)
        self.assertAlmostEqual(ratio, 1.0, places=6)

    def test_ratio_is_clipped_outside_eps(self):
        old_lp = torch.zeros(1)
        new_lp = torch.ones(1) * 1.0        # ratio = e = 2.718 > 1.2
        loss_pos, _ = self.trainer._plan_loss(new_lp, old_lp, 1.0, 1, 1.0)
        loss_neg, _ = self.trainer._plan_loss(new_lp, old_lp, -1.0, 1, 1.0)
        self.assertAlmostEqual(float(loss_pos.detach()), -1.2, places=5)
        self.assertAlmostEqual(float(loss_neg.detach()), math.e, places=5)

    def test_length_mismatch_truncates_to_min(self):
        loss, _ = self.trainer._plan_loss(torch.zeros(3), torch.zeros(5), 0.0, 3, 1.0)
        self.assertAlmostEqual(float(loss.detach()), 0.0, places=9)

    def test_empty_completion_returns_none(self):
        loss, ratio = self.trainer._plan_loss(torch.zeros(0), torch.zeros(0), 1.0, 1, 1.0)
        self.assertIsNone(loss)
        self.assertIsNone(ratio)


class _ParamPolicy:
    """Minimal autograd-capable policy: logprob = log(sigmoid(w)) per token."""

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


class TestCaseLoss(unittest.TestCase):
    def setUp(self):
        if torch is None:  # pragma: no cover
            self.skipTest("torch not available")
        self.trainer = object.__new__(planner_policy_trainer.GRPOTrainer)
        self.trainer.eps = 0.2
        self.trainer.kl_coef = 0.0
        self.trainer.policy = _ParamPolicy()
        self.old_lp = math.log(1.0 / (1.0 + math.exp(-0.5)))   # == new logprob

    def bundle(self, n_samples=2, empty_tokens=False, offsets=None):
        offsets = [0.0] * n_samples if offsets is None else list(offsets)
        samples = []
        for off in offsets:
            n = 0 if empty_tokens else 3
            samples.append({
                "token_ids": [] if empty_tokens else [1, 2, 3],
                "old_logprobs": [self.old_lp + off] * n,
            })
        return {"inputs": {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
                "samples": samples}

    def test_zero_advantage_group_has_zero_loss_and_no_grad(self):
        """All rewards equal -> advantages 0 -> exactly 0 loss, 0 gradient:
        a collapsed group cannot move the adapter (matches group_advantages)."""
        res = self.trainer._case_loss(self.bundle(), [1.0, 1.0], [True, True], 1.0)
        self.assertEqual(res["loss"], 0.0)
        self.assertEqual(res["advantages"], [0.0, 0.0])
        self.assertAlmostEqual(res["ratio_mean"], 1.0, places=6)
        grad = self.trainer.policy.w.grad
        self.assertTrue(grad is None or float(grad.abs()) == 0.0)

    def test_symmetric_advantages_at_exact_ratio_one_cancel_to_zero_grad(self):
        """Documented behavior: with old_logprobs == new logprobs (ratio exactly
        1 for every token) the PPO-clip objective is at the boundary of
        min(surr1, surr2), so torch splits the subgradient 50/50 between the two
        branches.  Since group_advantages() mean-centers (sum adv == 0), the two
        samples' gradients cancel exactly -> zero gradient even though the
        rewards differ.  Worth checking on the real run that a weight sync is
        never bit-identical (lora_norm_delta != 0)."""
        res = self.trainer._case_loss(self.bundle(), [0.0, 1.0], [True, True], 1.0)
        self.assertAlmostEqual(res["advantages"][0], -1.0, places=4)
        self.assertAlmostEqual(res["advantages"][1], 1.0, places=4)
        self.assertAlmostEqual(res["ratio_mean"], 1.0, places=6)
        self.assertEqual(res["loss"], 0.0)
        self.assertTrue(self.trainer.policy.w.grad is None
                        or float(self.trainer.policy.w.grad.abs()) == 0.0)

    def test_asymmetric_ratios_produce_gradient(self):
        res = self.trainer._case_loss(self.bundle(offsets=[0.01, -0.01]),
                                      [0.0, 1.0], [True, True], 1.0)
        self.assertAlmostEqual(res["ratio_mean"],
                               (math.exp(-0.01) + math.exp(0.01)) / 2, places=5)
        self.assertTrue(math.isfinite(res["loss"]))
        self.assertIsNotNone(self.trainer.policy.w.grad)
        self.assertGreater(float(self.trainer.policy.w.grad.abs()), 0.0)

    def test_empty_completions_are_skipped(self):
        res = self.trainer._case_loss(self.bundle(empty_tokens=True), [1.0, 1.0],
                                      [True, True], 1.0)
        self.assertEqual(res["skipped"], 2)
        self.assertEqual(res["ratio_mean"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)