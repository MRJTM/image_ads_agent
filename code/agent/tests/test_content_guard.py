#!/usr/bin/env python3
"""Unittest suite for the plan_rm content guard (CJK ratio + min length).

Motivation (see tmp/code_dev/20261204_历史brief与运行脚本归档/content_guard_README.md): plan-RM runs kept
parse_fail ~= 0 and no reward on the fail floor, yet the plan language slid from
Chinese to English around step 150 (cjk_med 0.89 -> 0.00).  The RM has a weak
"shorter / less Chinese" component; KL(0.02) penalizes the sampler, not monotone
content drift.  The guard adds an explicit, env-gated reward penalty:

    penalty = PLAN_CJK_PENALTY * max(0, PLAN_CJK_MIN - cjk_ratio) / PLAN_CJK_MIN
            + PLAN_LEN_PENALTY * max(0, PLAN_MIN_CHARS - n_chars) / PLAN_MIN_CHARS

Every assertion runs the REAL production code in code/agent/trainer/scheduler.py:
``plan_content_stats`` / ``ContentGuard`` / ``apply_content_guard`` and, for the
integration cases, the real ``scheduler.run_step`` with fake policy / rollout /
scorer (no vllm, no GPU model, no FLUX replica).

Run:
    .venv/bin/python -m unittest discover -s code/agent/tests -t . -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]        # .../code/agent
AGENT_DIR = RL_DIR.parent / "agent"                 # .../code/agent

from code.agent.trainer import planner_policy_trainer        # noqa: E402
from code.agent.trainer import scheduler   # noqa: E402

CANDIDATES = [
    {"id": "R0", "role": "hero", "caption": "product on white", "ocr_text": ""},
    {"id": "R1", "role": "scene", "caption": "product in use", "ocr_text": ""},
]

# 66 non-whitespace chars, 60 of them CJK -> ratio ~0.909, comfortably above
# CJK_MIN=0.5 and longer than MIN_CHARS=60: a "good" plan.
ZH_LONG = ("这是一段完整的中文计划，说明第一张图展示产品主图，第二张图展示使用场景，"
           "第三张图展示卖点细节，整体采用竖版构图，文案放在上方留白处。")

# 0 CJK, 102 non-whitespace chars: longer than MIN_CHARS, so only the CJK term
# can fire (exactly PLAN_CJK_PENALTY = 10.0 at the defaults).
EN_LONG = ("This plan describes a hero product shot, a lifestyle scene and a "
           "benefit close up in a vertical mobile first layout for ads.")


def valid_plan_text(plan: str, n_imgs: int = 1) -> str:
    """A plan JSON string that planner.validate_plan() accepts as-is."""
    imgs = {f"img{i + 1}": {"prompt": f"prompt {i + 1}", "ref": ["R0"]}
            for i in range(n_imgs)}
    return json.dumps({"plan": plan, "imgs": imgs}, ensure_ascii=False)


# ===========================================================================
# 1. plan_content_stats  (the measurement both penalty terms share)
# ===========================================================================
class TestPlanContentStats(unittest.TestCase):
    def test_empty_string_is_zero_chars_zero_ratio(self):
        st = scheduler.plan_content_stats("")
        self.assertEqual(st, {"chars": 0, "cjk": 0, "cjk_ratio": 0.0})

    def test_none_is_treated_as_empty(self):
        self.assertEqual(scheduler.plan_content_stats(None)["chars"], 0)

    def test_whitespace_only_is_zero_chars(self):
        st = scheduler.plan_content_stats("  \n\t\r\n   ")
        self.assertEqual(st["chars"], 0)
        self.assertEqual(st["cjk"], 0)
        self.assertEqual(st["cjk_ratio"], 0.0)

    def test_pure_english_ratio_is_zero(self):
        st = scheduler.plan_content_stats("three images, hero shot, layout")
        self.assertEqual(st["cjk"], 0)
        self.assertEqual(st["cjk_ratio"], 0.0)
        self.assertGreater(st["chars"], 0)

    def test_exactly_half_cjk(self):
        """"中文ab" -> 2 CJK / 4 non-whitespace -> exactly 0.5 (the boundary)."""
        st = scheduler.plan_content_stats("中文ab")
        self.assertEqual(st["chars"], 4)
        self.assertEqual(st["cjk"], 2)
        self.assertEqual(st["cjk_ratio"], 0.5)

    def test_spaces_are_not_counted_on_either_side(self):
        """Whitespace must not dilute the ratio: pretty-printed JSON is common."""
        compact = scheduler.plan_content_stats("中文ab")
        spaced = scheduler.plan_content_stats("中 文\t a\n b")
        self.assertEqual(spaced["chars"], compact["chars"])
        self.assertEqual(spaced["cjk_ratio"], compact["cjk_ratio"])

    def test_ascii_punctuation_counts_against_the_ratio(self):
        st = scheduler.plan_content_stats("中文,,ab")
        self.assertEqual(st["chars"], 6)
        self.assertEqual(st["cjk"], 2)
        self.assertAlmostEqual(st["cjk_ratio"], 2 / 6, places=12)


# ===========================================================================
# 2. ContentGuard.penalty  (formula, boundaries, direction)
# ===========================================================================
class TestContentGuardPenalty(unittest.TestCase):
    def guard(self, **kw):
        kw.setdefault("enabled", True)
        return scheduler.ContentGuard(**kw)

    def test_long_chinese_plan_has_zero_penalty(self):
        g = self.guard()
        self.assertEqual(g.penalty(ZH_LONG), 0.0)

    def test_long_english_plan_costs_the_full_cjk_penalty(self):
        """ratio 0, len >= MIN_CHARS -> exactly CJK_PENALTY and nothing else."""
        g = self.guard()
        self.assertGreaterEqual(scheduler.plan_content_stats(EN_LONG)["chars"], 60)
        self.assertEqual(g.penalty(EN_LONG), 10.0)
        self.assertGreaterEqual(g.penalty(EN_LONG), 10.0 - 1e-9)

    def test_short_chinese_plan_pays_only_the_length_term(self):
        """Chinese but 4 chars: cjk term is 0, length term is 3*(60-4)/60."""
        g = self.guard()
        pen = g.penalty("中文计划")
        self.assertAlmostEqual(pen, 3.0 * (60 - 4) / 60, places=12)
        self.assertAlmostEqual(pen, 2.8, places=12)

    def test_both_terms_stack(self):
        """Short English: 10.0 (no CJK) + 3.0*(60-11)/60 = 12.45."""
        g = self.guard()
        text = "hello world"                     # 10 chars after the space
        n = scheduler.plan_content_stats(text)["chars"]
        self.assertEqual(n, 10)
        self.assertAlmostEqual(g.penalty(text),
                               10.0 + 3.0 * (60 - n) / 60, places=12)

    def test_empty_text_pays_both_maxima(self):
        g = self.guard()
        self.assertAlmostEqual(g.penalty(""), 13.0, places=12)

    def test_ratio_at_the_cjk_min_is_free(self):
        """Exactly CJK_MIN -> max(0, 0) = 0 for the CJK term (>= is enough)."""
        g = self.guard()
        text = "中文abcd" * 10                   # 60 chars, exactly 1/3 CJK
        st = scheduler.plan_content_stats(text)
        self.assertGreaterEqual(st["chars"], 60)
        g2 = self.guard(cjk_min=st["cjk_ratio"])
        self.assertAlmostEqual(g2.penalty(text), 0.0, places=12)
        # and one notch stricter must start charging
        g3 = self.guard(cjk_min=st["cjk_ratio"] + 0.1)
        self.assertGreater(g3.penalty(text), 0.0)

    def test_penalty_is_monotone_in_cjk_ratio(self):
        """The gradient must point toward Chinese, not away from it."""
        g = self.guard(min_chars=0)              # isolate the CJK term
        ratios, pens = [], []
        for n_cjk in (0, 10, 20, 30, 40):
            text = "中" * n_cjk + "a" * (60 - n_cjk)
            ratios.append(scheduler.plan_content_stats(text)["cjk_ratio"])
            pens.append(g.penalty(text))
        self.assertEqual(ratios, sorted(ratios))
        self.assertEqual(pens, sorted(pens, reverse=True))
        self.assertAlmostEqual(pens[0], 10.0, places=12)   # ratio 0
        self.assertEqual(pens[-1], 0.0)                    # ratio >= 0.5

    def test_disabled_guard_never_charges(self):
        g = scheduler.ContentGuard()             # enabled=False
        for text in (ZH_LONG, EN_LONG, "", "中文计划", None):
            self.assertEqual(g.penalty(text), 0.0)
        # even with aggressive coefficients, off stays off
        g2 = scheduler.ContentGuard(enabled=False, cjk_min=1.0,
                                    cjk_penalty=99.0, min_chars=10_000,
                                    len_penalty=99.0)
        self.assertEqual(g2.penalty(""), 0.0)


# ===========================================================================
# 3. env plumbing  (defaults must reproduce today's behavior)
# ===========================================================================
class TestContentGuardEnv(unittest.TestCase):
    def test_defaults_on_a_clean_env(self):
        g = scheduler.ContentGuard.from_env({})
        self.assertFalse(g.enabled)
        self.assertEqual((g.cjk_min, g.cjk_penalty, g.min_chars, g.len_penalty),
                         (0.5, 10.0, 60, 3.0))

    def test_guard_flag_values(self):
        self.assertFalse(scheduler.ContentGuard.from_env(
            {"PLAN_CONTENT_GUARD": "0"}).enabled)
        for v in ("1", "true", "TRUE", "yes", "on", " 1 "):
            self.assertTrue(scheduler.ContentGuard.from_env(
                {"PLAN_CONTENT_GUARD": v}).enabled, v)

    def test_overrides(self):
        g = scheduler.ContentGuard.from_env({
            "PLAN_CONTENT_GUARD": "1", "PLAN_CJK_MIN": "0.7",
            "PLAN_CJK_PENALTY": "4.5", "PLAN_MIN_CHARS": "120",
            "PLAN_LEN_PENALTY": "1.5"})
        self.assertTrue(g.enabled)
        self.assertEqual((g.cjk_min, g.cjk_penalty, g.min_chars, g.len_penalty),
                         (0.7, 4.5, 120, 1.5))

    def test_bad_value_falls_back_instead_of_crashing(self):
        """A typo in an env var must not abort a 200-step run mid-flight."""
        g = scheduler.ContentGuard.from_env({
            "PLAN_CONTENT_GUARD": "1", "PLAN_CJK_PENALTY": "10.0x"})
        self.assertTrue(g.enabled)
        self.assertEqual(g.cjk_penalty, 10.0)

    def test_apply_content_guard_is_bit_identical_when_off(self):
        for reward in (0.0, -1.5, 2.0, -10.0, -0.0, 1e-17):
            out, pen = scheduler.apply_content_guard(reward, EN_LONG,
                                                     scheduler.ContentGuard())
            self.assertEqual(pen, 0.0)
            self.assertEqual(repr(out), repr(float(reward)))


# ===========================================================================
# 4. scheduler.run_step integration (real reward branch, fake collaborators)
# ===========================================================================
def _make_bundle(texts):
    return {
        "candidates": CANDIDATES,
        "samples": [
            {"text": t, "token_ids": [11, 12, 13],
             "old_logprobs": [-0.1, -0.1, -0.1], "gen_seconds": 0.001}
            for t in texts
        ],
    }


class FakePolicy:
    def __init__(self, texts_by_case):
        self.texts_by_case = texts_by_case

    def sample(self, case, group_size, temperature, top_p, seed,
               batch_size=None):
        texts = self.texts_by_case[str(case.get("carousel_id"))]
        assert len(texts) == group_size, (len(texts), group_size)
        return _make_bundle(texts)


class FakePlanRM:
    def __init__(self, values):
        self.values = values

    def score_case_plans(self, case, plans):
        return list(self.values)[:len(plans)]


class FakeRollout:
    """plan_rm mode only: render_plan/finish_plan must never be called."""

    n_replicas = 1

    def __init__(self, plan_rm):
        self.plan_rm = plan_rm
        self.render_calls = []

    def render_plan(self, *a, **kw):
        self.render_calls.append((a, kw))
        raise AssertionError("plan_rm mode must not render")

    def finish_plan(self, case, rec):
        raise AssertionError("plan_rm mode must not finish_plan")


class StubTrainer:
    max_grad_norm = 1.0
    params = []              # falsy -> run_step skips optimizer step

    def __init__(self, policy, rollout, out_dir):
        self.policy = policy
        self.rollout = rollout
        self.out_dir = out_dir
        self.seen = []

    def _case_loss(self, bundle, rewards, parse_ok, loss_scale):
        self.seen.append((list(rewards), list(parse_ok)))
        return {"loss": 0.0, "advantages": planner_policy_trainer.group_advantages(rewards),
                "ratio_mean": 1.0, "tokens": 3, "skipped": 0,
                "logprob_seconds": 0.0}


class RunStepHarness(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out_dir = self._tmp.name
        self._saved = {k: os.environ.pop(k, None)
                       for k in scheduler.ContentGuard.ENV_KEYS}
        # This suite is about the soft ContentGuard penalty, not the T3 hard
        # gate (code/agent/trainer/scheduler.py:PlanGate); the fixture plans here are
        # short (well under PLAN_GATE_MIN_CHARS/MIN_TOKENS) on purpose, so
        # they would be floored by the gate before the guard ever got a say.
        # Keep the gate off here; it has its own tests in test_guards.py.
        self._saved["PLAN_GATE"] = os.environ.get("PLAN_GATE")
        os.environ["PLAN_GATE"] = "0"
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        for k, v in self._saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

    def run_step(self, texts_by_case, rm_values, group_size=2):
        cases = [{"carousel_id": cid} for cid in texts_by_case]
        rollout = FakeRollout(plan_rm=FakePlanRM(rm_values))
        trainer = StubTrainer(FakePolicy(texts_by_case), rollout, self.out_dir)
        self.stats = scheduler.run_step(
            trainer, cases, 0, group_size, 2, overlap=False, case_batch=1)
        with open(os.path.join(self.out_dir, "samples.jsonl"),
                  encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        self.trainer = trainer
        return self.stats

    def rewards(self):
        return [r["reward"] for r in self.rows]


class TestRunStepGuardOff(RunStepHarness):
    def test_guard_off_rewards_are_bit_identical_to_old_behavior(self):
        """Post-F2: the failure no longer takes the fixed -10 constant -- it
        floors at (worst legit shaped reward - PLAN_RM_FAIL_MARGIN), i.e.
        min(-1.5, 2.0, -0.25) - 1.0 = -2.5.  Parseable plans still get
        exactly their RM score (guard off -> no shaping)."""
        rm_values = [-1.5, 2.0, -0.25]
        self.run_step({"c1": [valid_plan_text("图一"), valid_plan_text(EN_LONG),
                              "garbage", valid_plan_text("图三")]},
                      rm_values, group_size=4)
        self.assertEqual([repr(r) for r in self.rewards()],
                         [repr(float(v)) for v in (-1.5, 2.0, -2.5, -0.25)])
        self.assertEqual(self.trainer.seen[0][0], [-1.5, 2.0, -2.5, -0.25])

    def test_guard_off_writes_no_content_fields(self):
        self.run_step({"c1": [valid_plan_text(ZH_LONG), valid_plan_text(EN_LONG)]},
                      [-1.0, -1.0])
        for row in self.rows:
            self.assertNotIn("content_penalty", row)
        self.assertNotIn("content_penalty_mean", self.stats)
        self.assertNotIn("cjk_ratio_mean", self.stats)

    def test_explicit_zero_coefficients_also_leave_rewards_alone(self):
        """Guard armed but every coefficient 0 -> penalty 0 -> old rewards."""
        os.environ.update({"PLAN_CONTENT_GUARD": "1", "PLAN_CJK_PENALTY": "0",
                           "PLAN_LEN_PENALTY": "0"})
        self.run_step({"c1": [valid_plan_text(EN_LONG), valid_plan_text(ZH_LONG)]},
                      [-1.0, -1.0])
        self.assertEqual(self.rewards(), [-1.0, -1.0])
        self.assertEqual([r["content_penalty"] for r in self.rows], [0.0, 0.0])


class TestRunStepGuardOn(RunStepHarness):
    def setUp(self):
        super().setUp()
        os.environ["PLAN_CONTENT_GUARD"] = "1"

    def test_english_plan_loses_to_an_equal_scoring_chinese_plan(self):
        """Same RM score for both: only the guard breaks the tie, and it must
        put the English plan strictly below the Chinese one."""
        self.run_step({"c1": [valid_plan_text(ZH_LONG),
                              valid_plan_text(EN_LONG)]}, [-1.0, -1.0])
        zh, en = self.rewards()
        self.assertEqual(zh, -1.0)                 # good plan untouched
        self.assertAlmostEqual(en, -1.0 - 10.0, places=9)
        self.assertLess(en, zh)
        advs = planner_policy_trainer.group_advantages(self.rewards())
        self.assertEqual(max(range(2), key=lambda i: advs[i]), 0)

    def test_english_reward_is_strictly_below_any_qualified_chinese_plan(self):
        """Worst qualified Chinese plan vs best possible English plan: the RM
        spread seen in the run (~[-2.0, 0.0]) must not flip the order."""
        self.run_step({"c1": [valid_plan_text(ZH_LONG), valid_plan_text(EN_LONG)]},
                      [-2.0, 0.0])
        zh, en = self.rewards()
        self.assertEqual(zh, -2.0)
        self.assertLessEqual(en, 0.0 - 10.0)
        self.assertLess(en, zh)

    def test_parse_fail_still_takes_fail_reward(self):
        """Post-F2: the group floor is (legit shaped reward - margin) =
        -1.0 - 1.0 = -2.0, strictly below the one legit plan in this group,
        not the old fixed -10 constant."""
        self.run_step({"c1": ["garbage", valid_plan_text(ZH_LONG)]},
                      [-1.0])
        self.assertEqual(self.rewards(), [-2.0, -1.0])
        self.assertTrue(self.rows[0]["parse_fail"])
        self.assertEqual(self.rows[0]["content_penalty"], 0.0)
        self.assertEqual(self.rows[0]["floor_reward"], -2.0)

    def test_rows_and_step_metrics_carry_the_new_fields(self):
        self.run_step({"c1": [valid_plan_text(ZH_LONG), valid_plan_text(EN_LONG)]},
                      [-1.0, -1.0])
        pens = [r["content_penalty"] for r in self.rows]
        self.assertEqual(pens, [0.0, 10.0])
        self.assertAlmostEqual(self.stats["content_penalty_mean"], 5.0, places=9)
        self.assertAlmostEqual(self.stats["cjk_ratio_mean"],
                               (scheduler.plan_content_stats(ZH_LONG)["cjk_ratio"]
                                + 0.0) / 2, delta=1e-4)

    def test_short_chinese_plan_is_pushed_below_a_long_one(self):
        self.run_step({"c1": [valid_plan_text(ZH_LONG), valid_plan_text("中文计划")]},
                      [-1.0, -1.0])
        good, short = self.rewards()
        self.assertEqual(good, -1.0)
        self.assertAlmostEqual(short, -1.0 - 3.0 * (60 - 4) / 60, places=9)
        self.assertLess(short, good)

    def test_guard_can_turn_a_length_preference_around(self):
        """Reproduces the drift's driver: the RM mildly prefers the (shorter)
        English plan, the guard must reverse that ordering."""
        self.run_step({"c1": [valid_plan_text(ZH_LONG), valid_plan_text(EN_LONG)]},
                      [-1.50, -1.40])           # RM prefers English by 0.10
        zh, en = self.rewards()
        self.assertLess(en, zh)
        self.assertAlmostEqual(en - zh, (-1.40 - 10.0) - (-1.50), places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)