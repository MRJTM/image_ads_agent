#!/usr/bin/env python3
"""20261201 修复img-ctr_RL_P0: review 20261201_042947 P0-1 / P0-2 / P0-3.

CPU only, small fakes; no model is loaded.

  P0-1  failed samples get <= -1σ advantage, all-failed groups still get a
        negative signal; std-aware floor; plan-field CJK gate; validate_plan
        message no longer promises a Chinese check.
  P0-2  LR warmup/decay, adaptive KL, behaviour-policy PPO clip (real trust
        region with TIS on; image path only by default), train-state
        save/load round trip.
  P0-3  PolicyGuard (window / KL / plan CJK / val regress / val CJK), image
        defaults only; stop kinds; checkpoint marker at stop; adapter_best;
        RESUME falls back to best or refuses; plan-RM unchanged; replay of
        the 11-30 run stops at <= step 620.

Run:
    .venv/bin/python -m unittest code.agent.tests.test_imgctr_p0_round3 -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
RL_DIR = os.path.join(REPO, "code", "agent")

import torch  # noqa: E402

from code.agent.trainer import planner_policy_trainer  # noqa: E402
from code.agent.inference import planner  # noqa: E402
from code.agent.inference import rollout as rollout_mod  # noqa: E402
from code.agent.train import train_planner_policy_step  # noqa: E402
from code.agent.trainer import scheduler  # noqa: E402
from code.agent.tests import test_imgctr_reward_parity as par  # noqa: E402

REPLAY_METRICS = os.path.join(
    REPO, "tmp/output", "rl", "imgctr_8gpu_v2_20261130", "overlap1_steps3000",
    "step_metrics.jsonl")


def _env(**kw):
    return mock.patch.dict(os.environ, {k: str(v) for k, v in kw.items()},
                           clear=False)


# ---------------------------------------------------------------------------
# P0-1
# ---------------------------------------------------------------------------
class P01AdvantageTest(unittest.TestCase):
    """Four group shapes; failure = any non-ok image-path sample."""

    def _advs(self, rewards, failed):
        pen = [1.0 if f else 0.0 for f in failed]
        return planner_policy_trainer.penalized_advantages(rewards, pen)

    def test_all_legit_unchanged(self):
        r = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(self._advs(r, [False] * 4), planner_policy_trainer.group_advantages(r))

    def test_one_legit_fifteen_failed(self):
        legit = 5.0
        with _env(IMG_DYN_FLOOR=1, IMG_FLOOR_MARGIN=2.0, IMG_FLOOR_STD_K=1.0):
            floor = scheduler.img_floor_for([legit], -20.0)
        r = [legit] + [floor] * 15
        a = self._advs(r, [False] + [True] * 15)
        # without the penalty a failure is only ~ -0.26σ
        self.assertGreater(planner_policy_trainer.group_advantages(r)[1], -0.3)
        self.assertTrue(all(x <= -1.0 for x in a[1:]), a)
        self.assertGreater(a[0], 0)

    def test_all_failed_group_has_signal(self):
        r = [-25.0] * 16
        self.assertTrue(all(abs(x) < 1e-6 for x in planner_policy_trainer.group_advantages(r)))
        a = self._advs(r, [True] * 16)
        self.assertTrue(all(abs(x + 1.0) < 1e-6 for x in a))

    def test_half_failed(self):
        r = [6.0, 4.0, 5.0, 3.0] + [0.0] * 4
        a = self._advs(r, [False] * 4 + [True] * 4)
        self.assertTrue(all(x <= -1.0 for x in a[4:]), a)

    def test_run_step_passes_penalty_to_loss(self):
        seen = {}

        class _T(par._FakeTrainer):
            def _case_loss(self, bundle, rewards, plan_oks, scale):
                seen["pen"] = list(bundle.get("_adv_penalty") or [])
                seen["mask"] = bundle.get("_adv_mask")
                return super()._case_loss(bundle, rewards, plan_oks, scale)

        with tempfile.TemporaryDirectory() as td:
            engine = par._engine(td)
            with mock.patch.dict(os.environ, par.BASE_ENV, clear=False), \
                    mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                      par._fake_ctr), \
                    mock.patch.object(scheduler, "_relevance_fn",
                                      return_value=par._fake_rel), \
                    mock.patch.object(scheduler, "_sample_group",
                                      return_value=([par._bundle()], 0.0)):
                st = scheduler.run_step(_T(engine, td), [par.CASE], step=0,
                                        group_size=par.G, imgs_per_plan=2,
                                        overlap=False, case_batch=1)
        # round4 (round3_verify P2): plans 2/3 failed on the fake worker's
        # "safety filter" error -> a POLICY failure again (round3 masked it
        # as infra): penalised, not masked, not counted as infra.
        self.assertEqual(seen["pen"], [0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertIsNone(seen["mask"])
        self.assertEqual(st["img_infra_fail_n"], 0)
        self.assertEqual(st["img_infra_fail_rate"], 0.0)
        self.assertGreater(st["img_fail_rate_policy"], 0.0)
        advs = planner_policy_trainer.penalized_advantages(st["rewards"], seen["pen"],
                                         seen["mask"])
        # gate/parse/safety failures: <= -1σ.  The 低相关 plan (index 1) sits
        # at floor+IMG_REL_FAIL_BONUS by design: negative, below every legit
        # plan, above the broken ones.
        self.assertTrue(all(a <= -1.0 for a in advs[2:]), advs)
        self.assertLess(advs[1], -0.5)
        self.assertGreater(advs[1], max(advs[2:]))
        self.assertIn("plan_cjk_p50", st)
        self.assertGreater(st["plan_cjk_p50"], 0.5)

    def test_penalty_off_is_plain_grpo(self):
        with _env(IMG_FAIL_ADV_PENALTY=0):
            self.assertEqual(scheduler.img_fail_adv_penalty(), 0.0)


class P01FloorAndGateTest(unittest.TestCase):
    def test_std_aware_floor(self):
        with _env(IMG_DYN_FLOOR=1, IMG_FLOOR_MARGIN=2.0, IMG_FLOOR_STD_K=1.0):
            self.assertEqual(scheduler.img_floor_for([0.0, 10.0], -20), -5.0)
            self.assertEqual(scheduler.img_floor_for([4.0, 5.0], -20), 2.0)
        with _env(IMG_FLOOR_STD_K=0):
            self.assertEqual(scheduler.img_floor_for([0.0, 10.0], -20), -2.0)

    def _plan(self, text):
        return {"plan": text,
                "imgs": {"img1": {"prompt": par._prompt("NORMAL"),
                                  "ref": []}}}

    def test_plan_field_must_be_chinese(self):
        with _env(IMG_GATE_PLAN_CJK_MIN=0.5):
            why = scheduler.img_gate_reason(
                self._plan("Use the reference image as the hero shot."), {})
            self.assertIn("plan field not Chinese", why)
            self.assertIsNone(scheduler.img_gate_reason(
                self._plan("中文计划：用参考图做主图，突出产品细节。"), {}))
        with _env(IMG_GATE_PLAN_CJK_MIN=0):
            self.assertIsNone(scheduler.img_gate_reason(
                self._plan("Use the reference image as the hero shot."), {}))

    def test_validate_plan_message_is_honest(self):
        _plan, errs = planner.validate_plan(
            {"plan": "", "imgs": {"img1": {"prompt": "x", "ref": []}}}, [])
        self.assertIn("plan must be a non-empty string (write it in Chinese)",
                      errs)
        # The parser deliberately does NOT check the language (plan-ctr
        # shares it); an English plan still parses.
        plan, errs = planner.validate_plan(
            {"plan": "english plan", "imgs": {"img1": {"prompt": "x",
                                                         "ref": []}}}, [])
        self.assertIsNotNone(plan, errs)


# ---------------------------------------------------------------------------
# P0-2
# ---------------------------------------------------------------------------
class P02LrKlTest(unittest.TestCase):
    def test_lr_default_constant(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in ("RL_LR_WARMUP_STEPS", "RL_LR_DECAY"):
                os.environ.pop(k, None)
            self.assertEqual({planner_policy_trainer.lr_at(s, 3e-5, 100) for s in range(100)},
                             {3e-5})

    def test_warmup_then_cosine(self):
        with _env(RL_LR_WARMUP_STEPS=10, RL_LR_DECAY="cosine",
                  RL_LR_MIN_RATIO=0.1, RL_LR_DECAY_STEPS=0):
            self.assertAlmostEqual(planner_policy_trainer.lr_at(0, 1e-5, 110), 1e-6)
            self.assertAlmostEqual(planner_policy_trainer.lr_at(9, 1e-5, 110), 1e-5)
            self.assertAlmostEqual(planner_policy_trainer.lr_at(10, 1e-5, 110), 1e-5)
            self.assertAlmostEqual(planner_policy_trainer.lr_at(110, 1e-5, 110), 1e-6)
            mid = planner_policy_trainer.lr_at(60, 1e-5, 110)
            self.assertAlmostEqual(mid, 1e-6 + 0.5 * 9e-6)

    def test_linear(self):
        # round4: an explicit horizon is honoured only when forced (or when
        # total_steps is unknown); otherwise the horizon is total_steps.
        with _env(RL_LR_WARMUP_STEPS=0, RL_LR_DECAY="linear",
                  RL_LR_MIN_RATIO=0.0, RL_LR_DECAY_STEPS=100,
                  RL_LR_DECAY_STEPS_FORCE=1):
            self.assertAlmostEqual(planner_policy_trainer.lr_at(50, 2e-5, 999), 1e-5)
        with _env(RL_LR_WARMUP_STEPS=0, RL_LR_DECAY="linear",
                  RL_LR_MIN_RATIO=0.0, RL_LR_DECAY_STEPS=100,
                  RL_LR_DECAY_STEPS_FORCE=0):
            self.assertAlmostEqual(planner_policy_trainer.lr_at(50, 2e-5, 100), 1e-5)
            self.assertAlmostEqual(planner_policy_trainer.lr_at(50, 2e-5, 0), 1e-5)

    def test_adaptive_kl(self):
        with _env(RL_KL_TARGET=0):
            self.assertEqual(planner_policy_trainer.adapt_kl_coef(0.04, 9.0), 0.04)
        with _env(RL_KL_TARGET=0.05, RL_KL_COEF_MIN=0.01, RL_KL_COEF_MAX=1.0):
            self.assertEqual(planner_policy_trainer.adapt_kl_coef(0.04, 0.2), 0.08)
            self.assertEqual(planner_policy_trainer.adapt_kl_coef(0.04, 0.01), 0.02)
            self.assertEqual(planner_policy_trainer.adapt_kl_coef(0.04, 0.05), 0.04)
            self.assertEqual(planner_policy_trainer.adapt_kl_coef(0.8, 0.2), 1.0)
            self.assertEqual(planner_policy_trainer.adapt_kl_coef(0.0, 0.2), 0.02)
            self.assertEqual(planner_policy_trainer.adapt_kl_coef(0.04, None), 0.04)


class _TinyPolicy:
    """Policy stand-in with one scalar LoRA-like parameter ``p``.

    completion logprob of every token = base + p (grad flows to p).
    """

    torch = torch
    device = "cpu"

    def __init__(self, base=-1.0):
        self.p = torch.nn.Parameter(torch.zeros(()))
        self.base = base
        self.training = True

    def trainable_parameters(self):
        return [self.p]

    def eval(self):
        self.training = False

    def train(self, mode=True):
        self.training = bool(mode)

    def completion_logprobs(self, inputs, ids):
        return torch.full((len(ids),), self.base) + self.p


def _trainer(plan_rm=None, **env):
    ro = SimpleNamespace(plan_rm=plan_rm)
    with _env(**env), tempfile.TemporaryDirectory() as td:
        t = planner_policy_trainer.GRPOTrainer(_TinyPolicy(), ro, td, lr=1e-3, eps=0.2,
                             kl_coef=0.0)
    return t


class P02BehaviourClipTest(unittest.TestCase):
    def test_auto_on_for_image_off_for_plan_rm(self):
        self.assertTrue(_trainer(RL_BEHAVIOR_CLIP="auto").behavior_clip)
        self.assertFalse(_trainer(plan_rm=object(),
                                  RL_BEHAVIOR_CLIP="auto").behavior_clip)
        self.assertFalse(_trainer(RL_BEHAVIOR_CLIP="0").behavior_clip)

    def _bundle(self, vllm_lp, n=4):
        return {"inputs": {"input_ids": torch.zeros((1, 3), dtype=torch.long)},
                "samples": [{"token_ids": [1] * n,
                             "old_logprobs": [vllm_lp] * n},
                            {"token_ids": [1] * n,
                             "old_logprobs": [vllm_lp] * n}]}

    def _run(self, behaviour: bool, vllm_lp: float):
        t = _trainer(RL_BEHAVIOR_CLIP="1" if behaviour else "0",
                     RL_RECOMPUTE_OLD_LP="1", RL_TIS="1")
        t.policy.p.grad = None
        res = t._case_loss(self._bundle(vllm_lp), [1.0, 0.0], [True, True],
                           1.0)
        g = t.policy.p.grad
        return res, (0.0 if g is None else float(g))

    def test_ratio_is_one_without_behaviour_clip(self):
        # HF and vLLM disagree by 0.5 nat: with the recompute the PPO ratio
        # is exactly 1 and nothing is clipped -- the trust region is gone.
        res, _g = self._run(False, -1.5)
        self.assertEqual(res["clipped_tokens"], 0)
        self.assertAlmostEqual(res["ratio_mean"], 1.0, places=6)

    def test_behaviour_clip_binds_on_stale_tokens(self):
        # pi_theta / pi_vLLM = e^0.5 = 1.65 > 1.2: the positive-advantage
        # sample is clipped (no further push), the negative one is not.
        res, g = self._run(True, -1.5)
        self.assertEqual(res["behavior_clip"], 1)
        self.assertEqual(res["clipped_tokens"], 4)
        self.assertEqual(res["clip_tokens"], 8)
        # Only the negative-advantage sample contributes: it pushes p down,
        # i.e. a positive gradient on the minimised loss.
        self.assertGreater(g, 0.0)

    def test_in_range_matches_plain_pg(self):
        res, g = self._run(True, -1.0)          # vLLM == HF: R == 1
        self.assertEqual(res["clipped_tokens"], 0)
        res0, g0 = self._run(False, -1.0)
        self.assertAlmostEqual(g, g0, places=6)


class P02TrainStateTest(unittest.TestCase):
    def test_round_trip(self):
        t = _trainer(RL_BEHAVIOR_CLIP="0")
        t.policy.p.grad = torch.ones(())
        t.optimizer.step()
        t.kl_coef = 0.123
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as td:
            path = t.save_train_state(td, step=42)
            want = torch.rand(3)
            t2 = _trainer(RL_BEHAVIOR_CLIP="0")
            st = t2.load_train_state(path)
            got = torch.rand(3)
        self.assertEqual(st["step"], 42)
        self.assertAlmostEqual(t2.kl_coef, 0.123)
        s1 = t.optimizer.state_dict()["state"][0]
        s2 = t2.optimizer.state_dict()["state"][0]
        self.assertTrue(torch.equal(s1["exp_avg"], s2["exp_avg"]))
        self.assertTrue(torch.equal(want, got))


# ---------------------------------------------------------------------------
# P0-3
# ---------------------------------------------------------------------------
def _img_row(step, **kw):
    r = {"step": step, "img_fail_rate": 0.0, "parse_fail_rate": 0.0,
         "gate_fail_rate": 0.0, "img_partial_n": 0, "kl": 0.05}
    r.update(kw)
    return r


class P03PolicyGuardTest(unittest.TestCase):
    def _g(self, **env):
        return train_planner_policy_step.PolicyGuard(env={k: str(v) for k, v in env.items()})

    def test_window_is_not_reset_by_noise(self):
        g = self._g()
        # round4: default RL_DEGEN_BAD_RATE is 0.3, so "bad" steps use 0.4
        seq = [0.4, 0.0, 0.4, 0.0, 0.4, 0.0, 0.4, 0.0, 0.4]
        out = [g.update(_img_row(i, parse_fail_rate=v))
               for i, v in enumerate(seq)]
        self.assertTrue(all(o is None for o in out[:-1]))
        self.assertTrue(out[-1].startswith("degen_window 5/"))

    def test_kl_and_plan_cjk(self):
        g = self._g()
        out = [g.update(_img_row(i, kl=0.5)) for i in range(5)]
        self.assertTrue(out[-1].startswith("kl_high x5"))
        g = self._g()
        out = [g.update(_img_row(i, plan_cjk_p50=0.3)) for i in range(5)]
        self.assertTrue(out[-1].startswith("plan_cjk x5"))

    def test_val_regress_uses_abs_and_best(self):
        g = self._g()
        self.assertIsNone(g.update(_img_row(0, val_reward_abs=2.0,
                                            val_reward=9.0)))
        self.assertIsNone(g.update(_img_row(1, val_reward_abs=0.5,
                                            val_reward=9.5)))
        r = g.update(_img_row(2, val_reward_abs=0.6, val_reward=9.9))
        self.assertTrue(r.startswith("val_regress x2"), r)

    def test_val_cjk(self):
        g = self._g()
        g.update(_img_row(0, val_cjk=0.4))
        self.assertTrue(g.update(_img_row(1, val_cjk=0.5)).startswith("val_cjk"))

    def test_plan_rows_untouched_by_default(self):
        g = self._g()
        for i in range(12):
            self.assertIsNone(g.update({"step": i, "parse_fail_rate": 0.5,
                                        "kl": 0.9, "val_cjk": 0.1,
                                        "unscored_rate": 0.5}))
        g = self._g(RL_STOP_KL_MAX=0.3)        # explicit -> applies
        out = [g.update({"step": i, "kl": 0.9}) for i in range(5)]
        self.assertTrue(out[-1].startswith("kl_high"))

    def test_stop_kind(self):
        self.assertEqual(train_planner_policy_step.stop_kind("kl_high x5"), "policy")
        self.assertEqual(train_planner_policy_step.stop_kind("reward degenerate x5"), "policy")
        self.assertEqual(train_planner_policy_step.stop_kind("low_sm x5"), "infra")
        self.assertEqual(train_planner_policy_step.stop_kind(None), "infra")

    @unittest.skipUnless(os.path.isfile(REPLAY_METRICS),
                         "11-30 run metrics not on this disk")
    def test_replay_1130_run_stops_by_620(self):
        from code.agent.script import replay_guards
        rows = replay_guards.load_rows(REPLAY_METRICS)
        old = replay_guards.replay(rows, use_policy=False)
        new = replay_guards.replay(rows, use_policy=True)
        self.assertEqual((old["step"], old["reason"]), (650, "low_sm x5"))
        self.assertLessEqual(new["step"], 620)
        self.assertEqual(new["kind"], "policy")


class _DirPol:
    """Fake policy whose save_adapter writes a real (tiny) adapter dir."""

    def __init__(self):
        self.saved = []
        self._n = 1.0

    def lora_norm(self):
        self._n += 0.01
        return self._n

    def save_adapter(self, path):
        os.makedirs(path, exist_ok=True)
        Path(path, "adapter_config.json").write_text("{}")
        Path(path, "adapter_model.safetensors").write_bytes(b"w")
        self.saved.append(os.path.basename(path))


class _FakeTrainerState:
    def __init__(self, *a, **kw):
        self.kl_coef = 0.04
        self.states = []

    def save_train_state(self, d, step):
        Path(d, "train_state.pt").write_text(str(step))
        self.states.append(step)

    @staticmethod
    def format_metrics(m):
        return "metrics"


class P03LoopCheckpointTest(unittest.TestCase):
    ENV_KEYS = ("RL_VAL_CASES_FILE", "RL_VAL_EVERY", "RL_UTIL_WARMUP",
                "RL_SAVE_TRAIN_STATE", "RL_SAVE_BEST", "RL_KEEP_LAST")

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = self._tmp.name
        saved = {k: os.environ.get(k) for k in self.ENV_KEYS}

        def _restore():
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.addCleanup(_restore)
        for k in self.ENV_KEYS:
            os.environ.pop(k, None)

    def _loop(self, step_fn, val_fn=None, max_steps=20, plan_rm=None):
        vf = os.path.join(self.tmp, "val.json")
        Path(vf).write_text(json.dumps([{"carousel_id": "v0"}]))
        os.environ["RL_VAL_CASES_FILE"] = vf
        os.environ["RL_VAL_EVERY"] = "2"
        args = SimpleNamespace(
            node_rank=0, num_nodes=1, cases_per_step=1, max_steps=max_steps,
            sync_every=0, lr=1e-5, eps=0.2, kl_coef=0.04, group_size=2,
            imgs_per_plan=1, temperature=1.0, top_p=0.95, seed=None,
            overlap=False, case_batch=1, policy_batch=None, save_every=2,
            cases="<test>", rollout_root=os.path.join(self.tmp, "ro"))
        pol = _DirPol()
        ro = SimpleNamespace(plan_rm=plan_rm)
        cases = [{"carousel_id": f"c{i}"} for i in range(40)]
        with mock.patch.object(train_planner_policy_step.grpo_mod, "GRPOTrainer",
                               _FakeTrainerState), \
                mock.patch.object(train_planner_policy_step.sched_mod, "run_step",
                                  side_effect=step_fn), \
                mock.patch("code.agent.eval.val_eval.eval_val_shard",
                           side_effect=val_fn or (lambda *a, **k: {})):
            hist = train_planner_policy_step.run_multinode(pol, ro, cases, out_dir=self.tmp,
                                           rank_dir=self.tmp, args=args)
        return args, hist, pol

    def test_kl_stop_marks_ckpt_and_keeps_best(self):
        def step_fn(trainer, chunk, step, *a, **kw):
            return {"step": step, "img_fail_rate": 0.0, "img_partial_n": 0,
                    "parse_fail_rate": 0.0, "gate_fail_rate": 0.0,
                    "adv_spread": 1.0, "mean_reward": 1.0,
                    "kl": 0.5 if step >= 6 else 0.05, "_defer_write": True}

        vals = iter([1.0, 3.0, 2.0, 2.5, 2.4, 2.3, 2.2])

        def val_fn(*a, **k):
            return {"val_reward_abs": next(vals), "val_reward": 0.0}

        args, hist, pol = self._loop(step_fn, val_fn)
        self.assertEqual(hist[-1]["step"], 10)            # 6..10 = kl x5
        self.assertTrue(hist[-1]["guard_stop"].startswith("kl_high"))
        stop_ad = os.path.join(self.tmp, "adapter_step010")
        mk = json.loads(Path(stop_ad, "DEGENERATE_STOP").read_text())
        self.assertEqual(mk["kind"], "policy")
        run_mk = json.loads(Path(self.tmp, "DEGENERATE_STOP").read_text())
        self.assertEqual(run_mk["kind"], "policy")
        best = json.loads(Path(self.tmp, "adapter_best", "BEST.json").read_text())
        self.assertEqual((best["step"], best["score"]), (2, 3.0))
        self.assertTrue(Path(self.tmp, "adapter_best", "train_state.pt").is_file())
        self.assertTrue(Path(stop_ad, "train_state.pt").is_file())
        kept = sorted(d for d in os.listdir(self.tmp)
                      if d.startswith("adapter_step"))
        self.assertEqual(kept, ["adapter_step008", "adapter_step010"])

    def test_plan_rm_loop_unchanged(self):
        """plan-RM: no best, no train_state, no policy guard on plan rows."""
        def step_fn(trainer, chunk, step, *a, **kw):
            return {"step": step, "parse_fail_rate": 0.0, "unscored_rate": 0.0,
                    "adv_spread": 1.0, "mean_reward": 0.01 * step, "kl": 0.9,
                    "_defer_write": True}

        args, hist, pol = self._loop(
            step_fn, lambda *a, **k: {"val_reward": 1.0}, max_steps=8,
            plan_rm=object())
        self.assertEqual(len(hist), 8)
        self.assertFalse(Path(self.tmp, "adapter_best").exists())
        self.assertFalse(any(Path(self.tmp, d, "train_state.pt").exists()
                             for d in os.listdir(self.tmp)
                             if d.startswith("adapter_step")))


class P03ResumeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.d = self._tmp.name
        self.addCleanup(os.environ.pop, "RL_RESUME_ON_DEGENERATE", None)
        os.environ.pop("RL_RESUME_ON_DEGENERATE", None)
        self.ad = os.path.join(self.d, "adapter_step650")
        os.makedirs(self.ad)

    def _mark(self, reason="kl_high x5", kind=None, where=None):
        p = {"step": 650, "reason": reason}
        if kind:
            p["kind"] = kind
        Path(where or self.d, "DEGENERATE_STOP").write_text(json.dumps(p))

    def _best(self, step=600):
        b = os.path.join(self.d, "adapter_best")
        os.makedirs(b)
        Path(b, "BEST.json").write_text(json.dumps(
            {"step": step, "score": 3.1, "metric": "val_reward_abs"}))
        return b

    def _args(self, mode="carousel"):
        return SimpleNamespace(resume_from=self.ad, start_step=651,
                               reward_mode=mode)

    def test_falls_back_to_best(self):
        self._mark()
        b = self._best()
        a = self._args()
        train_planner_policy_step.guard_resume(a, self.d, self.d)
        self.assertEqual((a.resume_from, a.start_step), (b, 601))
        self.assertFalse(Path(self.d, "DEGENERATE_STOP").exists())
        self.assertTrue(any(n.startswith("DEGENERATE_STOP.resolved_")
                            for n in os.listdir(self.d)))

    def test_refuses_without_best(self):
        self._mark()
        with self.assertRaises(SystemExit):
            train_planner_policy_step.guard_resume(self._args(), self.d, self.d)

    def test_marked_adapter_alone_triggers(self):
        self._mark(where=self.ad)
        with self.assertRaises(SystemExit):
            train_planner_policy_step.guard_resume(self._args(), self.d, self.d)

    def test_infra_stop_resumes_normally(self):
        self._mark(reason="low_sm x5")
        a = self._args()
        train_planner_policy_step.guard_resume(a, self.d, self.d)
        self.assertEqual(a.resume_from, self.ad)

    def test_plan_rm_default_allows(self):
        self._mark()
        a = self._args(mode="plan_rm")
        train_planner_policy_step.guard_resume(a, self.d, self.d)
        self.assertEqual(a.resume_from, self.ad)

    def test_refuse_mode(self):
        self._mark()
        self._best()
        os.environ["RL_RESUME_ON_DEGENERATE"] = "refuse"
        with self.assertRaises(SystemExit):
            train_planner_policy_step.guard_resume(self._args(), self.d, self.d)


if __name__ == "__main__":
    unittest.main()
