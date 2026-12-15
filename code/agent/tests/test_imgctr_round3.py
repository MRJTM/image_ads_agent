#!/usr/bin/env python3
"""20261201 修复img-ctr_round3: review 20261201_051023 P0-A / P1-A..D.

  P0-A  dual-clip bounds the behaviour ratio for negative advantages
        (reproduces the review's R=148 case); behaviour ratio p99/max are
        reported and guarded.
  P1-A  FLUX / relevance infrastructure failures are masked out of the loss
        and the group statistics (no -1σ penalty), counted separately.
  P1-B  after a fallback to adapter_best the abandoned trajectory's adapters
        are moved aside, so new checkpoints survive pruning and RESUME no
        longer picks the marked one; a re-saved step dir has no stale marker.
  P1-C/D VLLM_STRICT per-request checks and the tis_trust guard are on for
        the image line only by default; plan-ctr keeps its old behaviour.
  Smoke package knobs.

Run:
    .venv/bin/python -m unittest code.agent.tests.test_imgctr_round3 -v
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
from code.agent.train import train_planner_policy_multinode  # noqa: E402
from code.agent.train import train_planner_policy_step  # noqa: E402
from code.agent.trainer import scheduler  # noqa: E402
from code.agent.inference import vllm_backend  # noqa: E402
from code.agent.tests import test_imgctr_p0_round3 as r3  # noqa: E402

SMOKE = Path(REPO, "tmp", "submit", "imgctr_smoke_r3_20261201", "submit.yaml")


def _env(**kw):
    return mock.patch.dict(os.environ, {k: str(v) for k, v in kw.items()},
                           clear=False)


# ---------------------------------------------------------------------------
# P0-A
# ---------------------------------------------------------------------------
class P0ADualClipTest(unittest.TestCase):
    """HF lp = -1; vLLM lp = -6  ->  R = pi_theta / pi_vLLM = e^5 = 148."""

    def _grad(self, vllm_lp, dual_c):
        env = {"RL_BEHAVIOR_CLIP": "1", "RL_RECOMPUTE_OLD_LP": "1",
               "RL_TIS": "1", "RL_DUAL_CLIP_C": str(dual_c)}
        t = r3._trainer(**env)
        t.policy.p.grad = None
        b = {"inputs": {"input_ids": torch.zeros((1, 3), dtype=torch.long)},
             "samples": [{"token_ids": [1] * 4,
                          "old_logprobs": [vllm_lp] * 4}] * 2}
        # rewards [0, 1] -> advantages [-1, +1]
        with _env(**env):
            res = t._case_loss(b, [0.0, 1.0], [True, True], 1.0)
        g = t.policy.p.grad
        return res, (0.0 if g is None else float(g))

    def test_r148_unbounded_without_dual_clip(self):
        res, g = self._grad(-6.0, 0)
        # negative sample: d(-R*a)/dp = R = 148, x4 tokens / 8 total tokens
        self.assertGreater(g, 70.0)
        self.assertGreater(res["behavior_ratio_max"], 140.0)

    def test_r148_bounded_with_dual_clip(self):
        res, g = self._grad(-6.0, 3)
        c, a_abs, toks, total = 3.0, 1.0, 4, 8
        self.assertLessEqual(abs(g), c * a_abs * toks / total + 1e-6)
        self.assertGreater(res["clipped_tokens"], 0)
        self.assertGreater(res["behavior_ratio_p99"], 140.0)

    def test_moderate_ratio_untouched(self):
        # R = e^0.5 = 1.65 < c: negative sample keeps its full weight
        _res, g_dual = self._grad(-1.5, 3)
        _res, g_plain = self._grad(-1.5, 0)
        self.assertAlmostEqual(g_dual, g_plain, places=5)

    def test_default_c_only_under_behaviour_clip(self):
        with _env(RL_DUAL_CLIP_C=""):
            self.assertEqual(planner_policy_trainer._dual_clip_c(True), 3.0)
            self.assertIsNone(planner_policy_trainer._dual_clip_c(False))
        with _env(RL_DUAL_CLIP_C="0"):
            self.assertIsNone(planner_policy_trainer._dual_clip_c(True))

    def test_guard_on_behaviour_ratio(self):
        g = train_planner_policy_step.RunGuard(patience=2, warmup=0, min_sm=0, slow_factor=0,
                               lora_eps=0)
        row = {"img_fail_rate": 0.0, "behavior_ratio_p99": 5.0}
        self.assertIsNone(g.update(dict(row)))
        self.assertEqual(g.update(dict(row)), "tis_trust x2")
        g = train_planner_policy_step.RunGuard(patience=2, warmup=0, min_sm=0, slow_factor=0,
                               lora_eps=0)
        row = {"img_fail_rate": 0.0, "behavior_clip_frac": 0.2}
        g.update(dict(row))
        self.assertEqual(g.update(dict(row)), "tis_trust x2")


# ---------------------------------------------------------------------------
# P1-A
# ---------------------------------------------------------------------------
class P1AInfraTest(unittest.TestCase):
    def test_render_error_plus_15_legit(self):
        legit = [float(i) for i in range(15)]
        rewards = [-25.0] + legit
        mask = [False] + [True] * 15
        pen = [0.0] * 16
        a = planner_policy_trainer.penalized_advantages(rewards, pen, mask)
        self.assertEqual(a[0], 0.0)
        ref = planner_policy_trainer.group_advantages(legit)
        for x, y in zip(a[1:], ref):
            self.assertAlmostEqual(x, y, places=9)

    def test_assign_marks_infra(self):
        recs = {0: {"score": 5.0, "reward": 5.0, "rel_pass": True},
                1: {"score": None, "reward": 0.0,
                    "errors": ["img1: RuntimeError: flux worker exited "
                               "while generating (rc=-9)",
                               "no valid image generated"]},
                2: {"score": None, "reward": 0.0,
                    "errors": ["img1: empty prompt", "no valid image generated"]},
                3: {"score": None, "reward": 0.0,
                    "errors": ["no valid image generated"]},
                4: {"score": 6.0, "reward": 6.0, "rel_pass": None,
                    "rel_error": "clip down"}}
        with _env(IMG_REL_UNJUDGED="floor"):
            outs, _f = scheduler.assign_img_group_rewards(
                6, [True] * 6, {}, recs, -20.0)
        self.assertEqual([o["infra"] for o in outs],
                         [False, True, False, False, True, True])
        self.assertEqual(outs[5]["status"], "render_error")

    def test_case_loss_skips_masked_samples(self):
        t = r3._trainer(RL_BEHAVIOR_CLIP="0")
        b = {"inputs": {"input_ids": torch.zeros((1, 3), dtype=torch.long)},
             "samples": [{"token_ids": [1] * 4, "old_logprobs": [-1.0] * 4}
                         for _ in range(3)],
             "_adv_mask": [True, True, False]}
        res = t._case_loss(b, [0.0, 1.0, -25.0], [True] * 3, 1.0)
        self.assertEqual(res["skipped"], 1)
        self.assertEqual(res["advantages"][2], 0.0)


# ---------------------------------------------------------------------------
# P1-B
# ---------------------------------------------------------------------------
class _DirPol:
    def save_adapter(self, path):
        os.makedirs(path, exist_ok=True)
        Path(path, "adapter_config.json").write_text("{}")
        Path(path, "adapter_model.safetensors").write_bytes(b"w")


class P1BResumeLifecycleTest(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.d = self._t.name
        self.addCleanup(os.environ.pop, "RL_RESUME_ON_DEGENERATE", None)
        os.environ.pop("RL_RESUME_ON_DEGENERATE", None)
        pol = _DirPol()
        for s in (640, 650):
            pol.save_adapter(os.path.join(self.d, f"adapter_step{s}"))
        Path(self.d, "adapter_step650", "DEGENERATE_STOP").write_text(
            json.dumps({"step": 650, "reason": "kl_high x5", "kind": "policy"}))
        Path(self.d, "DEGENERATE_STOP").write_text(
            json.dumps({"step": 650, "reason": "kl_high x5", "kind": "policy"}))
        best = os.path.join(self.d, "adapter_best")
        pol.save_adapter(best)
        Path(best, "BEST.json").write_text(json.dumps(
            {"step": 600, "score": 3.0, "metric": "val_reward_abs"}))

    def test_new_checkpoints_survive_and_resume_point_moves(self):
        a = SimpleNamespace(resume_from=os.path.join(self.d, "adapter_step650"),
                            start_step=651, reward_mode="carousel")
        train_planner_policy_step.guard_resume(a, self.d, self.d)
        self.assertEqual(a.start_step, 601)
        self.assertFalse(Path(self.d, "adapter_step650").exists())
        aband = [n for n in os.listdir(self.d) if n.startswith("abandoned_")]
        self.assertEqual(len(aband), 1)
        self.assertEqual(sorted(os.listdir(os.path.join(self.d, aband[0]))),
                         ["adapter_step640", "adapter_step650"])
        pol = _DirPol()
        for s in (610, 620):
            train_planner_policy_step._save_step_adapter(
                pol, None, os.path.join(self.d, f"adapter_step{s}"), s, False)
            train_planner_policy_step._prune_step_adapters(self.d, keep=2)
        kept = sorted(n for n in os.listdir(self.d)
                      if n.startswith("adapter_step"))
        self.assertEqual(kept, ["adapter_step610", "adapter_step620"])
        rp = train_planner_policy_multinode.find_resume_point(self.d, self.d, 1)
        self.assertEqual(rp["step"], 620)

    def test_resave_into_marked_dir_drops_stale_marker(self):
        ad = os.path.join(self.d, "adapter_step650")
        Path(ad, "train_state.pt").write_text("old")
        train_planner_policy_step._save_step_adapter(_DirPol(), None, ad, 650, False)
        self.assertFalse(Path(ad, "DEGENERATE_STOP").exists())
        self.assertFalse(Path(ad, "train_state.pt").exists())
        self.assertTrue(Path(ad, "adapter_model.safetensors").exists())


# ---------------------------------------------------------------------------
# P1-C / P1-D
# ---------------------------------------------------------------------------
class P1CDPlanCtrDefaultsTest(unittest.TestCase):
    def test_vllm_strict_auto_is_line_gated(self):
        with _env(VLLM_STRICT="", RL_REWARD_PATH="plan_rm"):
            self.assertFalse(vllm_backend.strict_integrity())
        with _env(VLLM_STRICT="auto", RL_REWARD_PATH="image"):
            self.assertTrue(vllm_backend.strict_integrity())
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_STRICT", None)
            os.environ.pop("RL_REWARD_PATH", None)
            self.assertFalse(vllm_backend.strict_integrity())
        with _env(VLLM_STRICT="1", RL_REWARD_PATH="plan_rm"):
            self.assertTrue(vllm_backend.strict_integrity())

    def test_plan_ctr_truncation_still_counts_only(self):
        vr = vllm_backend.VllmRollout(
            "/m", 1, prompt_builder=lambda c: (
                [{"role": "user", "content": "x"}], [], {}))
        resp = {"prompt_token_ids": [1, 2], "choices": [
            {"index": 0, "token_ids": [5, 6, 7], "message": {"content": "a"},
             "logprobs": {"content": [{"logprob": -1.0}, {"logprob": -1.0}]}}]}
        with _env(VLLM_STRICT="", RL_REWARD_PATH="plan_rm"), \
                mock.patch.object(vr, "_request", return_value=resp):
            out = vr.sample_case({"carousel_id": "c"}, group_size=1)
        self.assertEqual(len(out["samples"][0]["ids"]), 2)

    def _clean_guard(self):
        keys = ("RL_UTIL_MISMATCH_KL_P95_MAX", "RL_UTIL_TIS_CLIP_MAX",
                "RL_UTIL_BEHAVIOR_CLIP_MAX", "RL_UTIL_BEHAVIOR_RATIO_P99_MAX",
                "RL_UTIL_PATIENCE", "RL_UTIL_WARMUP", "RL_UTIL_MIN_SM_MEAN",
                "RL_UTIL_LORA_EPS")
        saved = {k: os.environ.get(k) for k in keys}
        for k in keys:
            os.environ.pop(k, None)

        def _restore():
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.addCleanup(_restore)

    def test_tis_trust_off_for_plan_rows_by_default(self):
        self._clean_guard()
        os.environ.update({"RL_UTIL_WARMUP": "0", "RL_UTIL_MIN_SM_MEAN": "0",
                           "RL_UTIL_LORA_EPS": "0"})
        g = train_planner_policy_step.RunGuard.from_env()
        row = {"unscored_rate": 0.0, "tis_clip_frac": 0.5,
               "mismatch_kl_p95": 0.5}
        for _ in range(8):
            self.assertIsNone(g.update(dict(row)))

    def test_tis_trust_plan_rows_opt_in(self):
        self._clean_guard()
        os.environ.update({"RL_UTIL_WARMUP": "0", "RL_UTIL_MIN_SM_MEAN": "0",
                           "RL_UTIL_LORA_EPS": "0",
                           "RL_UTIL_TIS_CLIP_MAX": "0.05"})
        g = train_planner_policy_step.RunGuard.from_env()
        row = {"unscored_rate": 0.0, "tis_clip_frac": 0.5}
        out = [g.update(dict(row)) for _ in range(5)]
        self.assertEqual(out[-1], "tis_trust x5")


# ---------------------------------------------------------------------------
# Smoke package
# ---------------------------------------------------------------------------
@unittest.skipUnless(SMOKE.is_file(), "smoke package not on this disk")
class SmokePackageTest(unittest.TestCase):
    def test_knobs(self):
        import yaml
        d = yaml.safe_load(SMOKE.read_text())
        e = d["jobRunParams"]["envsList"]
        self.assertTrue(all(isinstance(v, str) for v in e.values()))
        want = {"LR": "1.0e-5", "MAX_STEPS": "50", "PHASES": "1:50",
                "RL_LR_WARMUP_STEPS": "10", "RL_LR_DECAY": "cosine",
                "RL_BEHAVIOR_CLIP": "1", "RL_DUAL_CLIP_C": "3",
                "VLLM_STRICT": "1", "RL_STOP_KL_MAX": "0.3",
                "RL_DEGEN_WINDOW": "10", "RL_STOP_PLAN_CJK_MIN": "0.6",
                "RL_SAVE_BEST": "1", "RL_SAVE_TRAIN_STATE": "1",
                "RESUME": "0", "REWARD_MODE": "carousel"}
        for k, v in want.items():
            self.assertEqual(e.get(k), v, k)
        self.assertLessEqual(int(e["MAX_STEPS"]), 50)
        self.assertNotIn("CTR_CLIP_MODEL", e)
        self.assertEqual(d["caption"], "imgctr_smoke_r3_20261201")


if __name__ == "__main__":
    unittest.main()
