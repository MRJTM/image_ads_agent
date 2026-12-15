#!/usr/bin/env python3
"""20261201 修复img-ctr_round4: round3_verify P1-E + P2s + smoke calibration.

  P1-E  a restart after a fallback to adapter_best but before the first new
        checkpoint resumes from best (not step 0) and never overwrites
        adapter_best; a fresh run keeps an existing BEST.json unless
        RL_RESET_BEST=1.
  P2    safety/content-filter render errors are policy failures (not infra);
        infra bursts never trip the policy-kind degen_window but RunGuard's
        infra-kind img_infra; the LR decay horizon follows max_steps.
  entry LR_OVERRIDE_FILE is opt-in; effective LR + source in settings.json.
  final val (and checkpoint) at the last step on the image line.
  image-line guard defaults = smoke-calibrated; plan-ctr unchanged.

Run:
    .venv/bin/python -m unittest code.agent.tests.test_imgctr_round4 -v
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
RL_DIR = os.path.join(REPO, "code", "agent")

from code.agent.trainer import planner_policy_trainer  # noqa: E402
from code.agent.train import train_planner_policy_multinode  # noqa: E402
from code.agent.train import train_planner_policy_step  # noqa: E402
from code.agent.trainer import scheduler  # noqa: E402
from code.agent.tests import test_imgctr_p0_round3 as r3  # noqa: E402

ENTRY = Path(RL_DIR, "script", "train_planner_policy_debug.sh")
GUARD_KEYS = ("RL_UTIL_MISMATCH_KL_P95_MAX", "RL_UTIL_TIS_CLIP_MAX",
              "RL_UTIL_BEHAVIOR_CLIP_MAX", "RL_UTIL_BEHAVIOR_RATIO_P99_MAX",
              "RL_UTIL_PATIENCE", "RL_UTIL_WARMUP", "RL_UTIL_MIN_SM_MEAN",
              "RL_UTIL_LORA_EPS", "RL_UTIL_IMG_INFRA_MAX", "RL_DEGEN_BAD_RATE",
              "RL_DEGEN_WINDOW", "RL_DEGEN_WINDOW_MIN", "RL_RESET_BEST",
              "RL_RESUME_ON_DEGENERATE", "RL_LR_DECAY", "RL_LR_DECAY_STEPS",
              "RL_LR_DECAY_STEPS_FORCE", "RL_LR_WARMUP_STEPS",
              "RL_LR_MIN_RATIO", "RL_FINAL_VAL", "RL_LR_SOURCE")


def _env(**kw):
    return mock.patch.dict(os.environ, {k: str(v) for k, v in kw.items()},
                           clear=False)


class _Clean(unittest.TestCase):
    def setUp(self):
        saved = {k: os.environ.get(k) for k in GUARD_KEYS}

        def _restore():
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.addCleanup(_restore)
        for k in GUARD_KEYS:
            os.environ.pop(k, None)
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.d = self._t.name


class _DirPol:
    def __init__(self, tag="w"):
        self.tag = tag
        self._n = 0.0

    def lora_norm(self):
        self._n += 0.01
        return self._n

    def save_adapter(self, path):
        os.makedirs(path, exist_ok=True)
        Path(path, "adapter_config.json").write_text("{}")
        Path(path, "adapter_model.safetensors").write_text(self.tag)


# ---------------------------------------------------------------------------
# P1-E
# ---------------------------------------------------------------------------
class P1ERestartAfterFallbackTest(_Clean):
    def setUp(self):
        super().setUp()
        pol = _DirPol("collapsed")
        for s in (640, 650):
            pol.save_adapter(os.path.join(self.d, f"adapter_step{s}"))
        mk = json.dumps({"step": 650, "reason": "kl_high x5", "kind": "policy"})
        Path(self.d, "adapter_step650", "DEGENERATE_STOP").write_text(mk)
        Path(self.d, "DEGENERATE_STOP").write_text(mk)
        best = os.path.join(self.d, "adapter_best")
        _DirPol("best600").save_adapter(best)
        Path(best, "train_state.pt").write_text("600")
        self.best_json = json.dumps(
            {"step": 600, "score": 3.0, "metric": "val_reward_abs"})
        Path(best, "BEST.json").write_text(self.best_json)

    def _fallback(self):
        a = SimpleNamespace(resume_from=os.path.join(self.d, "adapter_step650"),
                            start_step=651, reward_mode="carousel")
        train_planner_policy_step.guard_resume(a, self.d, self.d)
        return a

    def test_fallback_materializes_best_step(self):
        a = self._fallback()
        self.assertEqual(a.start_step, 601)
        ad = Path(self.d, "adapter_step600")
        self.assertEqual(ad.joinpath("adapter_model.safetensors").read_text(),
                         "best600")
        self.assertEqual(ad.joinpath("train_state.pt").read_text(), "600")
        self.assertFalse(ad.joinpath("DEGENERATE_STOP").exists())
        self.assertFalse(Path(self.d, "adapter_step600.tmp").exists())

    def test_restart_before_first_new_ckpt_resumes_from_best(self):
        """Fallback, then the worker dies before step 610 is written."""
        self._fallback()
        # the restart: auto-resume / entry RESUME look for adapter_step*
        rp = train_planner_policy_multinode.find_resume_point(self.d, self.d, 1)
        self.assertEqual(rp["step"], 600)
        self.assertEqual(rp["start_step"], 601)
        a = SimpleNamespace(resume_from=rp["adapter"], start_step=601,
                            reward_mode="carousel")
        train_planner_policy_step.guard_resume(a, self.d, self.d)   # nothing left to guard
        self.assertEqual(a.start_step, 601)
        self.assertEqual(Path(self.d, "adapter_best", "BEST.json").read_text(),
                         self.best_json)

    def test_entry_falls_back_to_adapter_best(self):
        """No adapter_step* at all (e.g. materialization lost): entry
        resumes from adapter_best, train_planner_policy_step.py reads its step from BEST.json."""
        for n in ("adapter_step640", "adapter_step650"):
            train_planner_policy_step.shutil.rmtree(os.path.join(self.d, n))
        self.assertEqual(train_planner_policy_step._adapter_step_from_path(
            os.path.join(self.d, "adapter_best")), 600)
        txt = ENTRY.read_text()
        start = txt.index('    if [ "${RESUME:-0}" = "1" ]; then')
        end = txt.index('    HEARTBEAT=off OVERLAP="$OV"', start)
        snippet = txt[start:end]
        plog = os.path.join(self.d, "plog")
        script = (f'PLOG={plog}; PDIR={self.d}; TAG=t; RESUME=1; '
                  f'EXTRA_ARGS=()\n{snippet}\necho "ARGS ${{EXTRA_ARGS[*]}}"')
        out = subprocess.run(["bash", "-c", script], capture_output=True,
                             text=True, check=True).stdout
        self.assertIn(f"--resume-from {self.d}/adapter_best", out)
        self.assertIn("falling back to", Path(plog).read_text())

    def test_fresh_run_keeps_existing_best(self):
        self.assertEqual(train_planner_policy_step._initial_best(self.d, resumed=False), 3.0)
        with _env(RL_RESET_BEST=1):
            self.assertIsNone(train_planner_policy_step._initial_best(self.d, resumed=False))
        self.assertEqual(train_planner_policy_step._initial_best(self.d, resumed=True), 3.0)


class _LoopBase(_Clean):
    def _loop(self, step_fn, val_fn, max_steps=7, plan_rm=None,
              val_every="100", resume_from=None):
        vf = os.path.join(self.d, "val.json")
        Path(vf).write_text(json.dumps([{"carousel_id": "v0"}]))
        env = {"RL_VAL_CASES_FILE": vf, "RL_VAL_EVERY": val_every,
               "RL_KEEP_LAST": "5"}
        args = SimpleNamespace(
            node_rank=0, num_nodes=1, cases_per_step=1, max_steps=max_steps,
            sync_every=0, lr=1e-5, eps=0.2, kl_coef=0.04, group_size=2,
            imgs_per_plan=1, temperature=1.0, top_p=0.95, seed=None,
            overlap=False, case_batch=1, policy_batch=None, save_every=100,
            cases="<test>", rollout_root=os.path.join(self.d, "ro"),
            resume_from=resume_from, start_step=0)
        calls = []

        def _val(*a, **k):
            calls.append(k.get("step"))
            return val_fn(k.get("step"))
        with _env(**env), \
                mock.patch.object(train_planner_policy_step.grpo_mod, "GRPOTrainer",
                                  r3._FakeTrainerState), \
                mock.patch.object(train_planner_policy_step.sched_mod, "run_step",
                                  side_effect=step_fn), \
                mock.patch("code.agent.eval.val_eval.eval_val_shard", side_effect=_val):
            hist = train_planner_policy_step.run_multinode(_DirPol(), SimpleNamespace(
                plan_rm=plan_rm), [{"carousel_id": f"c{i}"} for i in range(40)],
                out_dir=self.d, rank_dir=self.d, args=args)
        return hist, calls


def _img_row(step, **kw):
    m = {"step": step, "img_fail_rate": 0.0, "img_partial_n": 0,
         "img_fail_rate_policy": 0.0, "img_infra_fail_rate": 0.0,
         "parse_fail_rate": 0.0, "gate_fail_rate": 0.0, "adv_spread": 1.0,
         "mean_reward": 1.0, "kl": 0.01, "_defer_write": True}
    m.update(kw)
    return m


class P1ELoopTest(_LoopBase):
    def test_step0_val_does_not_overwrite_best_on_fresh_restart(self):
        best = os.path.join(self.d, "adapter_best")
        _DirPol("best600").save_adapter(best)
        bj = json.dumps({"step": 600, "score": 3.0, "metric": "val_reward_abs"})
        Path(best, "BEST.json").write_text(bj)
        self._loop(lambda tr, ch, step, *a, **k: _img_row(step),
                   lambda s: {"val_reward_abs": 1.0, "val_reward": 0.0},
                   max_steps=3)
        self.assertEqual(Path(best, "BEST.json").read_text(), bj)
        self.assertEqual(Path(best, "adapter_model.safetensors").read_text(),
                         "best600")


# ---------------------------------------------------------------------------
# final val / settings / LR horizon
# ---------------------------------------------------------------------------
class FinalValSettingsTest(_LoopBase):
    def test_final_val_and_ckpt_on_image_line(self):
        hist, calls = self._loop(
            lambda tr, ch, step, *a, **k: _img_row(step),
            lambda s: {"val_reward_abs": float(s), "val_reward": 0.0})
        self.assertEqual(calls, [0, 6])
        self.assertTrue(Path(self.d, "adapter_step006").is_dir())
        b = json.loads(Path(self.d, "adapter_best", "BEST.json").read_text())
        self.assertEqual(b["step"], 6)

    def test_plan_rm_no_final_val(self):
        _hist, calls = self._loop(
            lambda tr, ch, step, *a, **k: {
                "step": step, "parse_fail_rate": 0.0, "unscored_rate": 0.0,
                "adv_spread": 1.0, "mean_reward": 1.0, "_defer_write": True},
            lambda s: {"val_reward": 1.0}, plan_rm=object())
        self.assertEqual(calls, [0])
        self.assertFalse(Path(self.d, "adapter_step006").exists())

    def test_settings_json_has_effective_lr_and_horizon(self):
        os.environ.update({"RL_LR_DECAY": "cosine", "RL_LR_DECAY_STEPS": "50",
                           "RL_LR_SOURCE": "env"})
        self._loop(lambda tr, ch, step, *a, **k: _img_row(step),
                   lambda s: {"val_reward_abs": 0.0}, max_steps=7)
        st = json.loads(Path(self.d, "settings.json").read_text())
        self.assertEqual(st["lr"], 1e-5)
        self.assertEqual(st["lr_source"], "env")
        self.assertEqual(st["lr_decay_steps"], 7)        # not the copied 50
        self.assertEqual(st["max_steps"], 7)
        self.assertEqual(st["guard_img_defaults"]["RL_DEGEN_BAD_RATE"], 0.3)
        self.assertTrue(Path(self.d, "settings_history.jsonl").is_file())


class LrHorizonTest(_Clean):
    def test_copied_50_does_not_floor_a_300_step_run(self):
        os.environ.update({"RL_LR_WARMUP_STEPS": "10", "RL_LR_DECAY": "cosine",
                           "RL_LR_DECAY_STEPS": "50", "RL_LR_MIN_RATIO": "0.1"})
        self.assertEqual(planner_policy_trainer.lr_decay_horizon(300), 300)
        self.assertGreater(planner_policy_trainer.lr_at(60, 1e-5, 300), 9e-6)
        self.assertAlmostEqual(planner_policy_trainer.lr_at(300, 1e-5, 300), 1e-6)
        os.environ["RL_LR_DECAY_STEPS_FORCE"] = "1"
        self.assertEqual(planner_policy_trainer.lr_decay_horizon(300), 50)

    def test_smoke_schedule_unchanged(self):
        """MAX_STEPS=50 + RL_LR_DECAY_STEPS=50: identical to the smoke."""
        os.environ.update({"RL_LR_WARMUP_STEPS": "10", "RL_LR_DECAY": "cosine",
                           "RL_LR_DECAY_STEPS": "50", "RL_LR_MIN_RATIO": "0.1"})
        self.assertAlmostEqual(planner_policy_trainer.lr_at(30, 1e-5, 50), 5.5e-6)
        self.assertAlmostEqual(planner_policy_trainer.lr_at(49, 1e-5, 50), 1.0138e-6, places=9)


# ---------------------------------------------------------------------------
# P2: safety filter = policy; infra bursts
# ---------------------------------------------------------------------------
class P2InfraTest(_Clean):
    def test_safety_filter_is_policy(self):
        # round5: the worker message must START with a filter verdict
        for e in ("img1: NSFW content detected",
                  "img2: Safety checker flagged the prompt",
                  "img1: SAFETY_FILTER: blocked"):
            self.assertFalse(scheduler.render_failure_is_infra(
                {"errors": [e]}), e)
        self.assertTrue(scheduler.render_failure_is_infra(
            {"errors": ["img1: BrokenPipeError: worker died"]}))
        self.assertFalse(scheduler.render_failure_is_infra(
            {"errors": ["img1: empty prompt"]}))

    def test_assign_safety_failure_penalised(self):
        recs = {0: {"score": None, "errors": ["img1: NSFW content detected"]},
                1: {"score": 1.0, "reward": 1.0}}
        outs, _ = scheduler.assign_img_group_rewards(
            2, [True, True], {}, recs, -20.0)
        self.assertEqual(outs[0]["status"], scheduler.IMG_STATUS_RENDER_FAIL)
        self.assertFalse(outs[0]["infra"])

    def test_infra_burst_does_not_trip_degen_window(self):
        pg = train_planner_policy_step.PolicyGuard.from_env()
        reasons = [pg.update(_img_row(s, img_fail_rate=0.9,
                                      img_fail_rate_policy=0.0,
                                      img_infra_fail_rate=0.9))
                   for s in range(10)]
        self.assertEqual(reasons, [None] * 10)

    def test_policy_render_failures_still_trip_degen_window(self):
        pg = train_planner_policy_step.PolicyGuard.from_env()
        reasons = [pg.update(_img_row(s, img_fail_rate=0.5,
                                      img_fail_rate_policy=0.5))
                   for s in range(5)]
        self.assertTrue(str(reasons[-1]).startswith("degen_window"))
        self.assertEqual(train_planner_policy_step.stop_kind(reasons[-1]), "policy")

    def test_infra_burst_is_infra_kind_stop(self):
        os.environ.update({"RL_UTIL_WARMUP": "0", "RL_UTIL_MIN_SM_MEAN": "0",
                           "RL_UTIL_LORA_EPS": "0"})
        g = train_planner_policy_step.RunGuard.from_env()
        out = [g.update(_img_row(s, img_infra_fail_rate=0.8))
               for s in range(5)]
        self.assertEqual(out[-1], "img_infra x5")
        self.assertEqual(train_planner_policy_step.stop_kind(out[-1]), "infra")
        g2 = train_planner_policy_step.RunGuard.from_env()
        self.assertEqual([g2.update(_img_row(s, img_infra_fail_rate=0.3))
                          for s in range(6)], [None] * 6)


# ---------------------------------------------------------------------------
# smoke-calibrated defaults: image line only
# ---------------------------------------------------------------------------
class CalibratedDefaultsTest(_Clean):
    def test_image_defaults(self):
        g = train_planner_policy_step.RunGuard.from_env()
        self.assertEqual(g.thr("behavior_clip_max", True), 0.1)
        self.assertEqual(g.thr("behavior_ratio_p99_max", True), 2.5)
        self.assertEqual(g.thr("mismatch_p95_max", True), 0.12)
        self.assertEqual(g.thr("tis_clip_max", True), 0.05)
        pg = train_planner_policy_step.PolicyGuard.from_env()
        self.assertEqual(pg._thr("RL_DEGEN_BAD_RATE", True), 0.3)

    def test_plan_defaults_unchanged(self):
        g = train_planner_policy_step.RunGuard.from_env()
        self.assertEqual(g.thr("behavior_clip_max", False), 0.05)
        self.assertEqual(g.thr("behavior_ratio_p99_max", False), 2.0)
        self.assertEqual(g.thr("mismatch_p95_max", False), 0.05)
        pg = train_planner_policy_step.PolicyGuard.from_env()
        self.assertEqual(pg._thr("RL_DEGEN_BAD_RATE", False), 0.0)

    def test_plan_opt_in_one_knob_keeps_other_old_defaults(self):
        os.environ.update({"RL_UTIL_WARMUP": "0", "RL_UTIL_MIN_SM_MEAN": "0",
                           "RL_UTIL_LORA_EPS": "0",
                           "RL_UTIL_TIS_CLIP_MAX": "0.05"})
        g = train_planner_policy_step.RunGuard.from_env()
        row = {"unscored_rate": 0.0, "behavior_clip_frac": 0.07}
        out = [g.update(dict(row)) for _ in range(5)]
        self.assertEqual(out[-1], "tis_trust x5")      # 0.07 > plan 0.05

    def test_smoke_values_pass_on_image_rows(self):
        os.environ.update({"RL_UTIL_WARMUP": "0", "RL_UTIL_MIN_SM_MEAN": "0",
                           "RL_UTIL_LORA_EPS": "0"})
        g = train_planner_policy_step.RunGuard.from_env()
        row = _img_row(0, behavior_clip_frac=0.069, behavior_ratio_p99=1.83,
                       mismatch_kl_p95=0.093, tis_clip_frac=0.0)
        self.assertEqual([g.update(dict(row)) for _ in range(6)], [None] * 6)
        pg = train_planner_policy_step.PolicyGuard.from_env()
        self.assertEqual([pg.update(_img_row(s, gate_fail_rate=0.28))
                          for s in range(10)], [None] * 10)


# ---------------------------------------------------------------------------
# entry: LR override is opt-in
# ---------------------------------------------------------------------------
class EntryLrOverrideTest(_Clean):
    def _run(self, **env):
        txt = ENTRY.read_text()
        start = txt.index("export RL_LR_SOURCE=")
        end = txt.index("# Container libcuda.so.1", start)
        plog = os.path.join(self.d, "plog")
        script = (f"PLOG={plog}\n{txt[start:end]}\n"
                  'echo "LR=${LR:-} SRC=$RL_LR_SOURCE"')
        e = {k: v for k, v in os.environ.items()
             if k not in ("LR", "LR_OVERRIDE_FILE")}
        e.update(env)
        out = subprocess.run(["bash", "-c", script], capture_output=True,
                             text=True, env=e, check=True).stdout.strip()
        return out.splitlines()[-1], Path(plog).read_text()

    def test_default_ignores_shared_override_file(self):
        out, plog = self._run(LR="1.0e-5")
        self.assertEqual(out, "LR=1.0e-5 SRC=env")
        self.assertIn("LR_EFFECTIVE=1.0e-5 source=env", plog)
        self.assertNotIn("LR_OVERRIDE=", plog)

    def test_explicit_override(self):
        f = os.path.join(self.d, "lr.txt")
        Path(f).write_text("3e-5\n")
        out, plog = self._run(LR="1.0e-5", LR_OVERRIDE_FILE=f)
        self.assertEqual(out, "LR=3e-5 SRC=override_file")
        self.assertIn("LR_EFFECTIVE=3e-5 source=override_file", plog)


if __name__ == "__main__":
    unittest.main()
