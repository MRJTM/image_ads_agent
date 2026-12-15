#!/usr/bin/env python3
"""Regression tests for the 2026-11-30 8-GPU fullchain review (P0-1..P0-3, P1-3/4/9).

Source verdict: ``tmp/code_dev/20261204_历史brief与运行脚本归档/review_imgctr_fullchain_20261130.md``.

  P0-1  ``KL_COEF`` reaches the trainer: ``--kl-coef`` defaults to the env var
        and the PHASES launcher forwards it in PHASE_ARGS.
  P0-2  ``RL_VAL_MAX_CASES`` defaults to 20 on both reward paths and
        ``RL_VAL_EVERY`` to 100 on the image path (20 on the plan path), so a
        long run cannot spend a third of its wall clock on validation.  Val
        renders run in a pool sized to the flux replica count (one plan per
        replica at a time), which is what makes 20 cases affordable.
  P0-3  auto-timestamped run dir, ``--resume-from`` drives ``start_step``
        (``adapter_stepNNN`` + 1), every ``step_metrics.jsonl`` row carries a
        ``run_id`` that changes per process, and the entry auto-picks the last
        adapter when ``RESUME=1``.
  P1-3  val scores a failed plan at the reward path's fail floor, not 0.0.
  P1-4  single-node runs prune old rollout dirs too (no ``num_nodes > 1``).
  P1-9  a NaN/Inf CTR score becomes ``score=None`` (image fail floor), never a
        NaN reward that would poison ``group_advantages``.

Every test drives the real production function; only models / GPUs / bash
side effects are stubbed.

Run:
    .venv/bin/python -m unittest discover -s code/agent/tests -t . -v
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

RL_DIR = Path(__file__).resolve().parents[1]        # .../code/agent
REPO = RL_DIR.parents[1]

from code.agent.inference import rollout as rollout_mod  # noqa: E402
from code.agent.train import train_planner_policy_step  # noqa: E402
from code.agent.eval import val_eval  # noqa: E402
from code.agent.inference import vllm_backend  # noqa: E402
from code.agent.tests.test_fullreview_fixes import (  # noqa: E402
    ENTRY, _Env, _LoopCase, _Pol, _args)
from code.agent.tests.test_guards import _CallsPlanRM, _PlanRMRollout, _plan_json, _ZH_PROMPT  # noqa: E402


# ===========================================================================
# P0-1: --kl-coef defaults to KL_COEF (the PHASES launcher forwards the env)
# ===========================================================================
class P01KlCoefDefaultTest(_Env):
    ENV = {"KL_COEF": None}

    def _parsed_args(self, argv):
        """Run train_planner_policy_step.main() up to its dry-run return, capturing argparse."""
        seen = {}
        orig = train_planner_policy_step.argparse.ArgumentParser.parse_args

        def _pa(parser, *a, **kw):
            ns = orig(parser, *a, **kw)
            seen["ns"] = ns
            return ns

        argv = (["train_planner_policy_step.py", "--dry-run", "--out-root", self.tmp,
                 "--cases", os.path.join(self.tmp, "cases.json")] + argv)
        with mock.patch.object(train_planner_policy_step.argparse.ArgumentParser,
                               "parse_args", _pa), \
                mock.patch.object(train_planner_policy_step, "select_cases", return_value=[]), \
                mock.patch.object(train_planner_policy_step.mn_mod, "dry_run_report",
                                  return_value=0), \
                mock.patch.object(sys, "argv", argv):
            train_planner_policy_step.main()
        return seen["ns"]

    def test_kl_coef_defaults_to_env(self):
        with mock.patch.dict(os.environ, {"KL_COEF": "0.07"}):
            ns = self._parsed_args([])
        self.assertAlmostEqual(ns.kl_coef, 0.07)

    def test_kl_coef_unset_is_zero(self):
        self.assertAlmostEqual(self._parsed_args([]).kl_coef, 0.0)

    def test_explicit_flag_wins_over_env(self):
        with mock.patch.dict(os.environ, {"KL_COEF": "0.07"}):
            ns = self._parsed_args(["--kl-coef", "0.33"])
        self.assertAlmostEqual(ns.kl_coef, 0.33)


# ===========================================================================
# P0-2: validation budget (20 cases, every 100 steps on the image path,
# parallel renders bounded by the replica count)
# ===========================================================================
class _ValPolicy:
    def __init__(self, texts):
        self.texts = texts

    def sample(self, case, group_size=4, temperature=1.0, top_p=0.95,
               seed=None, batch_size=None):
        return {"candidates": [],
                "samples": [{"text": t, "token_ids": list(range(250)),
                             "old_logprobs": [-0.1] * 250}
                            for t in self.texts[:group_size]]}


class _ValImgRollout:
    """Image path: every plan renders "fine" but CTR returns nothing.

    ``run_plan`` sleeps briefly so the thread pool's overlap is observable
    instead of depending on GIL interleaving, and raises on ``boom_on_call``
    (1-based) to prove one bad plan cannot abort the whole val round.
    """

    n_replicas = 6
    rollout_root = None

    def __init__(self, boom_on_call=None):
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self.boom_on_call = boom_on_call
        self._mu = threading.Lock()

    def run_plan(self, case, plan, step=0, plan_idx=0, imgs_per_plan=2):
        with self._mu:
            self.calls += 1
            n = self.calls
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.01)
            if self.boom_on_call is not None and n == self.boom_on_call:
                raise RuntimeError("flux died mid-plan")
            return {"score": None, "reward": 0.0, "errors": ["ctr: boom"]}
        finally:
            with self._mu:
                self.active -= 1


class P02ValBudgetTest(_Env):
    # 20261201: val now runs the training IMG_GATE before rendering; these
    # budget tests use Chinese stand-in prompts, so the gate is switched off
    # to keep exercising the render pool (gate parity is covered in
    # test_imgctr_reward_parity).
    ENV = {"RL_VAL_MAX_CASES": None, "RL_VAL_EVERY": None,
           "RL_VAL_CASES_FILE": None, "IMG_FAIL_REWARD": None,
           "IMG_GATE": "0"}

    @staticmethod
    def _cases(n):
        return [{"carousel_id": str(i)} for i in range(n)]

    def _texts(self, g=4):
        return [_plan_json(_ZH_PROMPT and ("方案" + chr(0x4E00 + i)) * 20)
                for i in range(g)]

    def test_default_cap_is_20_on_the_plan_path(self):
        rm = _CallsPlanRM([1.0] * 4)
        summ = val_eval.eval_val_shard(
            _ValPolicy(self._texts()), _PlanRMRollout(rm),
            self._cases(30), step=0, group_size=4)
        self.assertEqual(summ["val_cases"], 20)
        self.assertEqual(len(rm.calls), 20)

    def test_default_cap_is_20_on_the_image_path(self):
        roll = _ValImgRollout()
        summ = val_eval.eval_val_shard(
            _ValPolicy(self._texts()), roll, self._cases(30), step=0,
            group_size=4)
        self.assertEqual(summ["val_cases"], 20)
        self.assertEqual(roll.calls, 80)          # 20 cases x G=4 plans

    def test_zero_means_no_cap(self):
        os.environ["RL_VAL_MAX_CASES"] = "0"
        rm = _CallsPlanRM([1.0] * 4)
        summ = val_eval.eval_val_shard(
            _ValPolicy(self._texts()), _PlanRMRollout(rm),
            self._cases(7), step=0, group_size=4)
        self.assertEqual(summ["val_cases"], 7)

    def test_env_override_is_honoured(self):
        os.environ["RL_VAL_MAX_CASES"] = "2"
        rm = _CallsPlanRM([1.0] * 4)
        summ = val_eval.eval_val_shard(
            _ValPolicy(self._texts()), _PlanRMRollout(rm),
            self._cases(10), step=0, group_size=4)
        self.assertEqual(summ["val_cases"], 2)

    def test_val_renders_run_in_a_pool_sized_to_the_replicas(self):
        roll = _ValImgRollout()
        val_eval.eval_val_shard(_ValPolicy(self._texts()), roll,
                                self._cases(3), step=0, group_size=4)
        self.assertEqual(roll.calls, 12)          # 3 cases x G=4 plans
        self.assertGreater(roll.max_active, 1, "val renders are serial again")
        self.assertLessEqual(roll.max_active, roll.n_replicas,
                             "more plans in flight than flux replicas")

    def test_single_replica_val_renders_are_serial(self):
        roll = _ValImgRollout()
        roll.n_replicas = 1
        val_eval.eval_val_shard(_ValPolicy(self._texts()), roll,
                                self._cases(3), step=0, group_size=4)
        self.assertGreater(roll.calls, 1)
        self.assertEqual(roll.max_active, 1)

    def test_one_failed_plan_does_not_abort_the_val_round(self):
        roll = _ValImgRollout(boom_on_call=1)
        summ = val_eval.eval_val_shard(_ValPolicy(self._texts()), roll,
                                       self._cases(2), step=0, group_size=4)
        self.assertEqual(summ["val_cases"], 2)
        self.assertEqual(roll.calls, 8)           # every plan still attempted
        self.assertIsNotNone(summ["val_reward"])
        self.assertEqual(summ["val_parse_fail"], 0.0)


class P02ValEveryDefaultTest(_LoopCase):
    """RL_VAL_EVERY defaults to 100: a 25-step run validates only at step 0."""

    ENV = {"RL_VAL_EVERY": None, "RL_VAL_CASES_FILE": None,
           "RL_VAL_MAX_CASES": None, "IMG_FAIL_REWARD": None}

    def test_default_100_misses_step_20(self):
        vf = os.path.join(self.tmp, "val.json")
        Path(vf).write_text(json.dumps(
            {f"https://u/{i}": {"carousel_id": str(i)} for i in range(5)}))
        os.environ["RL_VAL_CASES_FILE"] = vf
        seen = []

        def _fake_eval(*a, **k):
            seen.append(k["step"])
            return {}

        with mock.patch.object(val_eval, "eval_val_shard", side_effect=_fake_eval):
            self.loop(_Pol(), _args(max_steps=25), _healthy_noop)
        self.assertEqual(seen, [0])

    def test_plan_path_keeps_every_20(self):
        """R3: an unset RL_VAL_EVERY on the plan path still means every 20."""
        f = train_planner_policy_step._default_val_every
        self.assertEqual(f(SimpleNamespace(plan_rm=object())), "20")
        self.assertEqual(f(SimpleNamespace(plan_rm=None)), "100")
        self.assertEqual(f(None), "100")

    def test_env_override_runs_every_step(self):
        vf = os.path.join(self.tmp, "val.json")
        Path(vf).write_text(json.dumps({"https://u/0": {"carousel_id": "0"}}))
        os.environ["RL_VAL_CASES_FILE"] = vf
        os.environ["RL_VAL_EVERY"] = "1"
        seen = []

        def _fake_eval(*a, **k):
            seen.append(k["step"])
            return {}

        with mock.patch.object(val_eval, "eval_val_shard", side_effect=_fake_eval):
            self.loop(_Pol(), _args(max_steps=4), _healthy_noop)
        self.assertEqual(seen, [0, 1, 2, 3])


def _healthy_noop(trainer, chunk, step, *a, **kw):
    return {"step": step, "parse_fail_rate": 0.0, "unscored_rate": 0.0,
            "adv_spread": 3.0, "mean_reward": 0.01 * step,
            "fail_reward_used": -10.0, "step_seconds": 20.0,
            "sm_gpu0_mean": 60.0, "sm_gpu1_mean": 40.0, "_defer_write": True}


# ===========================================================================
# P0-3: run dir / resume cursor / run_id
# ===========================================================================
class P03RunNameTest(P01KlCoefDefaultTest):
    ENV = {"KL_COEF": None}

    def test_run_name_auto_timestamped(self):
        ns = self._parsed_args([])
        self.assertRegex(ns.run_name, r"^\d{8}_\d{6}$")

    def test_explicit_run_name_kept(self):
        ns = self._parsed_args(["--run-name", "myrun"])
        self.assertEqual(ns.run_name, "myrun")


class P03ResumeCursorTest(P01KlCoefDefaultTest):
    ENV = {"KL_COEF": None}

    def _adapter_dir(self, step):
        d = os.path.join(self.tmp, f"adapter_step{step:03d}")
        os.makedirs(d, exist_ok=True)
        Path(d, "adapter_config.json").write_text("{}")
        Path(d, "adapter_model.safetensors").write_text("x")
        return d

    def test_start_step_inferred_from_resume_from(self):
        d = self._adapter_dir(4)
        self.assertEqual(self._parsed_args(["--resume-from", d]).start_step, 5)

    def test_trailing_slash_ok(self):
        d = self._adapter_dir(12)
        self.assertEqual(
            self._parsed_args(["--resume-from", d + "/"]).start_step, 13)

    def test_explicit_start_step_wins(self):
        d = self._adapter_dir(4)
        ns = self._parsed_args(["--resume-from", d, "--start-step", "9"])
        self.assertEqual(ns.start_step, 9)

    def test_non_adapter_dir_starts_at_zero(self):
        d = os.path.join(self.tmp, "ckpt")
        os.makedirs(d, exist_ok=True)
        self.assertEqual(self._parsed_args(["--resume-from", d]).start_step, 0)

    def test_adapter_step_parser(self):
        f = train_planner_policy_step._adapter_step_from_path
        self.assertEqual(f("/x/adapter_step004"), 4)
        self.assertEqual(f("/x/adapter_step004/"), 4)
        self.assertEqual(f("/x/adapter_step000"), 0)
        self.assertIsNone(f("/x/checkpoint-3"))
        self.assertIsNone(f("/x/adapter_stepZZZ"))
        self.assertIsNone(f(None))


class R4AdapterSyncResumeTest(_Env):
    """R4: the first sync of a resumed run must load ``resume_from``.

    Treating ``step == start_step`` as "step-1 is already loaded" looked for an
    adapter that may live under another run dir (or be unavailable on a
    read-only peer rank) and crashed.  It has to load the resume adapter, then
    fall back to the normal "step-1 is loaded" path on the next step.
    """

    ENV = {"RL_ADAPTER_READONLY": None, "RL_ADAPTER_LOCAL_DIR": None}

    def _sync(self, resume_from, start_step):
        vr = mock.Mock()
        vr.sync_adapter.return_value = 0.01
        sync = vllm_backend.AdapterSync(
            mock.Mock(), vr, os.path.join(self.tmp, "run"),
            resume_from=resume_from, local_dir=os.path.join(self.tmp, "local"),
            start_step=start_step)
        return sync, vr

    def test_first_step_of_resumed_run_loads_resume_adapter(self):
        src = os.path.join(self.tmp, "adapter_step004")
        os.makedirs(src, exist_ok=True)
        sync, vr = self._sync(src, 5)
        sync(5)
        self.assertEqual(sync.last_detail["mode"], "resume")
        self.assertEqual(sync.last_detail["adapter"], src)
        vr.sync_adapter.assert_called_once_with(src, "step005")
        # the NEXT step returns to the normal "<step-1> is already loaded" path
        sync(6)
        self.assertEqual(sync.last_detail["mode"], "step")

    def test_step_zero_without_resume_uses_base(self):
        sync, vr = self._sync(None, 0)
        sync(0)
        self.assertEqual(sync.last_detail["mode"], "base")
        vr.use_base.assert_called_once()


class P03RunIdTest(_LoopCase):
    ENV = {"RL_VAL_CASES_FILE": None, "RL_VAL_EVERY": None}

    def test_every_row_carries_a_run_id_that_changes_per_process(self):
        rank_dir = os.path.join(self.tmp, "run")
        _h, rows1 = self.loop(_Pol(), _args(max_steps=3), _healthy_noop,
                              rank_dir=rank_dir)
        self.assertEqual(len(rows1), 3)             # first segment only
        self.assertEqual(len({r["run_id"] for r in rows1}), 1)
        self.assertTrue(all(r["run_id"] == rows1[0]["run_id"] for r in rows1))

        # A restart appends a SECOND segment: the file now holds both, each
        # row tagged with its own run_id, steps restarting at 0.
        _h, rows2 = self.loop(_Pol(), _args(max_steps=3), _healthy_noop,
                              rank_dir=rank_dir)
        self.assertEqual(len(rows2), 6)             # append-only history
        self.assertEqual([r["step"] for r in rows2], [0, 1, 2, 0, 1, 2])
        ids = {r["run_id"] for r in rows2}
        self.assertEqual(len(ids), 2)               # restart = new segment
        self.assertNotEqual(rows2[0]["run_id"], rows2[3]["run_id"])
        self.assertTrue(all(r["run_id"] == rows2[0]["run_id"] for r in rows2[:3]))
        self.assertTrue(all(r["run_id"] == rows2[3]["run_id"] for r in rows2[3:]))


class P03EntryResumePickTest(_Env):
    """RESUME=1 makes the PHASES branch forward the newest adapter."""

    ENV = {"RESUME": None}

    _BLOCK_RE = re.compile(
        r'    phase_args "\$OV" "\$STEPS" "\$RUN_NAME/\$TAG"\n'
        r'(?P<body>.*?)(?=    HEARTBEAT=off OVERLAP)', re.S)

    def _run_block(self, pdir):
        src = ENTRY.read_text()
        m = self._BLOCK_RE.search(src)
        self.assertIsNotNone(m, "PHASES branch block not found")
        script = textwrap.dedent(f"""
            set -u
            PLOG={os.path.join(self.tmp, 'plog')}
            PDIR={pdir}
            GPU_PLAN=0:policy,1-7:flux
            REP=7
            TAG=overlap0_steps10
            RUN_NAME=runit
            EXTRA_ARGS=()
            OV=0
            STEPS=10
            """) + m.group("body") + textwrap.dedent("""
            printf '%s\\n' "${EXTRA_ARGS[@]}"
            """)
        out = subprocess.run(["bash", "-c", script], capture_output=True,
                             text=True, check=True).stdout
        return out.splitlines()

    def _mk_adapter(self, pdir, step, sub="",
                    weights="adapter_model.safetensors", config=True):
        d = os.path.join(pdir, *([sub] if sub else []),
                         f"adapter_step{step:03d}")
        os.makedirs(d, exist_ok=True)
        if config:
            Path(d, "adapter_config.json").write_text("{}")
        if weights:
            Path(d, weights).write_text("x")
        return d

    def _mk_adapters(self, pdir, steps, sub=""):
        for s in steps:
            self._mk_adapter(pdir, s, sub=sub)

    def test_resume_1_picks_newest_adapter(self):
        pdir = os.path.join(self.tmp, "overlap0_steps10")
        self._mk_adapters(pdir, [2, 10, 4])
        os.environ["RESUME"] = "1"
        args = self._run_block(pdir)
        i = args.index("--resume-from")
        self.assertTrue(args[i + 1].endswith("adapter_step010"), args)
        self.assertTrue(os.path.isdir(args[i + 1]))

    def test_resume_1_skips_torn_adapter_and_falls_back(self):
        """A SIGKILL mid-save leaves a config-only step dir; resume must not
        pick it (load_resume_adapter would crash forever) -- use the newest
        COMPLETE adapter instead."""
        pdir = os.path.join(self.tmp, "overlap0_steps10")
        self._mk_adapter(pdir, 4)
        self._mk_adapter(pdir, 5, weights=None)          # torn: config only
        os.environ["RESUME"] = "1"
        args = self._run_block(pdir)
        i = args.index("--resume-from")
        self.assertTrue(args[i + 1].endswith("adapter_step004"), args)
        plog = Path(self.tmp, "plog").read_text()
        self.assertIn("skip incomplete adapter", plog)
        self.assertIn("adapter_step005", plog)

    def test_resume_1_all_torn_forwards_nothing(self):
        pdir = os.path.join(self.tmp, "overlap0_steps10")
        self._mk_adapter(pdir, 5, weights=None)
        self._mk_adapter(pdir, 6, config=False)          # weights, no config
        os.environ["RESUME"] = "1"
        args = self._run_block(pdir)
        self.assertNotIn("--resume-from", args)
        plog = Path(self.tmp, "plog").read_text()
        self.assertIn("none (no complete adapter_step*", plog)

    def test_resume_1_accepts_bin_weights(self):
        pdir = os.path.join(self.tmp, "overlap0_steps10")
        self._mk_adapter(pdir, 7, weights="adapter_model.bin")
        os.environ["RESUME"] = "1"
        args = self._run_block(pdir)
        i = args.index("--resume-from")
        self.assertTrue(args[i + 1].endswith("adapter_step007"), args)

    def test_resume_1_sees_local_dp_rank_dirs(self):
        pdir = os.path.join(self.tmp, "overlap0_steps10")
        self._mk_adapters(pdir, [3], sub="rank0")
        self._mk_adapters(pdir, [3], sub="rank1")
        os.environ["RESUME"] = "1"
        args = self._run_block(pdir)
        self.assertIn("--resume-from", args)

    def test_resume_0_forwards_nothing(self):
        pdir = os.path.join(self.tmp, "overlap0_steps10")
        self._mk_adapters(pdir, [2])
        args = self._run_block(pdir)
        self.assertNotIn("--resume-from", args)

    def test_resume_1_without_adapter_does_not_crash(self):
        pdir = os.path.join(self.tmp, "empty")
        os.makedirs(pdir)
        os.environ["RESUME"] = "1"
        args = self._run_block(pdir)
        self.assertNotIn("--resume-from", args)


# ===========================================================================
# P1-3: failed val plan scores at the reward path's fail floor, not 0.0
# ===========================================================================
class P13ValFailFloorTest(_Env):
    # 20261201: val_reward now uses the training floor (an all-failed group
    # lands on IMG_EMPTY_FLOOR, -25, exactly like run_step); the fixed
    # IMG_FAIL_REWARD scale lives on in the checkpoint-comparable
    # val_reward_abs.
    ENV = {"IMG_FAIL_REWARD": None, "RL_VAL_MAX_CASES": None,
           "IMG_GATE": "0", "IMG_EMPTY_FLOOR": None, "IMG_DYN_FLOOR": None}

    def test_image_path_failure_uses_fail_reward(self):
        roll = _ValImgRollout()
        summ = val_eval.eval_val_shard(
            _ValPolicy([_plan_json("方案" * 40)]), roll,
            [{"carousel_id": "0"}], step=0, group_size=2)
        self.assertEqual(summ["val_reward_abs"], -20.0)
        self.assertEqual(summ["val_reward"], -25.0)   # training empty floor
        self.assertIsNone(summ["val_score"])

    def test_env_floor_is_respected(self):
        os.environ["IMG_FAIL_REWARD"] = "-7.5"
        roll = _ValImgRollout()
        summ = val_eval.eval_val_shard(
            _ValPolicy([_plan_json("方案" * 40)]), roll,
            [{"carousel_id": "0"}], step=0, group_size=2)
        self.assertEqual(summ["val_reward_abs"], -7.5)

    def test_static_floor_rollback_matches_training(self):
        os.environ["IMG_FAIL_REWARD"] = "-7.5"
        os.environ["IMG_DYN_FLOOR"] = "0"
        roll = _ValImgRollout()
        summ = val_eval.eval_val_shard(
            _ValPolicy([_plan_json("方案" * 40)]), roll,
            [{"carousel_id": "0"}], step=0, group_size=2)
        self.assertEqual(summ["val_reward"], -7.5)


# ===========================================================================
# P1-4: single-node also prunes old rollout dirs
# ===========================================================================
class P14SingleNodePruneTest(_LoopCase):
    ENV = {"RL_VAL_CASES_FILE": None, "RL_VAL_EVERY": None}

    def test_step_000_is_pruned_on_single_node(self):
        rr = os.path.join(self.tmp, "rollout")
        for s in range(4):
            os.makedirs(os.path.join(rr, f"step_{s:03d}"))
        args = _args(max_steps=3, num_nodes=1, rollout_root=rr)
        self.loop(_Pol(), args, _healthy_noop)
        self.assertFalse(os.path.exists(os.path.join(rr, "step_000")))
        self.assertTrue(os.path.exists(os.path.join(rr, "step_001")))


# ===========================================================================
# P1-9: a non-finite CTR score never becomes a reward
# ===========================================================================
class P19NonFiniteScoreTest(_Env):
    ENV = {"SCORE_CLIP_DEVICE": None}

    def _engine(self):
        return rollout_mod.RolloutEngine(None, ctr_device="cuda:0",
                                         rollout_root=self.tmp)

    def _img(self):
        p = os.path.join(self.tmp, "img.png")
        Path(p).write_bytes(b"\x89PNG\r\n")
        return p

    def _score(self, value):
        eng = self._engine()
        rec = {"images": [self._img()], "errors": []}

        def fake_ctr(case, imgs, device=None):
            return {"score": value, "error": None}

        with mock.patch.object(rollout_mod.score_carousel, "score_ctr", fake_ctr):
            return eng.score_plan({"carousel_id": "c"}, rec)

    def test_nan_score_becomes_none(self):
        rec = self._score(float("nan"))
        self.assertIsNone(rec["score"])
        self.assertEqual(rec["reward"], 0.0)

    def test_inf_score_becomes_none(self):
        rec = self._score(float("inf"))
        self.assertIsNone(rec["score"])
        self.assertEqual(rec["reward"], 0.0)

    def test_finite_score_passes_through(self):
        rec = self._score(3.14159)
        self.assertAlmostEqual(rec["score"], 3.1416)
        self.assertAlmostEqual(rec["reward"], 3.14159)


if __name__ == "__main__":
    unittest.main()