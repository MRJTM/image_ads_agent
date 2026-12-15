#!/usr/bin/env python3
"""Regression tests for the img-ctr (image reward) P0/P1 fixes of 2026-11-28.

One test group per defect, each running the real production function and
replacing only the heavy model/GPU side with fakes:

  P0-2  image plans fail at IMG_FAIL_REWARD (-20), plan-rm keeps -10, and
        step_metrics records the floor it actually applied.
  P0-5  train mode refuses to read the held-out validation split as --cases.
  P1-1  SAVE_EVERY=10 writes adapter_step000/010/020 (not 009/019/029).
  P0-6  a FLUX replica is respawned after consecutive failures, capped by
        RL_FLUX_MAX_RESPAWN, then marked dead and skipped by the lease.
  P1-2  RL_REF_KL=1 actually yields a non-zero kl term (not a 0.0 placeholder).

Run:
    .venv/bin/python -m unittest code.agent.tests.test_imgctr_p0 -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest import mock

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
RL_DIR = os.path.join(REPO, "code", "agent")

import torch  # noqa: E402
from code.agent.trainer import planner_policy_trainer  # noqa: E402
from code.agent.eval import metrics  # noqa: E402
from code.agent.inference import planner  # noqa: E402
from code.agent.inference import rollout as rollout_mod  # noqa: E402
from code.agent.train import train_planner_policy_step  # noqa: E402
from code.agent.trainer import scheduler  # noqa: E402


# ---------------------------------------------------------------------------
# P0-2  fail-reward floor per reward path
# ---------------------------------------------------------------------------
def _parse_fail_bundle(group_size: int = 2) -> dict:
    """A bundle whose every completion is unparseable plan text."""
    return {
        "inputs": {},
        "candidates": [],
        "samples": [
            {"text": "definitely not a plan", "token_ids": [1, 2],
             "old_logprobs": [0.0, 0.0]}
            for _ in range(group_size)
        ],
    }


class _FakeTrainer:
    """Only the surface run_step touches; no torch model at all."""

    def __init__(self, rollout=None):
        self.policy = object()
        self.rollout = rollout
        self.params: list = []
        self.max_grad_norm = 1.0
        self.loss_calls = 0

    def _case_loss(self, bundle, rewards, plan_oks, scale):
        self.loss_calls += 1
        return {"tokens": 2, "loss": 0.0, "ratio_mean": 1.0,
                "logprob_seconds": 0.0}


class TestFailRewardFloor(unittest.TestCase):
    def test_image_path_default_floor_is_minus_20(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IMG_FAIL_REWARD", None)
            got = scheduler.fail_reward_for(SimpleNamespace(plan_rm=None))
        self.assertEqual(got, -20.0)

    def test_plan_rm_path_keeps_minus_10(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PLAN_RM_FAIL_REWARD", None)
            got = scheduler.fail_reward_for(SimpleNamespace(plan_rm=object()))
        self.assertEqual(got, -10.0)

    def test_env_overrides_each_path_independently(self):
        env = {"IMG_FAIL_REWARD": "-33", "PLAN_RM_FAIL_REWARD": "-7"}
        with mock.patch.dict(os.environ, env, clear=False):
            self.assertEqual(scheduler.fail_reward_for(
                SimpleNamespace(plan_rm=None)), -33.0)
            self.assertEqual(scheduler.fail_reward_for(
                SimpleNamespace(plan_rm=object())), -7.0)

    def _run_step(self, rollout) -> dict:
        bundle = _parse_fail_bundle()
        with tempfile.TemporaryDirectory() as td:
            trainer = _FakeTrainer(rollout)
            trainer.out_dir = td
            with mock.patch.object(scheduler, "_sample_group",
                                   return_value=([bundle], 0.0)):
                return scheduler.run_step(
                    trainer, [{"carousel_id": "c1"}], step=0, group_size=2,
                    imgs_per_plan=1, overlap=False, case_batch=1)

    def test_run_step_records_image_floor(self):
        rollout = SimpleNamespace(plan_rm=None, n_replicas=1)
        # B1 Fix #2: the image path now applies a group-dynamic floor.  An
        # all-parse-fail group has no legit plan, so it would land on
        # IMG_EMPTY_FLOOR (-25); roll the dynamic floor back to assert the
        # original static -20 behaviour this test documents.
        with mock.patch.dict(os.environ, {"IMG_FAIL_REWARD": "-20.0",
                                          "IMG_DYN_FLOOR": "0"},
                             clear=False):
            st = self._run_step(rollout)
        self.assertEqual(st["fail_reward_used"], -20.0)
        self.assertEqual(st["rewards"], [-20.0, -20.0])
        self.assertEqual(st["mean_reward"], -20.0)

    def test_run_step_records_plan_floor(self):
        rollout = SimpleNamespace(plan_rm=object(), n_replicas=1)
        with mock.patch.dict(os.environ, {"PLAN_RM_FAIL_REWARD": "-10.0"},
                             clear=False):
            st = self._run_step(rollout)
        self.assertEqual(st["fail_reward_used"], -10.0)
        self.assertEqual(st["rewards"], [-10.0, -10.0])

    def test_plan_rm_step_row_has_no_img_fail_rate(self):
        # The plan-rm step row must stay field-for-field identical: the new
        # image-path metric is written by the image branch only.
        rollout = SimpleNamespace(plan_rm=object(), n_replicas=1)
        with mock.patch.dict(os.environ, {"PLAN_RM_FAIL_REWARD": "-10.0"},
                             clear=False):
            st = self._run_step(rollout)
        self.assertNotIn("img_fail_rate", st)


# ---------------------------------------------------------------------------
# P0-2b  render/CTR failures must land on the fail floor (not 0.0)
# ---------------------------------------------------------------------------
_VALID_PLAN_TEXT = json.dumps(
    {"plan": "中文计划：用参考图做主图", "imgs": {"img1": {"prompt": "a red car",
                                                         "ref": []}}},
    ensure_ascii=False)


def _ok_bundle(group_size: int = 2) -> dict:
    """A bundle whose every completion parses into a valid one-image plan."""
    return {
        "inputs": {},
        "candidates": [],
        "samples": [
            {"text": _VALID_PLAN_TEXT, "token_ids": [1, 2],
             "old_logprobs": [0.0, 0.0]}
            for _ in range(group_size)
        ],
    }


class _GenFlux:
    """FluxClient stand-in: writes a tiny image, or fails on demand."""

    def __init__(self, device: str = "cuda:1", behavior: str = "ok"):
        self.device = device
        self._dead = False
        self.respawns = 0
        self.behavior = behavior

    def generate(self, prompt, refs, out_path, seed):
        if self.behavior == "raise":
            raise RuntimeError("klein crashed")
        if self.behavior == "not_ok":
            return {"ok": False, "error": "safety filter"}
        with open(out_path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
        return {"ok": True}

    def respawn(self) -> bool:
        self.respawns += 1
        return True


def _ctr_ok(case, paths, device=None):
    return {"score": 3.5}


def _ctr_none(case, paths, device=None):
    return {"score": None, "error": "ctr model down"}


def _ctr_raise(case, paths, device=None):
    raise RuntimeError("ctr model exploded")


class TestImgFailFloor(unittest.TestCase):
    """The image path used to score a dead plan 0.0, which outranked 31.6% of
    the real plan distribution (median +2.66, p25 -1.07) and got reinforced."""

    def _run_step(self, behavior: str = "ok", ctr=None, group_size: int = 2,
                  env: dict | None = None) -> dict:
        bundle = _ok_bundle(group_size)
        # B1 Fix #2/#3/#4 roll back to the pre-fix behaviour here: static
        # floor, and no pre-render / relevance gate, so these tests keep
        # asserting exactly what they did before (the new gates have their own
        # test classes below).
        base_env = {"IMG_FAIL_REWARD": "-20.0", "IMG_DYN_FLOOR": "0",
                    "IMG_GATE": "0", "IMG_REL_GATE": "0"}
        if env:
            base_env.update(env)
        with tempfile.TemporaryDirectory() as td:
            engine = rollout_mod.RolloutEngine(
                flux=None, flux_clients=[_GenFlux(behavior=behavior)],
                rollout_root=os.path.join(td, "rollout"))
            trainer = _FakeTrainer(engine)
            trainer.out_dir = td
            with mock.patch.dict(os.environ, base_env,
                                 clear=False), \
                    mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                      ctr or _ctr_ok), \
                    mock.patch.object(scheduler, "_sample_group",
                                      return_value=([bundle], 0.0)):
                return scheduler.run_step(
                    trainer, [{"carousel_id": "c1"}], step=0,
                    group_size=group_size, imgs_per_plan=1, overlap=False,
                    case_batch=1)

    def test_render_failure_takes_img_floor(self):
        # generate() raises -> no image file -> no valid image -> score None
        st = self._run_step(behavior="raise")
        self.assertEqual(st["rewards"], [-20.0, -20.0])
        self.assertEqual(st["fail_reward_used"], -20.0)

    def test_no_image_generated_takes_img_floor(self):
        # worker answers ok=false (safety filter) -> no scorable image
        st = self._run_step(behavior="not_ok")
        self.assertEqual(st["rewards"], [-20.0, -20.0])

    def test_ctr_none_takes_img_floor(self):
        st = self._run_step(ctr=_ctr_none)
        self.assertEqual(st["rewards"], [-20.0, -20.0])

    def test_ctr_exception_takes_img_floor(self):
        st = self._run_step(ctr=_ctr_raise)
        self.assertEqual(st["rewards"], [-20.0, -20.0])

    def test_all_failed_group_reports_img_fail_rate_one(self):
        st = self._run_step(behavior="raise")
        self.assertEqual(st["img_fail_rate"], 1.0)
        # parse_fail_rate stays 0: a render failure still parses, which is
        # exactly why the old breaker never fired.
        self.assertEqual(st["parse_fail_rate"], 0.0)

    def test_healthy_step_keeps_real_score_and_zero_fail_rate(self):
        st = self._run_step(ctr=_ctr_ok)
        self.assertEqual(st["rewards"], [3.5, 3.5])
        self.assertEqual(st["img_fail_rate"], 0.0)

    def test_img_fail_reward_zero_reproduces_old_behaviour(self):
        # Escape hatch for the old behaviour: an explicit 0 floor must give
        # exactly the pre-fix 0.0, and must not touch anything else.
        st = self._run_step(ctr=_ctr_none, env={"IMG_FAIL_REWARD": "0.0"})
        self.assertEqual(st["fail_reward_used"], 0.0)
        self.assertEqual(st["rewards"], [0.0, 0.0])


class TestImgDegenerateBreaker(unittest.TestCase):
    """The image path must be visible to the circuit breaker."""

    def test_img_fail_rate_half_trips_breaker(self):
        m = {"parse_fail_rate": 0.0, "adv_spread": 0.3, "img_fail_rate": 0.5}
        self.assertTrue(train_planner_policy_step.is_degenerate_step(m, -20.0))

    def test_img_collapsed_advantage_trips_breaker(self):
        m = {"parse_fail_rate": 0.0, "adv_spread": 0.0, "img_fail_rate": 0.1}
        self.assertTrue(train_planner_policy_step.is_degenerate_step(m, -20.0))

    def test_img_healthy_step_does_not_trip(self):
        m = {"parse_fail_rate": 0.0, "adv_spread": 0.3, "img_fail_rate": 0.1}
        self.assertFalse(train_planner_policy_step.is_degenerate_step(m, -20.0))

    def test_plan_rm_row_without_img_field_is_unchanged(self):
        dead = {"parse_fail_rate": 1.0, "adv_spread": 0.0, "unscored_rate": 1.0}
        live = {"parse_fail_rate": 0.0, "adv_spread": 0.9, "unscored_rate": 0.1}
        self.assertTrue(train_planner_policy_step.is_degenerate_step(dead, -10.0))
        self.assertFalse(train_planner_policy_step.is_degenerate_step(live, -10.0))


# ---------------------------------------------------------------------------
# P0-5  never train on the held-out validation split
# ---------------------------------------------------------------------------
class TestValSplitGuard(unittest.TestCase):
    def _write_cases(self, root: str, sub: str) -> str:
        d = os.path.join(root, sub)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "cases.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"c1": {"carousel_id": "c1"}}, f)
        return path

    def test_train_mode_rejects_image_gen_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_cases(td, "image_gen_baseline")
            with mock.patch.dict(os.environ, {"ALLOW_VAL_TRAIN": ""},
                                 clear=False):
                with self.assertRaises(SystemExit):
                    train_planner_policy_step.select_cases(path, 0, 0, mode="train")

    def test_train_mode_rejects_planner_default_val_path(self):
        with mock.patch.dict(os.environ, {"ALLOW_VAL_TRAIN": ""}):
            with self.assertRaises(SystemExit):
                train_planner_policy_step.select_cases(train_planner_policy_step.planner.DEFAULT_CASES, 0, 0,
                                       mode="train")

    def test_allow_val_train_opt_in(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_cases(td, "image_gen_baseline")
            with mock.patch.dict(os.environ, {"ALLOW_VAL_TRAIN": "1"},
                                 clear=False):
                rows = train_planner_policy_step.select_cases(path, 0, 0, mode="train")
        self.assertEqual([c["carousel_id"] for c in rows], ["c1"])

    def test_normal_train_file_is_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_cases(td, "train_split")
            with mock.patch.dict(os.environ, {"ALLOW_VAL_TRAIN": ""},
                                 clear=False):
                rows = train_planner_policy_step.select_cases(path, 0, 0, mode="train")
        self.assertEqual(len(rows), 1)


# ---------------------------------------------------------------------------
# P1-1  save cadence: SAVE_EVERY=10 -> steps 0/10/20
# ---------------------------------------------------------------------------
class _FakePolicy:
    def __init__(self):
        self.saved: list = []

    def lora_norm(self) -> float:
        return 1.0

    def save_adapter(self, path: str) -> None:
        self.saved.append(os.path.basename(path))


class TestSaveCadence(unittest.TestCase):
    def test_save_every_10_writes_steps_0_10_20(self):
        policy = _FakePolicy()
        args = SimpleNamespace(
            node_rank=0, num_nodes=1, cases_per_step=1, max_steps=25,
            sync_every=0, lr=1e-6, eps=0.2, kl_coef=0.0, group_size=2,
            imgs_per_plan=1, temperature=1.0, top_p=0.95, seed=None,
            overlap=False, case_batch=1, policy_batch=None, save_every=10,
            cases="<test>", rollout_root="/tmp/nonexistent")

        def fake_run_step(trainer, chunk, step, *a, **kw):
            return {"parse_fail_rate": 0.0, "mean_reward": 1.0,
                    "fail_reward_used": -20.0}

        class _FakeTrainerCls:
            def __init__(self, *a, **kw):
                pass

            @staticmethod
            def format_metrics(m):
                return "metrics"

        cases = [{"carousel_id": f"c{i}"} for i in range(30)]
        # The fake policy never learns (lora_norm constant, flat reward):
        # the F5 no-learning breaker would rightly stop it at step 14, so it
        # is disabled here -- this test is only about the save cadence.
        with tempfile.TemporaryDirectory() as td, mock.patch.object(
                train_planner_policy_step.grpo_mod, "GRPOTrainer", _FakeTrainerCls), \
                mock.patch.object(train_planner_policy_step.sched_mod, "run_step",
                                  side_effect=fake_run_step), \
                mock.patch.dict(os.environ, {"RL_UTIL_PATIENCE": "0"}):
            hist = train_planner_policy_step.run_multinode(policy, None, cases,
                                           out_dir=td, rank_dir=td, args=args)
        self.assertEqual(len(hist), 25)
        self.assertEqual(policy.saved,
                         ["adapter_step000", "adapter_step010",
                          "adapter_step020"])


# ---------------------------------------------------------------------------
# P0-6  FLUX replica respawn + cap
# ---------------------------------------------------------------------------
class _FakeFlux:
    def __init__(self, device: str = "cuda:1", respawn_ok: bool = True):
        self.device = device
        self.respawns = 0
        self._dead = False
        self.respawn_ok = respawn_ok
        self.respawn_calls = 0

    def respawn(self) -> bool:
        self.respawn_calls += 1
        self.respawns += 1
        if not self.respawn_ok:
            self._dead = True
        return self.respawn_ok


class TestFluxRespawn(unittest.TestCase):
    def _engine(self, clients):
        return rollout_mod.RolloutEngine(flux=None, flux_clients=clients)

    def test_respawn_after_consecutive_failures_is_capped(self):
        env = {"RL_FLUX_CONSECUTIVE_FAILS": "2", "RL_FLUX_MAX_RESPAWN": "2"}
        client = _FakeFlux()
        engine = self._engine([client])
        with mock.patch.dict(os.environ, env, clear=False):
            engine._note_replica(0, False)      # 1 failure -> tolerated
            self.assertEqual(client.respawn_calls, 0)
            engine._note_replica(0, False)      # 2 in a row -> respawn #1
            self.assertEqual(client.respawn_calls, 1)
            self.assertEqual(engine._stats[0]["respawns"], 1)
            engine._note_replica(0, True)       # success resets the streak
            self.assertEqual(engine._stats[0]["consecutive_failures"], 0)
            engine._note_replica(0, False)
            engine._note_replica(0, False)      # -> respawn #2 (at cap)
            self.assertEqual(client.respawn_calls, 2)
            engine._note_replica(0, False)
            engine._note_replica(0, False)      # cap reached -> dead, no #3
            self.assertEqual(client.respawn_calls, 2)
            self.assertTrue(client._dead)

    def test_dead_replica_is_skipped_by_lease(self):
        dead, live = _FakeFlux("cuda:1"), _FakeFlux("cuda:2")
        dead._dead = True
        engine = self._engine([dead, live])
        with engine._lease() as leased:
            self.assertIsNotNone(leased)
            self.assertIs(leased[1], live)

    def test_all_dead_yields_none_instead_of_blocking(self):
        a, b = _FakeFlux("cuda:1"), _FakeFlux("cuda:2")
        a._dead = b._dead = True
        engine = self._engine([a, b])
        with engine._lease() as leased:
            self.assertIsNone(leased)


# ---------------------------------------------------------------------------
# P1-2  RL_REF_KL=1 must produce a non-zero kl term
# ---------------------------------------------------------------------------
class _KLPolicy:
    def __init__(self, ref_offset: float = -1.0):
        self.torch = torch
        self.device = "cpu"
        self.logprob_batch = True
        self.theta = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.ref_offset = float(ref_offset)
        self.ref_calls = 0

    def trainable_parameters(self):
        return [self.theta]

    def train(self):
        pass

    def eval(self):
        pass

    def completion_logprobs(self, inputs, token_ids):
        return self.theta[:len(token_ids)]

    def completion_logprobs_batch(self, inputs, token_ids_list):
        return [self.theta[:len(t)] for t in token_ids_list]

    def ref_completion_logprobs(self, inputs, token_ids):
        self.ref_calls += 1
        return torch.full((len(token_ids),), self.ref_offset)

    def ref_completion_logprobs_batch(self, inputs, token_ids_list):
        self.ref_calls += 1
        return [torch.full((len(t),), self.ref_offset) for t in token_ids_list]


class TestRefKLEnabled(unittest.TestCase):
    def test_ref_kl_one_gives_nonzero_kl(self):
        bundle = {
            "inputs": {"input_ids": torch.zeros((1, 2), dtype=torch.long)},
            "samples": [
                {"token_ids": [1, 2, 3], "old_logprobs": [0.0, 0.0, 0.0]},
                {"token_ids": [4, 5, 6], "old_logprobs": [0.0, 0.0, 0.0]},
            ],
        }
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"RL_REF_KL": "1"}):
            pol = _KLPolicy(ref_offset=-1.0)
            tr = planner_policy_trainer.GRPOTrainer(pol, None, td, lr=1e-3, kl_coef=0.1)
            metrics.install_ratio_tap()
            metrics._TAP.reset()
            res = tr._case_loss(bundle, [0.0, 0.0], [True, True], 1.0)
            tap = metrics._TAP.summary()
        self.assertEqual(pol.ref_calls, 1)
        expected_kl = float(torch.exp(torch.tensor(-1.0)).item())
        self.assertAlmostEqual(tap["kl"], expected_kl, places=4)
        self.assertGreater(tap["kl"], 0.0)
        self.assertAlmostEqual(res["loss"], 0.1 * expected_kl, places=5)


# ---------------------------------------------------------------------------
# B1 Fix #2  image-path group-dynamic floor
# ---------------------------------------------------------------------------
_LONG_PROMPT = (
    "A premium nine by sixteen vertical mobile advertising image of a modern "
    "red sports car parked on a clean concrete plaza at golden hour, soft "
    "natural daylight, shallow depth of field, crisp commercial photography, "
    "high detail, believable colour, generous negative space at the top for a "
    "short headline overlay, realistic materials and textures, correct "
    "proportions and reflections")
_SHORT_PROMPT = "a red car"


def _long_plan_text(prompt: str = _LONG_PROMPT) -> str:
    return json.dumps(
        {"plan": "中文计划：用参考图做主图",
         "imgs": {"img1": {"prompt": prompt, "ref": []}}},
        ensure_ascii=False)


def _bundle(texts) -> dict:
    return {"inputs": {}, "candidates": [],
            "samples": [{"text": t, "token_ids": [1, 2],
                         "old_logprobs": [0.0, 0.0]} for t in texts]}


def _ctr_score(value):
    def _fn(case, paths, device=None):
        return {"score": value}
    return _fn


class TestImgDynFloor(unittest.TestCase):
    """The image floor follows the group's legitimate plans so a dead plan can
    never outrank a real one (plan_rm F2 parity), with an empty-group fallback
    and a rollback switch."""

    def _run(self, texts, env=None, ctr=None) -> dict:
        bundle = _bundle(texts)
        base_env = {"IMG_GATE": "0", "IMG_REL_GATE": "0"}
        if env:
            base_env.update(env)
        with tempfile.TemporaryDirectory() as td:
            engine = rollout_mod.RolloutEngine(
                flux=None, flux_clients=[_GenFlux()],
                rollout_root=os.path.join(td, "rollout"))
            trainer = _FakeTrainer(engine)
            trainer.out_dir = td
            with mock.patch.dict(os.environ, base_env, clear=False), \
                    mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                      ctr or _ctr_score(5.0)), \
                    mock.patch.object(scheduler, "_sample_group",
                                      return_value=([bundle], 0.0)):
                return scheduler.run_step(
                    trainer, [{"carousel_id": "c1"}], step=0,
                    group_size=len(texts), imgs_per_plan=1, overlap=False,
                    case_batch=1)

    def test_legit_present_floor_is_min_minus_margin(self):
        st = self._run([_long_plan_text(), "definitely not a plan"])
        # legit plan scores 5.0; floor = 5.0 - 2.0 (IMG_FLOOR_MARGIN)
        self.assertEqual(st["rewards"], [5.0, 3.0])
        self.assertAlmostEqual(st["img_floor_min"], 3.0)
        self.assertAlmostEqual(st["img_floor_p50"], 3.0)

    def test_empty_group_falls_back_to_empty_floor(self):
        st = self._run(["definitely not a plan", "still not a plan"])
        self.assertEqual(st["rewards"], [-25.0, -25.0])
        self.assertAlmostEqual(st["img_floor_min"], -25.0)

    def test_rollback_restores_static_fail_reward(self):
        st = self._run([_long_plan_text(), "definitely not a plan"],
                       env={"IMG_DYN_FLOOR": "0", "IMG_FAIL_REWARD": "-20.0"})
        self.assertEqual(st["rewards"], [5.0, -20.0])

    def test_margin_env_moves_the_floor(self):
        st = self._run([_long_plan_text(), "definitely not a plan"],
                       env={"IMG_FLOOR_MARGIN": "1.0"})
        self.assertEqual(st["rewards"], [5.0, 4.0])


class TestImgGateIntegration(unittest.TestCase):
    def test_gate_reject_before_render_is_floored_and_counted(self):
        # g=0 renders and scores 5.0; g=1's prompt is too short -> rejected
        # before FLUX, floored at min(legit) - margin = 3.0, and counted.
        bundle = _bundle([_long_plan_text(), _long_plan_text(_SHORT_PROMPT)])
        env = {"IMG_GATE": "1", "IMG_REL_GATE": "0"}
        with tempfile.TemporaryDirectory() as td:
            engine = rollout_mod.RolloutEngine(
                flux=None, flux_clients=[_GenFlux()],
                rollout_root=os.path.join(td, "rollout"))
            trainer = _FakeTrainer(engine)
            trainer.out_dir = td
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                      _ctr_score(5.0)), \
                    mock.patch.object(scheduler, "_sample_group",
                                      return_value=([bundle], 0.0)):
                st = scheduler.run_step(
                    trainer, [{"carousel_id": "c1"}], step=0, group_size=2,
                    imgs_per_plan=1, overlap=False, case_batch=1)
        self.assertEqual(st["rewards"], [5.0, 3.0])
        self.assertEqual(st["gate_fail_n"], 1)
        self.assertAlmostEqual(st["gate_fail_rate"], 0.5)


# ---------------------------------------------------------------------------
# B1 Fix #3  pre-render image gate: four reject types + pass
# ---------------------------------------------------------------------------
class TestImgGateReason(unittest.TestCase):
    @staticmethod
    def _case(price=None) -> dict:
        return {"carousel_id": "c1",
                "product": ({} if price is None else {"price": price})}

    @staticmethod
    def _plan(prompt: str, ref=None) -> dict:
        return {"plan": "中文", "imgs": {"img1": {"prompt": prompt,
                                                  "ref": ref or []}}}

    def test_clean_plan_passes(self):
        self.assertIsNone(scheduler.img_gate_reason(
            self._plan(_LONG_PROMPT, ref=["R0"]), self._case("$99"), 1))

    def test_reject_non_english(self):
        prompt = ("一件红色跑车停在广场上" * 4
                  + " a red sports car parked on a plaza with soft light")
        reason = scheduler.img_gate_reason(self._plan(prompt), self._case(), 0)
        self.assertIsNotNone(reason)
        self.assertIn("non-English", reason)

    def test_reject_too_few_words(self):
        reason = scheduler.img_gate_reason(
            self._plan(_SHORT_PROMPT), self._case(), 0)
        self.assertIsNotNone(reason)
        self.assertIn("words <", reason)

    def test_reject_too_many_words(self):
        prompt = " ".join(["car"] * 260)
        reason = scheduler.img_gate_reason(self._plan(prompt), self._case(), 0)
        self.assertIsNotNone(reason)
        self.assertIn("words >", reason)

    def test_reject_price_when_product_price_empty(self):
        prompt = _LONG_PROMPT + " now 50% off this week only"
        reason = scheduler.img_gate_reason(self._plan(prompt), self._case(), 0)
        self.assertIsNotNone(reason)
        self.assertIn("price", reason)

    def test_price_allowed_when_product_has_price(self):
        prompt = _LONG_PROMPT + " available now for $99 only"
        self.assertIsNone(scheduler.img_gate_reason(
            self._plan(prompt), self._case("$99"), 0))

    def test_reject_all_empty_refs_with_candidates(self):
        reason = scheduler.img_gate_reason(
            self._plan(_LONG_PROMPT, ref=[]), self._case("$99"), 3)
        self.assertIsNotNone(reason)
        self.assertIn("ref=[]", reason)

    def test_reject_non_dict_plan(self):
        self.assertIn("no plan", scheduler.img_gate_reason(None, self._case()))

    def test_env_toggle(self):
        with mock.patch.dict(os.environ, {"IMG_GATE": "0"}):
            self.assertFalse(scheduler._img_gate_enabled())
        with mock.patch.dict(os.environ, {"IMG_GATE": "1"}):
            self.assertTrue(scheduler._img_gate_enabled())


# ---------------------------------------------------------------------------
# B1 Fix #4  relevance hard gate
# ---------------------------------------------------------------------------
class TestRelevanceGate(unittest.TestCase):
    @staticmethod
    def _img(td: str) -> str:
        p = os.path.join(td, "a.png")
        with open(p, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
        return p

    def test_low_relevance_fails_high_and_mid_pass(self):
        with tempfile.TemporaryDirectory() as td:
            rec = {"images": [self._img(td)]}
            self.assertFalse(scheduler.plan_relevance_pass(
                lambda c, p: {"label": "低相关"}, {}, rec))
            self.assertTrue(scheduler.plan_relevance_pass(
                lambda c, p: {"label": "高相关"}, {}, rec))
            self.assertTrue(scheduler.plan_relevance_pass(
                lambda c, p: {"label": "中相关"}, {}, rec))

    def test_model_error_and_exception_count_as_pass(self):
        with tempfile.TemporaryDirectory() as td:
            rec = {"images": [self._img(td)]}
            self.assertTrue(scheduler.plan_relevance_pass(
                lambda c, p: {"error": "model down"}, {}, rec))

            def _boom(c, p):
                raise RuntimeError("clip exploded")

            self.assertTrue(scheduler.plan_relevance_pass(_boom, {}, rec))

    def test_no_renderable_image_counts_as_pass(self):
        rec = {"images": ["/nonexistent/x.png"]}
        self.assertTrue(scheduler.plan_relevance_pass(
            lambda c, p: {"label": "低相关"}, {}, rec))

    def test_env_toggle(self):
        with mock.patch.dict(os.environ, {"IMG_REL_GATE": "0"}):
            self.assertFalse(scheduler._img_rel_gate_enabled())
        with mock.patch.dict(os.environ, {"IMG_REL_GATE": "1"}):
            self.assertTrue(scheduler._img_rel_gate_enabled())

    def test_low_relevance_plan_is_capped_just_above_floor(self):
        # Both plans render and score 5.0; the second is 低相关 -> floored at
        # group_floor + 0.5 so it can never outrank the legit plan.
        labels = iter([{"label": "高相关"}, {"label": "低相关"}])
        fake_rel = lambda c, p: next(labels)  # noqa: E731
        bundle = _bundle([_long_plan_text(), _long_plan_text()])
        env = {"IMG_GATE": "0", "IMG_REL_GATE": "1"}
        with tempfile.TemporaryDirectory() as td:
            engine = rollout_mod.RolloutEngine(
                flux=None, flux_clients=[_GenFlux()],
                rollout_root=os.path.join(td, "rollout"))
            trainer = _FakeTrainer(engine)
            trainer.out_dir = td
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                      _ctr_score(5.0)), \
                    mock.patch.object(scheduler, "_relevance_fn",
                                      return_value=fake_rel), \
                    mock.patch.object(scheduler, "_sample_group",
                                      return_value=([bundle], 0.0)):
                st = scheduler.run_step(
                    trainer, [{"carousel_id": "c1"}], step=0, group_size=2,
                    imgs_per_plan=1, overlap=False, case_batch=1)
        self.assertEqual(st["rewards"], [5.0, 3.5])
        self.assertEqual(st["rel_reject_n"], 1)


# ---------------------------------------------------------------------------
# B1 Fix #5  PLAN_MAX_IMGS cap (default 2, env restores 3)
# ---------------------------------------------------------------------------
class TestPlanMaxImgs(unittest.TestCase):
    @staticmethod
    def _three_img_obj() -> dict:
        return {"plan": "中文计划",
                "imgs": {f"img{i}": {"prompt": "a red car", "ref": []}
                         for i in (1, 2, 3)}}

    def test_default_cap_is_two(self):
        self.assertEqual(planner.MAX_IMGS, 2)
        self.assertIn("img1, img2", planner.SYSTEM_PROMPT)
        self.assertNotIn("img3", planner.SYSTEM_PROMPT)

    def test_validate_plan_rejects_three_images(self):
        plan, errs = planner.validate_plan(self._three_img_obj(), [])
        self.assertIsNone(plan)
        self.assertTrue(any("at most 2 images" in e for e in errs), errs)

    def test_env_restores_three_images(self):
        import importlib
        with mock.patch.dict(os.environ, {"PLAN_MAX_IMGS": "3"}, clear=False):
            m = importlib.reload(planner)
            try:
                self.assertEqual(m.MAX_IMGS, 3)
                self.assertIn("img3", m.SYSTEM_PROMPT)
                plan, errs = m.validate_plan(self._three_img_obj(), [])
                self.assertIsNotNone(plan, errs)
                self.assertEqual(sorted(plan["imgs"]),
                                 ["img1", "img2", "img3"])
            finally:
                os.environ.pop("PLAN_MAX_IMGS", None)
                importlib.reload(m)
        self.assertEqual(planner.MAX_IMGS, 2)


if __name__ == "__main__":
    unittest.main()