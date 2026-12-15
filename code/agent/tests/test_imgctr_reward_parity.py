#!/usr/bin/env python3
"""20261201 修复img-ctr_reward口径: train/val reward parity + render/gate fixes.

CPU only.  Real ``RolloutEngine`` / ``scheduler.run_step`` /
``val_eval._eval_val_shard``; only FLUX, CTR, the relevance model and the
policy sampler are fakes.

  * One case, six samples: normal / low-relevance / render failure / partial
    render / pre-render gate failure / parse failure.  Training rewards and
    validation rewards must match row by row, and so must img_fail_rate.
  * A stale PNG at the target path never earns a reward.
  * The relevance gate fails fast (default) or degrades visibly + RunGuard
    stops; the readiness probe catches an unavailable gate.
  * vLLM prompt mismatch / truncated logprobs / missing token ids stop the
    run (VLLM_STRICT=1) and the violation is latched.

Run:
    .venv/bin/python -m unittest code.agent.tests.test_imgctr_reward_parity -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
RL_DIR = os.path.join(REPO, "code", "agent")

from code.agent.inference import rollout as rollout_mod  # noqa: E402
from code.agent.train import train_planner_policy_step  # noqa: E402
from code.agent.trainer import scheduler  # noqa: E402
from code.agent.eval import val_eval  # noqa: E402
from code.agent.inference import vllm_backend  # noqa: E402

_WORDS = (
    "premium vertical mobile advertising image of a modern red sports car "
    "parked on a clean concrete plaza at golden hour with soft natural "
    "daylight shallow depth of field crisp commercial photography high detail")


def _prompt(tag: str) -> str:
    # >= 25 English words, no CJK, no price words: passes IMG_GATE.
    return f"{tag} {_WORDS}"


def _plan_text(tag: str) -> str:
    return json.dumps(
        {"plan": "中文计划：用参考图做主图",
         "imgs": {"img1": {"prompt": _prompt(tag), "ref": []},
                  "img2": {"prompt": _prompt(tag), "ref": []}}},
        ensure_ascii=False)


# plan index -> tag that drives the fakes
TAGS = ["NORMAL", "LOWREL", "FAILALL", "FAILSECOND"]
TEXTS = [_plan_text(t) for t in TAGS] + [
    json.dumps({"plan": "中文计划", "imgs": {
        "img1": {"prompt": "too short", "ref": []}}}, ensure_ascii=False),
    "definitely not a plan",
]
G = len(TEXTS)
CTR_BY_PLAN = {0: 5.0, 1: 6.0, 2: 9.0, 3: 9.0}  # 2/3 must never be scored


def _bundle() -> dict:
    return {"inputs": {}, "candidates": [], "prompt_len": 4,
            "samples": [{"text": t, "token_ids": [1, 2],
                         "old_logprobs": [0.0, 0.0]} for t in TEXTS]}


def _plan_idx_of(path: str) -> int:
    for part in path.split(os.sep):
        if part.startswith("p") and "_" in part and part[1:3].isdigit():
            return int(part[1:3])
    raise AssertionError(f"no plan dir in {path}")


class _TagFlux:
    """FluxClient stand-in whose behaviour is driven by the prompt tag."""

    def __init__(self, device: str = "cuda:1"):
        self.device = device
        self._dead = False
        self.respawns = 0

    def generate(self, prompt, refs, out_path, seed):
        tag = prompt.split()[0]
        is_second = out_path.endswith("img2.png")
        if tag == "FAILALL" or (tag == "FAILSECOND" and is_second):
            return {"ok": False, "error": "safety filter"}
        with open(out_path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
        return {"ok": True}

    def respawn(self) -> bool:
        self.respawns += 1
        return True


def _fake_ctr(case, paths, device=None):
    idx = {_plan_idx_of(p) for p in paths}
    assert len(idx) == 1, paths
    return {"score": CTR_BY_PLAN[idx.pop()]}


def _fake_rel(case, paths):
    return {"label": "低相关" if _plan_idx_of(paths[0]) == 1 else "高相关",
            "score": 0.5}


class _FakeTrainer:
    def __init__(self, rollout, out_dir):
        self.policy = object()
        self.rollout = rollout
        self.params: list = []
        self.max_grad_norm = 1.0
        self.out_dir = out_dir

    def _case_loss(self, bundle, rewards, plan_oks, scale):
        return {"tokens": 2, "loss": 0.0, "ratio_mean": 1.0,
                "logprob_seconds": 0.0}


class _FakePolicy:
    def sample(self, case, group_size=4, temperature=1.0, top_p=0.95,
               seed=None, batch_size=None):
        return _bundle()


BASE_ENV = {"IMG_GATE": "1", "IMG_REL_GATE": "1", "IMG_DYN_FLOOR": "1",
            "IMG_FLOOR_MARGIN": "2.0", "IMG_REQUIRE_ALL": "1",
            "IMG_REL_GATE_ON_ERROR": "fail", "RL_VAL_MAX_CASES": "0",
            "ASYNC_ROLLOUT": "0"}
CASE = {"carousel_id": "c1", "query": "red car"}


def _engine(td: str) -> rollout_mod.RolloutEngine:
    return rollout_mod.RolloutEngine(
        flux=None, flux_clients=[_TagFlux()],
        rollout_root=os.path.join(td, "rollout"))


def _train(td: str, rel=_fake_rel, env=None) -> dict:
    engine = _engine(td)
    trainer = _FakeTrainer(engine, td)
    e = dict(BASE_ENV)
    e.update(env or {})
    with mock.patch.dict(os.environ, e, clear=False), \
            mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                              _fake_ctr), \
            mock.patch.object(scheduler, "_relevance_fn", return_value=rel), \
            mock.patch.object(scheduler, "_sample_group",
                              return_value=([_bundle()], 0.0)):
        return scheduler.run_step(trainer, [CASE], step=0, group_size=G,
                                  imgs_per_plan=2, overlap=False,
                                  case_batch=1)


def _val(td: str, rel=_fake_rel, env=None):
    engine = _engine(td)
    rows: list = []
    e = dict(BASE_ENV)
    e.update(env or {})
    with mock.patch.dict(os.environ, e, clear=False), \
            mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                              _fake_ctr), \
            mock.patch.object(scheduler, "_relevance_fn", return_value=rel):
        res = val_eval._eval_val_shard(_FakePolicy(), engine, [CASE], step=0,
                                       group_size=G, imgs_per_plan=2,
                                       rows_out=rows)
    return res, rows


class TrainValParityTest(unittest.TestCase):
    EXPECTED = [5.0, 3.5, 3.0, 3.0, 3.0, 3.0]
    STATUSES = ["ok", "rel_fail", "render_fail", "render_partial",
                "gate_fail", "parse_fail"]

    def test_train_rewards_per_sample(self):
        with tempfile.TemporaryDirectory() as td:
            st = _train(td)
        # legit = {plan0: 5.0}; floor = 5.0 - 2.0 = 3.0; 低相关 = floor + 0.5
        self.assertEqual(st["rewards"], self.EXPECTED)
        self.assertEqual(st["img_fail_rate"], round(2 / G, 4))
        self.assertEqual(st["img_partial_n"], 1)
        self.assertEqual(st["rel_reject_n"], 1)
        self.assertEqual(st["rel_gate_active"], 1)
        self.assertEqual(st["rel_error_rate"], 0.0)
        self.assertEqual(st["gate_fail_n"], 1)

    def test_val_matches_train_row_by_row(self):
        with tempfile.TemporaryDirectory() as td:
            st = _train(td)
        with tempfile.TemporaryDirectory() as td:
            res, rows = _val(td)
        rows = sorted(rows, key=lambda r: r["plan_idx"])
        self.assertEqual([r["plan_idx"] for r in rows], list(range(G)))
        self.assertEqual([r["reward"] for r in rows], st["rewards"])
        self.assertEqual([r["status"] for r in rows], self.STATUSES)
        # raw CTR kept only for actually-scored complete renders
        self.assertEqual([r["raw_score"] for r in rows],
                         [5.0, 6.0, None, None, None, None])
        self.assertEqual([r["rel_pass"] for r in rows],
                         [True, False, None, None, None, None])
        self.assertTrue(all(r["floor"] == 3.0 for r in rows))
        self.assertAlmostEqual(res["val_reward"],
                               round(sum(st["rewards"]) / G, 4))
        self.assertEqual(res["val_score"], 5.5)       # raw CTR mean
        self.assertEqual(res["val_img_fail_rate"], st["img_fail_rate"])
        self.assertEqual(res["val_img_partial_n"], 1)
        self.assertEqual(res["val_rel_pass_rate"], 0.5)
        self.assertEqual(res["val_rel_gate_active"], 1)
        self.assertEqual(res["val_floor_mean"], 3.0)
        self.assertEqual(res["val_img_gate_fail_rate"], round(1 / G, 4))

    def test_val_baseline_records_real_rel_pass(self):
        with tempfile.TemporaryDirectory() as td:
            engine = _engine(td)
            with mock.patch.dict(os.environ, BASE_ENV, clear=False), \
                    mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                      _fake_ctr), \
                    mock.patch.object(scheduler, "_relevance_fn",
                                      return_value=_fake_rel):
                val_eval._eval_val_shard(_FakePolicy(), engine, [CASE],
                                         step=0, group_size=G,
                                         imgs_per_plan=2, out_dir=td)
            with open(os.path.join(td, "val_base_cases.json")) as f:
                base = json.load(f)
        self.assertEqual(base["c1"]["rel_pass"], 0.5)

    def test_pure_assignment_is_deterministic(self):
        recs = {0: {"score": 5.0, "reward": 5.0, "rel_pass": True},
                1: {"score": 6.0, "reward": 6.0, "rel_pass": False},
                2: {"score": None, "reward": 0.0},
                3: {"score": None, "reward": 0.0, "render_partial": True}}
        with mock.patch.dict(os.environ, BASE_ENV, clear=False):
            a, fa = scheduler.assign_img_group_rewards(
                G, [True] * 5 + [False], {4: "gate"}, recs, -20.0)
            b, fb = scheduler.assign_img_group_rewards(
                G, [True] * 5 + [False], {4: "gate"}, recs, -20.0)
        self.assertEqual(a, b)
        self.assertEqual(fa, 3.0)
        self.assertEqual([o["reward"] for o in a], self.EXPECTED)
        self.assertEqual([o["status"] for o in a], self.STATUSES)


class RenderIntegrityTest(unittest.TestCase):
    def test_stale_png_never_scored(self):
        """A file left at the exact target path by an earlier render must not
        be scored when this render fails."""
        with tempfile.TemporaryDirectory() as td:
            engine = _engine(td)
            fixed = mock.Mock(hex="deadbeef00ff")
            stale_dir = os.path.join(td, "rollout", "step_000", "c1",
                                     "p02_deadbeef00")
            os.makedirs(stale_dir)
            for k in ("img1", "img2"):
                with open(os.path.join(stale_dir, f"{k}.png"), "wb") as f:
                    f.write(b"\x89PNG stale")
            plan = json.loads(TEXTS[2])     # FAILALL
            with mock.patch.object(rollout_mod.uuid, "uuid4",
                                   return_value=fixed), \
                    mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                      side_effect=AssertionError("scored")):
                rec = engine.run_plan(CASE, plan, step=0, plan_idx=2,
                                      imgs_per_plan=2)
            self.assertEqual(rec["render_dir"], stale_dir)
            self.assertFalse(os.path.exists(os.path.join(stale_dir, "img1.png")))
        self.assertIsNone(rec["score"])
        self.assertEqual(rec["render_status"], "none")

    def test_partial_render_is_not_scored(self):
        with tempfile.TemporaryDirectory() as td:
            engine = _engine(td)
            plan = json.loads(TEXTS[3])     # FAILSECOND
            with mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                   side_effect=AssertionError("scored")):
                rec = engine.run_plan(CASE, plan, step=0, plan_idx=3,
                                      imgs_per_plan=2)
        self.assertIsNone(rec["score"])
        self.assertTrue(rec["render_partial"])
        self.assertEqual((rec["render_ok_n"], rec["render_expected"]), (1, 2))

    def test_require_all_off_scores_only_fresh_ok_images(self):
        with tempfile.TemporaryDirectory() as td:
            engine = _engine(td)
            plan = json.loads(TEXTS[3])
            seen = []

            def _ctr(case, paths, device=None):
                seen.append(list(paths))
                return {"score": 1.0}

            with mock.patch.dict(os.environ, {"IMG_REQUIRE_ALL": "0"}), \
                    mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                      _ctr):
                rec = engine.run_plan(CASE, plan, step=0, plan_idx=3,
                                      imgs_per_plan=2)
        self.assertEqual(rec["score"], 1.0)
        self.assertEqual(len(seen[0]), 1)
        self.assertTrue(seen[0][0].endswith("img1.png"))

    def test_each_render_gets_its_own_dir(self):
        with tempfile.TemporaryDirectory() as td:
            engine = _engine(td)
            plan = json.loads(TEXTS[0])
            with mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                   _fake_ctr):
                a = engine.run_plan(CASE, plan, step=0, plan_idx=0)
                b = engine.run_plan(CASE, plan, step=0, plan_idx=0)
        self.assertNotEqual(a["render_dir"], b["render_dir"])
        self.assertTrue(a["render_dir"].startswith(
            os.path.join(td, "rollout", "step_000")))


class RelGateTest(unittest.TestCase):
    def test_error_fails_fast_in_train_and_val(self):
        bad = lambda c, p: {"error": "ckpt missing"}  # noqa: E731
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(scheduler.RelGateError):
                _train(td, rel=bad)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(scheduler.RelGateError):
                _val(td, rel=bad)

    def test_unavailable_fails_fast(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(scheduler.RelGateError):
                _train(td, rel=None)

    def test_degrade_is_visible_and_guard_stops(self):
        def boom(c, p):
            raise RuntimeError("clip exploded")

        env = {"IMG_REL_GATE_ON_ERROR": "degrade"}
        with tempfile.TemporaryDirectory() as td:
            st = _train(td, rel=boom, env=env)
        with tempfile.TemporaryDirectory() as td:
            res, rows = _val(td, rel=boom, env=env)
        # Degraded + IMG_REL_UNJUDGED=floor (default): unjudged renders are
        # NOT legit -> no legit plan left -> whole group on IMG_EMPTY_FLOOR.
        self.assertEqual(st["rewards"], [-25.0] * G)
        self.assertEqual([r["status"] for r in sorted(
            rows, key=lambda r: r["plan_idx"])][:2],
            ["rel_unjudged", "rel_unjudged"])
        self.assertEqual([r["reward"] for r in sorted(
            rows, key=lambda r: r["plan_idx"])], st["rewards"])
        self.assertEqual(st["rel_error_rate"], 1.0)
        self.assertEqual(res["val_rel_error_rate"], 1.0)
        self.assertIsNone(res["val_rel_pass_rate"])

        g = train_planner_policy_step.RunGuard(patience=2, warmup=0, min_sm=0,
                               slow_factor=0, lora_eps=0)
        self.assertIsNone(g.update(dict(st)))
        self.assertEqual(g.update(dict(st)), "rel_gate x2")

        with tempfile.TemporaryDirectory() as td:
            st2 = _train(td, rel=None, env=env)
        self.assertEqual(st2["rel_gate_active"], 0)

    def test_degrade_ctr_opt_in_is_fail_open(self):
        def boom(c, p):
            raise RuntimeError("clip exploded")

        env = {"IMG_REL_GATE_ON_ERROR": "degrade", "IMG_REL_UNJUDGED": "ctr"}
        with tempfile.TemporaryDirectory() as td:
            st = _train(td, rel=boom, env=env)
        self.assertEqual(st["rewards"], [5.0, 6.0, 3.0, 3.0, 3.0, 3.0])

    def test_stop_alias(self):
        with mock.patch.dict(os.environ, {"IMG_REL_GATE_ON_ERROR": "stop"}):
            self.assertEqual(scheduler.rel_gate_on_error(), "fail")

    def test_guard_ignores_rows_without_rel_fields(self):
        g = train_planner_policy_step.RunGuard(patience=1, warmup=0, min_sm=0, slow_factor=0,
                               lora_eps=0)
        self.assertIsNone(g.update({"mean_reward": 0.0}))   # plan-ctr row
        self.assertIsNone(g.update({"rel_gate_active": 1,
                                    "rel_error_rate": 0.0}))

    def test_readiness_probe(self):
        with mock.patch.dict(os.environ, {"IMG_REL_GATE": "1",
                                          "IMG_REL_GATE_ON_ERROR": "fail"}):
            with self.assertRaises(scheduler.RelGateError):
                scheduler.relevance_readiness_probe(lambda: None)
            ok = scheduler.relevance_readiness_probe(
                lambda: (lambda c, p: {"label": "中相关", "score": 0.5}))
            self.assertEqual(ok["rel_gate_active"], 1)
        with mock.patch.dict(os.environ, {"IMG_REL_GATE": "1",
                                          "IMG_REL_GATE_ON_ERROR": "degrade"}):
            st = scheduler.relevance_readiness_probe(
                lambda: (lambda c, p: {"error": "ckpt not found"}))
            self.assertEqual(st["rel_gate_active"], 0)
        with mock.patch.dict(os.environ, {"IMG_REL_GATE": "0"}):
            st = scheduler.relevance_readiness_probe(lambda: None)
            self.assertEqual(st["rel_probe"], "disabled")

    def test_probe_image_passes_real_valid_image(self):
        # smoke r3 (2026-12-01): a solid 64x64 PNG is 156 bytes and the real
        # score_carousel._valid_image (>=1024 bytes) rejected it, so the probe
        # failed on every launch.  Use the real validator, not a fake rel_fn.
        from code.reward import score_carousel  # noqa: E402
        with tempfile.TemporaryDirectory() as td:
            p = scheduler.write_rel_probe_image(os.path.join(td, "probe.png"))
            self.assertGreater(os.path.getsize(p), 1024)
            self.assertTrue(score_carousel._valid_image(p))
        seen = []

        def rel(case, paths):
            bad = [q for q in paths if not score_carousel._valid_image(q)]
            seen.extend(paths)
            if bad:
                return {"score": None, "label": None,
                        "error": f"invalid image(s): {bad}"}
            return {"score": 0.5, "label": "中相关"}
        with mock.patch.dict(os.environ, {"IMG_REL_GATE": "1",
                                          "IMG_REL_GATE_ON_ERROR": "fail"}):
            st = scheduler.relevance_readiness_probe(lambda: rel)
        self.assertEqual(st["rel_gate_active"], 1)
        self.assertEqual(len(seen), 1)

    def test_rel_gate_off_is_old_behaviour(self):
        with tempfile.TemporaryDirectory() as td:
            st = _train(td, rel=None, env={"IMG_REL_GATE": "0"})
        # No gate: plan1 is legit too -> floor = 5 - 2 = 3, plan1 keeps 6.0
        self.assertEqual(st["rewards"], [5.0, 6.0, 3.0, 3.0, 3.0, 3.0])
        self.assertNotIn("rel_gate_active", st)


class ValAbsRewardTest(unittest.TestCase):
    """Review P1-2: val_reward_abs must be comparable across checkpoints."""

    def test_more_failures_and_higher_legit_lowers_abs(self):
        # ckpt A: 4 legit plans at CTR 2.0.  ckpt B: 1 legit at 8.0 and three
        # render failures.  Under the dynamic floor B's shaped val_reward is
        # HIGHER (8, 6, 6, 6 -> 6.5 vs 2.0); val_reward_abs must go DOWN.
        good = _plan_text("NORMAL")
        bad = _plan_text("FAILALL")

        class _Pol:
            def __init__(self, texts):
                self.texts = texts

            def sample(self, case, group_size=4, **kw):
                return {"inputs": {}, "candidates": [],
                        "samples": [{"text": t, "token_ids": [1],
                                     "old_logprobs": [0.0]}
                                    for t in self.texts]}

        def run(texts, score):
            with tempfile.TemporaryDirectory() as td, \
                    mock.patch.dict(os.environ, BASE_ENV, clear=False), \
                    mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                      lambda c, p, device=None: {"score": score}), \
                    mock.patch.object(scheduler, "_relevance_fn",
                                      return_value=lambda c, p: {
                                          "label": "高相关"}):
                return val_eval._eval_val_shard(
                    _Pol(texts), _engine(td), [CASE], step=0, group_size=4,
                    imgs_per_plan=2)

        a = run([good] * 4, 2.0)
        b = run([good] + [bad] * 3, 8.0)
        self.assertGreater(b["val_reward"], a["val_reward"])   # the trap
        self.assertEqual(a["val_reward_abs"], 2.0)
        self.assertEqual(b["val_reward_abs"], (8.0 - 60.0) / 4)
        self.assertLess(b["val_reward_abs"], a["val_reward_abs"])
        self.assertEqual(a["val_raw_ctr_legit_mean"], 2.0)
        self.assertEqual(b["val_raw_ctr_legit_mean"], 8.0)
        self.assertEqual(b["val_fail_rate"], 0.75)
        self.assertEqual(b["val_fail_rate_render"], 0.75)
        self.assertEqual(b["val_fail_rate_parse"], 0.0)

    def test_fail_reasons_split(self):
        with tempfile.TemporaryDirectory() as td:
            res, _rows = _val(td)
        self.assertEqual(res["val_fail_rate_parse"], round(1 / G, 4))
        self.assertEqual(res["val_fail_rate_gate"], round(1 / G, 4))
        self.assertEqual(res["val_fail_rate_render"], round(2 / G, 4))
        self.assertEqual(res["val_fail_rate_rel"], round(1 / G, 4))
        self.assertEqual(res["val_reward_abs"], round((5.0 - 100.0) / G, 4))
        self.assertEqual(res["val_raw_ctr_legit_mean"], 5.0)


class TrustGuardTest(unittest.TestCase):
    def _g(self):
        return train_planner_policy_step.RunGuard(patience=2, warmup=0, min_sm=0,
                                  slow_factor=0, lora_eps=0)

    def test_mismatch_p95_stops(self):
        g = self._g()
        row = {"mismatch_kl_p95": 0.2, "tis_clip_frac": 0.0, "img_fail_rate": 0.0}
        self.assertIsNone(g.update(dict(row)))
        self.assertEqual(g.update(dict(row)), "tis_trust x2")

    def test_tis_clip_frac_stops(self):
        g = self._g()
        row = {"mismatch_kl_p95": 0.0, "tis_clip_frac": 0.2, "img_fail_rate": 0.0}
        g.update(dict(row))
        self.assertEqual(g.update(dict(row)), "tis_trust x2")

    def test_healthy_rows_pass(self):
        g = self._g()
        for _ in range(4):
            self.assertIsNone(g.update({"mismatch_kl_p95": 1e-3,
                                        "tis_clip_frac": 0.005,
                                        "img_fail_rate": 0.0}))

    def test_step_reports_mismatch_p95(self):
        class _T(_FakeTrainer):
            def _case_loss(self, bundle, rewards, plan_oks, scale):
                return {"tokens": 2, "loss": 0.0, "ratio_mean": 1.0,
                        "logprob_seconds": 0.0, "tis_tokens": 20,
                        "mismatch_kl": 0.01, "tis_clip_frac": 0.0,
                        "mismatch_kl_samples": [0.0] * 18 + [-0.3, 0.3]}

        with tempfile.TemporaryDirectory() as td:
            engine = _engine(td)
            with mock.patch.dict(os.environ, dict(BASE_ENV, IMG_REL_GATE="0"),
                                 clear=False), \
                    mock.patch.object(rollout_mod.score_carousel, "score_ctr",
                                      _fake_ctr), \
                    mock.patch.object(scheduler, "_sample_group",
                                      return_value=([_bundle()], 0.0)):
                st = scheduler.run_step(_T(engine, td), [CASE], step=0,
                                        group_size=G, imgs_per_plan=2,
                                        overlap=False, case_batch=1)
        self.assertEqual(st["mismatch_kl_max"], 0.3)
        self.assertEqual(st["mismatch_kl_p95"], 0.3)


class LoraDropoutBanTest(unittest.TestCase):
    def test_train_mode_rejects_dropout(self):
        argv = ["train_planner_policy_step.py", "--mode", "train", "--lora-dropout", "0.05",
                "--cases", "/nonexistent.json"]
        import signal
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(signal, "signal"), \
                mock.patch.dict(os.environ, {"RL_ALLOW_LORA_DROPOUT": "0"}):
            with self.assertRaises(SystemExit) as cm:
                train_planner_policy_step.main()
        self.assertIn("lora-dropout", str(cm.exception))


class VllmStrictTest(unittest.TestCase):
    def _vr(self):
        return vllm_backend.VllmRollout(
            "/m", 1, prompt_builder=lambda c: (
                [{"role": "user", "content": "x"}], [], {}))

    def _resp(self, truncated=False, no_ids=False):
        ch = {"index": 0, "token_ids": [5, 6], "message": {"content": "a"},
              "logprobs": {"content": [{"logprob": -1.0}, {"logprob": -1.0}]}}
        if truncated:
            ch["token_ids"] = [5, 6, 7]
        if no_ids:
            ch.pop("token_ids")
        return {"prompt_token_ids": [1, 2], "choices": [ch]}

    def test_truncation_stops_and_latches(self):
        vr = self._vr()
        with mock.patch.dict(os.environ, {"VLLM_STRICT": "1"}), \
                mock.patch.object(vr, "_request",
                                  return_value=self._resp(truncated=True)):
            with self.assertRaises(vllm_backend.VllmIntegrityError):
                vr.sample_case({"carousel_id": "c"}, group_size=1)
        with mock.patch.dict(os.environ, {"VLLM_STRICT": "1"}), \
                mock.patch.object(vr, "_request", return_value=self._resp()):
            with self.assertRaises(vllm_backend.VllmIntegrityError):
                vr.sample_case({"carousel_id": "c"}, group_size=1)
        self.assertEqual(vr.counters_snapshot()["logprob_truncated"], 1)

    def test_no_token_ids_stops(self):
        vr = self._vr()
        with mock.patch.dict(os.environ, {"VLLM_STRICT": "1"}), \
                mock.patch.object(vr, "_request",
                                  return_value=self._resp(no_ids=True)):
            with self.assertRaises(vllm_backend.VllmIntegrityError):
                vr.sample_case({"carousel_id": "c"}, group_size=1)

    def test_strict_off_keeps_counting(self):
        vr = self._vr()
        with mock.patch.dict(os.environ, {"VLLM_STRICT": "0"}), \
                mock.patch.object(vr, "_request",
                                  return_value=self._resp(truncated=True)):
            out = vr.sample_case({"carousel_id": "c"}, group_size=1)
        self.assertEqual(len(out["samples"][0]["ids"]), 2)
        self.assertEqual(vr.counters_snapshot()["logprob_truncated"], 1)

    def test_prompt_mismatch_checked_every_request(self):
        import torch

        class _Pol:
            max_new_tokens = 8

            def build_prompt(self, case):
                return [], [], {}

            def encode(self, messages, images):
                return {"input_ids": torch.tensor([[1, 2, 3]])}

        class _Ro:
            def __init__(self):
                self.n = 0

            def sample_case(self, case, **kw):
                self.n += 1
                ids = [1, 2, 3] if self.n == 1 else [1, 9, 3]
                return {"case_id": "c", "messages": [], "images": [],
                        "candidates": {}, "prompt_len": 3,
                        "prompt_token_ids": ids,
                        "samples": [{"index": 0, "text": "t", "ids": [1],
                                     "logprobs": [-0.1]}]}

        vp = vllm_backend.VllmPolicy(_Pol(), _Ro())
        with mock.patch.dict(os.environ, {"VLLM_STRICT": "1"}):
            vp.sample({"carousel_id": "c"}, group_size=1)       # match
            with self.assertRaises(vllm_backend.VllmIntegrityError):
                vp.sample({"carousel_id": "c"}, group_size=1)   # 2nd: id diff

    def test_sample_one_reraises_fatal(self):
        class _P:
            def sample(self, *a, **k):
                raise vllm_backend.VllmIntegrityError("prompt_mismatch")

        with self.assertRaises(vllm_backend.VllmIntegrityError):
            scheduler._sample_one(_P(), {"carousel_id": "c"}, 2, 1.0, 0.95,
                                  None, None)


if __name__ == "__main__":
    unittest.main()
