#!/usr/bin/env python3
"""Unit tests for the step-to-step double buffer (``ASYNC_ROLLOUT``).

Covers the buffer itself (``code/agent/data/async_buffer.py``) and its integration
point in ``scheduler.run_step``:

  1. env off  -> no buffer, no async_* metric fields (pre-buffer behavior)
  2. the buffer keeps exactly ONE slot (a second prefetch replaces the first)
  3. sample/render/loss ordering from a mock call log: the next step is
     sampled *before* the current step's update, but after its own sampling
  4. staleness is recorded on the consuming step (``staleness_steps == 1``)
  5. ratio out of the trust band is counted + warned about, in-band is not
  6. prefetch failure while *submitting renders* falls back to the sync path
  7. prefetch failure while *sampling* falls back to the sync path
  8. step 0 has nothing to consume -> plain sync step, then it prefetches 1
  9. no next step supplied -> no prefetch at all (last step of a run)
 10. a prefetched payload whose group count changed is dropped, not scored
 11. staleness above ASYNC_MAX_STALENESS is refused
 12. ASYNC_ROLLOUT parsing accepts 1/true/yes/on and nothing else

No FLUX, no CUDA, no real model: ``_sample_group``, ``_render_task`` and
``planner_policy_trainer.parse_plan`` are all mocked, and the fake trainer's ``_case_loss`` just
records a call.
"""
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
RL_DIR = os.path.join(REPO, "code", "agent")

from code.agent.data import async_buffer  # noqa: E402
from code.agent.trainer import planner_policy_trainer  # noqa: E402
from code.agent.trainer import scheduler  # noqa: E402

ENV_ON = {"ASYNC_ROLLOUT": "1"}


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------
def _bundle(n: int = 2, text: str = "case") -> dict:
    return {"inputs": {}, "candidates": [{"id": "a"}],
            "samples": [{"text": f"{text}-plan{j}", "token_ids": [1, 2, 3],
                         "old_logprobs": [0.0, 0.0, 0.0],
                         "gen_seconds": 0.0} for j in range(n)]}


class _Log:
    """Thread-safe call log shared by the mocked sample/render/loss hooks."""

    def __init__(self):
        self.events = []
        self.lock = threading.Lock()

    def add(self, what: str, step: int) -> None:
        with self.lock:
            self.events.append((what, int(step), threading.current_thread().name))

    def kinds(self, what: str):
        return [(e[1], e[2]) for e in self.events if e[0] == what]

    def index(self, what: str, step: int) -> int:
        for i, e in enumerate(self.events):
            if e[0] == what and e[1] == int(step):
                return i
        raise AssertionError(f"no {what} event for step {step}: {self.events}")


class _FakeRollout:
    """n_replicas + plan_rm=None (image path) + finish_plan passthrough."""

    def __init__(self, n_replicas: int = 1):
        self.n_replicas = n_replicas
        self.plan_rm = None

    def finish_plan(self, case, rec):
        rec = dict(rec)
        rec.setdefault("reward", 1.0)
        rec.setdefault("ctr_seconds", 0.0)
        rec.setdefault("errors", [])
        rec.setdefault("images", [])
        return rec


class _FakeTrainer:
    """Only the surface run_step touches: no torch model at all."""

    def __init__(self, rollout):
        import torch  # only for the (CPU) param + grad-clip call

        self.policy = object()
        self.rollout = rollout
        # Non-empty so run_step actually reaches optimizer.step(); a real CPU
        # tensor keeps clip_grad_norm_ happy.
        self.params = [torch.zeros(1, requires_grad=True)]
        self.max_grad_norm = 1.0
        self.opt_steps = 0
        self.out_dir = tempfile.mkdtemp(prefix="rl_async_test_")
        self.optimizer = SimpleNamespace(
            step=lambda: self.log.add("update", self.step),
            zero_grad=lambda **kw: None)

    def _case_loss(self, bundle, rewards, plan_oks, scale):
        self.log.add("loss", self.step)
        return {"tokens": 6, "loss": 0.0, "ratio_mean": 1.0,
                "logprob_seconds": 0.0}


def _fake_parse(text, candidates):
    return ({"plan": text or "p"}, [])


def _fake_render(rollout, case, plan, step, g, imgs_per_plan):
    return {"case_id": str(case.get("carousel_id")), "step": step,
            "plan_idx": g, "reward": 1.0, "flux_seconds": 0.01,
            "ctr_seconds": 0.0, "errors": [], "images": []}


class _Harness:
    """Patches sample/render/parse for one test and runs scheduler.run_step."""

    def __init__(self, log, n_replicas=1, sample_fail=None, render_fail=None,
                 bundles_per_call=1, plans_per_bundle=2):
        self.log = log
        self.n_replicas = n_replicas
        self.sample_fail = sample_fail or (lambda step, thread: False)
        self.render_fail = render_fail or (lambda step, thread: False)
        self.bundles_per_call = bundles_per_call
        self.plans_per_bundle = plans_per_bundle
        self.trainers = []

    # -- mocked hooks ----------------------------------------------------
    def _sample_group(self, policy, cases_group, base_ci, step, group_size,
                      temperature, top_p, seed, policy_batch):
        self.log.add("sample", step)
        if self.sample_fail(int(step), threading.current_thread().name):
            raise RuntimeError(f"sample boom at step {step}")
        return ([_bundle(self.plans_per_bundle, text=f"c{base_ci + j}")
                 for j in range(len(cases_group))], 0.001)

    def _render_task(self, rollout, case, plan, step, g, imgs_per_plan):
        if self.render_fail(int(step), threading.current_thread().name):
            raise RuntimeError(f"render boom at step {step}")
        self.log.add("render", step)
        return _fake_render(rollout, case, plan, step, g, imgs_per_plan)

    # -- driver ----------------------------------------------------------
    def run(self, cases, step, env=None, next_cases=None, next_step=None,
            next_seed=None, case_batch=1, overlap=True, buf=None):
        # ONE trainer for the whole harness, like a real run: the async buffer
        # is cached on the trainer, so a second step only sees the prefetch if
        # it goes through the same object.
        trainer = self.trainers[0] if self.trainers else None
        if trainer is None:
            trainer = _FakeTrainer(_FakeRollout(self.n_replicas))
            trainer.log = self.log
            self.trainers.append(trainer)
        trainer.step = step
        if buf is not None:
            # Preset the step buffer (lets a test own the executors).
            trainer._async_rollout = buf
        # B1 Fix #2/#3/#4: this suite is about the async double buffer, not
        # the new image-path floor/gates.  Its fixtures are stub plans (no
        # ``imgs``) rendered by a fake ``_render_task``, so keep the image
        # gate, relevance gate and group-dynamic floor off here; they have
        # their own tests in test_imgctr_p0.
        base_env = {"IMG_GATE": "0", "IMG_REL_GATE": "0", "IMG_DYN_FLOOR": "0"}
        base_env.update(env or {})
        with mock.patch.object(scheduler, "_sample_group", self._sample_group), \
                mock.patch.object(scheduler, "_render_task", self._render_task), \
                mock.patch.object(planner_policy_trainer, "parse_plan", _fake_parse), \
                mock.patch.dict(os.environ, base_env, clear=False):
            stats = scheduler.run_step(
                trainer, cases, step=step, group_size=self.plans_per_bundle,
                imgs_per_plan=1, overlap=overlap, case_batch=case_batch,
                next_cases=next_cases, next_step=next_step,
                next_seed=next_seed)
        return trainer, stats

    def close(self):
        for t in self.trainers:
            buf = getattr(t, "_async_rollout", None)
            if buf is not None:
                buf.close()


CASES = [{"carousel_id": "c0"}, {"carousel_id": "c1"}]


class _FlakyPool(ThreadPoolExecutor):
    """ThreadPoolExecutor whose submit() fails on the GPU0 worker only.

    Models a render submission that blows up inside the *prefetch* while the
    step's own (main-thread) submissions keep working, so the test can prove
    the fallback path rather than a broken step.
    """

    def __init__(self):
        super().__init__(max_workers=1, thread_name_prefix="flux")
        self.failed = 0

    def submit(self, fn, *a, **kw):
        if threading.current_thread().name.startswith("gpu0"):
            self.failed += 1
            raise RuntimeError("flux replica pool unavailable")
        return super().submit(fn, *a, **kw)


class _NoopPool(ThreadPoolExecutor):
    def __init__(self):
        super().__init__(max_workers=1, thread_name_prefix="gpu0")


def _payload(step, sampled_at_step, n_groups=1, seconds=0.0):
    """A prefetch payload shaped exactly like scheduler._prefetch_step's."""
    groups = []
    for i in range(n_groups):
        parsed = [(True, {"plan": "p"}, []) for _ in range(2)]
        prepared = [(i, CASES[i % len(CASES)], _bundle(2), parsed)]
        groups.append((seconds, prepared, [None, None]))
    return {"prepared": True, "step": int(step),
            "sampled_at_step": int(sampled_at_step), "groups": groups,
            "marks": {}}


# ---------------------------------------------------------------------------
# 12 / buffer plumbing: env parsing + single slot
# ---------------------------------------------------------------------------
class TestAsyncEnvGate(unittest.TestCase):
    def test_truthy_strings_only(self):
        for v in ("1", "true", "TRUE", "yes", "on", " On "):
            self.assertTrue(async_buffer.async_enabled({"ASYNC_ROLLOUT": v}), v)
        for v in ("0", "", "false", "no", "off", "2", "enable"):
            self.assertFalse(async_buffer.async_enabled({"ASYNC_ROLLOUT": v}), v)
        self.assertFalse(async_buffer.async_enabled({}))

    def test_from_env_reads_band_and_staleness(self):
        buf = async_buffer.AsyncRollout.from_env(
            SimpleNamespace(n_replicas=3),
            env={"ASYNC_ROLLOUT": "1", "ASYNC_RATIO_LO": "0.8",
                 "ASYNC_RATIO_HI": "1.25", "ASYNC_MAX_STALENESS": "2"})
        try:
            self.assertTrue(buf.enabled)
            self.assertEqual(buf.n_replicas, 3)
            self.assertAlmostEqual(buf.ratio_lo, 0.8)
            self.assertAlmostEqual(buf.ratio_hi, 1.25)
            self.assertEqual(buf.max_staleness, 2)
        finally:
            buf.close()

    def test_disabled_buffer_ignores_prefetch(self):
        buf = async_buffer.AsyncRollout(enabled=False)
        try:
            self.assertFalse(buf.prefetch(1, lambda s: _payload(s, s)))
            self.assertIsNone(buf.take(1))
        finally:
            buf.close()


class TestAsyncSingleSlot(unittest.TestCase):
    def test_second_prefetch_replaces_the_first(self):
        buf = async_buffer.AsyncRollout(enabled=True)
        try:
            self.assertTrue(buf.prefetch(1, lambda s: _payload(s, s)))
            self.assertTrue(buf.prefetch(2, lambda s: _payload(s, s)))
            # Exactly one slot: the step-1 payload is gone, not queued.
            self.assertEqual(buf.dropped, 1)
            self.assertEqual(buf.prefetched, 2)
            got = buf.take(2)
            self.assertIsNotNone(got)
            self.assertEqual(got["step"], 2)
            self.assertEqual(buf.reused, 1)
            self.assertEqual(buf.stats()["async_reused"], 1)
            # ... and nothing is left for step 1.
            self.assertIsNone(buf.take(1))
            self.assertEqual(buf.last_drop_reason, "no_pending")
        finally:
            buf.close()

    def test_take_without_prefetch_is_a_fallback(self):
        buf = async_buffer.AsyncRollout(enabled=True)
        try:
            self.assertIsNone(buf.take(0))
            self.assertEqual(buf.fallbacks, 1)
            self.assertEqual(buf.last_drop_reason, "no_pending")
        finally:
            buf.close()

    def test_staleness_above_max_is_refused(self):
        buf = async_buffer.AsyncRollout(enabled=True, max_staleness=1)
        try:
            buf.prefetch(3, lambda s: _payload(s, 1))
            self.assertIsNone(buf.take(3))
            self.assertEqual(buf.dropped, 1)
            self.assertIn("stale", buf.last_drop_reason)
        finally:
            buf.close()


class TestAsyncRatioBand(unittest.TestCase):
    def test_out_of_band_counts_and_warns(self):
        buf = async_buffer.AsyncRollout(enabled=True)
        try:
            self.assertTrue(buf.note_ratio(1.02))
            self.assertEqual(buf.ratio_out, 0)
            with mock.patch("builtins.print") as p:
                self.assertFalse(buf.note_ratio(1.7))
                self.assertFalse(buf.note_ratio(0.55))
            self.assertEqual(buf.ratio_out, 2)
            self.assertEqual(buf.last_ratio, 0.55)
            self.assertTrue(any("WARNING" in str(c) for c in p.call_args_list))
            self.assertEqual(buf.stats()["async_ratio_out"], 2)
        finally:
            buf.close()


# ---------------------------------------------------------------------------
# 1 / scheduler with the buffer OFF: byte-identical pre-buffer behavior
# ---------------------------------------------------------------------------
class TestAsyncOff(unittest.TestCase):
    def test_no_buffer_no_async_fields(self):
        log = _Log()
        h = _Harness(log)
        try:
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ASYNC_ROLLOUT", None)
                trainer, st = h.run(CASES, step=0)
            self.assertIsNone(scheduler._buffer_for(trainer))
            self.assertFalse(hasattr(trainer, "_async_rollout"))
            self.assertIsNone(scheduler._buffer_for(
                SimpleNamespace(rollout=None)))
        finally:
            h.close()
        self.assertNotIn("async_rollout", st)
        self.assertNotIn("staleness_steps", st)
        self.assertEqual(st["rewards"], [1.0] * 4)   # 2 cases x G=2
        self.assertEqual(len(log.kinds("sample")), 2)  # case_batch=1
        self.assertEqual(st["case_batch"], 1)

    def test_env_zero_is_off(self):
        with mock.patch.dict(os.environ, {"ASYNC_ROLLOUT": "0"}, clear=False):
            self.assertFalse(scheduler.async_enabled())


# ---------------------------------------------------------------------------
# 8 / step 0 has nothing to consume; 9 / last step prefetches nothing
# ---------------------------------------------------------------------------
class TestAsyncStepZero(unittest.TestCase):
    def test_step_zero_runs_sync_then_prefetches_one(self):
        log = _Log()
        h = _Harness(log)
        try:
            trainer, st = h.run(CASES, step=0, env=ENV_ON,
                                next_cases=CASES, next_step=1)
            buf = trainer._async_rollout
            # step 0 could not be served from the buffer ...
            self.assertEqual(st["async_fallbacks"], 1)
            self.assertEqual(st["async_reused"], 0)
            self.assertEqual(st["staleness_steps"], 0)
            # ... and it produced exactly one prefetch for step 1.
            self.assertEqual(st["async_prefetched"], 1)
            self.assertTrue(buf.wait(1))
            self.assertIsNotNone(buf.take(1))
        finally:
            h.close()

    def test_last_step_does_not_prefetch(self):
        log = _Log()
        h = _Harness(log)
        try:
            _t, st = h.run(CASES, step=0, env=ENV_ON,
                           next_cases=None, next_step=None)
        finally:
            h.close()
        self.assertEqual(st["async_prefetched"], 0)
        # Exactly the step's own sampling, nothing queued for a step that does
        # not exist (the last step of a run must not prefetch).
        self.assertEqual(len(log.kinds("sample")), 2)


# ---------------------------------------------------------------------------
# 3 / 4 / ordering + staleness across two real steps
# ---------------------------------------------------------------------------
class TestAsyncPipeline(unittest.TestCase):
    def test_prefetch_is_sampled_before_the_update_and_reused_next_step(self):
        log = _Log()
        h = _Harness(log)
        try:
            h.run(CASES, step=0, env=ENV_ON, next_cases=CASES, next_step=1)
            _t1, st1 = h.run(CASES, step=1, env=ENV_ON,
                             next_cases=None, next_step=None)
        finally:
            h.close()
        s0 = log.index("sample", 0)
        s1 = log.index("sample", 1)
        u0 = log.index("update", 0)
        # Design invariant: step 1 is sampled on the GPU0 worker AFTER step 0's
        # own sampling and BEFORE step 0's optimizer.step() -> the prefetched
        # plans are exactly one update stale (never zero, which would silently
        # just be the existing in-step pipeline).
        self.assertLess(s0, s1)
        self.assertLess(s1, u0)
        # ... and its renders were *submitted* during step 0 (the prefetch), so
        # step 1 finds them in flight instead of starting its own flux pass.
        self.assertLess(log.index("render", 1), u0)
        # The prefetch is the *only* sampling for step 1 (both of its groups): the
        # step was served from the buffer, not re-sampled.
        s1_events = [e for e in log.kinds("sample") if e[0] == 1]
        s0_events = [e for e in log.kinds("sample") if e[0] == 0]
        self.assertEqual(len(s1_events), len(s0_events))
        self.assertEqual(len(s1_events), 2)          # 2 cases, case_batch=1
        self.assertEqual(st1["async_reused"], 1)
        self.assertEqual(st1["staleness_steps"], 1)
        self.assertEqual(st1["rewards"], [1.0] * 4)
        self.assertEqual(len(log.kinds("loss")), 4)   # 2 steps x 2 groups

    def test_consumed_payload_reuses_render_futures(self):
        log = _Log()
        h = _Harness(log)
        try:
            h.run(CASES, step=0, env=ENV_ON, next_cases=CASES, next_step=1)
            n_render_after_0 = len(log.kinds("render"))
            _t1, st1 = h.run(CASES, step=1, env=ENV_ON,
                             next_cases=None, next_step=None)
        finally:
            h.close()
        # Every step-1 plan (2 cases x 2 plans) was submitted by step 0's
        # prefetch; consuming the buffer never submits a new render.
        self.assertGreaterEqual(n_render_after_0, 2)   # prefetch fired
        self.assertEqual(len([r for r in log.kinds("render") if r[0] == 1]), 4)
        self.assertEqual(st1["async_reused"], 1)
        self.assertTrue(all(r == 1.0 for r in st1["rewards"]))


# ---------------------------------------------------------------------------
# 6 / 7 / prefetch failures fall back to the sync path, never to bad data
# ---------------------------------------------------------------------------
class TestAsyncFallback(unittest.TestCase):
    def test_render_submit_failure_falls_back(self):
        log = _Log()
        h = _Harness(log)
        pool = _FlakyPool()
        buf = async_buffer.AsyncRollout(enabled=True, n_replicas=1,
                                        render_pool=pool)
        try:
            h.run(CASES, step=0, env=ENV_ON, next_cases=CASES, next_step=1,
                  buf=buf)
            _t1, st1 = h.run(CASES, step=1, env=ENV_ON,
                             next_cases=None, next_step=None, buf=buf)
        finally:
            buf.close()
            h.close()
        self.assertGreaterEqual(pool.failed, 1)
        self.assertEqual(st1["async_reused"], 0)      # the slot was dropped
        self.assertGreaterEqual(st1["async_fallbacks"], 1)
        self.assertEqual(st1["rewards"], [1.0] * 4)   # still a full, valid step
        self.assertEqual(st1["parse_fail_rate"], 0.0)

    def test_sample_failure_falls_back(self):
        log = _Log()
        state = {"fired": False}

        def _fail_once(step, thread):
            # Only the FIRST step-1 sampling attempt fails: that is the
            # prefetch.  The sync retry (same GPU0 worker) must succeed, or we
            # would be testing a broken harness instead of the fallback.
            if int(step) == 1 and not state["fired"]:
                state["fired"] = True
                return True
            return False

        h = _Harness(log, sample_fail=_fail_once)
        try:
            h.run(CASES, step=0, env=ENV_ON, next_cases=CASES, next_step=1)
            _t1, st1 = h.run(CASES, step=1, env=ENV_ON,
                             next_cases=None, next_step=None)
        finally:
            h.close()
        self.assertTrue(state["fired"])
        self.assertEqual(st1["async_reused"], 0)
        self.assertGreaterEqual(st1["async_fallbacks"], 1)
        self.assertEqual(st1["rewards"], [1.0] * 4)
        # The failed prefetch attempt, then the sync path's own two groups.
        s1 = [e for e in log.kinds("sample") if e[0] == 1]
        self.assertEqual(len(s1), 3)
        self.assertTrue(s1[0][1].startswith("gpu0"))


# ---------------------------------------------------------------------------
# 10 / a payload that no longer matches the step is dropped, not scored
# ---------------------------------------------------------------------------
class TestAsyncMismatch(unittest.TestCase):
    def test_group_count_mismatch_drops_and_resamples(self):
        log = _Log()
        h = _Harness(log)
        buf = async_buffer.AsyncRollout(enabled=True, n_replicas=1,
                                        pool=_NoopPool())
        try:
            # 1 buffered group, but the step will run 2 (case_batch=1 x 2 cases)
            self.assertTrue(buf.prefetch(1, lambda s: _payload(s, 1, n_groups=1)))
            self.assertTrue(buf.wait(1))
            _t, st = h.run(CASES, step=1, env=ENV_ON, buf=buf)
        finally:
            buf.close()
            h.close()
        self.assertEqual(st["async_reused"], 0)
        self.assertGreaterEqual(st["async_dropped"], 1)
        self.assertEqual(st["rewards"], [1.0] * 4)
        # the sync path sampled BOTH groups for step 1
        self.assertEqual(len([e for e in log.kinds("sample") if e[0] == 1]), 2)

    def test_step_mismatch_drops_and_resamples(self):
        log = _Log()
        h = _Harness(log)
        buf = async_buffer.AsyncRollout(enabled=True, n_replicas=1,
                                        pool=_NoopPool())
        try:
            self.assertTrue(buf.prefetch(5, lambda s: _payload(s, 5)))
            _t, st = h.run(CASES, step=1, env=ENV_ON, buf=buf)
        finally:
            buf.close()
            h.close()
        self.assertEqual(st["async_reused"], 0)
        self.assertGreaterEqual(st["async_dropped"], 1)
        self.assertEqual(st["rewards"], [1.0] * 4)

    def test_short_next_chunk_is_not_prefetched(self):
        # Tail of a shard: 1 case next vs 2 now -> the group counts differ, so
        # no prefetch is wasted (its renders could never be consumed).
        log = _Log()
        h = _Harness(log)
        try:
            _t, st = h.run(CASES, step=0, env=ENV_ON,
                           next_cases=[{"carousel_id": "c9"}], next_step=1)
        finally:
            h.close()
        self.assertEqual(st["async_prefetched"], 0)
        self.assertEqual([e for e in log.kinds("sample") if e[0] == 1], [])


if __name__ == "__main__":
    unittest.main()
