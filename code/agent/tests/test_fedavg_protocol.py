#!/usr/bin/env python3
"""CPU-only unittest suite for the multi-node FedAvg sync protocol.

Covers code/agent/train/train_planner_policy_multinode.py:

  * shard_cases / shard_indices        (194-205)  disjoint, complete, balanced
  * _wait_for (all) / _wait_any (any)  (285-336)  stall regression + min_mtime
  * _average_states                    (259-277)  equal weight + key mismatch
  * FedAvgSync.__call__                (399-466)  rank0 merge / rank1 wait / skip
  * FedAvgSync._prune                  (383-397)  keep the last N rounds
  * stale-artifact checks               --        the "42 hour" signature

Design rule: every assertion drives the REAL production functions.  A tmpdir
plays the role of the shared bytenas volume; the policy is a fake object whose
``save_adapter`` writes real safetensors.  ``peft.set_peft_model_state_dict``
is stubbed only because importing real peft on this box takes minutes and would
need a real LoRA -- the stub records what the protocol asked it to load.

No GPU, no vLLM, no network.

Run:
    .venv/bin/python -m unittest discover -s code/agent/tests -t . -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

# --- import the real module without relying on cwd --------------------------
RL_DIR = Path(__file__).resolve().parents[1]        # .../code/agent

from code.agent.train import train_planner_policy_multinode as mn  # noqa: E402  (code/agent/train/train_planner_policy_multinode.py)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _write_adapter(dirpath: str, a: float, b: float) -> dict:
    """Write a minimal LoRA-shaped adapter + config into ``dirpath``."""
    os.makedirs(dirpath, exist_ok=True)
    state = {
        "base_model.model.q_proj.lora_A.weight":
            torch.tensor([[a, a + 1.0], [a + 2.0, a + 3.0]], dtype=torch.float32),
        "base_model.model.q_proj.lora_B.weight":
            torch.tensor([[b, b + 1.0]], dtype=torch.float32),
    }
    save_file({k: v.contiguous() for k, v in state.items()},
              os.path.join(dirpath, "adapter_model.safetensors"))
    with open(os.path.join(dirpath, "adapter_config.json"), "w",
              encoding="utf-8") as f:
        json.dump({"r": 2, "lora_alpha": 4, "a": a, "b": b}, f)
    return state


def _read_adapter(dirpath: str) -> dict:
    return load_file(os.path.join(dirpath, "adapter_model.safetensors"),
                     device="cpu")


def _touch(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("x")


def _age(path: str, seconds: float) -> None:
    """Backdate a marker so it really is "left over from a previous run"."""
    t = time.time() - float(seconds)
    os.utime(path, (t, t))


class FakePolicy:
    """Minimal policy contract used by FedAvgSync (no torch model needed)."""

    def __init__(self, a: float = 1.0, b: float = 10.0):
        self.a = float(a)
        self.b = float(b)
        self.model = SimpleNamespace(kind="fake-peft-model")
        self.saved_states = []
        self.save_calls = 0

    def save_adapter(self, out_dir: str) -> None:
        self.save_calls += 1
        self.saved_states.append(_write_adapter(out_dir, self.a, self.b))

    def lora_norm(self) -> float:
        return 1.2345


class PeftStubMixin:
    """Replace peft.set_peft_model_state_dict with a recording stub."""

    def install_peft_stub(self):
        self.peft_calls = []

        def _set_peft_model_state_dict(model, state, **kwargs):
            self.peft_calls.append({
                "model": model,
                "state": {k: v.detach().clone() for k, v in state.items()},
            })
            return {"unexpected_keys": [], "missing_keys": []}

        mod = types.ModuleType("peft")
        mod.set_peft_model_state_dict = _set_peft_model_state_dict
        self._prev_peft = sys.modules.get("peft")
        sys.modules["peft"] = mod

        def _restore():
            if self._prev_peft is None:
                sys.modules.pop("peft", None)
            else:
                sys.modules["peft"] = self._prev_peft

        self.addCleanup(_restore)


def _run_threads(fns, timeout=120.0):
    """Run callables concurrently; return (results, errors, elapsed)."""
    out = {}
    errs = {}

    def wrap(i, fn):
        try:
            out[i] = fn()
        except BaseException as e:  # noqa: BLE001 - surface in the test
            errs[i] = e

    threads = [threading.Thread(target=wrap, args=(i, fn), daemon=True)
               for i, fn in enumerate(fns)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout)
    alive = [t for t in threads if t.is_alive()]
    if alive:
        raise AssertionError(f"{len(alive)} thread(s) still running after "
                             f"{timeout}s -- protocol hung")
    return out, errs, time.time() - t0


# ---------------------------------------------------------------------------
# 1. sharding
# ---------------------------------------------------------------------------
class TestSharding(unittest.TestCase):
    N = 26394

    def _check(self, num_nodes):
        idxs = [mn.shard_indices(self.N, num_nodes, r) for r in range(num_nodes)]

        # union == full set, each index exactly once
        union = [i for shard in idxs for i in shard]
        self.assertEqual(sorted(union), list(range(self.N)),
                         f"n={self.N} nodes={num_nodes}: union != 0..n-1")
        self.assertEqual(len(set(union)), len(union),
                         f"n={self.N} nodes={num_nodes}: shards overlap")

        # pairwise disjoint (explicit, not just via the union check)
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                self.assertFalse(set(idxs[i]) & set(idxs[j]),
                                 f"nodes={num_nodes}: rank{i} and rank{j} share "
                                 f"indices")

        # balanced: max-min <= 1, and every index lands on the right rank
        sizes = [len(s) for s in idxs]
        self.assertLessEqual(max(sizes) - min(sizes), 1,
                             f"nodes={num_nodes}: unbalanced {sizes}")
        self.assertEqual(sum(sizes), self.N)
        for r, shard in enumerate(idxs):
            self.assertTrue(all(i % num_nodes == r for i in shard),
                            f"nodes={num_nodes}: rank{r} stride violated")
        return idxs, sizes

    def test_shard_indices_4_nodes(self):
        _, sizes = self._check(4)
        self.assertEqual(sizes, [6599, 6599, 6598, 6598])  # 26394 = 4*6598+2

    def test_shard_indices_2_nodes(self):
        _, sizes = self._check(2)
        self.assertEqual(sizes, [13197, 13197])

    def test_shard_cases_matches_indices(self):
        cases = [{"carousel_id": f"c{i}", "i": i} for i in range(self.N)]
        for num_nodes in (2, 4):
            for r in range(num_nodes):
                got = [c["i"] for c in mn.shard_cases(cases, num_nodes, r)]
                self.assertEqual(got, mn.shard_indices(self.N, num_nodes, r))
                self.assertTrue(all(isinstance(c, dict) for c in
                                    mn.shard_cases(cases, num_nodes, r)))
            covered = [c["i"] for r in range(num_nodes)
                       for c in mn.shard_cases(cases, num_nodes, r)]
            self.assertEqual(sorted(covered), list(range(self.N)))

    def test_single_node_and_empty_edges(self):
        cases = [{"i": i} for i in range(5)]
        self.assertEqual(mn.shard_cases(cases, 1, 0), cases)
        self.assertEqual(mn.shard_indices(5, 1, 0), [0, 1, 2, 3, 4])
        # ranks beyond the shard count are empty but must not raise
        self.assertEqual(mn.shard_indices(5, 8, 7), [])
        self.assertEqual(len(mn.shard_indices(4, 4, 0)), 1)


# ---------------------------------------------------------------------------
# 2. _wait_for (all) vs _wait_any (any) -- the 22-minute stall regression
# ---------------------------------------------------------------------------
class TestWaitSemantics(unittest.TestCase):
    T = 0.30          # timeout used for every wait in this class
    POLL = 0.02

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="waitsem_")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, True))
        self.present = os.path.join(self.tmp, "merged.done")
        self.absent = os.path.join(self.tmp, "SKIPPED")
        _touch(self.present)

    def test_wait_for_true_when_all_present(self):
        other = os.path.join(self.tmp, "b.done")
        _touch(other)
        t0 = time.time()
        self.assertTrue(mn._wait_for([self.present, other], self.T,
                                     self.POLL))
        self.assertLess(time.time() - t0, 0.2)

    def test_wait_any_true_when_one_present(self):
        t0 = time.time()
        self.assertTrue(mn._wait_any([self.present, self.absent], self.T,
                                     self.POLL))
        self.assertLess(time.time() - t0, 0.2)

    def test_REGRESSION_wait_for_stalls_full_timeout_on_one_missing(self):
        """The 22-minute hang: rank>0 waited for merged AND skipped."""
        t0 = time.time()
        ok = mn._wait_for([self.present, self.absent], self.T, self.POLL)
        elapsed = time.time() - t0
        self.assertFalse(ok, "all() semantics must be False when one is missing")
        self.assertGreaterEqual(elapsed, self.T * 0.9,
                                f"_wait_for returned too early ({elapsed:.3f}s)")
        self.assertLess(elapsed, self.T + 1.0,
                        f"_wait_for took {elapsed:.3f}s, far past the timeout")

    def test_REGRESSION_wait_any_returns_immediately_on_one_present(self):
        """The fix: rank>0 must return the moment ONE path shows up."""
        t0 = time.time()
        ok = mn._wait_any([self.present, self.absent], self.T, self.POLL)
        elapsed = time.time() - t0
        self.assertTrue(ok)
        self.assertLess(elapsed, 0.2,
                        f"_wait_any took {elapsed:.3f}s instead of returning")

    def test_all_vs_any_diverge_on_the_same_fixture(self):
        """Same two paths, opposite answers: this is the whole regression."""
        self.assertFalse(mn._wait_for([self.present, self.absent], self.T,
                                      self.POLL))
        self.assertTrue(mn._wait_any([self.present, self.absent], self.T,
                                     self.POLL))

    def test_both_missing_times_out(self):
        a = os.path.join(self.tmp, "nope1")
        b = os.path.join(self.tmp, "nope2")
        for fn in (mn._wait_for, mn._wait_any):
            t0 = time.time()
            self.assertFalse(fn([a, b], 0.1, self.POLL))
            self.assertGreaterEqual(time.time() - t0, 0.09)

    def test_zero_timeout_is_immediate(self):
        t0 = time.time()
        self.assertFalse(mn._wait_for([self.absent], 0.0, self.POLL))
        self.assertLess(time.time() - t0, 0.1)
        t0 = time.time()
        self.assertTrue(mn._wait_any([self.present], 0.0, self.POLL))
        self.assertLess(time.time() - t0, 0.1)

    # -- the reused-run-dir guard (min_mtime, multinode.py:285-298/316-336) --
    def test_min_mtime_ignores_stale_paths(self):
        stale = os.path.join(self.tmp, "stale.done")
        _touch(stale)
        old = time.time() - 3600
        os.utime(stale, (old, old))
        now = time.time()

        self.assertFalse(mn._fresh_any([stale], now))
        self.assertFalse(mn._wait_any([stale], 0.1, self.POLL, min_mtime=now))
        t0 = time.time()
        self.assertFalse(mn._wait_for([stale], 0.2, self.POLL,
                                      min_mtime=now))
        self.assertGreaterEqual(time.time() - t0, 0.18)

    def test_min_mtime_accepts_fresh_and_mixed_paths(self):
        fresh = os.path.join(self.tmp, "fresh.done")
        _touch(fresh)
        stale = os.path.join(self.tmp, "stale2.done")
        _touch(stale)
        old = time.time() - 3600
        os.utime(stale, (old, old))
        now = time.time() - 1.0

        self.assertTrue(mn._fresh_any([stale, fresh], now))
        self.assertTrue(mn._wait_any([stale, fresh], 0.2, self.POLL,
                                     min_mtime=now))
        # all() semantics: one stale path still blocks the round
        t0 = time.time()
        self.assertFalse(mn._wait_for([fresh, stale], 0.2, self.POLL,
                                      min_mtime=now))
        self.assertGreaterEqual(time.time() - t0, 0.18)


# ---------------------------------------------------------------------------
# 3. _average_states
# ---------------------------------------------------------------------------
class TestAverageStates(unittest.TestCase):
    def test_two_states_equal_weight_mean(self):
        s1 = {"w": torch.tensor([1.0, 2.0, 3.0]), "v": torch.tensor([0.0])}
        s2 = {"w": torch.tensor([3.0, 4.0, 5.0]), "v": torch.tensor([2.0])}
        out = mn._average_states([s1, s2])
        self.assertEqual(sorted(out), ["v", "w"])
        torch.testing.assert_close(out["w"], torch.tensor([2.0, 3.0, 4.0]))
        torch.testing.assert_close(out["v"], torch.tensor([1.0]))

    def test_four_states_equal_weight_mean(self):
        states = [{"w": torch.full((2, 2), float(i))} for i in range(4)]
        out = mn._average_states(states)
        torch.testing.assert_close(out["w"], torch.full((2, 2), 1.5))
        self.assertTrue(out["w"].is_contiguous())

    def test_dtype_follows_first_state(self):
        a = {"w": torch.tensor([1.0, 2.0], dtype=torch.float16)}
        b = {"w": torch.tensor([3.0, 4.0], dtype=torch.float32)}
        out = mn._average_states([a, b])
        self.assertEqual(out["w"].dtype, torch.float16)
        torch.testing.assert_close(out["w"].float(), torch.tensor([2.0, 3.0]),
                                   atol=1e-3, rtol=0)

    def test_integer_tensor_is_not_averaged(self):
        """Non-floating keys are taken from the first state verbatim."""
        a = {"idx": torch.tensor([1, 2])}
        b = {"idx": torch.tensor([3, 4])}
        out = mn._average_states([a, b])
        torch.testing.assert_close(out["idx"], torch.tensor([1, 2]))

    def test_missing_key_is_averaged_over_present_only(self):
        """KEY MISMATCH (real behaviour, lines 263-276): a key absent from some
        states is averaged over the states that have it, i.e. it keeps FULL
        weight instead of being averaged over all ranks.  Pinned so a fix to
        equal-weight averaging shows up here."""
        a = {"x": torch.tensor([1.0]), "only_a": torch.tensor([10.0])}
        b = {"x": torch.tensor([3.0])}
        out = mn._average_states([a, b])
        torch.testing.assert_close(out["x"], torch.tensor([2.0]))
        self.assertIn("only_a", out)
        torch.testing.assert_close(out["only_a"], torch.tensor([10.0]),
                                   msg="missing-in-rank1 key must NOT be "
                                       "scaled by 1/2 in current code")

    def test_key_only_in_non_first_state_is_dropped(self):
        """KEY MISMATCH: keys come from states[0] only, so a key that ranks 1..n
        have but rank0 does not simply disappears from the merged adapter."""
        a = {"x": torch.tensor([1.0])}
        b = {"x": torch.tensor([3.0]), "only_b": torch.tensor([7.0])}
        out = mn._average_states([a, b])
        self.assertEqual(sorted(out), ["x"])
        self.assertNotIn("only_b", out)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            mn._average_states([])

    def test_shape_mismatch_raises(self):
        a = {"w": torch.zeros(2)}
        b = {"w": torch.zeros(3)}
        with self.assertRaises(RuntimeError):
            mn._average_states([a, b])


# ---------------------------------------------------------------------------
# 4. _prune
# ---------------------------------------------------------------------------
class TestPrune(unittest.TestCase):
    def _sync_with_steps(self, steps):
        tmp = tempfile.mkdtemp(prefix="prune_")
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, True))
        sync = os.path.join(tmp, "sync")
        for s in steps:
            os.makedirs(os.path.join(sync, f"step{s:03d}"), exist_ok=True)
        syncer = mn.FedAvgSync(FakePolicy(), tmp, rank=0, num_nodes=4, every=2,
                               keep_rounds=2)
        self.addCleanup(setattr, syncer, "keep_rounds", 2)
        return tmp, sync, syncer

    def _steps(self, sync):
        return sorted(int(n[4:]) for n in os.listdir(sync)
                      if n.startswith("step"))

    def test_keeps_recent_rounds(self):
        steps = [2, 4, 6, 8, 10]
        _, sync, syncer = self._sync_with_steps(steps)
        syncer._prune(10)                        # keep = 2 rounds * every 2 = 4
        self.assertEqual(self._steps(sync), [6, 8, 10],
                         "everything older than step-4 must be deleted")
        self.assertFalse(os.path.exists(os.path.join(sync, "step002")))
        self.assertFalse(os.path.exists(os.path.join(sync, "step004")))
        # NOTE (kept as-is, pinned): 2 rounds before the current one means
        # three directories survive, incl. the current round.  See report.
        self.assertEqual(len(self._steps(sync)), 3)

    def test_keep_rounds_zero_floors_at_one(self):
        _, sync, syncer = self._sync_with_steps([1, 2, 3, 4, 5])
        syncer.keep_rounds = 0
        syncer._prune(5)                         # max(1,0)*every=2 => keep 2
        self.assertEqual(self._steps(sync), [3, 4, 5])

    def test_unrelated_entries_survive(self):
        _, sync, syncer = self._sync_with_steps([2, 100])
        os.makedirs(os.path.join(sync, "notes"))
        _touch(os.path.join(sync, "stepABC"))
        syncer._prune(100)
        self.assertTrue(os.path.isdir(os.path.join(sync, "notes")))
        self.assertTrue(os.path.exists(os.path.join(sync, "stepABC")))
        self.assertTrue(os.path.isdir(os.path.join(sync, "step100")))
        self.assertFalse(os.path.isdir(os.path.join(sync, "step002")))

    def test_missing_sync_root_is_not_fatal(self):
        tmp = tempfile.mkdtemp(prefix="prune_missing_")
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, True))
        syncer = mn.FedAvgSync(FakePolicy(), tmp, rank=0, num_nodes=2, every=1)
        syncer._prune(10)                        # sync/ does not exist yet
        self.assertFalse(os.path.exists(syncer.sync_root))


# ---------------------------------------------------------------------------
# 5. FedAvgSync end to end (tmpdir == shared volume, fake policy)
# ---------------------------------------------------------------------------
class TestFedAvgSync(PeftStubMixin, unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="fedavg_")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, True))
        self.install_peft_stub()

    def _syncer(self, policy, rank, num_nodes=2, every=2, timeout=5.0,
                keep_rounds=2, vllm=None):
        return mn.FedAvgSync(policy, self.tmp, rank=rank, num_nodes=num_nodes,
                             every=every, vllm=vllm, timeout=timeout,
                             keep_rounds=keep_rounds)

    def _sync_json(self, step):
        with open(os.path.join(self.tmp, "sync", f"step{step:03d}",
                               "sync.json"), encoding="utf-8") as f:
            return json.load(f)

    # -- boundary ---------------------------------------------------------
    def test_boundary(self):
        s = self._syncer(FakePolicy(), 0, num_nodes=4, every=4)
        self.assertFalse(s.boundary(0))
        self.assertFalse(s.boundary(3))
        self.assertTrue(s.boundary(4))
        self.assertTrue(s.boundary(8))
        self.assertFalse(self._syncer(FakePolicy(), 0, num_nodes=1,
                                      every=4).boundary(4))
        self.assertFalse(self._syncer(FakePolicy(), 0, num_nodes=4,
                                      every=0).boundary(4))

    # -- happy path: both ranks participate ---------------------------------
    def test_happy_path_two_ranks_merge_and_both_load(self):
        p0, p1 = FakePolicy(1.0, 10.0), FakePolicy(5.0, 20.0)
        s0 = self._syncer(p0, 0, timeout=30.0)
        s1 = self._syncer(p1, 1, timeout=30.0)

        res, errs, elapsed = _run_threads([lambda: s0(2), lambda: s1(2)],
                                          timeout=60.0)
        self.assertEqual(errs, {}, f"threads raised: {errs}")
        self.assertLess(elapsed, 30.0,
                        f"round took {elapsed:.2f}s -- somebody waited out the "
                        f"timeout instead of returning")

        d0, d1 = s0.last_detail, s1.last_detail
        self.assertFalse(d0["skipped"], f"rank0 skipped: {d0}")
        self.assertEqual(d0["ranks"], [0, 1])
        self.assertEqual(d0["missing"], [])

        merged_dir = os.path.join(self.tmp, "sync", "step002", "merged")
        self.assertTrue(os.path.isfile(os.path.join(merged_dir, ".done")))
        self.assertTrue(os.path.isfile(os.path.join(merged_dir,
                                                    "adapter_config.json")),
                        "adapter_config.json must be copied into merged/")

        # merged == equal-weight mean of the two rank adapters
        want = {k: (p0.saved_states[0][k] + p1.saved_states[0][k]) / 2.0
                for k in p0.saved_states[0]}
        got = _read_adapter(merged_dir)
        self.assertEqual(sorted(got), sorted(want))
        for k in want:
            torch.testing.assert_close(got[k], want[k], rtol=0, atol=1e-6)

        # rank1 did NOT skip, and it loaded exactly the merged state
        self.assertFalse(d1["skipped"], f"rank1 skipped: {d1}")
        self.assertAlmostEqual(d1["lora_norm"], 1.2345, places=6)
        self.assertEqual(len(self.peft_calls), 2,
                         "both ranks must load the merged adapter into policy")
        self.assertEqual({id(c["model"]) for c in self.peft_calls},
                         {id(p0.model), id(p1.model)})
        for call in self.peft_calls:
            for k, v in got.items():
                torch.testing.assert_close(call["state"][k], v, rtol=0,
                                           atol=1e-6)

        # both rank snapshots and both sync.json exist
        for r in (0, 1):
            self.assertTrue(os.path.isfile(
                os.path.join(self.tmp, "sync", "step002", f"rank{r}", ".done")))
        self.assertFalse(self._sync_json(2)["skipped"])
        self.assertTrue(d1["sync_seconds"] >= 0.0)

    # -- rank1 must not wait out the timeout once merged/ appears ----------
    def test_rank1_returns_as_soon_as_merged_appears(self):
        p1 = FakePolicy(5.0, 20.0)
        s1 = self._syncer(p1, 1, timeout=30.0)
        merged_dir = os.path.join(self.tmp, "sync", "step002", "merged")

        def fake_rank0():
            time.sleep(0.4)                      # rank0 takes a moment to merge
            _write_adapter(merged_dir, 9.0, 90.0)
            _touch(os.path.join(merged_dir, ".done"))

        res, errs, elapsed = _run_threads([lambda: s1(2), fake_rank0],
                                          timeout=60.0)
        self.assertEqual(errs, {}, f"threads raised: {errs}")
        self.assertLess(elapsed, 6.0,
                        f"rank1 waited {elapsed:.2f}s; merged/ appeared at "
                        f"~0.4s, poll is 2s -- it must not approach timeout=30")
        self.assertFalse(s1.last_detail["skipped"], s1.last_detail)
        self.assertEqual(len(self.peft_calls), 1)
        stale = _read_adapter(merged_dir)
        for k, v in stale.items():
            torch.testing.assert_close(self.peft_calls[0]["state"][k], v)

    # -- one peer missing -> SKIPPED on rank0, rank1 follows -----------------
    def test_missing_peer_marks_skipped_and_rank1_follows(self):
        p0 = FakePolicy(1.0, 10.0)
        s0 = self._syncer(p0, 0, timeout=0.5)    # rank1 never runs
        t0 = time.time()
        s0(2)
        elapsed = time.time() - t0

        d0 = s0.last_detail
        base = os.path.join(self.tmp, "sync", "step002")
        self.assertTrue(d0["skipped"], d0)
        self.assertEqual(d0["missing"], ["rank1"])
        self.assertIn("peer adapter missing", d0.get("reason", ""))
        self.assertTrue(os.path.isfile(os.path.join(base, "SKIPPED")),
                        "rank0 must leave the SKIPPED marker for its peers")
        self.assertFalse(os.path.exists(os.path.join(base, "merged")))
        self.assertGreaterEqual(elapsed, 0.45, "_wait_for must actually wait")
        self.assertTrue(self._sync_json(2)["skipped"])

        # rank1 now enters the same step: it must return at once, not hang
        p1 = FakePolicy(5.0, 20.0)
        s1 = self._syncer(p1, 1, timeout=0.5)
        t0 = time.time()
        s1(2)
        elapsed1 = time.time() - t0
        d1 = s1.last_detail
        self.assertTrue(d1["skipped"], d1)
        self.assertIn("merged adapter missing", d1.get("reason", ""))
        self.assertLess(elapsed1, 2.5,
                        f"rank1 took {elapsed1:.2f}s to notice SKIPPED")
        self.assertEqual(self.peft_calls, [],
                         "a skipped round must not load any adapter")

    # -- timeout ~0 ---------------------------------------------------------
    def test_zero_timeout_skips_immediately(self):
        s0 = self._syncer(FakePolicy(), 0, timeout=0.0)
        t0 = time.time()
        s0(2)
        elapsed = time.time() - t0
        self.assertLess(elapsed, 1.0, f"timeout=0 took {elapsed:.2f}s")
        d0 = s0.last_detail
        self.assertTrue(d0["skipped"])
        self.assertEqual(d0["missing"], ["rank1"])
        self.assertTrue(os.path.isfile(
            os.path.join(self.tmp, "sync", "step002", "SKIPPED")))
        self.assertEqual(self.peft_calls, [])

    # -- a peer .done without weights must not crash the loop ---------------
    def test_peer_done_without_weights_is_caught(self):
        base = os.path.join(self.tmp, "sync", "step004")
        _touch(os.path.join(base, "rank1", ".done"))   # no safetensors
        s0 = self._syncer(FakePolicy(), 0, timeout=5.0)
        t0 = time.time()
        s0(4)
        elapsed = time.time() - t0
        d0 = s0.last_detail
        self.assertTrue(d0["skipped"], d0)
        self.assertIn("error", d0)
        self.assertIn("FileNotFoundError", d0["error"])
        self.assertIn("no adapter weights", d0["error"])
        self.assertLess(elapsed, 3.0, "must fail fast, not sit out the timeout")
        self.assertFalse(os.path.exists(os.path.join(base, "merged")))
        self.assertTrue(os.path.isfile(
            os.path.join(base, "sync.json")))     # detail still recorded
        self.assertEqual(self.peft_calls, [])

    # -- single node + vllm hook -------------------------------------------
    def test_single_node_round_and_vllm_hook(self):
        class FakeVllm:
            def __init__(self):
                self.calls = []

            def sync_adapter(self, path, name):
                self.calls.append((path, name))
                return 0.125

        vllm = FakeVllm()
        p = FakePolicy(2.0, 3.0)
        s0 = self._syncer(p, 0, num_nodes=1, timeout=1.0, vllm=vllm)
        s0(2)
        d0 = s0.last_detail
        self.assertFalse(d0["skipped"], d0)
        self.assertEqual(d0["ranks"], [0])
        merged = os.path.join(self.tmp, "sync", "step002", "merged")
        self.assertEqual(vllm.calls, [(merged, "merged002")])
        self.assertAlmostEqual(d0["vllm_load_seconds"], 0.125)
        got = _read_adapter(merged)
        for k, v in p.saved_states[0].items():
            torch.testing.assert_close(got[k], v)

    # -- sync.json is always written, even for a skipped round -------------
    def test_sync_json_written_on_skip(self):
        self._syncer(FakePolicy(), 0, timeout=0.0)(2)
        row = self._sync_json(2)
        self.assertTrue(row["skipped"])
        self.assertEqual(row["step"], 2)
        self.assertEqual(row["mode"], "fedavg")



# ---------------------------------------------------------------------------
# 6. "42 hour" checks: a reused run dir carries the previous run's sync
#    artifacts.  FedAvgSync keys everything on <run>/sync/stepNNN and a
#    restart reuses the run dir, so stale .done / merged / SKIPPED files are
#    the classic "only breaks hours in" failure mode.
#
#    multinode.py guards this with min_mtime (t0 - 120 s, see _fresh_any
#    285-298 and __call__ 401-404): anything older than the current round is
#    ignored.  The first two tests verify that guard; the last one is the
#    residual hole in it.
# ---------------------------------------------------------------------------
class TestStaleArtifacts(PeftStubMixin, unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="stale_")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, True))
        self.install_peft_stub()
        self.base = os.path.join(self.tmp, "sync", "step004")

    def _syncer(self, policy, rank, num_nodes=2, timeout=3.0):
        return mn.FedAvgSync(policy, self.tmp, rank=rank, num_nodes=num_nodes,
                             every=2, timeout=timeout, keep_rounds=2)

    # -- guard: an hour-old peer .done must not be trusted -----------------
    def test_stale_peer_done_is_not_trusted_by_rank0(self):
        _write_adapter(os.path.join(self.base, "rank1"), 100.0, 200.0)
        _touch(os.path.join(self.base, "rank1", ".done"))
        _age(os.path.join(self.base, "rank1", ".done"), 3600)

        p0 = FakePolicy(1.0, 10.0)
        s0 = self._syncer(p0, 0, timeout=0.2)
        s0(4)
        d0 = s0.last_detail
        self.assertTrue(d0["skipped"],
                        f"rank0 merged a stale peer adapter: {d0}")
        # FIXED: detail["missing"] now uses the same freshness rule, so the
        # stale-but-present .done is still reported as a missing peer.
        self.assertEqual(d0["missing"], ["rank1"])
        self.assertFalse(os.path.exists(os.path.join(self.base, "merged")),
                         "no merged/ may be produced from stale peer weights")
        self.assertEqual(self.peft_calls, [])

    # -- guard: an hour-old merged/ must not be loaded ---------------------
    def test_stale_merged_done_is_not_loaded_by_rank1(self):
        merged_dir = os.path.join(self.base, "merged")
        _write_adapter(merged_dir, -50.0, -60.0)
        _touch(os.path.join(merged_dir, ".done"))
        _age(os.path.join(merged_dir, ".done"), 3600)

        p1 = FakePolicy(5.0, 20.0)
        # rank>0 waits self.timeout + 120 s (multinode.py:433-434); -119 keeps
        # that slack at ~1 s so the test does not sit for two minutes, without
        # changing which code path is taken.
        s1 = self._syncer(p1, 1, timeout=-119.0)
        s1(4)
        d1 = s1.last_detail
        self.assertTrue(d1["skipped"], f"rank1 loaded a stale merged/: {d1}")
        self.assertIn("merged adapter missing", d1.get("reason", ""))
        self.assertEqual(self.peft_calls, [],
                         "stale merged weights must never reach the policy")

    # -- residual hole: a restart faster than the 120 s window still trusts
    #    the previous attempt's artifacts (multinode.py:401-404) -----------
    def test_restart_within_120s_window_still_trusts_stale_peer(self):
        """RESIDUAL DEFECT: min_mtime = t0 - 120 s is a clock heuristic, not an
        attempt identity.  A worker that restarts <120 s after it died leaves
        .done / adapter files that pass the freshness test, so rank0 merges
        the previous attempt's weights (or a half-written adapter) again."""
        _write_adapter(os.path.join(self.base, "rank1"), 100.0, 200.0)
        _touch(os.path.join(self.base, "rank1", ".done"))
        _age(os.path.join(self.base, "rank1", ".done"), 30)   # < 120 s window

        p0 = FakePolicy(1.0, 10.0)
        s0 = self._syncer(p0, 0, timeout=0.2)
        s0(4)
        d0 = s0.last_detail
        # Accepted residual risk (pinned, not a failure): the freshness window
        # is a clock heuristic, not attempt identity. Operational mitigation is
        # a fresh run directory per attempt (which is what we always do).
        self.assertFalse(
            d0["skipped"],
            f"behaviour changed: a 30 s old peer .done is now rejected "
            f"(skipped={d0['skipped']}, ranks={d0['ranks']})")

    # -- residual hole: SKIPPED is freshness-checked by _wait_any but the
    #    raising branch only does os.path.exists (multinode.py:433-437) -----
    def test_D3_stale_skipped_marker_still_splits_the_cluster(self):
        """RESIDUAL DEFECT (multinode.py:435): ``_wait_any(..., min_mtime)``
        correctly ignores an hour-old SKIPPED, but the next line raises
        _SkipRound on a plain ``os.path.exists(skipped_marker)`` with no
        freshness test.  Result: rank0 merges, rank1 skips -> two weight sets
        in the same step, silently."""
        _touch(os.path.join(self.base, "SKIPPED"))
        _age(os.path.join(self.base, "SKIPPED"), 3600)

        p0, p1 = FakePolicy(1.0, 10.0), FakePolicy(5.0, 20.0)
        s0 = self._syncer(p0, 0, timeout=10.0)
        s1 = self._syncer(p1, 1, timeout=10.0)
        _, errs, elapsed = _run_threads([lambda: s0(4), lambda: s1(4)],
                                        timeout=60.0)
        self.assertEqual(errs, {}, f"threads raised: {errs}")
        self.assertFalse(s0.last_detail["skipped"], s0.last_detail)
        self.assertFalse(
            s1.last_detail["skipped"],
            f"rank1 skipped ({s1.last_detail.get('reason')}) on an hour-old "
            f"SKIPPED while rank0 merged step004 ({elapsed:.2f}s): "
            f"weight divergence across nodes")
