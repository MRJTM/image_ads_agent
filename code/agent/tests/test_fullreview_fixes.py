#!/usr/bin/env python3
"""Regression tests for tmp/output/20261129_plan_ctr_fullreview (F1-F6, C1-C9, M2/M4-M6).

Every test drives the REAL production function / shell function; only models,
GPUs, the vLLM HTTP server and nvidia-smi are replaced by stubs.

Run:
    python3 -m unittest discover -s code/agent/tests
"""
from __future__ import annotations

import itertools
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

RL_DIR = Path(__file__).resolve().parents[1]        # .../code/agent
REPO = RL_DIR.parents[1]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from code.agent.trainer import planner_policy_trainer  # noqa: E402
from code.agent.eval import metrics  # noqa: E402
from code.agent.train import train_planner_policy_multinode  # noqa: E402
from code.agent.train import train_planner_policy_step  # noqa: E402
from code.agent.trainer import scheduler  # noqa: E402
from code.agent.inference import vllm_backend  # noqa: E402
from code.agent.tests.test_guards import (_LONG_ZH, _PlanRMRollout, _ScriptedPolicy,  # noqa: E402
                         _StubAdvTrainer, _plan_json)

ENTRY = RL_DIR / "script" / "train_planner_policy_debug.sh"
GUARD = RL_DIR / "script" / "launch_vllm_guarded.sh"
SUBMIT = REPO / "tmp" / "submit" / "planctr_1x8_20261130a" / "submit.yaml"
B_METRICS = REPO / "tmp/output/rl/planctr_1x8_20261129b/overlap1_steps200/step_metrics.jsonl"


class _Env(unittest.TestCase):
    """setUp/tearDown for env overrides (None = unset)."""

    ENV: dict = {}

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = self._tmp.name
        for k, v in self.ENV.items():
            self.addCleanup(self._put, k, os.environ.get(k))
            self._put(k, v)

    @staticmethod
    def _put(k, v):
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _shell_function(src: str, name: str) -> str:
    """Extract ``name() { ... }`` (top-level, closing brace in column 0)."""
    m = re.search(rf"^{name}\(\) \{{.*?^\}}\n", src, re.S | re.M)
    assert m, f"{name} not found"
    return m.group(0)


def _mk_exec(path: str, body: str) -> str:
    with open(path, "w") as f:
        f.write(body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return path


# ===========================================================================
# F1: KL is forwarded on the PHASES path and actually produces a KL value
# ===========================================================================
class F1KlForwardingTest(_Env):
    def _phase_args(self, extra_env: str = "") -> list:
        src = ENTRY.read_text()
        script = textwrap.dedent(f"""
            MODE=train; LIMIT_CASES=0; GROUP_SIZE=16; IMGS_PER_PLAN=2; SEED=1
            POLICY_BATCH=8; CASE_BATCH=2; POLICY_LOGPROB_BATCH=1; POLICY_LOGPROB_CHUNK=0
            CTR_DEVICE=cuda:0; POLICY_DEVICE=cuda:0; FLUX_MODEL=flux-3-klein
            REWARD_MODE=plan_rm; M={self.tmp}; CASES_FILE=tmp/output/rl/_dataset_cache/train_cases.json
            SAVE_EVERY=20; AUTO_RESUME=1; CASES_PER_STEP=2; ROLLOUT_BACKEND=vllm
            {extra_env}
        """) + _shell_function(src, "phase_args") + textwrap.dedent("""
            phase_args 1 900 run/tag
            printf '%s\\n' "${PHASE_ARGS[@]}"
        """)
        out = subprocess.run(["bash", "-c", script], capture_output=True,
                             text=True, check=True).stdout
        return out.splitlines()

    @staticmethod
    def _val(args, flag):
        return args[args.index(flag) + 1]

    def test_phase_args_carry_kl_eps_save_every_cases_resume(self):
        a = self._phase_args("KL_COEF=0.04; CLIP=0.2; TEMPERATURE=1.0; TOP_P=0.95")
        self.assertEqual(self._val(a, "--kl-coef"), "0.04")
        self.assertEqual(self._val(a, "--eps"), "0.2")
        self.assertEqual(self._val(a, "--temperature"), "1.0")
        self.assertEqual(self._val(a, "--top-p"), "0.95")
        self.assertEqual(self._val(a, "--save-every"), "20")
        self.assertEqual(self._val(a, "--cases"),
                         "tmp/output/rl/_dataset_cache/train_cases.json")
        self.assertEqual(self._val(a, "--auto-resume"), "1")
        self.assertEqual(self._val(a, "--rollout-backend"), "vllm")
        self.assertEqual(self._val(a, "--cases-per-step"), "2")

    def test_kl_flag_parses_into_run_debug_args(self):
        # the exact flags the entry emits must be accepted by train_planner_policy_step's parser
        a = self._phase_args("KL_COEF=0.04")
        with mock.patch.object(sys, "argv", ["train_planner_policy_step.py"] + a + ["--dry-run"]), \
                mock.patch.object(train_planner_policy_step.mn_mod, "dry_run_report",
                                  return_value=0) as dr, \
                mock.patch.object(train_planner_policy_step, "select_cases", return_value=[]):
            train_planner_policy_step.main()
        self.assertTrue(dr.called)

    def test_kl_metric_nonzero_only_with_kl_coef(self):
        tap = metrics._RatioTap()
        new = torch.tensor([-1.0, -0.5, -2.0])
        old = torch.tensor([-1.2, -0.4, -2.5])
        ref = torch.tensor([-1.5, -0.9, -2.2])
        tap.add(new, old, eps=0.2, kl_coef=0.0, ref_lp=ref)
        self.assertEqual(tap.summary()["kl"], 0.0)
        tap.reset()
        tap.add(new, old, eps=0.2, kl_coef=0.04, ref_lp=ref)
        self.assertGreater(tap.summary()["kl"], 0.0)

    def test_kl_term_changes_the_loss(self):
        tr = object.__new__(planner_policy_trainer.GRPOTrainer)
        tr.eps, tr.kl_coef, tr._current_ref_lp = 0.2, 0.0, None
        new = torch.tensor([-1.0, -0.5], requires_grad=True)
        old = torch.tensor([-1.0, -0.5])
        tr._current_ref_lp = torch.tensor([-2.0, -1.5])
        l0, _ = planner_policy_trainer.GRPOTrainer._plan_loss.__wrapped__(tr, new, old, 1.0, 2, 1.0) \
            if hasattr(planner_policy_trainer.GRPOTrainer._plan_loss, "__wrapped__") else \
            planner_policy_trainer.GRPOTrainer._plan_loss(tr, new, old, 1.0, 2, 1.0)
        tr.kl_coef = 0.04
        l1, _ = planner_policy_trainer.GRPOTrainer._plan_loss.__wrapped__(tr, new, old, 1.0, 2, 1.0) \
            if hasattr(planner_policy_trainer.GRPOTrainer._plan_loss, "__wrapped__") else \
            planner_policy_trainer.GRPOTrainer._plan_loss(tr, new, old, 1.0, 2, 1.0)
        self.assertGreater(float(l1), float(l0))


# ===========================================================================
# F2: local data parallel launcher + guard GPU mapping + barrier/sync root
# ===========================================================================
class F2LocalDpLauncherTest(_Env):
    def _run(self, plan, fail_rank=None, local_dp=4, sleep_s=30):
        src = ENTRY.read_text()
        pdir = os.path.join(self.tmp, "pdir")
        os.makedirs(pdir)
        fake = _mk_exec(os.path.join(self.tmp, "fakepy"), textwrap.dedent(f"""\
            #!/bin/bash
            out="{pdir}/argv_${{RL_NODE_ID}}"
            {{ echo "CVD=$CUDA_VISIBLE_DEVICES"; echo "PORT=$VLLM_PORT";
               echo "NODE=$RL_NODE_ID"; echo "SWEEP=$VLLM_GLOBAL_SWEEP";
               echo "SYNC=$RL_SYNC_ROOT"; echo "VGPU=$VLLM_GPU";
               printf 'ARG %s\\n' "$@"; }} > "$out"
            if [ "$RL_NODE_ID" = "localr{fail_rank}" ]; then exit 7; fi
            sleep {sleep_s}
            """))
        stub_fns = textwrap.dedent("""
            phase_args() { PHASE_ARGS=(--mode train --run-name "$3"); }
        """)
        script = textwrap.dedent(f"""
            PLOG={self.tmp}/plog; STAGE_ROOT={self.tmp}/stage; RUN_NAME=r
            LOCAL_DP={local_dp}; GPU_PLAN='{plan}'; PY={fake}
            LOCAL_DP_STAGGER=0; LOCAL_DP_POLL=1; VLLM_PORT=8127
        """) + stub_fns + _shell_function(src, "run_local_dp") + textwrap.dedent(f"""
            t0=$(date +%s)
            run_local_dp 1 900 TAG {pdir}
            echo "RC=$RC SECS=$(( $(date +%s) - t0 ))"
        """)
        out = subprocess.run(["bash", "-c", script], capture_output=True,
                             text=True, timeout=120).stdout
        return out, pdir

    def test_four_ranks_get_card_pairs_ports_and_rank_ids(self):
        out, pdir = self._run("0:policy,1:vllm,2:policy,3:vllm,"
                              "4:policy,5:vllm,6:policy,7:vllm", sleep_s=1)
        self.assertIn("RC=0", out)
        for i, (cvd, port) in enumerate([("0,1", 8127), ("2,3", 8137),
                                         ("4,5", 8147), ("6,7", 8157)]):
            body = Path(pdir, f"argv_localr{i}").read_text()
            self.assertIn(f"CVD={cvd}\n", body)
            self.assertIn(f"PORT={port}\n", body)
            self.assertIn("SWEEP=0\n", body)
            self.assertIn("VGPU=1\n", body)
            args = [l[4:] for l in body.splitlines() if l.startswith("ARG ")]
            self.assertEqual(args[args.index("--num-nodes") + 1], "4")
            self.assertEqual(args[args.index("--node-rank") + 1], str(i))
            self.assertEqual(args[args.index("--vllm-port") + 1], str(port))
            self.assertEqual(args[args.index("--gpu-plan") + 1], "0:policy,1:vllm")
            self.assertEqual(args[args.index("--sync-every") + 1], "20")

    def test_fail_fast_propagates_nonzero_rc(self):
        out, _ = self._run("0:policy,1:vllm,2:policy,3:vllm,"
                           "4:policy,5:vllm,6:policy,7:vllm", fail_rank=2)
        m = re.search(r"RC=(\d+) SECS=(\d+)", out)
        self.assertEqual(m.group(1), "7")
        self.assertLess(int(m.group(2)), 25)      # siblings killed, not waited
        plog = Path(self.tmp, "plog").read_text()
        self.assertIn("LOCAL_DP_FAIL_FAST rank=2 rc=7", plog)

    def test_plan_mismatch_refuses_to_launch(self):
        out, pdir = self._run("0:policy,1:vllm", fail_rank=None)
        self.assertIn("RC=5", out)
        self.assertEqual(os.listdir(pdir), [])

    def test_vllm_gpu_parse_takes_first_card_only(self):
        src = ENTRY.read_text()
        m = re.search(r"VLLM_GPU=\$\(awk.*?<<< \"\$GPU_PLAN\"\)", src, re.S)
        script = ('GPU_PLAN="0:policy,1:vllm,2:policy,3:vllm"\n' + m.group(0)
                  + '\necho "[$VLLM_GPU]"')
        out = subprocess.run(["bash", "-c", script], capture_output=True,
                             text=True).stdout.strip()
        self.assertEqual(out, "[1]")


class F2GuardGpuMappingTest(_Env):
    """launch_vllm_guarded.sh: local index -> physical card; eager default 0; 40 seqs."""

    ENV = {"VLLM_ENFORCE_EAGER": None, "VLLM_MAX_NUM_SEQS": None,
           "VLLM_GLOBAL_SWEEP": None}

    def _run_guard(self, cvd: str, extra_env=None):
        bindir = os.path.join(self.tmp, "bin")
        os.makedirs(bindir)
        smi_log = os.path.join(self.tmp, "smi.log")
        _mk_exec(os.path.join(bindir, "nvidia-smi"),
                 f"#!/bin/bash\necho \"$@\" >> {smi_log}\necho 0\n")
        _mk_exec(os.path.join(bindir, "free"), textwrap.dedent("""\
            #!/bin/bash
            echo "              total        used        free      shared  buff/cache   available"
            echo "Mem:            800          50          10           0         740         700"
            """))
        eng_log = os.path.join(self.tmp, "engine.log")
        fake_py = _mk_exec(os.path.join(self.tmp, "vpy"), textwrap.dedent(f"""\
            #!/bin/bash
            {{ echo "CVD=$CUDA_VISIBLE_DEVICES"; echo "VLLM_PORT=${{VLLM_PORT:-<unset>}}";
               printf 'ARG %s\\n' "$@"; }} > {eng_log}
            exit 0
            """))
        env = dict(os.environ)
        env.update({"PATH": bindir + os.pathsep + env["PATH"],
                    "CUDA_VISIBLE_DEVICES": cvd, "VLLM_PY": fake_py,
                    "LOGDIR": os.path.join(self.tmp, "glog"),
                    "VLLM_PORT": "8137", "TMPDIR": self.tmp})
        env.update(extra_env or {})
        subprocess.run(["bash", str(GUARD), "1", "/model", "8137", "60"],
                       env=env, capture_output=True, text=True, timeout=120)
        return (Path(smi_log).read_text() if os.path.exists(smi_log) else "",
                Path(eng_log).read_text() if os.path.exists(eng_log) else "")

    def test_local_index_maps_to_physical_card(self):
        smi, eng = self._run_guard("4,5")
        self.assertIn("CVD=5\n", eng)
        self.assertIn("-i 5", smi)
        self.assertNotIn("-i 1", smi)

    def test_defaults_eager_off_40_seqs_and_no_internal_vllm_port(self):
        _smi, eng = self._run_guard("0,1")
        args = [l[4:] for l in eng.splitlines() if l.startswith("ARG ")]
        self.assertNotIn("--enforce-eager", args)
        self.assertEqual(args[args.index("--max-num-seqs") + 1], "40")
        self.assertEqual(args[args.index("--port") + 1], "8137")
        self.assertIn("VLLM_PORT=<unset>", eng)

    def test_true_string_enables_eager(self):
        _smi, eng = self._run_guard("0,1", {"VLLM_ENFORCE_EAGER": "true"})
        self.assertIn("ARG --enforce-eager", eng)


class F2MultinodeHelpersTest(_Env):
    ENV = {"RL_SYNC_ROOT": None, "RL_LAUNCH_T0": None}

    def test_fedavg_sync_root_override(self):
        os.environ["RL_SYNC_ROOT"] = os.path.join(self.tmp, "local_sync")
        fed = train_planner_policy_multinode.FedAvgSync(None, "/shared/run", 0, 4, 20)
        self.assertEqual(fed.sync_root, os.path.join(self.tmp, "local_sync"))
        os.environ.pop("RL_SYNC_ROOT")
        fed = train_planner_policy_multinode.FedAvgSync(None, "/shared/run", 0, 4, 20)
        self.assertEqual(fed.sync_root, "/shared/run/sync")

    def test_start_barrier_waits_for_all_and_ignores_stale(self):
        out = self.tmp
        os.makedirs(os.path.join(out, "ready"))
        stale = os.path.join(out, "ready", "rank1")
        Path(stale).write_text("old")
        os.utime(stale, (time.time() - 3600, time.time() - 3600))
        os.environ["RL_LAUNCH_T0"] = str(time.time() - 1)
        res = {}

        def _r0():
            res[0] = train_planner_policy_multinode.start_barrier(out, 0, 2, timeout=10, poll=0.2)
        th = threading.Thread(target=_r0)
        th.start()
        time.sleep(0.8)
        self.assertTrue(th.is_alive())            # stale rank1 file ignored
        train_planner_policy_multinode.start_barrier(out, 1, 2, timeout=10, poll=0.2)
        th.join(5)
        self.assertTrue(res[0]["barrier_ok"])


# ===========================================================================
# F3: infra errors never blacklist; poison needs 2 failures; stop -> rc != 0
# ===========================================================================
class _FlakyPolicy:
    def __init__(self, errors):
        self.errors = dict(errors)     # cid -> list of exceptions (then OK)
        self.calls = []

    def sample(self, case, group_size=4, temperature=1.0, top_p=0.95,
               seed=None, batch_size=None):
        cid = str(case.get("carousel_id"))
        self.calls.append(cid)
        q = self.errors.get(cid) or []
        if q:
            raise q.pop(0)
        return {"samples": [{"text": "x", "token_ids": [1, 2]}
                            for _ in range(group_size)],
                "candidates": {}, "prompt_len": 3}


class F3InfraVsPoisonTest(_Env):
    ENV = {"RL_SAMPLE_ATTEMPTS": None}

    def test_classification(self):
        self.assertTrue(scheduler.is_infra_error(RuntimeError(
            "vLLM request /v1/chat/completions failed: URLError(ConnectionRefusedError(111))")))
        self.assertTrue(scheduler.is_infra_error(RuntimeError(
            "vLLM HTTP 503 on /v1/chat/completions: overloaded")))
        self.assertTrue(scheduler.is_infra_error(TimeoutError("timed out")))
        self.assertFalse(scheduler.is_infra_error(RuntimeError(
            'vLLM HTTP 400 on /v1/chat/completions: {"error":{"message":'
            '"Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK"')))

    def test_infra_failure_is_not_blacklisted(self):
        err = lambda: RuntimeError("vLLM request /v1/chat/completions failed: "  # noqa: E731
                                   "URLError(ConnectionRefusedError(111))")
        pol = _FlakyPolicy({"a": [err(), err()]})
        out, _ = scheduler._sample_group(pol, [{"carousel_id": "a"}], 0, 0, 2,
                                         1.0, 0.95, None, None)
        self.assertIn("infra_error", out[0])
        self.assertNotIn("sample_error", out[0])

    def test_one_transient_case_error_then_success_is_fine(self):
        pol = _FlakyPolicy({"a": [ValueError("bad png once")]})
        out, _ = scheduler._sample_group(pol, [{"carousel_id": "a"}], 0, 0, 2,
                                         1.0, 0.95, None, None)
        self.assertNotIn("sample_error", out[0])
        self.assertEqual(pol.calls, ["a", "a"])

    def test_two_case_errors_make_it_poison(self):
        pol = _FlakyPolicy({"a": [ValueError("png"), ValueError("png")]})
        out, _ = scheduler._sample_group(pol, [{"carousel_id": "a"}], 0, 0, 2,
                                         1.0, 0.95, None, None)
        self.assertIn("sample_error", out[0])
        self.assertEqual(out[0]["sample_attempts"], 2)

    def test_run_step_with_dead_vllm_keeps_blacklist_unchanged(self):
        bad = os.path.join(self.tmp, "bad_cases.txt")
        Path(bad).write_text("old\tkept\n")
        err = lambda: RuntimeError("vLLM request /v1/chat/completions failed: "  # noqa: E731
                                   "URLError(ConnectionRefusedError(111))")
        pol = _FlakyPolicy({"c1": [err(), err()], "c2": [err(), err()]})
        rollout = _PlanRMRollout(mock.Mock())
        tr = _StubAdvTrainer(pol, rollout, self.tmp)
        with mock.patch.dict(os.environ, {"BAD_CASES_FILE": bad}):
            st = scheduler.run_step(tr, [{"carousel_id": "c1"},
                                         {"carousel_id": "c2"}], 0,
                                    group_size=2, imgs_per_plan=1,
                                    overlap=False, case_batch=2)
        self.assertEqual(Path(bad).read_text(), "old\tkept\n")
        self.assertFalse(st.get("bad_cases"))
        self.assertEqual(st["infra_error_n"], 2)
        self.assertEqual(st["empty_sample_n"], 4)


class _FakeVr:
    def __init__(self, dead=False):
        self.dead = dead
        self.restarts = 0
        self.enforce_eager = False

    def alive(self):
        return not self.dead

    def restart(self, model_dir=None):
        self.restarts += 1
        self.dead = False

    def warmup(self):
        return 0.1

    def counters_snapshot(self):
        return {"logprob_truncated": 3 * self.restarts, "no_token_ids": 0}


class _Pol:
    def __init__(self, vr=None, save_sleep=0.0, norms=None):
        if vr is not None:
            self._rollout = vr
        self.saved = []
        self.save_sleep = save_sleep
        self._norms = itertools.count(1.0, 0.01) if norms is None else norms

    def lora_norm(self):
        return next(self._norms)

    def save_adapter(self, path):
        time.sleep(self.save_sleep)
        self.saved.append(os.path.basename(path))


class _FakeTrainer:
    def __init__(self, *a, **kw):
        pass

    @staticmethod
    def format_metrics(m):
        return "metrics"


def _args(**kw):
    base = dict(node_rank=0, num_nodes=1, cases_per_step=1, max_steps=8,
                sync_every=0, lr=1e-6, eps=0.2, kl_coef=0.04, group_size=2,
                imgs_per_plan=1, temperature=1.0, top_p=0.95, seed=None,
                overlap=False, case_batch=1, policy_batch=None,
                save_every=1000, cases="<test>", rollout_root="/tmp/nonexistent")
    base.update(kw)
    return SimpleNamespace(**base)


def _healthy_step(trainer, chunk, step, *a, **kw):
    return {"step": step, "parse_fail_rate": 0.0, "unscored_rate": 0.0,
            "adv_spread": 3.0, "mean_reward": 0.01 * step,
            "fail_reward_used": -10.0, "step_seconds": 20.0,
            "sm_gpu0_mean": 60.0, "sm_gpu1_mean": 40.0, "_defer_write": True}


class _LoopCase(_Env):
    ENV = {"RL_VAL_CASES_FILE": None, "RL_UTIL_PATIENCE": None,
           "RL_VLLM_MAX_RESPAWNS": None, "RL_DEGENERATE_PATIENCE": None,
           "RL_UTIL_WARMUP": None, "BAD_CASES_FILE": None}

    def loop(self, policy, args, step_fn=_healthy_step, n_cases=30,
             out_dir=None, rank_dir=None):
        cases = [{"carousel_id": f"c{i}"} for i in range(n_cases)]
        out_dir = out_dir or self.tmp
        rank_dir = rank_dir or out_dir
        with mock.patch.object(train_planner_policy_step.grpo_mod, "GRPOTrainer", _FakeTrainer), \
                mock.patch.object(train_planner_policy_step.sched_mod, "run_step",
                                  side_effect=step_fn):
            hist = train_planner_policy_step.run_multinode(policy, None, cases, out_dir=out_dir,
                                           rank_dir=rank_dir, args=args)
        rows = [json.loads(l) for l in
                Path(rank_dir, "step_metrics.jsonl").read_text().splitlines() if l]
        return hist, rows


class F3StopCodesTest(_LoopCase):
    def test_degenerate_stop_sets_rc7_and_marker(self):
        def dead(trainer, chunk, step, *a, **kw):
            return {"step": step, "parse_fail_rate": 1.0, "unscored_rate": 1.0,
                    "adv_spread": 0.0, "mean_reward": -10.0,
                    "fail_reward_used": -10.0, "_defer_write": True}
        args = _args(max_steps=20)
        hist, rows = self.loop(_Pol(), args, dead)
        self.assertEqual(args.stop_rc, train_planner_policy_step.RC_DEGENERATE)
        self.assertEqual(len(hist), 5)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "DEGENERATE_STOP")))
        self.assertIn("guard_stop", rows[-1])

    def test_dead_vllm_is_respawned_then_budget_stops_with_rc8(self):
        os.environ["RL_VLLM_MAX_RESPAWNS"] = "1"
        vr = _FakeVr(dead=True)                # dead before step 0

        def step_fn(trainer, chunk, step, *a, **kw):
            if step == 2:
                vr.dead = True                 # dies again mid-run
            return _healthy_step(trainer, chunk, step)
        args = _args(max_steps=10)
        hist, rows = self.loop(_Pol(vr), args, step_fn)
        self.assertEqual(vr.restarts, 1)
        self.assertEqual(rows[0]["vllm_respawns"], 1)
        self.assertEqual(rows[2]["vllm_alive"], 0)
        self.assertEqual(len(hist), 3)
        self.assertEqual(rows[-1]["step"], 3)  # the INFRA_STOP marker row
        self.assertEqual(args.stop_rc, train_planner_policy_step.RC_INFRA)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "INFRA_STOP")))

    def test_healthy_run_exits_rc0(self):
        args = _args(max_steps=8)
        hist, _ = self.loop(_Pol(), args)
        self.assertEqual(args.stop_rc, 0)
        self.assertEqual(len(hist), 8)


# ===========================================================================
# F4: NaN never reaches optimizer.step()
# ===========================================================================
class F4NanSkipTest(_Env):
    def _trainer(self):
        w = torch.nn.Parameter(torch.ones(3))
        return SimpleNamespace(params=[w], max_grad_norm=1.0,
                               optimizer=torch.optim.SGD([w], lr=0.1), w=w)

    def test_nonfinite_grad_skips_step_and_clears_grads(self):
        tr = self._trainer()
        (tr.w * float("nan")).sum().backward()
        out = scheduler.apply_update(tr, 1.0, step=3)
        self.assertEqual(out["nan_skip"], 1)
        self.assertEqual(out["grad_nonfinite"], 1)
        self.assertTrue(torch.equal(tr.w.detach(), torch.ones(3)))
        self.assertIsNone(tr.w.grad)

    def test_nan_loss_with_finite_grad_also_skips(self):
        tr = self._trainer()
        tr.w.sum().backward()
        out = scheduler.apply_update(tr, float("nan"))
        self.assertEqual(out["nan_skip"], 1)
        self.assertEqual(out["grad_nonfinite"], 0)
        self.assertTrue(torch.equal(tr.w.detach(), torch.ones(3)))

    def test_finite_step_updates(self):
        tr = self._trainer()
        tr.w.sum().backward()
        out = scheduler.apply_update(tr, 1.0)
        self.assertEqual(out["nan_skip"], 0)
        self.assertFalse(torch.equal(tr.w.detach(), torch.ones(3)))
        self.assertTrue(torch.isfinite(tr.w).all())

    def test_run_step_marks_nan_skip_and_lora_stays_finite(self):
        w = torch.nn.Parameter(torch.ones(3))

        class _T(_StubAdvTrainer):
            params = [w]
            optimizer = torch.optim.SGD([w], lr=0.1)
            poison = True

            def _case_loss(self, bundle, rewards, parse_ok, loss_scale):
                loss = (w * (float("nan") if _T.poison else 1.0)).sum()
                loss.backward()
                return {"loss": float(loss.item()), "advantages": [0.0] * len(rewards),
                        "ratio_mean": 1.0, "tokens": 3, "skipped": 0,
                        "logprob_seconds": 0.0}

        texts = [_plan_json(_LONG_ZH + "甲"), _plan_json(_LONG_ZH + "乙")]
        rm = mock.Mock()
        rm.score_case_plans = lambda case, plans: [1.0, 2.0][:len(plans)]
        del rm.score_group_plans
        tr = _T(_ScriptedPolicy(texts), _PlanRMRollout(rm), self.tmp)
        st = scheduler.run_step(tr, [{"carousel_id": "c"}], 0, group_size=2,
                                imgs_per_plan=1, overlap=False)
        self.assertEqual(st["nan_skip"], 1)
        self.assertTrue(torch.equal(w.detach(), torch.ones(3)))
        _T.poison = False
        st = scheduler.run_step(tr, [{"carousel_id": "c"}], 1, group_size=2,
                                imgs_per_plan=1, overlap=False)
        self.assertEqual(st["nan_skip"], 0)
        self.assertTrue(torch.isfinite(w).all())
        self.assertFalse(torch.equal(w.detach(), torch.ones(3)))

    def test_case_loss_drops_a_nan_completion_but_keeps_the_rest(self):
        class _P:
            logprob_batch = True
            device = "cpu"

            def __init__(self):
                self.w = torch.nn.Parameter(torch.zeros(1))

            def train(self):
                pass

            def completion_logprobs_batch(self, inputs, ids_list):
                return [self.w.expand(len(ids)) - 1.0 for ids in ids_list]

        tr = object.__new__(planner_policy_trainer.GRPOTrainer)
        tr.policy, tr.eps, tr.kl_coef, tr.ref_kl = _P(), 0.2, 0.0, False
        tr._current_ref_lp = None
        bundle = {"inputs": {"input_ids": torch.zeros(1, 4)},
                  "samples": [
                      {"token_ids": [1, 2, 3], "old_logprobs": [-1.0] * 3},
                      {"token_ids": [1, 2, 3], "old_logprobs": [float("nan"), -1, -1]},
                      {"token_ids": [1, 2, 3], "old_logprobs": [float("-inf"), -1, -1]}]}
        res = planner_policy_trainer.GRPOTrainer._case_loss(tr, bundle, [1.0, 0.0, 0.5],
                                          [True] * 3, 1.0)
        self.assertEqual(res["nonfinite_terms"], 1)     # NaN dropped
        self.assertTrue(math.isfinite(res["loss"]))      # -inf is clamped, finite
        self.assertTrue(torch.isfinite(tr.policy.w.grad).all())


# ===========================================================================
# F5: utilisation / throughput / learning-signal breaker
# ===========================================================================
def _row(**kw):
    base = {"mean_reward": 0.0, "step_seconds": 25.0, "lora_norm_delta": 1e-3,
            "sm_gpu0_mean": 60, "sm_gpu1_mean": 30, "sm_gpu2_mean": 45,
            "sm_gpu3_mean": 30, "sm_gpu4_mean": 60, "sm_gpu5_mean": 30,
            "sm_gpu6_mean": 60, "sm_gpu7_mean": 30, "gate_fail_rate": 0.1}
    base.update(kw)
    return base


class F5RunGuardTest(unittest.TestCase):
    def _feed(self, rows, **kw):
        g = train_planner_policy_step.RunGuard(**kw)
        for i, r in enumerate(rows):
            reason = g.update(dict(r))
            if reason:
                return i, reason
        return None, None

    def test_healthy_4x2_never_trips(self):
        rows = [_row(mean_reward=0.001 * i + 0.05 * math.sin(i),
                     lora_norm_delta=(4e-4 if i % 3 else -2e-4),
                     step_seconds=25 + (i % 7))
                for i in range(300)]
        self.assertEqual(self._feed(rows), (None, None))

    def test_low_8card_sm_trips_after_warmup_plus_patience(self):
        rows = [_row(**{f"sm_gpu{g}_mean": 0.0 for g in range(2, 8)})
                for _ in range(30)]
        i, reason = self._feed(rows)
        self.assertEqual(i, 14)                    # warmup 10 + 5
        self.assertTrue(reason.startswith("low_sm"))

    def test_step_seconds_doubling_trips(self):
        rows = [_row() for _ in range(20)] + [_row(step_seconds=60) for _ in range(10)]
        i, reason = self._feed(rows)
        self.assertEqual(i, 24)
        self.assertTrue(reason.startswith("slow_step"))

    def test_frozen_lora_and_flat_reward_trips_but_not_when_reward_rises(self):
        flat = [_row(lora_norm_delta=0.0, mean_reward=-0.5) for _ in range(30)]
        self.assertTrue(self._feed(flat)[1].startswith("no_learning"))
        rising = [_row(lora_norm_delta=0.0, mean_reward=0.01 * i) for i in range(30)]
        self.assertEqual(self._feed(rising), (None, None))

    def test_nan_skip_gate_and_fedavg_skips(self):
        self.assertTrue(self._feed([_row(nan_skip=1)] * 6)[1].startswith("nan_skip"))
        self.assertTrue(self._feed([_row(gate_fail_rate=0.6)] * 6)[1]
                        .startswith("gate_fail"))
        rows = []
        for r in range(3):
            rows += [_row()] * 19 + [_row(fedavg_mode="fedavg", fedavg_skipped=1)]
        i, reason = self._feed(rows)
        self.assertEqual(i, 39)
        self.assertIn("fedavg_skip", reason)

    @unittest.skipUnless(B_METRICS.is_file(), "11-29b metrics not on disk")
    def test_replay_of_the_11_29b_run_trips_on_low_sm(self):
        rows = [json.loads(l) for l in B_METRICS.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if "step" in r]
        i, reason = self._feed(rows)
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("low_sm"))
        self.assertLessEqual(i, 15)
        # the legacy reward-only breaker never fired on the same rows
        self.assertFalse(any(train_planner_policy_step.is_degenerate_step(r, -10.0) for r in rows))


# ===========================================================================
# F6: degradations are fields; eager defaults agree; M4/M5
# ===========================================================================
class F6BackendFieldsTest(_Env):
    ENV = {"VLLM_ENFORCE_EAGER": None, "VLLM_GLOBAL_SWEEP": None,
           "VLLM_GPU_UTIL_STRICT": None}

    def test_eager_parse_true_string_m4(self):
        os.environ["VLLM_ENFORCE_EAGER"] = "true"
        g = vllm_backend.VllmGuard(device=1, port=1, gpu_util=0.30)
        self.assertTrue(g.enforce_eager)
        self.assertEqual(g.gpu_util, 0.30)          # eager: no capture bump

    def test_default_is_cuda_graphs_and_util_bump_is_reported(self):
        g = vllm_backend.VllmGuard(device=1, port=1, gpu_util=0.30)
        self.assertFalse(g.enforce_eager)
        self.assertEqual(g.requested_gpu_util, 0.30)
        self.assertEqual(g.gpu_util, 0.55)

    def test_guard_env_is_explicit(self):
        g = vllm_backend.VllmGuard(device=1, port=1, gpu_util=0.30,
                                   enforce_eager=True, log_dir=self.tmp)
        with mock.patch.object(vllm_backend.subprocess, "Popen") as pop, \
                mock.patch.object(g, "wait_ready"), \
                mock.patch.object(g, "_port_open", return_value=False):
            g.start("/model")
        self.assertEqual(pop.call_args.kwargs["env"]["VLLM_ENFORCE_EAGER"], "1")
        self.assertNotEqual(os.environ.get("VLLM_ENFORCE_EAGER"), "1")  # M5

    def test_run_debug_no_longer_mutates_eager_env_m5(self):
        src = (RL_DIR / "train" / "train_planner_policy_step.py").read_text()
        self.assertNotIn('os.environ["VLLM_ENFORCE_EAGER"] = "1"', src)
        self.assertIn("enforce_eager=True", src)

    def test_scoped_sweep_never_pkills_other_engines(self):
        os.environ["VLLM_GLOBAL_SWEEP"] = "0"
        g = vllm_backend.VllmGuard(device=1, port=1)
        g._proc = mock.Mock()
        with mock.patch.object(g, "_port_open", return_value=True), \
                mock.patch.object(vllm_backend.time, "sleep"), \
                mock.patch.object(vllm_backend.time, "time",
                                  side_effect=itertools.count(0, 50)), \
                mock.patch.object(vllm_backend.subprocess, "run") as run:
            g.stop()
        run.assert_not_called()

    def test_truncation_and_missing_ids_are_counted(self):
        # 20261201: VLLM_STRICT=1 (default) now raises on these; the legacy
        # count-and-continue behaviour is what VLLM_STRICT=0 keeps.
        self.addCleanup(self._put, "VLLM_STRICT", os.environ.get("VLLM_STRICT"))
        os.environ["VLLM_STRICT"] = "0"
        vr = vllm_backend.VllmRollout(
            "/m", 1, prompt_builder=lambda c: ([{"role": "user", "content": "x"}], [], {}))
        resp = {"prompt_token_ids": [1, 2], "choices": [
            {"index": 0, "token_ids": [5, 6, 7], "message": {"content": "a"},
             "logprobs": {"content": [{"logprob": -1.0}, {"logprob": -1.0}]}},
            {"index": 1, "message": {"content": "b"}}]}
        with mock.patch.object(vr, "_request", return_value=resp):
            out = vr.sample_case({"carousel_id": "c"}, group_size=2)
        self.assertEqual(len(out["samples"][0]["ids"]), 2)
        c = vr.counters_snapshot()
        self.assertEqual(c["logprob_truncated"], 1)
        self.assertEqual(c["no_token_ids"], 1)


class F6RowFieldsTest(_LoopCase):
    def test_every_row_carries_backend_fields(self):
        vr = _FakeVr()
        args = _args(max_steps=3)
        args.backend_info = {"vllm_backend_requested": "vllm",
                             "vllm_backend_used": "vllm", "hf_fallback": 0,
                             "vllm_eager": 0, "vllm_gpu_util_effective": 0.55}
        _h, rows = self.loop(_Pol(vr), args)
        for r in rows:
            for k in ("vllm_backend_used", "hf_fallback", "vllm_eager",
                      "logprob_truncated", "vllm_alive", "vllm_respawns",
                      "kl_coef", "wall_seconds", "ckpt_seconds"):
                self.assertIn(k, r)
            self.assertEqual(r["vllm_backend_used"], "vllm")
            self.assertEqual(r["kl_coef"], 0.04)

    def test_hf_fallback_row(self):
        args = _args(max_steps=1)
        args.backend_info = {"vllm_backend_requested": "vllm",
                             "vllm_backend_used": "hf", "hf_fallback": 1}
        _h, rows = self.loop(_Pol(), args)
        self.assertEqual(rows[0]["vllm_backend_used"], "hf")
        self.assertEqual(rows[0]["hf_fallback"], 1)
        self.assertEqual(rows[0]["vllm_alive"], 0)


# ===========================================================================
# C1/C3/C4: append-once rows, honest wall time, resume cursor
# ===========================================================================
class C1C3C4LoopTest(_LoopCase):
    def test_rows_are_appended_once_and_parse(self):
        args = _args(max_steps=6, num_nodes=2)
        rank_dir = os.path.join(self.tmp, "rank0")
        os.makedirs(rank_dir)
        _h, rows = self.loop(_Pol(), args, rank_dir=rank_dir)
        self.assertEqual([r["step"] for r in rows], list(range(6)))
        self.assertTrue(all("_defer_write" not in r for r in rows))
        shared = Path(self.tmp, "step_metrics.jsonl").read_text().splitlines()
        self.assertEqual(len(shared), 6)

    def test_run_step_defers_its_own_write(self):
        texts = [_plan_json(_LONG_ZH + "甲"), _plan_json(_LONG_ZH + "乙")]
        rm = mock.Mock()
        rm.score_case_plans = lambda case, plans: [1.0, 2.0][:len(plans)]
        del rm.score_group_plans
        tr = _StubAdvTrainer(_ScriptedPolicy(texts), _PlanRMRollout(rm), self.tmp)
        tr.defer_metrics_row = True
        st = scheduler.run_step(tr, [{"carousel_id": "c"}], 0, group_size=2,
                                imgs_per_plan=1, overlap=False)
        self.assertTrue(st["_defer_write"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "step_metrics.jsonl")))

    def test_collector_skips_deferred_rows(self):
        col = metrics.MetricsCollector(self.tmp)
        col.enrich({"step": 0, "_defer_write": True, "step_seconds": 1.0})
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "step_metrics.jsonl")))

    def test_wall_seconds_includes_checkpoint(self):
        args = _args(max_steps=2, save_every=1)
        _h, rows = self.loop(_Pol(save_sleep=0.3), args)
        for r in rows:
            self.assertGreaterEqual(r["ckpt_seconds"], 0.3)
            self.assertGreaterEqual(r["wall_seconds"], r["ckpt_seconds"])
        self.assertIn("metrics_write_seconds_prev", rows[1])

    def test_find_resume_point_takes_newest_common_step(self):
        def mk(d, step):
            p = os.path.join(self.tmp, d, f"adapter_step{step:03d}")
            os.makedirs(p)
            Path(p, "adapter_config.json").write_text("{}")
            Path(p, "adapter_model.safetensors").write_text("x")
        mk("rank0", 20), mk("rank0", 40), mk("rank1", 20)
        os.makedirs(os.path.join(self.tmp, "rank1", "adapter_step040"))  # torn
        rp = train_planner_policy_multinode.find_resume_point(self.tmp, os.path.join(self.tmp, "rank1"), 2)
        self.assertEqual(rp["step"], 20)
        self.assertEqual(rp["start_step"], 21)
        self.assertTrue(rp["adapter"].endswith("rank1/adapter_step020"))
        self.assertIsNone(train_planner_policy_multinode.find_resume_point(self.tmp, self.tmp, 1))

    def test_loop_resumes_step_and_case_cursor(self):
        args = _args(max_steps=25, start_step=21, cases_per_step=1)
        seen = []

        def step_fn(trainer, chunk, step, *a, **kw):
            seen.append(chunk[0]["carousel_id"])
            return _healthy_step(trainer, chunk, step)
        _h, rows = self.loop(_Pol(), args, step_fn)
        self.assertEqual([r["step"] for r in rows], [21, 22, 23, 24])
        self.assertEqual(rows[0]["case_offset"], 21)
        self.assertEqual(seen[0], "c21")
        self.assertEqual(rows[0]["start_step"], 21)

    def test_rewrite_last_row_is_atomic(self):
        p = os.path.join(self.tmp, "m.jsonl")
        Path(p).write_text('{"step": 0}\n{"step": 1}\n')
        train_planner_policy_multinode.rewrite_last_row(p, {"step": 1, "x": 2})
        self.assertEqual(Path(p).read_text(), '{"step": 0}\n{"step": 1, "x": 2}\n')
        self.assertEqual([f for f in os.listdir(self.tmp) if ".tmp." in f], [])


# ===========================================================================
# C2: hot-load adapters go to node-local disk, newest 2 kept
# ===========================================================================
class C2AdapterLocalTest(_Env):
    ENV = {"RL_ADAPTER_LOCAL_DIR": None}

    def test_missing_step_adapter_is_saved_locally_and_pruned(self):
        local = os.path.join(self.tmp, "local")
        shared = os.path.join(self.tmp, "shared")
        os.makedirs(shared)

        def save(path):
            os.makedirs(path, exist_ok=True)
            Path(path, "adapter_config.json").write_text("{}")
        vr = mock.Mock()
        vr.sync_adapter.return_value = 0.01
        sync = vllm_backend.AdapterSync(mock.Mock(), vr, shared, save_fn=save,
                                        local_dir=local)
        for s in range(1, 6):
            sync(s)
        self.assertEqual(sorted(os.listdir(local)),
                         ["adapter_step003", "adapter_step004"])
        self.assertEqual(os.listdir(shared), [])
        # a checkpoint the scheduler DID write on shared disk is reused as-is
        save(os.path.join(shared, "adapter_step005"))
        sync(6)
        self.assertEqual(sync.last_detail["adapter"],
                         os.path.join(shared, "adapter_step005"))

    def test_default_local_dir_is_per_rank_and_can_be_disabled(self):
        a = vllm_backend.default_local_adapter_dir("/x/run/rank0")
        b = vllm_backend.default_local_adapter_dir("/x/run/rank1")
        self.assertNotEqual(a, b)
        os.environ["RL_ADAPTER_LOCAL_DIR"] = "off"
        self.assertIsNone(vllm_backend.default_local_adapter_dir("/x"))


# ===========================================================================
# C6: plan-RM text encoding batched (one CLIP call), identical scores
# ===========================================================================
class C6PlanRMBatchTest(_Env):
    ENV = {"PLAN_RM_BATCH_TEXT": None}

    def setUp(self):
        super().setUp()
        from code.agent.model import plan_rm
        self.pr = plan_rm
        self.calls = []

        def fake_encode(texts):
            self.calls.append(len(texts))
            return np.stack([np.random.RandomState(zlib.crc32(t.encode()))
                             .randn(8).astype(np.float16) for t in texts])

        class _Model:
            def score(self, vis, mask, tt, qq, st):
                return vis.sum((1, 2)) + 2 * tt.sum(1) + 3 * qq.sum(1) + mask.sum(1)
        rm = plan_rm.PlanRM.__new__(plan_rm.PlanRM)
        rm.tdim, rm.vocab, rm.struct_dim, rm.device = 8, None, 4, "cpu"
        rm.torch, rm._lock, rm.model = torch, threading.Lock(), _Model()
        self.rm = rm
        for name, fn in (("encode_texts", fake_encode),
                         ("struct_vec", lambda r, v, d: np.zeros(d, np.float32))):
            pt = mock.patch.object(plan_rm, name, fn)
            pt.start()
            self.addCleanup(pt.stop)
        self.case = {"carousel_id": "1", "query": "running shoes", "title": "Shoes"}
        self.plans = [{"plan": "第一句。第二句。", "imgs": {"img1": {"prompt": "a red shoe"}}},
                      {"plan": "只有一句", "imgs": {}},
                      {"plan": "", "imgs": {"img1": {"prompt": "x"}, "img2": {"prompt": "y"}}}]

    def test_batched_equals_per_record_with_one_encode_call(self):
        os.environ["PLAN_RM_BATCH_TEXT"] = "0"
        legacy = self.rm.score_case_plans(self.case, self.plans)
        n_legacy = len(self.calls)
        self.calls.clear()
        os.environ["PLAN_RM_BATCH_TEXT"] = "1"
        batched = self.rm.score_case_plans(self.case, self.plans)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(n_legacy, 3 * len(self.plans))
        for a, b in zip(legacy, batched):
            self.assertAlmostEqual(a, b, places=4)

    def test_group_scoring_equals_per_case(self):
        case2 = {"carousel_id": "2", "query": "", "title": ""}
        per = [self.rm.score_case_plans(self.case, self.plans),
               self.rm.score_case_plans(case2, self.plans[:2])]
        self.calls.clear()
        grp = self.rm.score_group_plans([(self.case, self.plans),
                                         (case2, self.plans[:2])])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(grp), 2)
        for x, y in zip(per, grp):
            for a, b in zip(x, y):
                self.assertAlmostEqual(a, b, places=4)

    def test_run_step_scores_the_whole_group_in_one_call(self):
        class _GroupRM:
            calls = 0

            def score_group_plans(self, items):
                _GroupRM.calls += 1
                return [[1.0 + i for i in range(len(p))] for _c, p in items]

            def score_case_plans(self, case, plans):
                raise AssertionError("per-case path must not be used")
        texts = [_plan_json(_LONG_ZH + "甲"), _plan_json(_LONG_ZH + "乙")]
        tr = _StubAdvTrainer(_ScriptedPolicy(texts), _PlanRMRollout(_GroupRM()),
                             self.tmp)
        st = scheduler.run_step(tr, [{"carousel_id": "a"}, {"carousel_id": "b"}],
                                0, group_size=2, imgs_per_plan=1, overlap=False,
                                case_batch=2)
        self.assertEqual(_GroupRM.calls, 1)
        self.assertEqual(st["plan_rm_calls"], 1)
        self.assertEqual(st["rewards"], [1.0, 2.0, 1.0, 2.0])


# ===========================================================================
# C7: SM trace survives a kill
# ===========================================================================
class C7SmTraceTest(_Env):
    def test_incremental_flush_survives_without_stop(self):
        s = scheduler.SmSampler(self.tmp, flush_every=100, keep_seconds=0)
        for i in range(250):
            s.add_sample(1000.0 + i, {0: {"util": 1.0, "mem_used": 1, "mem_total": 2}})
        path = os.path.join(self.tmp, "sm_trace.jsonl")
        self.assertEqual(len(Path(path).read_text().splitlines()), 200)  # "killed" here
        s.flush()
        lines = Path(path).read_text().splitlines()
        self.assertEqual(len(lines), 250)
        self.assertEqual(json.loads(lines[-1])["t"], 1249.0)

    def test_memory_is_trimmed_but_window_still_works(self):
        s = scheduler.SmSampler(self.tmp, flush_every=10, keep_seconds=30)
        for i in range(100):
            s.add_sample(float(i), {0: {"util": float(i), "mem_used": 1, "mem_total": 2}})
        self.assertLessEqual(len(s.trace), 41)
        w = s.window(95, 99)
        self.assertEqual(w["gpus"]["0"]["n"], 5)


# ===========================================================================
# C9: the cases of a group are sampled concurrently on the vLLM backend
# ===========================================================================
class C9ConcurrentSampleTest(_Env):
    ENV = {"RL_SAMPLE_CONCURRENT": None}

    class _SlowVllmPolicy:
        _rollout = object()

        def sample(self, case, group_size=4, temperature=1.0, top_p=0.95,
                   seed=None, batch_size=None):
            time.sleep(0.4)
            return {"samples": [{"text": "", "token_ids": [seed]}],
                    "candidates": {}, "case": case["carousel_id"]}

    def test_parallel_and_order_and_seeds_preserved(self):
        pol = self._SlowVllmPolicy()
        cases = [{"carousel_id": "a"}, {"carousel_id": "b"}]
        out, secs = scheduler._sample_group(pol, cases, 0, 3, 2, 1.0, 0.9, 7, None)
        self.assertLess(secs, 0.75)
        self.assertEqual([o["case"] for o in out], ["a", "b"])
        self.assertEqual([o["samples"][0]["token_ids"][0] for o in out],
                         [7 + 3000, 7 + 3000 + 1])

    def test_serial_when_disabled(self):
        os.environ["RL_SAMPLE_CONCURRENT"] = "0"
        out, secs = scheduler._sample_group(self._SlowVllmPolicy(),
                                            [{"carousel_id": "a"}, {"carousel_id": "b"}],
                                            0, 0, 2, 1.0, 0.9, None, None)
        self.assertGreaterEqual(secs, 0.8)


# ===========================================================================
# M6 + D9 fields
# ===========================================================================
class M6FieldsTest(_Env):
    ENV = {"PLAN_GATE": None, "PLAN_GATE_MIN_TOKENS": None}

    def test_token_quantiles_and_gate_case_quantiles(self):
        texts = [_plan_json(_LONG_ZH + "甲"), _plan_json(_LONG_ZH + "乙")]
        rm = mock.Mock()
        rm.score_case_plans = lambda case, plans: [1.0, 2.0][:len(plans)]
        del rm.score_group_plans
        tr = _StubAdvTrainer(_ScriptedPolicy(texts, n_tokens=250),
                             _PlanRMRollout(rm), self.tmp)
        st = scheduler.run_step(tr, [{"carousel_id": "c"}], 0, group_size=2,
                                imgs_per_plan=1, overlap=False)
        self.assertEqual(st["plan_tokens_p10"], 250)
        self.assertIn("gate_fail_rate_case_p90", st)


# ===========================================================================
# Submit package (C5 val set, 4-rank plan, knobs)
# ===========================================================================
@unittest.skipUnless(SUBMIT.is_file(), "submit package not built")
class SubmitPackageTest(unittest.TestCase):
    def setUp(self):
        import yaml
        self.d = yaml.safe_load(SUBMIT.read_text())
        self.e = self.d["jobRunParams"]["envsList"]

    def test_knobs(self):
        e = self.e
        self.assertTrue(all(isinstance(v, str) for v in e.values()))
        # 20261201 round3: the package is the 11-30 07:25 snapshot of the
        # plan-ctr run c, which really ran with KL_COEF=0.2 (see
        # shared_context/code_dev/20261130_plan_ctr_rl.md); the old 0.04
        # assertion was stale, the package is the source of truth.
        self.assertEqual(e["KL_COEF"], "0.2")
        self.assertEqual(e["RL_REF_KL"], "1")
        self.assertEqual(e["SAVE_EVERY"], "20")
        self.assertEqual(e["CASES_FILE"], "tmp/output/rl/_dataset_cache/train_cases.json")
        self.assertEqual(e["LOCAL_DP"], "4")
        self.assertEqual(e["NUM_NODES"], "1")
        self.assertEqual(e["GPU_PLAN"], "0:policy,1:vllm,2:policy,3:vllm,"
                                        "4:policy,5:vllm,6:policy,7:vllm")
        self.assertEqual(e["VLLM_MAX_NUM_SEQS"], "40")
        self.assertEqual(e["VLLM_GPU_UTIL"], "0.30")
        self.assertEqual(e["PLAN_GATE_MIN_TOKENS"], "120")
        self.assertEqual(e["RL_VAL_EVERY"], "20")
        self.assertNotIn("VLLM_GPU", e)
        self.assertIn("train_planner_policy_4dp.sh",
                      self.d["jobRunParams"]["entrypointFullScript"])
        self.assertNotIn("keepalive.py", self.d["jobRunParams"]["entrypointFullScript"])
        a = self.d["jobDefVersion"]["resource"]["arnoldConfig"]
        self.assertTrue(a["bytenasVolumes"])
        for k in ("preemptible", "multiResourcePool", "elasticTraining"):
            self.assertNotIn(k, a)

    def test_val_set_is_100_held_out_cases(self):
        vf = self.e["RL_VAL_CASES_FILE"]
        self.assertTrue(os.path.isfile(vf), vf)
        val = json.loads(Path(vf).read_text())
        val_ids = {str(c.get("carousel_id")) for c in
                   (val.values() if isinstance(val, dict) else val)}
        self.assertEqual(len(val_ids), 100)
        train = REPO / self.e["CASES_FILE"]
        if train.is_file():
            tr = json.loads(train.read_text())
            tr_ids = {str(c.get("carousel_id")) for c in
                      (tr.values() if isinstance(tr, dict) else tr)}
            self.assertEqual(val_ids & tr_ids, set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
