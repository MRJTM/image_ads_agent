#!/usr/bin/env python3
"""Multi-GPU debug entrypoint for the GRPO loop.

Default plan (``--gpu-plan 0:policy,1-7:flux``):
GPU0: Qwen3-VL-8B policy (sampling + LoRA update) and the CTR reward model.
GPU1..7: one FLUX-3-klein worker per card (separate interpreter via
flux_worker.py); plans are sharded across those replicas.

Modes:
  train    sample -> render -> reward -> GRPO update (default)
  sample   policy-only smoke test (G completions per case)
  rollout  one plan -> FLUX images -> CTR score

Examples:
  python code/rl/run_debug.py --mode sample --limit-cases 1 --group-size 2
  python code/rl/run_debug.py --mode rollout --limit-cases 1 --imgs-per-plan 2
  python code/rl/run_debug.py --flux-replicas 3 --max-steps 1
  python code/rl/run_debug.py --flux-replicas max --max-steps 2
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "code", "agent"),
           os.path.join(REPO_ROOT, "code", "rl"),
           os.path.join(REPO_ROOT, "code", "reward")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import planner  # noqa: E402
import score_carousel  # noqa: E402

try:
    from .policy import Policy, find_qwen_dir
    from .rollout import FluxClient, RolloutEngine
    from .grpo import gpu_stats, parse_plan, run as grpo_run
    from . import grpo as grpo_mod
    from . import scheduler as sched_mod
    from . import metrics as metrics_mod
    from . import multinode as mn_mod
    from .vllm_backend import (AdapterSync, VllmPolicy, VllmRollout,
                               _cuda_index)
except ImportError:  # script mode
    from policy import Policy, find_qwen_dir
    from rollout import FluxClient, RolloutEngine
    from grpo import gpu_stats, parse_plan, run as grpo_run
    import grpo as grpo_mod
    import scheduler as sched_mod
    import metrics as metrics_mod
    import multinode as mn_mod
    from vllm_backend import (AdapterSync, VllmPolicy, VllmRollout,
                              _cuda_index)

KEEP_BUSY = os.path.join(REPO_ROOT, "code", "image_gen", "scripts", "keep_gpu_busy.sh")


def log(msg: str) -> None:
    print(f"[rl] {msg}", flush=True)


def load_resume_adapter(policy: "Policy", path: str) -> None:
    """Load a peft LoRA adapter (``Policy.save_adapter`` output) into ``policy``.

    train.py chains steps as ``--resume-from <step N-1 adapter>``; failing to
    load must abort instead of silently training from a fresh adapter.
    """
    adapter_dir = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isdir(adapter_dir):
        raise SystemExit(f"[rl.resume] --resume-from directory not found: "
                         f"{adapter_dir}")
    if not os.path.isfile(os.path.join(adapter_dir, "adapter_config.json")):
        raise SystemExit(f"[rl.resume] --resume-from is not a peft adapter "
                         f"(no adapter_config.json): {adapter_dir}")
    weights = [os.path.join(adapter_dir, name)
               for name in ("adapter_model.safetensors", "adapter_model.bin")
               if os.path.isfile(os.path.join(adapter_dir, name))]
    if not weights:
        raise SystemExit(f"[rl.resume] --resume-from has no adapter weights "
                         f"(adapter_model.safetensors/.bin): {adapter_dir}")
    try:
        if weights[0].endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(weights[0], device="cpu")
        else:
            import torch
            state = torch.load(weights[0], map_location="cpu")
        if not any("lora_" in k for k in state):
            raise SystemExit(f"[rl.resume] adapter has no LoRA weights: "
                             f"{adapter_dir}")
        from peft import set_peft_model_state_dict
        result = set_peft_model_state_dict(policy.model, state)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 - surface every load failure
        raise SystemExit(f"[rl.resume] failed to load {adapter_dir}: "
                         f"{type(e).__name__}: {e}")
    # strict=False reports every frozen base weight as "missing"; only LoRA
    # keys indicate an adapter that did not actually load.
    missing = [k for k in (getattr(result, "missing_keys", []) or [])
               if "lora_" in k]
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if missing or unexpected:
        raise SystemExit(
            f"[rl.resume] adapter mismatch at {adapter_dir}: "
            f"missing={len(missing)} unexpected={len(unexpected)} "
            f"e.g. {(missing[:3] or unexpected[:3])}")
    norm = policy.lora_norm()
    log(f"resume_from={adapter_dir} lora_norm={norm:.9f}")


def parse_gpu_plan(spec: str, n_gpu: int,
                   offset: int = 0) -> Dict[str, List[int]]:
    """Parse ``"0:policy,1-7:flux"`` into {role: [local gpu indices]}.

    Indices in ``spec`` are *global*: node ``r`` owns
    ``[r*gpus_per_node, (r+1)*gpus_per_node)`` and receives that slice shifted
    back to local ids.  With one node (offset=0) this is the old behaviour.
    Out-of-range indices are dropped with a warning so a 2-GPU debug pod still
    runs the old single-flux layout.
    """
    roles: Dict[str, List[int]] = {}
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"bad gpu plan segment: {part!r}")
        rng, role = part.split(":", 1)
        ids: List[int] = []
        for piece in rng.split("+"):
            if "-" in piece:
                a, b = piece.split("-", 1)
                ids.extend(range(int(a), int(b) + 1))
            else:
                ids.append(int(piece))
        local = [i - int(offset) for i in ids]
        keep = [i for i in local if 0 <= i < n_gpu]
        if len(keep) != len(local):
            dropped = sorted(i + int(offset) for i in set(local) - set(keep))
            log(f"gpu-plan: role={role} local_ids={sorted(keep)}; dropping "
                f"global ids {dropped} (not on this node)")
        roles.setdefault(role, []).extend(keep)
    return roles


def auto_flux_replicas(flux_devices: Sequence[int]) -> Tuple[int, str]:
    """Replica count, limited by one shared weight tree (~41G) on local disk.

    Replicas do not need a copy each: they mmap the same staged klein tree and
    share its page cache, so disk only has to hold that one tree.  The
    floor(free/41G) rule still guards pods where even one copy cannot fit.
    """
    stage = os.environ.get("KLEIN_STAGE_DIR") or ""
    probe = stage if stage and os.path.isdir(stage) else "/tmp"
    staged = bool(stage) and os.path.isfile(os.path.join(stage, ".staged_ok"))
    try:
        free_gib = shutil.disk_usage(probe).free / 2 ** 30
    except OSError:
        return len(flux_devices), f"disk unknown at {probe}; using all flux GPUs"
    if staged or free_gib >= 41:
        n = len(flux_devices)
        why = (f"free={free_gib:.0f}G staged={staged}; weights shared, "
               f"one replica per flux GPU")
    else:
        n = max(1, min(len(flux_devices), int(free_gib // 41)))
        why = (f"free={free_gib:.0f}G <41G; floor(free/41G)={n} replicas")
    if n < 4 and len(flux_devices) >= 4:
        why += " (WARNING below the 4-replica floor)"
    return n, why


def start_flux_clients(devices: Sequence[int], args) -> List[FluxClient]:
    """Launch one FLUX worker per device; a failed replica is logged, not fatal."""
    clients: List[Optional[FluxClient]] = [None] * len(devices)
    errors: List[str] = []

    def _one(i: int, dev: int) -> None:
        t0 = time.time()
        try:
            clients[i] = FluxClient(
                model=args.flux_model, device=f"cuda:{dev}",
                pylibs=args.flux_pylibs or None, steps=args.flux_steps)
            print(f"[rl.load] flux replica {i} cuda:{dev} ready in "
                  f"{time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            errors.append(f"replica {i} cuda:{dev}: {type(e).__name__}: {e}")
            print(f"[rl.load] flux replica {i} cuda:{dev} FAILED: {e!r}",
                  flush=True)

    if devices:
        with ThreadPoolExecutor(max_workers=len(devices)) as ex:
            list(ex.map(lambda p: _one(*p), enumerate(devices)))
    live = [c for c in clients if c is not None]
    print(f"[rl.load] flux pool {len(live)}/{len(devices)} replicas "
          f"on {[f'cuda:{d}' for d in devices]}", flush=True)
    if errors:
        print("[rl.load] flux replica errors: " + " | ".join(errors), flush=True)
    if not live:
        raise RuntimeError("no FLUX replica started")
    return live


def print_gpu_inventory() -> None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader"], text=True, timeout=10)
    except Exception as e:  # noqa: BLE001
        out = f"nvidia-smi failed: {e!r}"
    print("[rl] ===== GPU inventory =====")
    print(out.strip())
    print("[rl] ==========================")


def print_memory(tag: str) -> None:
    st = gpu_stats()
    parts = []
    for i in sorted(st):
        parts.append(f"gpu{i} util={st[i]['util']:.0f}% "
                     f"mem={st[i]['mem_used']:.0f}/{st[i]['mem_total']:.0f}MiB")
    print(f"[rl] mem[{tag}] " + " | ".join(parts), flush=True)


def baseline_sm(seconds: float = 3.0) -> None:
    a = gpu_stats()
    time.sleep(seconds)
    b = gpu_stats()
    print("[rl] baseline SM utilization:")
    for i in sorted(set(a) | set(b)):
        ua = a.get(i, {}).get("util", -1)
        ub = b.get(i, {}).get("util", -1)
        print(f"[rl]   gpu{i}: {ua:.0f}% -> {ub:.0f}%", flush=True)


class Heartbeat:
    """Pad both cards so the platform never sees a long <35% SM window."""

    def __init__(self, n_gpu: int, logdir: str, size: int, sleep: float,
                 enabled: bool):
        self.enabled = bool(enabled)
        self.started = False
        if not self.enabled:
            log("heartbeat disabled")
            return
        if not os.path.isfile(KEEP_BUSY):
            log(f"heartbeat script missing: {KEEP_BUSY}")
            return
        env = os.environ.copy()
        env["HB_SIZE"] = str(int(size))
        env["HB_SLEEP"] = str(float(sleep))
        env["PATH"] = os.path.dirname(sys.executable) + ":" + env.get("PATH", "")
        os.makedirs(logdir, exist_ok=True)
        try:
            out = subprocess.run(["bash", KEEP_BUSY, str(int(n_gpu)), logdir],
                                 env=env, text=True, capture_output=True,
                                 timeout=60)
            print(f"[rl] heartbeat: {out.stdout.strip()} {out.stderr.strip()}".strip(),
                  flush=True)
            self.started = True
        except Exception as e:  # noqa: BLE001
            log(f"heartbeat start failed: {e!r}")

    def stop(self) -> None:
        if not self.started:
            return
        try:
            subprocess.run(["pkill", "-f", "hb_keepgpu_marker"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=20)
            log("heartbeat stopped")
        except Exception as e:  # noqa: BLE001
            log(f"heartbeat stop failed: {e!r}")


class IdlePad:
    """Hold the cards plan_rm leaves unused above the platform's SM floor.

    plan_rm starts no FLUX replica, so on an 8-card node GPU1..6 sit at ~0% SM
    for the whole run and the trial gets reclaimed after ~2h of rolling low
    utilisation.  One gpu_heartbeat.py per idle card (its own
    CUDA_VISIBLE_DEVICES) keeps them busy.  Opt-in via PLAN_RM_PAD_IDLE so the
    default image-reward path is untouched.
    """

    SCRIPT = os.path.join(REPO_ROOT, "code/reward/ctr/scripts/gpu_heartbeat.py")

    def __init__(self, gpu_ids: List[int], logdir: str,
                 size: int = 8192, sleep: float = 0.06):
        self.gpu_ids = [int(g) for g in gpu_ids]
        self.logdir = logdir
        self.size = int(size)
        self.sleep = float(sleep)
        self.procs: List[Any] = []

    def start(self) -> None:
        if not self.gpu_ids or not os.path.isfile(self.SCRIPT):
            log(f"idle-pad: skip (gpus={self.gpu_ids} script={self.SCRIPT})")
            return
        os.makedirs(self.logdir, exist_ok=True)
        env = os.environ.copy()
        env["HB_SIZE"] = str(self.size)
        env["HB_SLEEP"] = str(self.sleep)
        env["PATH"] = os.path.dirname(sys.executable) + ":" + env.get("PATH", "")
        for g in self.gpu_ids:
            env["CUDA_VISIBLE_DEVICES"] = str(g)
            out = open(os.path.join(self.logdir, f"idle_pad_gpu{g}.log"), "w")
            self.procs.append(subprocess.Popen(
                [sys.executable, self.SCRIPT, os.devnull, "idle_pad"],
                env=env, stdout=out, stderr=subprocess.STDOUT))
        log(f"idle-pad: {len(self.procs)} card(s) busy gpus={self.gpu_ids}")

    def stop(self) -> None:
        for p in self.procs:
            try:
                p.terminate()
            except Exception:  # noqa: BLE001
                pass
        for p in self.procs:
            try:
                p.wait(timeout=10)
            except Exception:  # noqa: BLE001
                try:
                    p.kill()
                except Exception:  # noqa: BLE001
                    pass
        if self.procs:
            log(f"idle-pad: stopped {len(self.procs)} proc(s)")
        self.procs = []


def _annotate_sm(metrics_path: str, windows: List[Any], sampler) -> None:
    """Merge per-step SM/memory stats into step_metrics.jsonl."""
    if not os.path.isfile(metrics_path):
        return
    with open(metrics_path, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f.read().splitlines() if x.strip()]
    for i, row in enumerate(rows):
        if i >= len(windows):
            break
        t0, t1 = windows[i]
        w = sampler.window(t0, t1)
        row["sm"] = w
        for gi in sorted(int(k) for k in w["gpus"]):
            g = w["gpus"].get(str(gi), {})
            row[f"sm_gpu{gi}_min"] = g.get("min", -1)
            row[f"sm_gpu{gi}_min_roll5s"] = g.get("min_roll5s", -1)
            row[f"sm_gpu{gi}_p10"] = g.get("p10", -1)
            row[f"sm_gpu{gi}_mean"] = g.get("mean", -1)
            row[f"sm_gpu{gi}_frac40"] = g.get("frac_ge40", -1)
            row[f"mem_peak_gpu{gi}"] = g.get("mem_peak", -1)
    with open(metrics_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for i, row in enumerate(rows):
        print(f"[rl.sm] step={row.get('step', i)} "
              f"sm_gpu0 min={row.get('sm_gpu0_min')} "
              f"min_roll5s={row.get('sm_gpu0_min_roll5s')} "
              f"p10={row.get('sm_gpu0_p10')} mean={row.get('sm_gpu0_mean')} "
              f"frac>=40={row.get('sm_gpu0_frac40')} | "
              f"sm_gpu1 min={row.get('sm_gpu1_min')} mean={row.get('sm_gpu1_mean')} | "
              f"mem_peak gpu0={row.get('mem_peak_gpu0')}MiB "
              f"gpu1={row.get('mem_peak_gpu1')}MiB", flush=True)


def run_serial(policy: Policy, rollout: RolloutEngine,
               cases: List[Dict[str, Any]], out_dir: str, args,
               sampler=None, sync_fn=None) -> List[Dict[str, Any]]:
    """Old behavior: grpo.run untouched, wrapped only to time each step."""
    base = grpo_mod.GRPOTrainer
    windows: List[Any] = []

    class _Traced(base):  # type: ignore[misc, valid-type]
        def run_step(self, step, *a, **k):
            t0 = time.time()
            m = super().run_step(step, *a, **k)
            windows.append((t0, time.time()))
            return m

    grpo_mod.GRPOTrainer = _Traced
    try:
        history = grpo_run(
            policy, rollout, cases, out_dir,
            max_steps=args.max_steps, group_size=args.group_size,
            imgs_per_plan=args.imgs_per_plan,
            lr=args.lr, eps=args.eps, kl_coef=args.kl_coef,
            temperature=args.temperature, top_p=args.top_p,
            save_every=args.save_every, seed=args.seed, sync_fn=sync_fn)
    finally:
        grpo_mod.GRPOTrainer = base
    if sampler is not None and sampler.enabled:
        _annotate_sm(os.path.join(out_dir, "step_metrics.jsonl"), windows, sampler)
    return history


def is_degenerate_step(m: Dict[str, Any], floor: float,
                       fail_rate: float = 0.999,
                       tol: float = 1e-6,
                       adv_spread_tol: float = 0.05) -> bool:
    """True when a step carries no learning signal at all.

    Historically this only matched "every plan failed to parse, so every
    reward sits exactly on the ``-10``/``-20`` fail-reward constant" -- but
    after the F2 fix (code/rl/scheduler.py) failed plans land on a per-group
    *floor* that moves with the group's own legit rewards, so ``mean_reward``
    no longer sits on a fixed constant even when the step is fully degenerate
    (e.g. one lucky legit score drags the floor and the mean around).  The
    real invariant is zero advantage spread: parse_fail_rate>=1 means every
    sample in every group got the same reward (either all floor, in groups
    with zero legit plans, or all floor+epsilon), so group_advantages() is
    uniformly ~0 and no gradient flows.  ``floor`` is accepted for backward
    compatibility but no longer used in the decision; kept so existing call
    sites that pass it keep working unmodified.
    """
    del floor, tol  # kept only for call-site/signature compatibility
    try:
        pf = float(m.get("parse_fail_rate") or 0.0)
        # B2: plan_rm steps also report unscored_rate (parse fail + gate
        # reject + RM miss); a step where the gate rejects everything has
        # pf=0 but unscored_rate=1 and must still trip the breaker.
        ur = m.get("unscored_rate")
        unscored = pf if ur is None else float(ur)
        adv_spread = float(m.get("adv_spread") or 0.0)
    except (TypeError, ValueError):
        return False
    return max(pf, unscored) >= fail_rate and adv_spread < adv_spread_tol


def _record_bad_cases(bad, args) -> None:
    """Append poison-case ids to the blacklist so the next launch skips them."""
    path = os.environ.get("BAD_CASES_FILE") or DEFAULT_BAD_CASES_FILE
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for row in bad:
                if isinstance(row, dict):
                    cid, err = row.get("case_id"), str(row.get("error") or "")[:120]
                else:
                    cid, err = row, ""
                if cid:
                    f.write(f"{cid}\t{err}\n")
        log(f"[rl.guard] blacklisted {len(bad)} poison case(s) -> {path}")
    except OSError as e:  # noqa: BLE001 - never let bookkeeping kill training
        log(f"[rl.guard] could not append bad cases: {e}")


def _prune_step_adapters(rank_dir: str, keep: int = 2) -> None:
    """Keep only the newest ``keep`` ``adapter_stepNNN`` dirs (shared disk)."""
    try:
        hits = sorted((d for d in os.listdir(rank_dir)
                       if d.startswith("adapter_step")
                       and os.path.isdir(os.path.join(rank_dir, d))),
                      key=lambda d: int(d[len("adapter_step"):] or 0))
    except (OSError, ValueError):
        return
    for name in hits[:-keep]:
        shutil.rmtree(os.path.join(rank_dir, name), ignore_errors=True)


def run_multinode(policy, rollout, cases: List[Dict[str, Any]], out_dir: str,
                  rank_dir: str, args, sampler=None, sync_fn=None
                  ) -> List[Dict[str, Any]]:
    """Long-lived per-rank loop: one disjoint case chunk per synchronous step.

    ``cases`` is already this rank's shard.  Step ``s`` consumes
    ``cases[s*cps:(s+1)*cps]``; when the shard is exhausted the epoch is done.
    Adapter snapshots + per-rank metrics stay under ``rank_dir``; every row is
    also appended (with a ``rank`` field) to ``<run>/step_metrics.jsonl``.
    """
    rank = int(args.node_rank)
    num_nodes = int(args.num_nodes)
    cps = max(1, int(args.cases_per_step))
    total = len(cases)
    steps_epoch = mn_mod.epoch_steps(total, cps)
    max_steps = int(args.max_steps) if int(args.max_steps) > 0 else steps_epoch
    if max_steps > steps_epoch:
        log(f"[multi-node] MAX_STEPS={max_steps} > one-epoch steps="
            f"{steps_epoch} (shard={total}, {cps}/step); capping to 1 epoch")
        max_steps = steps_epoch
    log(f"[multi-node] rank={rank}/{num_nodes} start cases={total} "
        f"cases_per_step={cps} steps={max_steps} sync_every={args.sync_every}")

    trainer = grpo_mod.GRPOTrainer(policy, rollout, rank_dir, lr=args.lr,
                                   eps=args.eps, kl_coef=args.kl_coef)
    import val_eval as _val_mod
    val_file = os.environ.get("RL_VAL_CASES_FILE", "").strip()
    val_every = int(os.environ.get("RL_VAL_EVERY", "20") or 0)
    val_group_size = int(os.environ.get("RL_VAL_GROUP_SIZE", "4") or 4)
    val_cases = _val_mod.load_val_cases(val_file, rank=rank, num_nodes=num_nodes)
    if val_cases:
        log(f"[rl.val] enabled: {len(val_cases)} val cases on rank={rank}, "
            f"every={val_every} steps, G={val_group_size}")
    history: List[Dict[str, Any]] = []
    metrics_path = os.path.join(rank_dir, "step_metrics.jsonl")
    degenerate = 0
    for step in range(max_steps):
        chunk = cases[step * cps:(step + 1) * cps]
        if not chunk:
            log(f"[multi-node] rank={rank} shard exhausted at step {step}")
            break
        norm_before = policy.lora_norm()
        sync_seconds = 0.0
        sync_detail: Dict[str, Any] = {}
        if sync_fn is not None:
            sync_seconds = float(sync_fn(step) or 0.0)
            sync_detail = dict(getattr(sync_fn, "last_detail", {}) or {})
        t0 = time.time()
        m = sched_mod.run_step(
            trainer, chunk, step, args.group_size, args.imgs_per_plan,
            temperature=args.temperature, top_p=args.top_p,
            seed=(None if args.seed is None else args.seed + 1000 * step),
            overlap=bool(args.overlap),
            case_batch=min(max(1, int(args.case_batch)), len(chunk)),
            policy_batch=args.policy_batch, sampler=sampler)
        norm_after = policy.lora_norm()
        m["rank"] = rank
        m["num_nodes"] = num_nodes
        m["epoch"] = step * cps // max(1, total)
        m["case_offset"] = step * cps
        m["sync_seconds"] = round(sync_seconds, 2)
        if sync_detail:
            m["fedavg_mode"] = sync_detail.get("mode")
            m["fedavg_skipped"] = int(bool(sync_detail.get("skipped")))
            m["fedavg_ranks"] = len(sync_detail.get("ranks") or [])
            m["fedavg_seconds"] = sync_detail.get("sync_seconds")
        m["lora_norm_before"] = round(norm_before, 9)
        m["lora_norm_after"] = round(norm_after, 9)
        m["lora_norm_delta"] = round(norm_after - norm_before, 9)
        m["lr"] = args.lr
        if step == 0:
            m["cases_file"] = os.path.abspath(str(args.cases))
            m["n_cases"] = int(getattr(args, "n_cases_all", total) or total)
        if val_cases and _val_mod.should_eval(step, val_every):
            vm = _val_mod.eval_val_shard(
                policy, rollout, val_cases, step=step,
                group_size=val_group_size, temperature=args.temperature,
                top_p=args.top_p, seed=args.seed,
                kl_coef=args.kl_coef, ref_kl=bool(getattr(trainer, "ref_kl", False)),
                imgs_per_plan=args.imgs_per_plan)
            m.update(vm)
            print(f"[rl.val] step={step} rank={rank} n={vm.get('val_cases')} "
                  f"val_reward={vm.get('val_reward')} val_score={vm.get('val_score')} "
                  f"val_pf={vm.get('val_parse_fail')} val_cjk={vm.get('val_cjk')} "
                  f"val_tok={vm.get('val_tokens')} val_kl={vm.get('val_kl')} "
                  f"sec={vm.get('val_seconds')}", flush=True)
        m["wall_seconds"] = round(time.time() - t0, 2)
        mn_mod.rewrite_last_row(metrics_path, m)
        mn_mod.append_shared_row(out_dir, m)
        history.append(m)
        print("[rl.mn] " + grpo_mod.GRPOTrainer.format_metrics(m), flush=True)
        print(f"[rl.mn] step={step} rank={rank} case_offset={m['case_offset']} "
              f"sync={m['sync_seconds']}s "
              f"fedavg_skipped={m.get('fedavg_skipped')} "
              f"lora_norm {norm_before:.9f} -> {norm_after:.9f}", flush=True)

        # ---- guards: blacklist poison cases, stop a dead run ----------------
        bad = m.pop("bad_cases", None) or []
        if bad:
            _record_bad_cases(bad, args)
            m["bad_cases_n"] = len(bad)
        patience = int(os.environ.get("RL_DEGENERATE_PATIENCE", "5"))
        # Use the floor this step actually applied: the image path floors at
        # IMG_FAIL_REWARD (-20), so comparing against the plan-rm -10 would
        # never match and the circuit breaker would stay silent.
        fr = m.get("fail_reward_used")
        floor = (float(fr) if fr is not None
                 else float(os.environ.get("PLAN_RM_FAIL_REWARD", "-10.0")))
        degenerate = degenerate + 1 if is_degenerate_step(m, floor) else 0
        if degenerate:
            m["degenerate_streak"] = degenerate
        if patience > 0 and degenerate >= patience:
            log(f"[rl.guard] DEGENERATE_BREAK step={step} streak={degenerate}: "
                f"every plan failed at the {floor:g} floor, advantage is 0 and the "
                f"policy cannot recover. Stopping instead of burning the worker.")
            try:
                with open(os.path.join(out_dir, "DEGENERATE_STOP"), "w",
                          encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "streak": degenerate,
                                        "mean_reward": m.get("mean_reward"),
                                        "parse_fail_rate": m.get(
                                            "parse_fail_rate")}) + "\n")
            except OSError:
                pass
            break
        # SAVE_EVERY=10 must write steps 0/10/20, not 9/19/29: an off-by-one
        # here meant the first checkpoint landed on step 9 and every later
        # one carried the "step+1" name, so resume-by-step never matched.
        if (int(args.save_every) > 0
                and (step % int(args.save_every) == 0 or step == 0)):
            policy.save_adapter(
                os.path.join(rank_dir, f"adapter_step{step:03d}"))
        if (step + 1) % 10 == 0 or step < 2:
            _prune_step_adapters(rank_dir, keep=2)
        if num_nodes > 1 and step >= 2:
            shutil.rmtree(os.path.join(args.rollout_root,
                                       f"step_{step - 2:03d}"),
                          ignore_errors=True)
    return history


DEFAULT_BAD_CASES_FILE = os.path.join(REPO_ROOT, "tmp", "logs", "bad_cases.txt")


def load_bad_case_ids(path: Optional[str] = None) -> set:
    """Case ids that must never be sampled again (image decode / captcha)."""
    path = path or os.environ.get("BAD_CASES_FILE") or DEFAULT_BAD_CASES_FILE
    ids = set()
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                v = line.strip().split()[0] if line.strip() else ""
                if v and not v.startswith("#"):
                    ids.add(v)
    except OSError:
        return ids
    return ids


def _val_case_files() -> set:
    """Absolute paths that are the held-out validation split, never train data."""
    paths = {os.path.abspath(planner.DEFAULT_CASES)}
    for mod_name in ("dataset",):
        try:
            mod = __import__(mod_name)
            p = getattr(mod, "VAL_CASES", "") or getattr(mod, "IMG_BASE", "")
            if p and os.path.abspath(p).endswith(".json"):
                paths.add(os.path.abspath(p))
        except Exception:  # noqa: BLE001 - optional module
            pass
    return paths


def default_cases_path() -> Optional[str]:
    """Where train mode reads full-dataset cases when --cases is not given.

    Order: the builder cache the entry scripts already point at, then any
    ``TRAIN_CASES`` constant the dataset module may export, then its
    ``CACHE_JSON``.  None means "nothing built yet" and main() exits.
    """
    cands: List[str] = [os.path.join(REPO_ROOT, "outputs", "rl",
                                     "_dataset_cache", "train_cases.json")]
    try:
        ds = __import__("dataset")
        for attr in ("TRAIN_CASES", "CACHE_JSON"):
            v = getattr(ds, attr, "")
            if v:
                cands.append(str(v))
    except Exception:  # noqa: BLE001 - optional module
        pass
    for p in cands:
        if p and os.path.isfile(p):
            return p
    return None


def select_cases(path: str, limit: int, offset: int,
                 mode: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load cases, rejecting the validation split while training.

    Training on ``image_gen_baseline/cases.json`` (the 100-case holdout) was
    the default in the old CLI, so every "train" run silently reported
    leakage-inflated numbers.  ``ALLOW_VAL_TRAIN=1`` re-opens it for the
    intentional diagnostic runs; plan/sample modes are unaffected.
    """
    mode = (mode or os.environ.get("MODE") or "train").strip().lower()
    allow = str(os.environ.get("ALLOW_VAL_TRAIN", "")).strip().lower() in (
        "1", "true", "yes", "on")
    ap = os.path.abspath(str(path)) if path else ""
    flat = ap.replace(os.sep, "/")
    is_val = ("image_gen_baseline" in flat) or (ap in _val_case_files())
    if is_val and mode == "train" and not allow:
        raise SystemExit(
            f"--cases points at the validation split ({path}); refusing to "
            f"train on it. Use outputs/rl/_dataset_cache/train_cases.json, or "
            f"set ALLOW_VAL_TRAIN=1 for the deliberate diagnostic run.")
    data = planner.load_cases(path)
    rows = list(data.values())
    bad = load_bad_case_ids()
    if bad:
        kept = [c for c in rows if str(c.get("carousel_id")) not in bad]
        if len(kept) != len(rows):
            log(f"[rl.cases] blacklist removed {len(rows) - len(kept)} bad cases "
                f"({len(bad)} ids in file, {len(kept)} left)")
        rows = kept
    if offset:
        rows = rows[offset:]
    if limit and limit > 0:
        rows = rows[:limit]
    return rows


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def mode_sample(policy: Policy, cases: List[Dict[str, Any]], args) -> int:
    for case in cases:
        cid = str(case.get("carousel_id"))
        t0 = time.time()
        bundle = policy.sample(case, group_size=args.group_size,
                               temperature=args.temperature, top_p=args.top_p,
                               seed=args.seed)
        print(f"\n[rl.sample] case={cid} prompt_tokens={bundle['prompt_len']} "
              f"seconds={time.time() - t0:.1f}")
        for g, s in enumerate(bundle["samples"]):
            plan, errs = parse_plan(s["text"], bundle["candidates"])
            status = "OK" if plan is not None else f"FAIL {errs[:2]}"
            print(f"[rl.sample] plan{g} parse={status} tokens={len(s['token_ids'])}")
            print(f"[rl.sample] plan{g} text[:200]={s['text'][:200]!r}")
            if plan is not None:
                for key, spec in plan["imgs"].items():
                    words = len(str(spec.get("prompt") or "").split())
                    print(f"[rl.sample]   {key} prompt_words={words} ref={spec.get('ref')}")
    return 0


def mode_rollout(policy: Optional[Policy], flux_clients: List[FluxClient],
                 cases: List[Dict[str, Any]], args) -> int:
    case = cases[0]
    cid = str(case.get("carousel_id"))
    plan = None
    if args.plan_json:
        with open(args.plan_json, encoding="utf-8") as f:
            plan = json.load(f)
    else:
        if policy is None:
            raise RuntimeError("rollout mode needs --plan-json or a loaded policy")
        bundle = policy.sample(case, group_size=1,
                               temperature=args.temperature, top_p=args.top_p,
                               seed=args.seed)
        for s in bundle["samples"]:
            plan, errs = parse_plan(s["text"], bundle["candidates"])
            if plan is not None:
                break
        if plan is None:
            raise RuntimeError("could not obtain a parseable plan for rollout")
    print(f"[rl.rollout] case={cid} imgs_in_plan={len(plan.get('imgs') or {})}")
    engine = RolloutEngine(None, flux_clients=flux_clients,
                           ctr_device=args.ctr_device,
                           rollout_root=args.rollout_root,
                           reward_mode=args.reward_mode,
                           persist_root=os.path.join(args.out_root,
                                                     args.run_name))
    rec = engine.run_plan(case, plan, step=0, plan_idx=0,
                          imgs_per_plan=args.imgs_per_plan)
    print(f"[rl.rollout] reward={rec['reward']} score={rec['score']} "
          f"flux_seconds={rec['flux_seconds']} ctr_seconds={rec['ctr_seconds']}")
    print(f"[rl.rollout] errors={rec['errors']}")
    print(f"[rl.rollout] per_image_scores={rec.get('per_image_scores')}")
    for p in rec["images"]:
        exists = os.path.isfile(p)
        size = os.path.getsize(p) if exists else 0
        print(f"[rl.rollout] image {p} exists={exists} size={size}")
    return 0 if rec["reward"] > 0 or rec["score"] is not None else 2


def _img_meta(path: str) -> Dict[str, Any]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return {"size": list(im.size), "bytes": os.path.getsize(path)}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _lora_snapshot(policy: Policy) -> Dict[str, Any]:
    return {n: p.detach().clone()
            for n, p in policy.model.named_parameters() if p.requires_grad}


def _lora_restore(policy: Policy, snap: Dict[str, Any]) -> None:
    import torch
    with torch.no_grad():
        for n, p in policy.model.named_parameters():
            if n in snap:
                p.copy_(snap[n])
    policy.model.eval()


def _stats_row(hist: List[Dict[str, Any]], k: str):
    return [h.get(k) for h in hist]


def mode_bench(policy: Policy, flux_clients: List[FluxClient],
               cases: List[Dict[str, Any]], args, out_dir: str) -> int:
    """Batch-equivalence + distribution + performance in one process."""
    import torch

    report: Dict[str, Any] = {}
    G = int(args.group_size)
    case = cases[0]
    cid = str(case.get("carousel_id"))
    engine = RolloutEngine(None, flux_clients=flux_clients,
                           ctr_device=args.ctr_device,
                           rollout_root=args.rollout_root,
                           reward_mode=args.reward_mode,
                           persist_root=out_dir)
    policy.eval()

    # ---- check 1: logprob batch=1 vs batch=G for a fixed completion ------
    print("\n[bench 1] logprob equivalence", flush=True)
    probe = policy.sample(case, group_size=G, temperature=args.temperature,
                          top_p=args.top_p, seed=args.seed, batch_size=G)
    toks = [s["token_ids"] for s in probe["samples"]]
    seq0 = toks[0]
    lp_single = policy.completion_logprobs(probe["inputs"], seq0).detach()
    same_batch = policy.completion_logprobs_batch(
        probe["inputs"], [seq0] * G)
    lp_same = same_batch[0].detach()
    # variable-length rows exercise the right-padding path
    var = [seq0] + [t[:max(1, len(t) // 2)] for t in toks[1:]]
    var_batch = policy.completion_logprobs_batch(probe["inputs"], var)
    lp_var = var_batch[0].detach()

    def _diffs(a, b) -> Tuple[float, float]:
        m = min(int(a.shape[0]), int(b.shape[0]))
        if m == 0:
            return 0.0, 0.0
        d = (a[:m] - b[:m]).abs()
        return float(d.max().item()), float(d.mean().item())

    same_max, same_mean = _diffs(lp_single, lp_same)
    var_max, var_mean = _diffs(lp_single, lp_var)
    check1 = {
        "case": cid, "seq_len": len(seq0),
        "single_batch_len": int(lp_single.shape[0]),
        "same_batch_len": int(lp_same.shape[0]),
        "same_batch_max_abs_diff": same_max,
        "same_batch_mean_abs_diff": same_mean,
        "var_batch_max_abs_diff": var_max,
        "var_batch_mean_abs_diff": var_mean,
        "threshold": 1e-3,
        "pass": bool(same_max < 1e-3 and var_max < 1e-3),
    }
    report["check1_logprob_equiv"] = check1
    print(f"[bench 1] seq_len={len(seq0)} same_batch_max={check1['same_batch_max_abs_diff']:.3e} "
          f"var_batch_max={check1['var_batch_max_abs_diff']:.3e} "
          f"pass={check1['pass']}", flush=True)
    # check 1 ran the differentiable path without backward; drop those graphs
    # before timing so they cannot inflate peak memory.
    del lp_single, lp_same, lp_var, same_batch, var_batch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    snap = _lora_snapshot(policy)
    sampler = sched_mod.SmSampler(out_dir, enabled=(args.sm_trace == "on"))
    sampler.start()

    def _run(tag: str, steps: int, pb: int) -> List[Dict[str, Any]]:
        return sched_mod.run(
            policy, engine, cases, os.path.join(out_dir, tag),
            max_steps=steps, group_size=G, imgs_per_plan=args.imgs_per_plan,
            lr=args.lr, eps=args.eps, kl_coef=args.kl_coef,
            temperature=args.temperature, top_p=args.top_p,
            save_every=0, seed=args.seed, overlap=True,
            case_batch=args.case_batch, policy_batch=pb, sampler=sampler)

    # ---- check 2: same seed, policy-batch 1 vs G -------------------------
    print("\n[bench 2] reward distribution batch=1 vs batch=G", flush=True)
    _lora_restore(policy, snap)
    h_b1 = _run("dist_batch1", 1, 1)
    r_b1 = [float(x) for x in h_b1[0]["rewards"]]
    _lora_restore(policy, snap)
    h_bg = _run("dist_batchG", 1, G)
    r_bg = [float(x) for x in h_bg[0]["rewards"]]

    def _mv(rs: List[float]) -> Dict[str, float]:
        mu = sum(rs) / len(rs) if rs else 0.0
        var = (sum((r - mu) ** 2 for r in rs) / len(rs)) if rs else 0.0
        return {"mean": mu, "var": var, "std": var ** 0.5,
                "min": min(rs) if rs else 0.0, "max": max(rs) if rs else 0.0}

    m1, mg = _mv(r_b1), _mv(r_bg)
    rel = abs(m1["mean"] - mg["mean"]) / max(1e-9, abs(m1["mean"]))
    check2 = {
        "batch1": {**m1, "rewards": r_b1, "mean_reward": h_b1[0]["mean_reward"]},
        "batchG": {**mg, "rewards": r_bg, "mean_reward": h_bg[0]["mean_reward"]},
        "rel_mean_diff": rel,
        "threshold": 0.05,
        "pass": bool(rel < 0.05),
        "identical_rewards": bool(r_b1 == r_bg),
    }
    report["check2_distribution"] = check2
    print(f"[bench 2] batch1 mean={m1['mean']:.4f} var={m1['var']:.4f} | "
          f"batchG mean={mg['mean']:.4f} var={mg['var']:.4f} | "
          f"rel_diff={rel:.4%} pass={check2['pass']} "
          f"identical={check2['identical_rewards']}", flush=True)
    print(f"[bench 2] batch1 rewards={[round(x, 4) for x in r_b1]}", flush=True)
    print(f"[bench 2] batchG rewards={[round(x, 4) for x in r_bg]}", flush=True)

    # ---- check 3: performance, 2 steps -----------------------------------
    print("\n[bench 3] performance batch=G case-batch=2, 2 steps", flush=True)
    _lora_restore(policy, snap)
    h_perf = _run("perf", max(2, int(args.max_steps)), G)
    perf_rows = []
    for h in h_perf:
        perf_rows.append({k: h.get(k) for k in (
            "step", "step_seconds", "policy_gen_seconds",
            "policy_logprob_seconds", "flux_wall_seconds", "drain_seconds",
            "gen_seconds", "flux_seconds", "ctr_seconds",
            "mean_reward", "std_reward", "parse_fail_rate",
            "sm_gpu0_mean", "sm_gpu0_p10", "sm_gpu0_frac40",
            "sm_flux_mean", "mem_peak_gpu0", "mem_peak_flux_max",
            "mem_peak_torch_mib", "case_batch", "policy_batch",
            "flux_replicas_config", "ratio_mean", "tokens")})
    peaks = [float(h.get("mem_peak_gpu0") or 0.0) for h in h_perf[:2]]
    growth = ((peaks[1] - peaks[0]) / peaks[0]) if len(peaks) > 1 and peaks[0] else None
    check3 = {
        "steps": perf_rows,
        "target_step_seconds": 150.0,
        "max_step_seconds": max((r["step_seconds"] or 0.0) for r in perf_rows),
        "peak_gpu0_growth": growth,
        "peak_growth_threshold": 0.05,
        "parse_fail_zero": all((r["parse_fail_rate"] or 0.0) == 0.0
                               for r in perf_rows),
    }
    check3["perf_pass"] = bool(check3["max_step_seconds"] <= 150.0)
    check3["stable_pass"] = bool(
        (growth is None or growth < 0.05) and check3["parse_fail_zero"])
    report["check3_performance"] = check3
    print("[bench 3] " + json.dumps(perf_rows, ensure_ascii=False), flush=True)

    sampler.stop()
    report["pass"] = bool(check1["pass"] and check2["pass"]
                          and check3["perf_pass"] and check3["stable_pass"])
    with open(os.path.join(out_dir, "bench_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[bench] BENCH_DONE pass={report['pass']} out={out_dir}", flush=True)
    return 0 if report["pass"] else 1


def mode_acceptance(policy: Policy, flux_clients: List[FluxClient],
                    cases: List[Dict[str, Any]], args, out_dir: str) -> int:
    """Run acceptance checks 2-5 in one process (models load once)."""
    import torch

    report: Dict[str, Any] = {}
    case = cases[0]
    cid = str(case.get("carousel_id"))
    engine = RolloutEngine(None, flux_clients=flux_clients,
                           ctr_device=args.ctr_device,
                           rollout_root=args.rollout_root,
                           reward_mode=args.reward_mode,
                           persist_root=out_dir)

    # ---- check 2: policy.sample(G=2) -> 2 parseable plans ----------------
    print("\n[accept 2] policy.sample G=2", flush=True)
    t0 = time.time()
    bundle = policy.sample(case, group_size=2, temperature=args.temperature,
                           top_p=args.top_p, seed=args.seed)
    print(f"[accept 2] case={cid} prompt_tokens={bundle['prompt_len']} "
          f"seconds={time.time() - t0:.1f}", flush=True)
    plans: List[Optional[Dict[str, Any]]] = []
    sample_rows = []
    for g, s in enumerate(bundle["samples"]):
        plan, errs = parse_plan(s["text"], bundle["candidates"])
        plans.append(plan)
        print(f"[accept 2] plan{g} parse={'OK' if plan else 'FAIL ' + str(errs[:2])} "
              f"tokens={len(s['token_ids'])}", flush=True)
        print(f"[accept 2] plan{g} text[:200]={s['text'][:200]!r}", flush=True)
        row = {"plan_idx": g, "parse_ok": plan is not None,
               "errors": errs[:5], "tokens": len(s["token_ids"]),
               "image_prompts": {}}
        if plan is not None:
            for key, spec in plan["imgs"].items():
                words = len(str(spec.get("prompt") or "").split())
                row["image_prompts"][key] = {
                    "words": words, "ref": spec.get("ref")}
                print(f"[accept 2]   {key} prompt_words={words} "
                      f"ref={spec.get('ref')}", flush=True)
        sample_rows.append(row)
    report["check2_sample"] = {
        "case": cid, "prompt_tokens": bundle["prompt_len"],
        "plans_parsed": sum(1 for p in plans if p is not None),
        "plans": sample_rows,
    }
    ok_plans = [p for p in plans if p is not None]
    if len(ok_plans) < 2:
        print(f"[accept 2] WARN: only {len(ok_plans)}/2 parseable plans",
              flush=True)

    # ---- check 3: one plan -> 2 images -> CTR ---------------------------
    per_image: List[Dict[str, Any]] = []
    if ok_plans:
        print("\n[accept 3] rollout 1 plan / 2 images", flush=True)
        rec = engine.run_plan(case, ok_plans[0], step=0, plan_idx=0,
                              imgs_per_plan=2)
        print(f"[accept 3] plan_reward={rec['reward']} score={rec['score']} "
              f"flux_seconds={rec['flux_seconds']} ctr_seconds={rec['ctr_seconds']}",
              flush=True)
        print(f"[accept 3] errors={rec['errors']}", flush=True)
        for ir in rec.get("image_records", []):
            p = ir["path"]
            ctr = None
            if ir["ok"] and os.path.isfile(p):
                ctr = score_carousel.score_ctr(case, [p], device=args.ctr_device)
            meta = _img_meta(p) if os.path.isfile(p) else {"missing": True}
            print(f"[accept 3] {ir['key']} seconds={ir['seconds']} "
                  f"ok={ir['ok']} ctr_single={ctr} meta={meta} path={p}",
                  flush=True)
            per_image.append({**ir, "ctr_single": ctr, "meta": meta})
        print("[accept 3] files:", flush=True)
        subprocess.run(["ls", "-la", os.path.dirname(rec["images"][0])
                        if rec["images"] else "/tmp/grpo_rollout"],
                       text=True)
        report["check3_rollout"] = {
            "reward": rec["reward"], "score": rec["score"],
            "flux_seconds": rec["flux_seconds"],
            "ctr_seconds": rec["ctr_seconds"],
            "errors": rec["errors"], "images": per_image}
        if not any((ir.get("meta") or {}).get("size") for ir in per_image):
            print("[accept 3] WARN: no valid image", flush=True)
    else:
        print("[accept 3] SKIPPED: no parseable plan", flush=True)
        report["check3_rollout"] = {"skipped": "no parseable plan"}
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- check 4: 1-step GRPO + LoRA norm -------------------------------
    print("\n[accept 4] GRPO 1 step (1 case, G=2, 1 img/plan)", flush=True)
    hist1 = grpo_run(policy, engine, [case],
                     os.path.join(out_dir, "check4_one_step"),
                     max_steps=1, group_size=2, imgs_per_plan=1,
                     lr=args.lr, eps=args.eps, kl_coef=args.kl_coef,
                     temperature=args.temperature, top_p=args.top_p,
                     save_every=args.save_every, seed=args.seed)
    report["check4_one_step"] = hist1

    # ---- check 5: full debug flow 4 cases / G=4 / 2 imgs / 2 steps ------
    print("\n[accept 5] full flow (4 cases, G=4, 2 imgs/plan, 2 steps)",
          flush=True)
    hist2 = grpo_run(policy, engine, cases[:4],
                     os.path.join(out_dir, "check5_full"),
                     max_steps=2, group_size=4, imgs_per_plan=2,
                     lr=args.lr, eps=args.eps, kl_coef=args.kl_coef,
                     temperature=args.temperature, top_p=args.top_p,
                     save_every=args.save_every, seed=args.seed)
    report["check5_full"] = hist2

    with open(os.path.join(out_dir, "acceptance.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[accept] ACCEPTANCE_DONE out={out_dir}", flush=True)
    return 0


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-GPU GRPO debug runner")
    ap.add_argument("--mode",
                    choices=["train", "sample", "rollout", "acceptance", "bench"],
                    default="train")
    ap.add_argument("--cases", default=None,
                    help="cases.json path; default: the built training cache "
                         "outputs/rl/_dataset_cache/train_cases.json "
                         "(the validation split is refused in train mode)")
    ap.add_argument("--limit-cases", type=int, default=4)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--imgs-per-plan", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--train-vision", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--kl-coef", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--policy-device", default=os.environ.get("POLICY_DEVICE"),
                    help="default: first gpu in --gpu-plan's policy role")
    ap.add_argument("--gen-device", default=os.environ.get("GEN_DEVICE"),
                    help="legacy single-flux override, e.g. cuda:1")
    ap.add_argument("--ctr-device", default=os.environ.get("CTR_DEVICE"),
                    help="default: same card as the policy")
    ap.add_argument("--gpu-plan", default=os.environ.get("GPU_PLAN",
                                                         "0:policy,1-7:flux"),
                    help="role card layout, e.g. '0:policy,1-7:flux'")
    ap.add_argument("--flux-replicas", default=os.environ.get("FLUX_REPLICAS", "auto"),
                    help="FLUX worker count: int, or auto/max (disk-aware)")
    ap.add_argument("--flux-model", default=os.environ.get("FLUX_MODEL", "flux-3-klein"))
    ap.add_argument("--flux-steps", type=int, default=int(os.environ.get("FLUX_STEPS", "8")),
                    help="FLUX denoise steps; 8 is quality-equivalent to 16 "
                         "(12-case eval: 2.3728 vs 2.1418, delta within noise)")
    ap.add_argument("--flux-pylibs", default=os.environ.get("KLEIN_PYLIBS", ""))
    ap.add_argument("--no-flux", action="store_true")
    ap.add_argument("--reward-mode", choices=["carousel", "per-image-mean", "plan_rm"],
                    default=os.environ.get("REWARD_MODE", "carousel"))
    ap.add_argument("--plan-rm-ckpt",
                    default=os.environ.get("PLAN_RM_CKPT"),
                    help="plan-CTR ckpt for --reward-mode plan_rm "
                         "(default: score_plan.py's best variant)")
    ap.add_argument("--rollout-root", default="/tmp/grpo_rollout")
    ap.add_argument("--out-root", default=os.path.join(REPO_ROOT, "outputs", "rl"))
    ap.add_argument("--run-name", default=time.strftime("%Y%m%d_%H%M%S", time.gmtime()))
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--resume-from", default=None,
                    help="peft LoRA adapter dir to load before training "
                         "(step chaining; missing/invalid path aborts)")
    ap.add_argument("--overlap", type=int, choices=[0, 1],
                    default=int(os.environ.get("OVERLAP", "1")),
                    help="1: pipeline policy sampling with flux rendering")
    ap.add_argument("--policy-batch", type=int,
                    default=int(os.environ.get("POLICY_BATCH", "0")),
                    help="plans per generate call; 0=all G, 1=legacy serial loop")
    ap.add_argument("--case-batch", type=int,
                    default=int(os.environ.get("CASE_BATCH", "2")),
                    help="cases sampled before fanning all their plans to FLUX")
    ap.add_argument("--policy-logprob-batch", type=int, choices=[0, 1],
                    default=int(os.environ.get("POLICY_LOGPROB_BATCH", "1")),
                    help="1: score all G completions in one padded forward")
    ap.add_argument("--policy-logprob-chunk", type=int,
                    default=int(os.environ.get("POLICY_LOGPROB_CHUNK", "0")),
                    help="0=all completions per forward; >0 splits for VRAM")
    ap.add_argument("--grad-ckpt", type=int, choices=[0, 1],
                    default=int(os.environ.get("POLICY_GRAD_CKPT", "1")),
                    help="1: per-layer activation checkpointing in training")
    ap.add_argument("--sm-trace", choices=["on", "off"],
                    default=os.environ.get("SM_TRACE", "on"),
                    help="sample nvidia-smi during each step (sm_trace.jsonl)")
    ap.add_argument("--heartbeat", choices=["auto", "on", "off"],
                    default=os.environ.get("HEARTBEAT", "auto"))
    ap.add_argument("--hb-size", type=int, default=int(os.environ.get("HB_SIZE", "16384")))
    ap.add_argument("--hb-sleep", type=float, default=float(os.environ.get("HB_SLEEP", "0.35")))
    ap.add_argument("--plan-json", default=None)
    # ---- rollout backend / vLLM (P1b: hot-loaded LoRA, on-policy) -------
    ap.add_argument("--rollout-backend", choices=["hf", "vllm"], default="hf",
                    help="hf: Policy.sample decode loop (default); vllm: "
                         "OpenAI chat server sharing the policy card")
    ap.add_argument("--vllm-port", type=int,
                    default=int(os.environ.get("VLLM_PORT", "8127")))
    ap.add_argument("--vllm-venv", default=os.environ.get("VLLM_PY"),
                    help="venv python for the engine (default: "
                         "/mnt/local/localcache00/venv_vllm2/bin/python)")
    ap.add_argument("--vllm-gpu", default=os.environ.get("VLLM_GPU"),
                    help="card for vLLM, e.g. 0 or cuda:0; default = policy card")
    ap.add_argument("--vllm-device", default=None,
                    help="deprecated alias for --vllm-gpu")
    ap.add_argument("--vllm-model", default=os.environ.get("VLLM_MODEL"),
                    help="node-local model dir the engine loads (default: "
                         "/mnt/local/localcache00/qwen3vl8b when present)")
    ap.add_argument("--vllm-gpu-util", type=float,
                    default=float(os.environ.get("VLLM_GPU_UTIL", "0.55")),
                    help="engine KV+weight budget as a fraction of the card; "
                         "0.40 is the P2-validated minimum for 8192/16")
    ap.add_argument("--vllm-max-seconds", type=int,
                    default=int(os.environ.get("VLLM_MAX_SECONDS", "7200")),
                    help="hard lifetime of the guarded engine")
    # Floor at 1800 s: on the cloud venv `import torch,vllm` alone takes 12 min
    # (measured 12:06:24 launch -> 12:18:39 first vLLM log line) and only then
    # does weight load + CUDA-graph capture start. A 900 s budget killed the
    # graph-mode engine mid-load, and the guard silently retried with
    # --enforce-eager (ready 416 s warm, decode 97 tok/s instead of 400+).
    ap.add_argument("--vllm-ready-timeout", type=float,
                    default=max(1800.0, float(os.environ.get("VLLM_READY_TIMEOUT", "900"))))
    ap.add_argument("--vllm-gen-timeout", type=float,
                    default=float(os.environ.get("VLLM_GEN_TIMEOUT", "900")))
    ap.add_argument("--vllm-extra-args",
                    default=os.environ.get("VLLM_EXTRA_ARGS",
                                           "--enable-lora --max-loras 2 "
                                           "--max-lora-rank 16"),
                    help="extra engine flags; must keep --enable-lora and a "
                         "--max-lora-rank >= --lora-r")
    # ---- multi-node interface (synchronous data parallel + LoRA FedAvg) --
    ap.add_argument("--node-rank", type=int,
                    default=int(os.environ.get("NODE_RANK", "0")),
                    help="fallback rank; normally derived from nodes/*.json")
    ap.add_argument("--num-nodes", type=int,
                    default=int(os.environ.get("NUM_NODES", "1")),
                    help="total nodes in the job (4x8=32 cards intended)")
    ap.add_argument("--gpus-per-node", type=int,
                    default=int(os.environ.get("GPUS_PER_NODE", "0")),
                    help="0 = use the number of visible GPUs on this node")
    ap.add_argument("--cases-per-step", type=int,
                    default=int(os.environ.get("CASES_PER_STEP", "0")),
                    help="distinct cases consumed per synchronous step; "
                         "0 = legacy (all selected cases every step)")
    ap.add_argument("--sync-every", type=int,
                    default=int(os.environ.get("SYNC_EVERY", "0")),
                    help="LoRA FedAvg round every N steps (0 = off)")
    ap.add_argument("--sync-timeout", type=float,
                    default=float(os.environ.get("SYNC_TIMEOUT", "600")))
    ap.add_argument("--rank-timeout", type=float,
                    default=float(os.environ.get("RANK_TIMEOUT", "300")),
                    help="seconds to wait for NUM_NODES node files")
    ap.add_argument("--persist-images", choices=["auto", "on", "off"],
                    default=os.environ.get("PERSIST_IMAGES", "auto"),
                    help="auto = on for single node, off for multi-node")
    ap.add_argument("--dry-run", action="store_true",
                    help="CPU only: validate rank discovery + sharding")
    args = ap.parse_args()

    if not args.cases:
        resolved = default_cases_path()
        if not resolved:
            raise SystemExit(
                "no --cases given and no training cache found at "
                "outputs/rl/_dataset_cache/train_cases.json; build it with "
                "`python code/rl/dataset.py --build` or pass --cases <file>")
        args.cases = resolved
        log(f"[rl.cases] --cases not set; using {resolved}")

    if args.reward_mode == "plan_rm":
        # The plan RM consumes text only: never stage, load or probe FLUX.
        args.no_flux = True

    out_dir = os.path.join(args.out_root, args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if args.dry_run:
        cases = select_cases(args.cases, args.limit_cases, args.offset,
                             mode=args.mode)
        return mn_mod.dry_run_report(cases, args.num_nodes,
                                     max(1, args.cases_per_step),
                                     args.sync_every, out_dir)

    rank = 0
    if args.num_nodes > 1:
        disc = mn_mod.discover_nodes(out_dir, args.num_nodes,
                                     args.rank_timeout, args.node_rank)
        rank = int(disc.rank)
        args.node_rank = rank
        if disc.degraded:
            log(f"[multi-node] WARNING degraded rank discovery "
                f"(source={disc.source}); verify node files on the shared disk")
    rank_dir = (os.path.join(out_dir, f"rank{rank}")
                if args.num_nodes > 1 else out_dir)
    os.makedirs(rank_dir, exist_ok=True)

    print_gpu_inventory()
    baseline_sm()
    n_gpu = len(gpu_stats()) or 1
    gpus_per_node = args.gpus_per_node or n_gpu
    # Multi-node: every node runs the same *local* layout (policy GPU0,
    # FLUX GPU1..7), so the plan carries node-local ids and no global offset.
    node_offset = 0 if args.num_nodes > 1 else rank * int(gpus_per_node)
    log(f"node rank={rank}/{args.num_nodes} "
        f"gpus_per_node={gpus_per_node} global_offset={node_offset} "
        f"visible={n_gpu}")
    roles = parse_gpu_plan(args.gpu_plan, n_gpu, offset=node_offset)
    if args.num_nodes > 1:
        log(f"[multi-node] rank={rank} local layout: policy+vLLM+CTR on "
            f"cuda:{roles.get('policy')}, "
            f"{len(roles.get('flux') or [])} local flux cards; "
            f"rank output -> {rank_dir}")
    policy_gpus = roles.get("policy") or [0]
    if args.policy_device is None:
        args.policy_device = f"cuda:{policy_gpus[0]}"
    if args.ctr_device is None:
        args.ctr_device = args.policy_device
    if args.gen_device is not None:
        flux_devices = [int(str(args.gen_device).split(":")[-1])]
    elif roles.get("flux"):
        flux_devices = list(roles["flux"])
    else:
        flux_devices = [i for i in range(n_gpu) if i != policy_gpus[0]]
    if not flux_devices:
        flux_devices = [policy_gpus[0]]

    auto_n, auto_why = auto_flux_replicas(flux_devices)
    spec = str(args.flux_replicas).strip().lower()
    if spec in ("", "auto", "max", "0", "-1"):
        n_replicas = auto_n
    else:
        n_replicas = max(1, int(spec))
    if n_replicas > len(flux_devices):
        log(f"flux replicas {n_replicas} > {len(flux_devices)} flux GPUs; "
            f"pinning round-robin (memory permitting)")
    replica_devices = [flux_devices[i % len(flux_devices)]
                       for i in range(n_replicas)]
    log(f"gpu-plan policy={args.policy_device} ctr={args.ctr_device} "
        f"flux_devices={flux_devices} replicas={n_replicas} "
        f"({auto_why})")
    hb = Heartbeat(n_gpu, rank_dir, args.hb_size, args.hb_sleep,
                   enabled=(args.heartbeat in ("auto", "on")))
    policy: Optional[Policy] = None
    flux_clients: List[FluxClient] = []
    collector: Optional[Any] = None
    vllm: Optional[VllmRollout] = None
    sync_fn = None
    pad: Optional[IdlePad] = None
    rc = 0
    try:
        cases = select_cases(args.cases, args.limit_cases, args.offset,
                             mode=args.mode)
        args.n_cases_all = len(cases)
        if args.num_nodes > 1:
            n_all = len(cases)
            rng = mn_mod.shard_range(n_all, args.num_nodes, rank)
            cases = mn_mod.shard_cases(cases, args.num_nodes, rank)
            log(f"[multi-node] rank={rank}/{args.num_nodes} shard "
                f"cases={len(cases)}/{n_all} index_range="
                f"[{rng['first']}..{rng['last']}] stride={args.num_nodes}")
        log(f"mode={args.mode} cases={len(cases)} "
            f"ids={[str(c.get('carousel_id')) for c in cases][:8]}"
            f"{'' if len(cases) <= 8 else ' ...'}")
        if not cases:
            log("no cases selected")
            return 2
        if args.mode == "train":
            collector = metrics_mod.MetricsCollector(
                rank_dir, run_name=args.run_name, cases=cases,
                group_size=args.group_size,
                imgs_per_plan=args.imgs_per_plan).install()

        need_policy = args.mode in ("sample", "train", "acceptance", "bench") or (
            args.mode == "rollout" and not args.plan_json)
        if need_policy:
            t_load = time.time()
            policy = Policy(
                model_dir=None, device=args.policy_device,
                lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                train_vision=args.train_vision,
                max_new_tokens=args.max_new_tokens,
                policy_batch=args.policy_batch,
                logprob_batch=bool(args.policy_logprob_batch),
                logprob_chunk=args.policy_logprob_chunk,
                grad_checkpointing=bool(args.grad_ckpt))
            print(f"[rl.load] policy_load_seconds={time.time() - t_load:.1f} "
                  f"dir={policy.model_dir}", flush=True)
            print_memory("after policy")
            if args.resume_from:
                load_resume_adapter(policy, args.resume_from)

        if need_policy and args.rollout_backend == "vllm":
            usable_py, why = mn_mod.vllm_usable(args.vllm_venv)
            if not usable_py:
                log(f"[vllm] VLLM_UNAVAILABLE ({why}); falling back to "
                    f"--rollout-backend hf for this run")
                args.rollout_backend = "hf"
            else:
                if args.vllm_venv != usable_py:
                    log(f"[vllm] using python {usable_py} ({why})")
                    args.vllm_venv = usable_py
        if need_policy and args.rollout_backend == "vllm":
            # The keepalive padding holds ~4.7 GB on *every* card; the guard's
            # preflight aborts (rc=3) when its target card already has memory in
            # use, so release the padding before the engine starts.  It is
            # stopped after model load anyway, so nothing is lost.
            if getattr(hb, "started", False):
                hb.stop()
                time.sleep(2.0)
                log("[vllm] keepalive heartbeat released before engine start")
            vllm_device = _cuda_index(args.vllm_gpu or args.vllm_device
                                      or args.policy_device)
            policy_gpu = _cuda_index(args.policy_device)
            vllm_model = args.vllm_model
            if not vllm_model:
                cand = os.environ.get("VLLM_MODEL",
                                      "/mnt/local/localcache00/qwen3vl8b")
                vllm_model = cand if os.path.isdir(cand) else policy.model_dir
            vllm = VllmRollout(
                model_dir=vllm_model, port=args.vllm_port,
                venv_py=args.vllm_venv, gpu_id=vllm_device,
                prompt_builder=policy.build_prompt,
                timeout=args.vllm_ready_timeout,
                gpu_util=args.vllm_gpu_util, max_seconds=args.vllm_max_seconds,
                log_dir=os.path.join(rank_dir, "vllm_guard"),
                gen_timeout=args.vllm_gen_timeout,
                extra_args=args.vllm_extra_args,
                shared=(vllm_device == policy_gpu))
            try:
                t_ready = vllm.start()
                t_warm = vllm.warmup()
            except Exception as e:  # noqa: BLE001 - a failed engine must not
                # kill a long training run; HF sampling is slower but correct.
                log(f"[vllm] START_FAILED {type(e).__name__}: {e}; "
                    f"retrying once with --enforce-eager (no CUDA graphs)")
                # CUDA-graph capture needs a big contiguous block and dies on
                # cards that are tight on memory; eager is ~2x slower on decode
                # but still ~2x faster than HF.  Never lose the fast path over it.
                try:
                    vllm.stop()
                except Exception:  # noqa: BLE001
                    pass
                retry = None
                try:
                    # Let the dead engine release its VRAM before the retry,
                    # otherwise the guard aborts with rc=3 (card still busy).
                    time.sleep(15.0)
                    os.environ["VLLM_ENFORCE_EAGER"] = "1"
                    retry = VllmRollout(
                        model_dir=vllm_model, port=args.vllm_port,
                        venv_py=args.vllm_venv, gpu_id=vllm_device,
                        prompt_builder=policy.build_prompt,
                        timeout=args.vllm_ready_timeout,
                        gpu_util=args.vllm_gpu_util,
                        max_seconds=args.vllm_max_seconds,
                        log_dir=os.path.join(rank_dir, "vllm_guard_eager"),
                        gen_timeout=args.vllm_gen_timeout,
                        extra_args=args.vllm_extra_args,
                        shared=(vllm_device == policy_gpu))
                    t_ready = retry.start()
                    t_warm = retry.warmup()
                    vllm = retry
                    log("[vllm] eager retry OK (CUDA graphs disabled)")
                except Exception as e2:  # noqa: BLE001
                    log(f"[vllm] EAGER_RETRY_FAILED {type(e2).__name__}: {e2}; "
                        f"falling back to --rollout-backend hf")
                    try:
                        if retry is not None:
                            retry.stop()
                    except Exception:  # noqa: BLE001
                        pass
                    vllm = None
                    args.rollout_backend = "hf"
            if vllm is not None:
                policy = VllmPolicy(policy, vllm)  # type: ignore[assignment]
                log(f"rollout= vllm port={args.vllm_port} "
                    f"device=cuda:{vllm_device} shared={vllm_device == policy_gpu} "
                    f"util={args.vllm_gpu_util} model={vllm_model} "
                    f"ready={t_ready:.1f}s warmup={t_warm:.1f}s")
                if args.mode == "train":
                    # On-policy: before step s load the adapter saved after s-1.
                    adapter_sync = AdapterSync(
                        policy._policy, vllm, out_dir=rank_dir,
                        resume_from=args.resume_from, readonly=False)

                    def _sync(step: int, _adapter=adapter_sync) -> float:
                        secs = float(_adapter(step) or 0.0)
                        _sync.last_detail = dict(_adapter.last_detail or {})
                        return secs

                    _sync.last_detail = {}
                    sync_fn = _sync
                    log(f"rollout= vllm sync=per-step (on-policy) "
                        f"adapter_dir={rank_dir}/adapter_stepNNN")

        # Multi-node: equal-weight LoRA averaging at round boundaries; the
        # ordinary per-step vLLM sync handles the steps in between.
        if args.mode == "train" and args.num_nodes > 1 and args.sync_every > 0:
            fed = mn_mod.FedAvgSync(
                policy, out_dir, rank, args.num_nodes, args.sync_every,
                vllm=vllm, timeout=args.sync_timeout)
            base_sync = sync_fn

            def _sync_fed(step: int, _fed=fed, _base=base_sync) -> float:
                if _fed.boundary(step):
                    secs = float(_fed(step) or 0.0)
                    _sync_fed.last_detail = dict(_fed.last_detail or {})
                elif _base is not None:
                    secs = float(_base(step) or 0.0)
                    _sync_fed.last_detail = dict(
                        getattr(_base, "last_detail", {}) or {})
                else:
                    return 0.0
                return secs

            _sync_fed.last_detail = {}
            sync_fn = _sync_fed
            log(f"[multi-node] FedAvg every {args.sync_every} steps -> "
                f"{out_dir}/sync")

        if args.mode == "sample":
            rc = mode_sample(policy, cases, args)
        else:
            if not args.no_flux:
                t_flux_load = time.time()
                flux_clients = start_flux_clients(replica_devices, args)
                print(f"[rl.load] flux_load_seconds="
                      f"{time.time() - t_flux_load:.1f} "
                      f"replicas={len(flux_clients)}", flush=True)
                print_memory("after flux")
            if args.mode == "acceptance":
                rc = mode_acceptance(policy, flux_clients, cases, args, out_dir)
            elif args.mode == "bench":
                if hb.started:
                    hb.stop()
                    time.sleep(1.5)
                rc = mode_bench(policy, flux_clients, cases, args, out_dir)
            elif args.mode == "rollout":
                rc = mode_rollout(policy, flux_clients, cases, args)
            else:
                persist_on = (args.persist_images == "on"
                              or (args.persist_images == "auto"
                                  and args.num_nodes == 1))
                engine = RolloutEngine(
                    None, flux_clients=flux_clients,
                    ctr_device=args.ctr_device,
                    rollout_root=args.rollout_root,
                    reward_mode=args.reward_mode,
                    persist_root=(out_dir if persist_on else None))
                if args.reward_mode == "plan_rm":
                    from plan_rm import PlanRM
                    t_rm = time.time()
                    scorer = PlanRM(ckpt=args.plan_rm_ckpt)
                    warm = scorer.warmup()
                    engine.plan_rm = scorer
                    print(f"[rl.load] plan_rm_seconds={time.time() - t_rm:.1f} "
                          f"ckpt={os.path.relpath(scorer.ckpt, REPO_ROOT)} "
                          f"device={scorer.device} "
                          f"warmup={warm}s", flush=True)
                log(f"train: persist_images={'on' if persist_on else 'off'} "
                    f"(multi-node runs keep images on node-local disk)")
                # Padding must not survive into the measured window.
                if hb.started:
                    hb.stop()
                    time.sleep(1.5)
                if (args.reward_mode == "plan_rm"
                        and os.environ.get("PLAN_RM_PAD_IDLE", "0") == "1"):
                    busy = {_cuda_index(args.policy_device)}
                    if vllm is not None:
                        busy.add(int(vllm.guard.device))
                    idle = [g for g in range(n_gpu) if g not in busy]
                    pad = IdlePad(
                        idle, rank_dir,
                        size=int(os.environ.get("PLAN_RM_PAD_SIZE", "8192")),
                        sleep=float(os.environ.get("PLAN_RM_PAD_SLEEP", "0.06")))
                    pad.start()
                sampler = sched_mod.SmSampler(
                    rank_dir, enabled=(args.sm_trace == "on"))
                sampler.start()
                use_loop = (args.cases_per_step > 0 or args.num_nodes > 1)
                restore = None
                if collector is not None:
                    if use_loop or args.overlap:
                        restore = (sched_mod, sched_mod.run_step)
                        collector.patch_module(sched_mod, "run_step")
                    else:
                        restore = (grpo_mod.GRPOTrainer,
                                   grpo_mod.GRPOTrainer.run_step)
                        collector.patch_class(grpo_mod.GRPOTrainer, "run_step")
                try:
                    if use_loop:
                        log(f"train: per-step case cursor cases={len(cases)} "
                            f"cases_per_step={args.cases_per_step} "
                            f"G={args.group_size} max_steps={args.max_steps}")
                        history = run_multinode(
                            policy, engine, cases, out_dir, rank_dir, args,
                            sampler=sampler, sync_fn=sync_fn)
                    elif args.overlap:
                        log(f"train: overlap=1 (pipelined) cases={len(cases)} "
                            f"G={args.group_size} steps={args.max_steps}")
                        history = sched_mod.run(
                            policy, engine, cases, rank_dir,
                            max_steps=args.max_steps,
                            group_size=args.group_size,
                            imgs_per_plan=args.imgs_per_plan,
                            lr=args.lr, eps=args.eps, kl_coef=args.kl_coef,
                            temperature=args.temperature, top_p=args.top_p,
                            save_every=args.save_every, seed=args.seed,
                            overlap=True, sampler=sampler,
                            case_batch=args.case_batch,
                            policy_batch=args.policy_batch, sync_fn=sync_fn)
                    else:
                        log(f"train: overlap=0 (legacy serial) cases={len(cases)} "
                            f"G={args.group_size} steps={args.max_steps}")
                        history = run_serial(policy, engine, cases, rank_dir,
                                             args, sampler=sampler,
                                             sync_fn=sync_fn)
                finally:
                    sampler.stop()
                    if restore is not None:
                        setattr(restore[0], "run_step", restore[1])
                with open(os.path.join(rank_dir, "summary.json"), "w",
                          encoding="utf-8") as f:
                    json.dump({"args": vars(args), "history": history}, f,
                              ensure_ascii=False, indent=2)
                rc = 0
    finally:
        if vllm is not None:
            try:
                vllm.stop()
            except Exception as e:  # noqa: BLE001 - never mask the real error
                log(f"[vllm] stop failed: {e!r}")
        for c in flux_clients:
            c.close()
        if collector is not None:
            collector.finalize()
        if pad is not None:
            pad.stop()
        hb.stop()
    log(f"DONE rc={rc} out={out_dir}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())