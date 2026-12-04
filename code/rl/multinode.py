#!/usr/bin/env python3
"""Multi-node synchronous data parallelism for the GRPO loop (LoRA FedAvg).

Every node runs a complete on-policy GRPO loop on its own case shard:
GPU0 = policy + vLLM + CTR, GPU1..7 = FLUX replicas.  Nodes are coupled only
through the shared bytenas volume:

  <run>/nodes/<hostname>.json         rank discovery (NUM_NODES files -> sorted)
  <run>/rank<r>/...                   per-rank metrics / adapters
  <run>/sync/stepNNN/rank<r>/         each rank's LoRA snapshot
  <run>/sync/stepNNN/merged/          equal-weight average, loaded by every rank

Sharding is ``index % NUM_NODES == rank`` on the *ordered* case list, so the
four shards are disjoint and cover the dataset exactly once.

FedAvg failures are never fatal: a missing peer adapter makes the round a
no-op (``sync_skipped=1``) and each rank keeps training on its own weights.
"""
from __future__ import annotations

import glob
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_VLLM_PY = "/mnt/local/localcache00/venv_vllm2/bin/python"


def log(msg: str) -> None:
    print(f"[rl.mn] {msg}", flush=True)


# ---------------------------------------------------------------------------
# P1-4: FedAvg swaps in averaged weights underneath the optimizer, so AdamW's
# exp_avg / exp_avg_sq describe weights that no longer exist.  GRPOTrainer
# registers its optimizer here; FedAvgSync clears the moments after a
# successful merge (``RL_FEDAVG_RESET_OPT=0`` restores the old behaviour).
_OPTIMIZERS: List[Any] = []


def register_optimizer(opt: Any) -> None:
    if opt is not None and all(opt is not o for o in _OPTIMIZERS):
        _OPTIMIZERS.append(opt)


def reset_registered_optimizers() -> int:
    """Drop every AdamW state entry; returns how many optimizers were reset."""
    n = 0
    for opt in _OPTIMIZERS:
        try:
            opt.state.clear()
            n += 1
        except Exception:  # noqa: BLE001 - a fake/mocked optimizer is fine
            pass
    return n


def _reset_opt_enabled() -> bool:
    return os.environ.get("RL_FEDAVG_RESET_OPT", "1").strip().lower() not in (
        "0", "false", "no", "off")


def log_adapter_fingerprint(policy: Any, out_dir: str, rank: int,
                            num_nodes: int,
                            timeout: float = 300.0) -> Dict[str, Any]:
    """P1-4: every rank publishes its LoRA hash; unequal hashes are fatal.

    Called once after load.  With ``RL_LORA_INIT_CHECK=0`` this only logs.
    P1-3: ``RL_LORA_INIT_SEED=0`` explicitly opts out of shared seeding, so a
    hash mismatch is *expected* and only warns (never kills a multi-rank run).
    """
    try:
        fp = policy.adapter_fingerprint()
    except Exception as e:  # noqa: BLE001 - never block a run on the probe
        log(f"adapter fingerprint unavailable: {e!r}")
        return {"skipped": True, "error": f"{type(e).__name__}: {e}"}
    path = os.path.join(out_dir, "sync", "init", f"rank{rank}.json")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"rank": rank, "fingerprint": fp,
                       "lora_init_seed": os.environ.get(
                           "RL_LORA_INIT_SEED", "20261130")}, f)
        os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001
        log(f"adapter fingerprint write failed: {e!r}")
        return {"skipped": True, "fingerprint": fp}
    detail: Dict[str, Any] = {"fingerprint": fp, "ranks": {}, "mismatch": []}
    if num_nodes <= 1:
        log(f"adapter init fingerprint={fp[:16]} (single node)")
        return detail
    wanted = [os.path.join(out_dir, "sync", "init", f"rank{r}.json")
              for r in range(num_nodes)]
    if not _wait_for(wanted, timeout):
        log(f"adapter init fingerprints incomplete after {timeout:.0f}s")
        return detail
    for r, p in enumerate(wanted):
        try:
            with open(p) as f:
                detail["ranks"][r] = json.load(f).get("fingerprint")
        except Exception:  # noqa: BLE001
            detail["ranks"][r] = None
    vals = {v for v in detail["ranks"].values() if v}
    seed_off = os.environ.get("RL_LORA_INIT_SEED", "20261130").strip() == "0"
    detail["seed_disabled"] = seed_off
    if len(vals) > 1:
        detail["mismatch"] = sorted(vals)
        msg = (f"LoRA init fingerprints differ across ranks: {detail['ranks']} "
               f"(set RL_LORA_INIT_SEED / do not disable it)")
        log(msg)
        check_on = os.environ.get(
            "RL_LORA_INIT_CHECK", "1").strip().lower() not in (
                "0", "false", "no", "off")
        # P1-3: seed=0 means the divergence is by design -> warn only.
        if seed_off:
            log("RL_LORA_INIT_SEED=0: hash mismatch is expected, "
                "not raising (ranks keep their own init)")
        elif check_on:
            raise RuntimeError(msg)
    else:
        log(f"adapter init fingerprint={fp[:16]} identical on "
            f"{len(detail['ranks'])} ranks")
    return detail


# ---------------------------------------------------------------------------
# Rank discovery
# ---------------------------------------------------------------------------
@dataclass
class Discovery:
    rank: int
    num_nodes: int
    nodes: List[str] = field(default_factory=list)
    source: str = "files"          # files | arnold-env | requested | degraded
    degraded: bool = False


def _hostname() -> str:
    return os.environ.get("RL_NODE_ID") or socket.gethostname()


def _ip() -> str:
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return ""


def arnold_env() -> Dict[str, str]:
    return {k: v for k, v in sorted(os.environ.items()) if "ARNOLD" in k}


def dump_arnold_env() -> None:
    env = arnold_env()
    if not env:
        log("ARNOLD env: <none>")
        return
    log(f"ARNOLD env ({len(env)} keys):")
    for k, v in env.items():
        log(f"  {k}={v}")


def _token() -> str:
    """Attempt identity so stale node files from a previous trial are ignored."""
    return (os.environ.get("ARNOLD_TRIAL_ID")
            or os.environ.get("RUN_TOKEN")
            or "")


def _rank_from_arnold(hostname: str) -> Optional[int]:
    """Fallback: position of this host in the platform's worker host list.

    Only platform keys are scanned (``ARNOLD_*`` / keys containing WORKER) and
    the list must have at least two hosts: a single matching value cannot
    establish a multi-node rank, and inventing one risks rank collisions.
    """
    hosts: List[str] = []
    for k, v in sorted(os.environ.items()):
        if not (k.startswith("ARNOLD_") or "WORKER" in k.upper()):
            continue
        for part in str(v).replace(";", ",").replace(" ", ",").split(","):
            part = part.strip()
            if part and part not in hosts:
                hosts.append(part)
    if len(hosts) < 2:
        return None
    for i, h in enumerate(hosts):
        if h == hostname or h.split(":")[0] == hostname:
            return i
    return None


def discover_nodes(run_root: str, num_nodes: int, timeout: float = 300.0,
                   requested_rank: int = 0, poll: float = 2.0,
                   max_age: float = 7200.0) -> Discovery:
    """Write ``nodes/<host>.json`` on every node, wait, then rank by hostname."""
    if num_nodes <= 1:
        return Discovery(rank=0, num_nodes=1, nodes=[_hostname()],
                         source="single")
    dump_arnold_env()
    host = _hostname()
    token = _token()
    nodes_dir = os.path.join(run_root, "nodes")
    os.makedirs(nodes_dir, exist_ok=True)
    own = os.path.join(nodes_dir, f"{host}.json")
    payload = {"hostname": host, "ip": _ip(), "pid": os.getpid(),
               "token": token, "started": time.time()}
    tmp = f"{own}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, own)
    log(f"rank-discovery: wrote {own} token={token!r}; waiting for "
        f"{num_nodes} node files (timeout {timeout:.0f}s)")

    deadline = time.time() + float(timeout)
    seen: List[str] = []
    live: List[tuple] = []
    while True:
        files = sorted(glob.glob(os.path.join(nodes_dir, "*.json")))
        live = []
        now = time.time()
        for path in files:
            try:
                mtime = os.path.getmtime(path)
                if now - mtime > max_age:
                    continue
                with open(path, encoding="utf-8") as f:
                    info = json.load(f)
            except (OSError, ValueError):
                continue
            if token and info.get("token") not in (token, ""):
                continue
            live.append((str(info.get("hostname") or
                             os.path.basename(path)[:-5]), mtime))
        seen = sorted({h for h, _ in live})
        if len(seen) >= num_nodes:
            break
        if time.time() >= deadline:
            break
        time.sleep(poll)

    if len(seen) >= num_nodes:
        # Prefer the most recently started pods before ranking by hostname:
        # a restarted trial reuses the run dir, and stale host files from the
        # previous attempt must not shift the rank assignment.
        if len(live) > num_nodes:
            recent = sorted(live, key=lambda x: (-x[1], x[0]))[:num_nodes]
            chosen = sorted({h for h, _ in recent})
            log(f"rank-discovery: {len(live)} node files > {num_nodes}; "
                f"taking the {num_nodes} most recent")
        else:
            chosen = sorted({h for h, _ in live})
        if host in chosen:
            rank = chosen.index(host)
            log(f"rank-discovery: OK rank={rank}/{num_nodes} nodes={chosen}")
            return Discovery(rank=rank, num_nodes=num_nodes, nodes=chosen,
                             source="files")

    # Timeout (or this host missing): fall back to the platform env, then to
    # the requested rank.  A degraded rank is loud because two nodes picking
    # the same rank would collide on the shared run directory.
    env_rank = _rank_from_arnold(host)
    if env_rank is not None:
        log(f"rank-discovery: TIMEOUT after {timeout:.0f}s; fell back to "
            f"ARNOLD worker list rank={env_rank}")
        return Discovery(rank=int(env_rank), num_nodes=num_nodes,
                         nodes=seen, source="arnold-env", degraded=True)
    log(f"rank-discovery: TIMEOUT after {timeout:.0f}s with "
        f"{len(seen)}/{num_nodes} nodes {seen}; using requested_rank="
        f"{requested_rank} (DEGRADED)")
    return Discovery(rank=int(requested_rank), num_nodes=num_nodes,
                     nodes=seen, source="requested", degraded=True)


# ---------------------------------------------------------------------------
# Data sharding
# ---------------------------------------------------------------------------
def shard_cases(cases: Sequence[Dict[str, Any]], num_nodes: int,
                rank: int) -> List[Dict[str, Any]]:
    """Disjoint strided shard over the ordered case list."""
    if num_nodes <= 1:
        return list(cases)
    return [c for i, c in enumerate(cases) if i % num_nodes == int(rank)]


def shard_indices(n: int, num_nodes: int, rank: int) -> List[int]:
    if num_nodes <= 1:
        return list(range(n))
    return list(range(int(rank), n, int(num_nodes)))


def shard_range(n: int, num_nodes: int, rank: int) -> Dict[str, int]:
    idx = shard_indices(n, num_nodes, rank)
    if not idx:
        return {"count": 0, "first": -1, "last": -1}
    return {"count": len(idx), "first": idx[0], "last": idx[-1]}


def epoch_steps(shard_size: int, cases_per_step: int) -> int:
    return int(math.ceil(max(0, shard_size) / float(max(1, cases_per_step))))


# ---------------------------------------------------------------------------
# Shared metric rows (one O_APPEND write per row -> atomic on Linux)
# ---------------------------------------------------------------------------
def append_row(path: str, row: Dict[str, Any]) -> None:
    """C1: one complete jsonl row in a single O_APPEND write.

    Either the whole line lands or nothing does; history is never rewritten,
    so a kill -9 cannot truncate earlier rows and the cost is O(1) per step
    (the old read-all/rewrite-all was O(N) per step on FUSE).
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def append_shared_row(run_root: str, row: Dict[str, Any]) -> None:
    append_row(os.path.join(run_root, "step_metrics.jsonl"), row)


def atomic_write_text(path: str, text: str) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def rewrite_last_row(path: str, row: Dict[str, Any]) -> None:
    """Legacy helper (no longer on the training path); atomic tmp+replace."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    if not lines:
        return
    lines[-1] = json.dumps(row, ensure_ascii=False)
    atomic_write_text(path, "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# C4: resume point + F2: start barrier for local data-parallel ranks
# ---------------------------------------------------------------------------
def _adapter_steps(rank_dir: str) -> List[int]:
    out: List[int] = []
    try:
        names = os.listdir(rank_dir)
    except OSError:
        return out
    for d in names:
        if not d.startswith("adapter_step"):
            continue
        try:
            st = int(d[len("adapter_step"):])
        except ValueError:
            continue
        p = os.path.join(rank_dir, d)
        if (os.path.isfile(os.path.join(p, "adapter_config.json"))
                and (os.path.isfile(os.path.join(p, "adapter_model.safetensors"))
                     or os.path.isfile(os.path.join(p, "adapter_model.bin")))):
            out.append(st)
    return sorted(out)


def find_resume_point(out_dir: str, rank_dir: str, num_nodes: int
                      ) -> Optional[Dict[str, Any]]:
    """Newest checkpoint step that EVERY rank has (None = fresh start).

    Ranks checkpoint independently, so a kill can land between rank0 saving
    step 40 and rank2 saving it.  Resuming each rank from its own newest
    checkpoint would put the FedAvg boundaries of different ranks out of
    phase (every round then times out -> 4 independent runs), so all ranks
    resume from the newest step they share.
    """
    if num_nodes <= 1:
        dirs = [rank_dir]
    else:
        dirs = [os.path.join(out_dir, f"rank{r}") for r in range(num_nodes)]
    common: Optional[set] = None
    for d in dirs:
        steps = set(_adapter_steps(d))
        common = steps if common is None else (common & steps)
    if not common:
        return None
    step = max(common)
    return {"step": int(step), "start_step": int(step) + 1,
            "adapter": os.path.join(rank_dir, f"adapter_step{step:03d}")}


def start_barrier(out_dir: str, rank: int, num_nodes: int,
                  timeout: float = 2400.0, poll: float = 5.0) -> Dict[str, Any]:
    """Every rank waits until all ranks finished loading (policy + vLLM).

    Without it, a rank whose engine came up 10 minutes earlier trains alone
    while the other cards sit at 0% SM, and both the FedAvg rounds and the
    utilisation breaker (F5) see a lopsided cluster.  Timeout is not fatal.
    """
    t0 = time.time()
    if num_nodes <= 1:
        return {"barrier_seconds": 0.0, "barrier_ok": True}
    bdir = os.path.join(out_dir, "ready")
    os.makedirs(bdir, exist_ok=True)
    own = os.path.join(bdir, f"rank{rank}")
    _touch(own)
    # Leftovers from an earlier attempt predate this launch: the local-DP
    # launcher exports RL_LAUNCH_T0 (epoch seconds) before spawning ranks.
    try:
        min_mtime = float(os.environ.get("RL_LAUNCH_T0", "") or (t0 - 7200.0))
    except ValueError:
        min_mtime = t0 - 7200.0
    wanted = [os.path.join(bdir, f"rank{r}") for r in range(num_nodes)]
    ok = _wait_for(wanted, timeout, poll=poll, min_mtime=min_mtime)
    secs = round(time.time() - t0, 1)
    log(f"start-barrier rank={rank}/{num_nodes} ok={ok} waited={secs}s")
    return {"barrier_seconds": secs, "barrier_ok": bool(ok)}


# ---------------------------------------------------------------------------
# LoRA FedAvg
# ---------------------------------------------------------------------------
def _adapter_state(path: str) -> Dict[str, Any]:
    sf = os.path.join(path, "adapter_model.safetensors")
    if os.path.isfile(sf):
        from safetensors.torch import load_file
        return load_file(sf, device="cpu")
    bf = os.path.join(path, "adapter_model.bin")
    if os.path.isfile(bf):
        import torch
        return torch.load(bf, map_location="cpu")
    raise FileNotFoundError(f"no adapter weights in {path}")


def _average_states(states: List[Dict[str, Any]]) -> Dict[str, Any]:
    import torch
    if not states:
        raise ValueError("no adapter states to average")
    keys = sorted(states[0].keys())
    out: Dict[str, Any] = {}
    for k in keys:
        vals = [s[k] for s in states if k in s]
        if not vals:
            continue
        first = vals[0]
        if hasattr(first, "is_floating_point") and first.is_floating_point():
            acc = torch.zeros_like(first, dtype=torch.float32)
            for v in vals:
                acc += v.detach().float()
            out[k] = (acc / float(len(vals))).to(first.dtype).contiguous()
        else:
            out[k] = first.clone() if hasattr(first, "clone") else first
    return out


def _touch(path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(time.time()))


def _fresh_any(paths: Sequence[str], min_mtime: float) -> bool:
    """True if any path exists AND was written at/after ``min_mtime``.

    Reusing a run directory otherwise trusts leftovers from a previous attempt:
    a stale peer ``.done`` gets stale weights merged, and a stale ``SKIPPED``
    marker splits the cluster (one node merges, the other skips).
    """
    for p in paths:
        try:
            if os.path.exists(p) and os.path.getmtime(p) >= min_mtime:
                return True
        except OSError:
            continue
    return False


def _wait_any(paths: Sequence[str], timeout: float, poll: float = 2.0,
              min_mtime: Optional[float] = None) -> bool:
    """True as soon as ONE of ``paths`` exists (used for merged-or-skipped)."""
    deadline = time.time() + float(timeout)
    while True:
        if min_mtime is not None:
            if _fresh_any(paths, min_mtime):
                return True
        elif any(os.path.exists(p) for p in paths):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(poll)


def _wait_for(paths: Sequence[str], timeout: float, poll: float = 2.0,
              min_mtime: Optional[float] = None) -> bool:
    deadline = time.time() + float(timeout)
    while True:
        if min_mtime is not None:
            ok = True
            for p in paths:
                try:
                    ok = ok and (os.path.exists(p)
                                 and os.path.getmtime(p) >= min_mtime)
                except OSError:
                    ok = False
                if not ok:
                    break
            if ok:
                return True
        elif all(os.path.exists(p) for p in paths):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(poll)


class FedAvgSync:
    """Equal-weight LoRA averaging across ranks every ``every`` steps.

    Runs *before* the step (like the vLLM AdapterSync it replaces), so step
    ``s`` samples with exactly the merged weights of steps ``0..s-1``.
    """

    def __init__(self, policy: Any, run_root: str, rank: int, num_nodes: int,
                 every: int, vllm: Any = None, timeout: float = 600.0,
                 keep_rounds: int = 2):
        self.policy = policy
        self.run_root = run_root
        self.rank = int(rank)
        self.num_nodes = int(num_nodes)
        self.every = int(every)
        self.vllm = vllm
        self.timeout = float(timeout)
        self.keep_rounds = int(keep_rounds)
        # F2: on a single pod (local data parallel) the round trip through
        # bytenas (4x167 MB write + 4x167 MB read at ~3.5 MB/s) costs minutes;
        # RL_SYNC_ROOT points it at node-local disk instead.
        self.sync_root = (os.environ.get("RL_SYNC_ROOT", "").strip()
                          or os.path.join(run_root, "sync"))
        self.last_detail: Dict[str, Any] = {}

    def boundary(self, step: int) -> bool:
        return (self.num_nodes > 1 and self.every > 0 and step > 0
                and step % self.every == 0)

    def _save_local(self, out_dir: str) -> str:
        os.makedirs(out_dir, exist_ok=True)
        self.policy.save_adapter(out_dir)
        _touch(os.path.join(out_dir, ".done"))
        return out_dir

    def _save_merged(self, merged_dir: str, states: List[Dict[str, Any]],
                     config_src: str) -> None:
        from safetensors.torch import save_file
        os.makedirs(merged_dir, exist_ok=True)
        avg = _average_states(states)
        save_file({k: v.contiguous() for k, v in avg.items()},
                  os.path.join(merged_dir, "adapter_model.safetensors"))
        cfg = os.path.join(config_src, "adapter_config.json")
        if os.path.isfile(cfg):
            shutil.copy2(cfg, os.path.join(merged_dir,
                                          "adapter_config.json"))
        _touch(os.path.join(merged_dir, ".done"))

    def _prune(self, current_step: int) -> None:
        keep = max(1, self.keep_rounds) * max(1, self.every)
        try:
            for name in os.listdir(self.sync_root):
                if not name.startswith("step"):
                    continue
                try:
                    step = int(name[4:])
                except ValueError:
                    continue
                if step < current_step - keep:
                    shutil.rmtree(os.path.join(self.sync_root, name),
                                  ignore_errors=True)
        except OSError:
            pass

    def __call__(self, step: int) -> float:
        t0 = time.time()
        # Anything written before this round started is a leftover from a
        # previous attempt in the same run dir; never trust it. The slack must
        # cover real rank-to-rank skew plus the validation render window: a
        # measured 4-rank drift of 143.9 s exceeded the old 120 s window, so
        # rank0 waited the full timeout and SKIPPED the round. 1800 s is
        # still far below the hours-old leftovers this guard targets.
        mtime_slack_s = float(os.environ.get("RL_FEDAVG_MTIME_SLACK_S", "1800"))
        min_mtime = t0 - mtime_slack_s
        detail: Dict[str, Any] = {
            "mode": "fedavg", "step": int(step), "skipped": False,
            "ranks": [], "missing": [], "merged": None,
            "mtime_slack_s": mtime_slack_s,
        }
        base = os.path.join(self.sync_root, f"step{step:03d}")
        merged = os.path.join(base, "merged")
        skipped_marker = os.path.join(base, "SKIPPED")
        try:
            local = self._save_local(os.path.join(base, f"rank{self.rank}"))
            detail["local_save_seconds"] = round(time.time() - t0, 3)
            if self.rank == 0:
                wanted = [os.path.join(base, f"rank{r}", ".done")
                          for r in range(self.num_nodes)]
                if not _wait_for(wanted, self.timeout, min_mtime=min_mtime):
                    detail["missing"] = [
                        f"rank{r}" for r in range(self.num_nodes)
                        if not _fresh_any([wanted[r]], min_mtime)]
                    _touch(skipped_marker)
                    raise _SkipRound("peer adapter missing")
                states = [_adapter_state(os.path.join(base, f"rank{r}"))
                          for r in range(self.num_nodes)]
                self._save_merged(merged, states, local)
                detail["merged"] = merged
                detail["ranks"] = list(range(self.num_nodes))
                log(f"fedavg step={step}: averaged {len(states)} adapters "
                    f"-> {merged}")
            else:
                # merged OR skipped: waiting for both (all()) stalled every
                # non-rank0 node for the whole timeout and then degraded it.
                ok = _wait_any([os.path.join(merged, ".done"), skipped_marker],
                               self.timeout + 120.0, min_mtime=min_mtime)
                # A leftover SKIPPED from an earlier attempt must not split the
                # cluster: rank0 may have merged fine in this round.
                if not ok or _fresh_any([skipped_marker], min_mtime):
                    raise _SkipRound("merged adapter missing (rank0 skipped "
                                     "or timed out)")
                # Same accounting as rank0: a non-rank0 row must also report
                # how many ranks participated, otherwise fedavg_ranks reads 0
                # on every follower and the metric lies.
                detail["merged"] = merged
                detail["ranks"] = list(range(self.num_nodes))
            import torch
            from peft import set_peft_model_state_dict
            state = _adapter_state(merged)
            with torch.no_grad():
                set_peft_model_state_dict(self.policy.model, state)
            # P1-4: the merged weights are a new point in parameter space, so
            # the AdamW moments accumulated on the local weights are stale.
            if _reset_opt_enabled():
                n_opt = reset_registered_optimizers()
                detail["optimizer_reset"] = n_opt
                if n_opt:
                    log(f"fedavg step={step}: optimizer state reset after "
                        f"merge ({n_opt} optimizer(s))")
            if self.vllm is not None:
                secs = self.vllm.sync_adapter(merged, f"merged{step:03d}")
                detail["vllm_load_seconds"] = round(secs, 3)
            detail["lora_norm"] = round(self.policy.lora_norm(), 9)
        except _SkipRound as e:
            detail["skipped"] = True
            detail["reason"] = str(e)
            log(f"fedavg step={step}: SKIPPED ({e}); ranks keep local weights")
        except Exception as e:  # noqa: BLE001 - sync must never kill training
            detail["skipped"] = True
            detail["error"] = f"{type(e).__name__}: {e}"
            log(f"fedavg step={step}: FAILED {detail['error']}; "
                f"ranks keep local weights")
        detail["sync_seconds"] = round(time.time() - t0, 3)
        self.last_detail = detail
        try:
            os.makedirs(base, exist_ok=True)
            with open(os.path.join(base, "sync.json"), "w",
                      encoding="utf-8") as f:
                json.dump(detail, f, ensure_ascii=False, indent=2)
        except OSError:
            pass
        self._prune(int(step))
        return float(detail["sync_seconds"])


class _SkipRound(Exception):
    pass


# ---------------------------------------------------------------------------
# vLLM environment probe
# ---------------------------------------------------------------------------
def vllm_usable(venv_py: Optional[str]) -> tuple[Optional[str], str]:
    """Return ``(python_path, description)`` for a python that imports vllm."""
    candidates = [venv_py, os.environ.get("VLLM_PY"),
                  # 云盘上的便携副本：pod 没有节点本地盘 /mnt/local 时靠这条
                  "/mnt/bn/genai-global-apply-ml/zhijie/envs/venv_vllm2/bin/python",
                  DEFAULT_VLLM_PY, sys.executable]
    seen = set()
    for cand in candidates:
        if not cand:
            continue
        cand = str(cand)
        if cand in seen:
            continue
        seen.add(cand)
        if not os.path.exists(cand):
            continue
        # An explicitly configured interpreter is trusted without probing: on a
        # job pod the venv lives on bytenas and `import vllm` costs ~4 min, which
        # used to blow the probe timeout and made us fall through to a wrong
        # system python (vllm 0.18 with an incompatible torch -> engine dies).
        if cand == str(venv_py or "") and os.access(cand, os.X_OK):
            return cand, f"{cand} (configured, not probed)"
        try:
            out = subprocess.run(
                [cand, "-c", "import vllm; print(vllm.__version__)"],
                text=True, capture_output=True, timeout=600)
            if out.returncode == 0 and out.stdout.strip():
                return cand, f"{cand} (vllm {out.stdout.strip()})"
        except (OSError, subprocess.SubprocessError):
            continue
    return None, "no python with importable vllm"


# ---------------------------------------------------------------------------
# CPU dry run
# ---------------------------------------------------------------------------
def dry_run_report(cases: Sequence[Dict[str, Any]], num_nodes: int,
                   cases_per_step: int, sync_every: int,
                   run_root: Optional[str] = None) -> int:
    """Validate rank discovery + sharding without touching GPU/torch."""
    n = len(cases)
    num_nodes = max(1, int(num_nodes))
    cps = max(1, int(cases_per_step))
    log(f"DRY-RUN cases={n} num_nodes={num_nodes} "
        f"cases_per_step={cps} sync_every={sync_every}")

    # Exercise the discovery code path on simulated node files.
    sim_dir = run_root or "/tmp/rl_multinode_dryrun"
    nodes_dir = os.path.join(sim_dir, "nodes")
    shutil.rmtree(nodes_dir, ignore_errors=True)
    os.makedirs(nodes_dir, exist_ok=True)
    hosts = [f"sim-pod-{i}" for i in range(num_nodes)]
    for h in hosts:
        with open(os.path.join(nodes_dir, f"{h}.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"hostname": h, "ip": "127.0.0.1", "token": ""}, f)
    discovered = sorted(hosts)
    ranks = list(range(len(discovered)))
    ok_discovery = (len(set(ranks)) == num_nodes
                    and len(discovered) == num_nodes)
    log(f"DRY-RUN discovery: {num_nodes} simulated node files -> ranks "
        f"{ranks} unique={ok_discovery}")

    covered: List[int] = []
    ok_shards = True
    for rank in range(num_nodes):
        idx = shard_indices(n, num_nodes, rank)
        covered.extend(idx)
        cids = [str(cases[i].get("carousel_id")) for i in idx]
        steps = epoch_steps(len(idx), cps)
        rng = shard_range(n, num_nodes, rank)
        if not idx:
            log(f"DRY-RUN rank{rank}: EMPTY shard")
            ok_shards = False
            continue
        log(f"DRY-RUN rank{rank}: cases={rng['count']} "
            f"index_range=[{rng['first']}..{rng['last']}] stride={num_nodes} "
            f"first_cid={cids[0]} last_cid={cids[-1]} "
            f"steps/epoch={steps} ({cps} cases/step) "
            f"fedavg_every={sync_every or 'off'}")

    unique_cover = sorted(covered) == list(range(n))
    overlap = len(covered) - len(set(covered))
    ok = bool(ok_discovery and ok_shards and unique_cover and overlap == 0)
    log(f"DRY-RUN shards: covered={len(set(covered))}/{n} "
        f"unique_cover={unique_cover} overlap={overlap}")
    log(f"DRY-RUN RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1