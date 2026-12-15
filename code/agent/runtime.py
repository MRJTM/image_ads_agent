"""Runtime helpers shared by the training entry, inference and eval layers.

``inference/`` and ``eval/`` used to import these GPU/FLUX helpers out of the
training entry (``code/agent/train/train_planner_policy_step.py``), which made
the lower layers depend on a CLI entry.  They live here instead: the entry, the
inference layer and the eval layer all import this neutral module, and neither
imports the other's entry.

Contents: GPU inventory/probing (``gpu_stats``), the FLUX replica pool
(``start_flux_clients``), resume-adapter loading, GPU-plan parsing and the
keep-GPU-busy ``Heartbeat`` used while weights load.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

from code.agent.inference.rollout import FluxClient
from code.paths import REPO_ROOT

KEEP_BUSY = os.path.join(str(REPO_ROOT), "code", "image_gen", "script", "launch_keep_gpu_busy.sh")


def log(msg: str) -> None:
    """带 ``[rl]`` 前缀实时输出训练主流程日志。"""
    print(f"[rl] {msg}", flush=True)


def gpu_stats() -> Dict[int, Dict[str, float]]:
    """调用 ``nvidia-smi`` 采集所有可见 GPU 的利用率与显存占用，失败时返回空字典。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10)
        stats: Dict[int, Dict[str, float]] = {}
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            idx, util, used, total = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            stats[idx] = {"util": util, "mem_used": used, "mem_total": total}
        return stats
    except Exception:  # noqa: BLE001
        return {}


def load_resume_adapter(policy: "Any", path: str) -> None:
    """严格加载已保存的 PEFT LoRA adapter 到 ``policy``；目录缺失、无 LoRA 键或键名不匹配立即 ``SystemExit``。"""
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
    """解析形如 ``"0:policy,1-7:flux"`` 的卡分配描述为 ``{role: [本机 GPU 编号]}``（越界卡打印警告并丢弃）。"""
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
    """结合本地盘可用空间与已 staging 权重目录决定 FLUX 副本数（共享一份 ~41G mmap 权重树），返回 ``(n, 原因)``。"""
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
    """多线程并发在每个指定 GPU 上拉起独立 ``FluxClient`` 子进程；单个副本失败仅记日志，全部失败则抛 ``RuntimeError``。"""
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
    """打印当前节点所有可见 GPU 的型号、显存与利用率清单。"""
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
    """打印带阶段标签 ``tag`` 的各卡利用率与显存占用快照。"""
    st = gpu_stats()
    parts = []
    for i in sorted(st):
        parts.append(f"gpu{i} util={st[i]['util']:.0f}% "
                     f"mem={st[i]['mem_used']:.0f}/{st[i]['mem_total']:.0f}MiB")
    print(f"[rl] mem[{tag}] " + " | ".join(parts), flush=True)


def baseline_sm(seconds: float = 3.0) -> None:
    """在加载模型前隔 ``seconds`` 秒采样两次 GPU 利用率作为空载基线打印。"""
    a = gpu_stats()
    time.sleep(seconds)
    b = gpu_stats()
    print("[rl] baseline SM utilization:")
    for i in sorted(set(a) | set(b)):
        ua = a.get(i, {}).get("util", -1)
        ub = b.get(i, {}).get("util", -1)
        print(f"[rl]   gpu{i}: {ua:.0f}% -> {ub:.0f}%", flush=True)


class Heartbeat:
    """模型加载期防回收占位进程管理器：启动 ``launch_keep_gpu_busy.sh`` 避免加载窗口低 SM 被平台回收。"""

    def __init__(self, n_gpu: int, logdir: str, size: int, sleep: float,
                 enabled: bool):
        self.enabled = bool(enabled)
        self.started = False
        if not self.enabled:
            log("heartbeat disabled")
            return
        if not os.path.isfile(KEEP_BUSY):
            log(f"[WARN] heartbeat script missing: {KEEP_BUSY}")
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
        """终止全部由 ``Heartbeat`` 拉起的占位子进程（在 vLLM 启动或正式训练测量窗口开始前调用）。"""
        if not self.started:
            return
        try:
            subprocess.run(["pkill", "-f", "hb_keepgpu_marker"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=20)
            log("heartbeat stopped")
        except Exception as e:  # noqa: BLE001
            log(f"heartbeat stop failed: {e!r}")