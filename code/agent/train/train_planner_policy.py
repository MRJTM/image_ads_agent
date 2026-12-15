#!/usr/bin/env python3
"""可断点续训的多步 GRPO 顶层子进程编排器（Orchestrator）。

核心作用：
  将一次多步训练拆分为逐个独立子进程执行（每步调用 ``train_planner_policy_step.py --max-steps 1
  --offset N --limit-cases K --resume-from <上步 adapter>``），自身不导入训练内部实现。
  每步完成后原子更新 ``train_state.json``（记录已消费的 ``carousel_id`` 与最新 adapter 相对路径），
  支持 ``--resume`` 零重复样本续训、``--plan-scope smoke|epoch`` 覆盖规划、``--dry-run`` 无卡演练，
  并基于实测步耗时线性外推不同数据规模的耗时预算。

输入：
  - YAML 训练配置（默认 ``code/agent/config/planner_policy_default.yaml``，支持分段格式或平铺格式）与 CLI 覆盖参数；
  - 离线 case 数据文件 ``cases_file``（``cases.json`` / ``train_cases_noleak.json``）；
  - 续训时读取 ``<run_root>/train_state.json``。

输出：
  - ``<run_root>/config_resolved.yaml``：合并 CLI 后的最终生效配置；
  - ``<run_root>/train_state.json``：原子持久化的续训状态与每步记录；
  - ``<run_root>/train_progress.jsonl``：逐行追加的轻量进度日志；
  - ``<run_root>/train_summary.json``：全流程汇总与多档位规模耗时外推（``projection``）；
  - ``<run_root>/steps/step_NNN/`` 与周期拷贝的 ``<run_root>/adapter_stepNNN/`` checkpoint。

与其他模块的关系（及与单进程训练器的分工）：
  - 本文件仅做跨步编排与状态持久化；真正的模型加载、GRPO group 构造/advantage/KL/clip 计算、
    三种 rollout 执行方式（同步串行 / 步内流水线 / ``ASYNC_ROLLOUT=1`` 跨步双缓冲）以及
    离线 ``plan_rm`` vs 在线 FLUX+CTR 奖励路径均在被本文件拉起的 ``train_planner_policy_step.py``、
    ``scheduler.py`` 与 ``planner_policy_trainer.py`` 中实现。
  - 依赖 ``code/tools/train_config.py`` 解析分段 YAML 配置。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:  # pragma: no cover - image always ships PyYAML
    yaml = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from code.tools.train_config import (
    SECTIONS,
    find_config_path,
    flatten_config,
    load_train_config,
)

DEFAULT_CONFIG = os.path.join(REPO_ROOT, "code", "agent", "config",
                              "planner_policy_default.yaml")
RUN_DEBUG = os.path.join(REPO_ROOT, "code", "agent", "train", "train_planner_policy_step.py")
DEFAULT_CASES_FILE = os.path.join(
    REPO_ROOT, "tmp", "output",
    "20261111_045200_image_gen_baseline_flux-gemini", "cases.json")

DEFAULTS: Dict[str, Any] = {
    "run_name": "",
    # --- scale placeholders (submitter overrides) -------------------------
    "cases": 4,              # 4=smoke; empty/0 = whole dataset (1 epoch)
    "max_steps": 2,          # smoke only; epoch derives it from coverage
    "plan_scope": "smoke",   # smoke|epoch
    "cases_per_step": 0,     # 0=auto
    "cases_file": DEFAULT_CASES_FILE,
    # --- GRPO hyper-parameters -------------------------------------------
    "group_size": 4,
    "imgs_per_plan": 2,
    "lr": 1e-6,
    "clip": 0.2,
    "kl_coef": 0.0,
    "temperature": 1.0,
    "top_p": 0.95,
    "max_new_tokens": 1024,
    "save_every": 5,
    "seed": 20261123,
    "policy_batch": 4,
    "flux_replicas": "auto",
    "case_batch": 2,
    # --- pipeline layout --------------------------------------------------
    "gpu_plan": "0:policy,1-7:flux",
    "flux_model": "flux-3-klein",
    "flux_steps": 16,
    "policy_logprob_batch": 1,
    "policy_logprob_chunk": 0,
    "out_root": "tmp/output/rl",
    "python": "",
}

_SIG = {"signum": None}


def utcnow() -> str:
    """返回当前 UTC 时间的 ISO-8601 字符串（秒精度）。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    """带 ``[train]`` 前缀实时打印编排器日志。"""
    print("[train] " + msg, flush=True)


def _abs(path: str) -> str:
    path = str(path)
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def atomic_write_json(path: str, obj: Dict[str, Any]) -> None:
    """以 ``.tmp.<pid>`` + ``fsync`` + ``os.replace`` + 目录 ``fsync`` 原子写入 JSON，防掉电/强杀损坏状态文件。"""
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        dfd = os.open(os.path.dirname(path) or ".", os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def append_jsonl(path: str, obj: Dict[str, Any]) -> None:
    """向 JSONL 文件追加一行并立即 ``flush`` + ``fsync`` 落盘。"""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_json(path: str) -> Optional[Dict[str, Any]]:
    """读取 JSON 文件；路径不存在时返回 ``None``。"""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """逐行读取 JSONL 文件并返回字典列表；路径不存在时返回空列表。"""
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_last_jsonl(path: str) -> Optional[Dict[str, Any]]:
    """读取 JSONL 文件的最后一条记录；文件不存在或为空时返回 ``None``。"""
    rows = read_jsonl(path)
    return rows[-1] if rows else None


RESOLVED_SECTIONS = (
    ("dataset", ("cases", "cases_file", "plan_scope", "cases_per_step")),
    ("model", ("flux_model", "flux_steps", "imgs_per_plan", "max_new_tokens")),
    ("train", ("max_steps", "group_size", "lr", "clip", "temperature",
               "top_p", "kl_coef", "seed", "save_every")),
    ("parallel", ("policy_batch", "case_batch", "flux_replicas",
                  "policy_logprob_batch", "policy_logprob_chunk", "gpu_plan")),
    ("out", ("out_root", "run_name", "python")),
)


def dump_resolved_config(cfg: Dict[str, Any], path: str) -> None:
    """将合并 CLI 覆盖后的最终配置按 ``RESOLVED_SECTIONS`` 分段原子写出至 ``config_resolved.yaml``。"""
    if yaml is None:
        raise SystemExit("PyYAML is required to write %s" % path)
    resolved: Dict[str, Dict[str, Any]] = {}
    for sec, keys in RESOLVED_SECTIONS:
        sec_dict: Dict[str, Any] = {}
        for k in keys:
            if k in cfg:
                sec_dict[k] = cfg[k]
        resolved[sec] = sec_dict
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False, allow_unicode=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_config(path: str) -> Dict[str, Any]:
    """加载 YAML 训练配置并与 ``DEFAULTS`` 合并，同时严格拒绝未知键防止拼写静默失效。

    兼容两类 YAML 布局：带 ``SECTIONS`` 分段的规范配置（经 ``load_train_config`` + ``flatten_config`` 展开）
    与扁平键值配置；若默认配置文件不存在则回退内置 ``DEFAULTS``。
    """
    cfg = dict(DEFAULTS)
    if not os.path.exists(path):
        if path == DEFAULT_CONFIG:
            log("config not found, using built-in defaults: %s" % path)
            return cfg
        raise SystemExit("Training config not found: %s" % path)
    if yaml is None:
        raise SystemExit("PyYAML is required to read %s" % path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if raw is None:
        raise SystemExit("Training config is empty: %s" % path)
    if not isinstance(raw, dict):
        raise SystemExit("Training config %s must be a YAML mapping at top level" % path)

    if any(k in SECTIONS for k in raw):
        loaded = flatten_config(load_train_config(path))
    else:
        loaded = raw

    unknown = [k for k in loaded if k not in DEFAULTS]
    if unknown:
        raise SystemExit(
            f"Unknown config key(s) {unknown!r} in {path}. "
            f"Allowed keys: {', '.join(sorted(DEFAULTS))}"
        )
    cfg.update(loaded)
    return cfg


def ordered_case_ids(cases_path: str) -> List[str]:
    """按与 ``train_planner_policy_step.select_cases`` 完全一致的顺序提取全部 ``carousel_id`` 列表。"""
    data = read_json(cases_path)
    if not data:
        return []
    rows = list(data.values()) if isinstance(data, dict) else list(data)
    ids: List[str] = []
    for i, row in enumerate(rows):
        if isinstance(row, dict):
            ids.append(str(row.get("carousel_id") or row.get("url") or i))
        else:
            ids.append(str(i))
    return ids


def python_bin(cfg: Dict[str, Any]) -> str:
    """按 ``cfg['python']`` -> ``PYTHON_BIN`` -> ``PY`` -> ``sys.executable`` 顺序解析子进程 Python 解释器。"""
    for cand in (cfg.get("python"), os.environ.get("PYTHON_BIN"),
                 os.environ.get("PY"), sys.executable):
        if cand and os.path.exists(str(cand)):
            return str(cand)
    return "python3"


def resume_from_supported() -> bool:
    """检查 ``train_planner_policy_step.py`` 是否暴露 ``--resume-from`` 参数（多步串联的前置契约）。"""
    try:
        with open(RUN_DEBUG, encoding="utf-8") as f:
            return "--resume-from" in f.read()
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Plan resolution
# ---------------------------------------------------------------------------
def _is_empty(value: Any) -> bool:
    return value is None or value == "" or value == 0 or value == "0"


def resolve_plan(scope: str, raw_cases: Any, max_steps_arg: Optional[int],
                 cases_per_step_arg: Optional[int], cfg: Dict[str, Any],
                 dataset_size: int) -> Dict[str, Any]:
    """将 ``smoke`` / ``epoch`` 计划占位符解析为确定的 ``(cases, cases_per_step, max_steps, epoch_fraction)`` 执行计划。"""
    if dataset_size <= 0:
        dataset_size = int(cfg.get("n_cases") or 0)
    full = _is_empty(raw_cases)
    if scope == "epoch":
        cases = dataset_size if full else min(int(raw_cases), dataset_size)
        if max_steps_arg is not None:
            max_steps = int(max_steps_arg)
            per_step = int(math.ceil(cases / float(max(max_steps, 1))))
        else:
            per_step = (int(cases_per_step_arg) if cases_per_step_arg
                        else int(cfg.get("cases_per_step") or 0)) or 4
            max_steps = int(math.ceil(cases / float(per_step)))
    else:  # smoke
        # Empty cases means "the whole dataset" per the config contract.
        cases = dataset_size if full else int(raw_cases)
        cases = min(cases, dataset_size) if dataset_size else cases
        max_steps = (int(max_steps_arg) if max_steps_arg is not None
                     else int(cfg.get("max_steps") or 2))
        per_step = (int(cases_per_step_arg) if cases_per_step_arg
                    else int(math.ceil(cases / float(max(max_steps, 1)))))
    per_step = max(1, per_step)
    max_steps = max(1, max_steps)
    covered = min(cases, per_step * max_steps)
    fraction = (covered / float(dataset_size)) if dataset_size else None
    return {
        "scope": scope,
        "cases": int(covered),
        "requested_cases": int(cases),
        "cases_per_step": int(per_step),
        "max_steps": int(max_steps),
        "dataset_size": int(dataset_size),
        "group_size": int(cfg.get("group_size") or 4),
        "epoch_fraction": fraction,
        "full_epoch": bool(full and scope == "epoch"),
    }


def print_plan(plan: Dict[str, Any], dataset_path: str) -> None:
    """打印解析后的训练规模计划及对应 1 epoch 的覆盖比例。"""
    pct = plan["epoch_fraction"]
    pct_s = "?" if pct is None else "%.1f%%" % (pct * 100.0)
    log("plan scope=%s cases=%d steps=%d cases/step=%d dataset=%d (%s: %s)"
        % (plan["scope"], plan["cases"], plan["max_steps"],
           plan["cases_per_step"], plan["dataset_size"], dataset_path, pct_s))
    if plan["scope"] == "epoch":
        log("相当于 1 epoch 的 %s" % pct_s)


def new_state(cfg: Dict[str, Any], run_root: str, plan: Dict[str, Any],
              dataset_path: str, dataset_ids: List[str]) -> Dict[str, Any]:
    """初始化 v2 版本的 ``train_state.json`` 状态字典（记录数据集 SHA-1 与已消费 case 游标）。"""
    return {
        "version": 2,
        "run_name": os.path.basename(run_root),
        "run_root": run_root,
        "config": cfg,
        "plan": plan,
        "dataset_path": dataset_path,
        "dataset_size": len(dataset_ids),
        "dataset_ids_sha1": _sha1("\n".join(dataset_ids)),
        "seed": int(cfg["seed"]),
        "completed_steps": 0,
        "next_step": 0,
        "consumed_case_ids": [],
        "adapter": None,
        "steps": [],
        "status": "running",
        "created_at": utcnow(),
        "updated_at": utcnow(),
    }


def pick_run_root(args, cfg: Dict[str, Any]) -> str:
    """确定本次运行输出目录：``--resume`` 时定位已有 ``train_state.json``（缺名时取最近修改），新跑时防重名覆盖。"""
    out_root = _abs(str(cfg["out_root"]))
    if args.resume:
        if args.run_name:
            root = os.path.join(out_root, args.run_name)
            if not os.path.exists(os.path.join(root, "train_state.json")):
                raise SystemExit("--resume: no train_state.json in %s" % root)
            return root
        hits = []
        for name in os.listdir(out_root) if os.path.isdir(out_root) else []:
            p = os.path.join(out_root, name, "train_state.json")
            if os.path.exists(p):
                hits.append((os.path.getmtime(p), os.path.join(out_root, name)))
        if not hits:
            raise SystemExit("--resume: no train_state.json under %s" % out_root)
        hits.sort()
        return hits[-1][1]
    name = args.run_name or cfg.get("run_name") or time.strftime(
        "grpo_train_%Y%m%dT%H%M%S", time.gmtime())
    root = os.path.join(out_root, str(name))
    if os.path.exists(os.path.join(root, "train_state.json")):
        raise SystemExit("run %s already has train_state.json; pass --resume "
                         "to continue or choose another --run-name" % root)
    return root


# ---------------------------------------------------------------------------
# One real step = one train_planner_policy_step.py subprocess
# ---------------------------------------------------------------------------
def build_step_cmd(cfg: Dict[str, Any], py: str, step_dir: str, offset: int,
                   n_cases: int, step: int,
                   adapter: Optional[str]) -> List[str]:
    """拼装单步 ``train_planner_policy_step.py --max-steps 1`` 子进程命令行，必要时挂接 ``--resume-from``。"""
    cmd = [
        py, RUN_DEBUG,
        "--mode", "train",
        "--cases", _abs(str(cfg["cases_file"])),
        "--limit-cases", str(n_cases),
        "--offset", str(offset),
        "--group-size", str(cfg["group_size"]),
        "--imgs-per-plan", str(cfg["imgs_per_plan"]),
        "--max-steps", "1",
        "--temperature", str(cfg["temperature"]),
        "--top-p", str(cfg["top_p"]),
        "--max-new-tokens", str(cfg["max_new_tokens"]),
        "--lr", str(cfg["lr"]),
        "--eps", str(cfg["clip"]),
        "--kl-coef", str(cfg["kl_coef"]),
        "--seed", str(int(cfg["seed"]) + step),
        "--save-every", "1",
        "--gpu-plan", str(cfg["gpu_plan"]),
        "--flux-replicas", str(cfg["flux_replicas"]),
        "--flux-model", str(cfg["flux_model"]),
        "--flux-steps", str(cfg["flux_steps"]),
        "--policy-batch", str(cfg["policy_batch"]),
        "--case-batch", str(cfg["case_batch"]),
        "--policy-logprob-batch", str(cfg["policy_logprob_batch"]),
        "--policy-logprob-chunk", str(cfg["policy_logprob_chunk"]),
        "--out-root", os.path.dirname(step_dir),
        "--run-name", os.path.basename(step_dir),
    ]
    if adapter:
        cmd += ["--resume-from", adapter]
    return cmd


def stream_cmd(cmd: List[str], log_path: str, step: int) -> int:
    """流式执行单步训练子进程，将合并后的 stdout/stderr 同步写入步日志与带 ``[sNNN]`` 前缀的终端输出。"""
    env = dict(os.environ)
    env.setdefault("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1")
    env["PYTHONUNBUFFERED"] = "1"
    log("step %d cmd: %s" % (step, " ".join(cmd)))
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                universal_newlines=True, bufsize=1)
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                sys.stdout.write("[s%03d] %s" % (step, line))
                sys.stdout.flush()
        except KeyboardInterrupt:
            proc.terminate()
            raise
        return proc.wait()


def step_artifacts(step_dir: str) -> Dict[str, Any]:
    """从已完成单步目录的 ``step_metrics.jsonl`` 与 ``samples.jsonl`` 汇总实际消费的 case、生图数与平均奖励。"""
    metrics = read_last_jsonl(os.path.join(step_dir, "step_metrics.jsonl"))
    rows = read_jsonl(os.path.join(step_dir, "samples.jsonl"))
    case_ids: List[str] = []
    n_images = 0
    for row in rows:
        cid = str(row.get("case_id"))
        if cid not in case_ids:
            case_ids.append(cid)
        n_images += len(row.get("images") or [])
    rewards = (metrics or {}).get("rewards") or []
    mean_reward = (metrics or {}).get("mean_reward")
    if mean_reward is None and rewards:
        mean_reward = sum(rewards) / len(rewards)
    return {
        "metrics": metrics or {},
        "case_ids": case_ids,
        "n_images": n_images,
        "mean_reward": float(mean_reward) if mean_reward is not None else None,
    }


def clean_step_dir(step_dir: str) -> None:
    """清理同一未完成步之前中断遗留的半成品 adapter 与指标文件，确保重试幂等。"""
    if not os.path.isdir(step_dir):
        return
    for name in os.listdir(step_dir):
        p = os.path.join(step_dir, name)
        if name.startswith("adapter_step") and os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
        elif name in ("step_metrics.jsonl", "samples.jsonl", "sm_steps.jsonl"):
            try:
                os.remove(p)
            except OSError:
                pass


def find_adapter(step_dir: str) -> Optional[str]:
    """在单步输出目录中查找按名称排序最新的 ``adapter_step*`` 目录路径。"""
    hits = sorted(d for d in os.listdir(step_dir)
                  if d.startswith("adapter_step")
                  and os.path.isdir(os.path.join(step_dir, d)))
    return os.path.join(step_dir, hits[-1]) if hits else None


# ---------------------------------------------------------------------------
# Dry run: same state/checkpoint/summary code path, no GPU, no train_planner_policy_step.
# ---------------------------------------------------------------------------
def dry_step(cfg: Dict[str, Any], step_dir: str, step: int,
             case_ids: List[str], seconds: float, prev_adapter: Optional[str],
             resume_dir: Optional[str]) -> str:
    """无 GPU 演练单步：写出假 adapter、``step_metrics.jsonl`` 与 ``samples.jsonl``，验证编排与续训链路。"""
    if seconds > 0:
        time.sleep(seconds)
    os.makedirs(step_dir, exist_ok=True)
    adapter = os.path.join(step_dir, "adapter_step000")
    os.makedirs(adapter, exist_ok=True)
    with open(os.path.join(adapter, "adapter_config.json"), "w",
              encoding="utf-8") as f:
        json.dump({"dry_run": True, "step": step, "r": 16,
                   "resume_from": os.path.basename(prev_adapter or "")}, f)
    reward = round(0.40 + 0.03 * step, 4)
    rewards = [reward] * int(cfg["group_size"])
    with open(os.path.join(step_dir, "step_metrics.jsonl"), "w",
              encoding="utf-8") as f:
        f.write(json.dumps({
            "step": 0, "rewards": rewards, "mean_reward": reward,
            "std_reward": 0.0, "parse_fail_rate": 0.0, "dry_run": True,
            "case_batch": len(case_ids), "step_seconds": seconds,
        }) + "\n")
    with open(os.path.join(step_dir, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for cid in case_ids:
            f.write(json.dumps({
                "case_id": cid, "step": 0, "dry_run": True,
                "images": ["dry://%s/%d" % (cid, i)
                           for i in range(int(cfg["imgs_per_plan"]))],
            }) + "\n")
    if resume_dir and os.path.isdir(resume_dir):
        with open(os.path.join(step_dir, "resumed_from.txt"), "w",
                  encoding="utf-8") as f:
            f.write(os.path.abspath(resume_dir) + "\n")
    return adapter


# ---------------------------------------------------------------------------
# Summary + projection
# ---------------------------------------------------------------------------
def build_projection(steps: List[Dict[str, Any]], plan: Dict[str, Any],
                     dataset_size: int, dry_run: bool) -> Dict[str, Any]:
    """基于已实测单步耗时，线性外推 10% / 25% / 50% / 100% 数据集等档位的总步数与耗时区间。"""
    walls = [float(s["wall_seconds"]) for s in steps
             if s.get("wall_seconds") is not None]
    per_step_cases = int(plan["cases_per_step"])
    group_size = int((steps[0].get("group_size") if steps else 0)
                     or plan.get("group_size") or 4)
    if not walls or sum(walls) <= 0.01:
        return {
            "available": False,
            "reason": "no measurable step time yet (dry-run steps slept 0s?)",
        }
    mean_wall = sum(walls) / len(walls)
    sec_per_case = mean_wall / max(per_step_cases, 1)
    lo, hi = min(walls), max(walls)
    # Always project a useful ladder so the submitter can pick a budget.
    wanted = [4, plan["cases"], int(round(dataset_size * 0.10)),
              int(round(dataset_size * 0.25)),
              int(round(dataset_size * 0.50)), dataset_size]
    seen = set()
    scales: List[Dict[str, Any]] = []
    for c in sorted(x for x in wanted if x and x > 0):
        c = min(int(c), dataset_size) if dataset_size else int(c)
        if c in seen or c <= 0:
            continue
        seen.add(c)
        n_steps = int(math.ceil(c / float(max(per_step_cases, 1))))
        scales.append(_project_one(c, n_steps, dataset_size, mean_wall,
                                   sec_per_case, lo, hi))
    return {
        "available": True,
        "dry_run": dry_run,
        "basis": ("按 %.2f s/step 外推（实测 %d 步均值；每步 %d cases；"
                  "G=%d；不含模型加载/权重 staging）"
                  % (mean_wall, len(walls), per_step_cases, group_size)),
        "step_seconds_min": round(lo, 2),
        "step_seconds_mean": round(mean_wall, 2),
        "step_seconds_max": round(hi, 2),
        "seconds_per_case_linear": round(sec_per_case, 2),
        "assumption": ("同 cases/step 下按单步实测线性外推；实际多 case "
                       "并行渲染时可能更快，加载与 staging 是每进程固定成本"),
        "scales": scales,
    }


def _project_one(cases: int, steps: int, dataset_size: int, mean_wall: float,
                 sec_per_case: float, lo: float, hi: float) -> Dict[str, Any]:
    est = steps * mean_wall
    return {
        "cases": int(cases),
        "pct_of_dataset": (round(100.0 * cases / dataset_size, 1)
                           if dataset_size else None),
        "steps": int(steps),
        "estimated_seconds": round(est, 1),
        "estimated_minutes": round(est / 60.0, 1),
        "estimated_hours": round(est / 3600.0, 2),
        "range_hours_from_step_min_max": [round(steps * lo / 3600.0, 2),
                                          round(steps * hi / 3600.0, 2)],
        "seconds_per_case": round(sec_per_case, 2),
    }


def write_summary(run_root: str, state: Dict[str, Any],
                  started_at: str) -> Dict[str, Any]:
    """汇总累计奖励曲线、已覆盖 epoch 比例与耗时外推，并原子写出 ``train_summary.json``。"""
    steps = state["steps"]
    rewards = [s["reward_mean"] for s in steps
               if s.get("reward_mean") is not None]
    cumulative: List[float] = []
    acc = 0.0
    for i, r in enumerate(rewards, 1):
        acc += r
        cumulative.append(round(acc / i, 6))
    plan = state["plan"]
    dataset_size = int(state.get("dataset_size") or plan.get("dataset_size") or 0)
    dry_run = bool(state["config"].get("_dry_run"))
    summary = {
        "run_name": state["run_name"],
        "run_root": run_root,
        "status": state["status"],
        "plan_scope": plan.get("scope"),
        "plan": plan,
        "dataset_path": state.get("dataset_path"),
        "dataset_size": dataset_size,
        "epoch_fraction_done": (round(len(state["consumed_case_ids"]) /
                                      float(dataset_size), 4)
                                if dataset_size else None),
        "config": state["config"],
        "started_at": started_at,
        "finished_at": utcnow() if state["status"] != "running" else None,
        "completed_steps": state["completed_steps"],
        "target_steps": plan.get("max_steps"),
        "reward_series": rewards,
        "reward_mean_cumulative": cumulative,
        "reward_mean": round(sum(rewards) / len(rewards), 6) if rewards else None,
        "total_images": sum(s.get("n_images", 0) for s in steps),
        "total_cases_consumed": len(state["consumed_case_ids"]),
        "total_seconds": round(sum(s.get("wall_seconds", 0) for s in steps), 2),
        "per_step_seconds": [s.get("wall_seconds") for s in steps],
        "steps": steps,
        "projection": build_projection(steps, plan, dataset_size, dry_run),
    }
    atomic_write_json(os.path.join(run_root, "train_summary.json"), summary)
    return summary


# ---------------------------------------------------------------------------
def _on_signal(signum, _frame):
    _SIG["signum"] = signum
    raise KeyboardInterrupt


def main(argv: Optional[List[str]] = None) -> int:
    """编排器 CLI 主入口：解析配置与计划 -> 创建或恢复 ``train_state.json`` -> 逐子进程串联执行各步并处理中断。"""
    pre_cfg = find_config_path(argv)
    cfg_path = _abs(pre_cfg if pre_cfg is not None else DEFAULT_CONFIG)
    cfg = load_config(cfg_path)

    ap = argparse.ArgumentParser(description="Resumable multi-step GRPO")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-run-steps", type=int, default=None)
    ap.add_argument("--dry-step-seconds", type=float, default=0.0)
    ap.add_argument("--plan-scope", choices=["smoke", "epoch"], default=None)
    ap.add_argument("--cases", type=int, default=None,
                    help="0 = whole dataset (1 epoch)")
    ap.add_argument("--cases-file", default=None)
    ap.add_argument("--cases-per-step", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--group-size", type=int, default=None)
    ap.add_argument("--imgs-per-plan", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--kl-coef", type=float, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--gpu-plan", default=None)
    ap.add_argument("--flux-replicas", default=None)
    ap.add_argument("--flux-model", default=None)
    ap.add_argument("--flux-steps", type=int, default=None)
    ap.add_argument("--case-batch", type=int, default=None)
    ap.add_argument("--policy-batch", type=int, default=None)
    ap.add_argument("--policy-logprob-batch", type=int, default=None)
    ap.add_argument("--policy-logprob-chunk", type=int, default=None)
    ap.add_argument("--python", default=None)
    args = ap.parse_args(argv)

    signal.signal(signal.SIGTERM, _on_signal)
    for key in ("out_root", "run_name", "group_size", "imgs_per_plan", "lr",
                "clip", "kl_coef", "temperature", "top_p", "max_new_tokens",
                "seed", "save_every", "gpu_plan", "flux_replicas",
                "flux_model", "flux_steps", "case_batch", "policy_batch",
                "policy_logprob_batch", "policy_logprob_chunk", "python"):
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    if args.cases_file is not None:
        cfg["cases_file"] = args.cases_file
    if args.cases is not None:
        cfg["cases"] = args.cases
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.cases_per_step is not None:
        cfg["cases_per_step"] = args.cases_per_step
    if args.plan_scope is not None:
        cfg["plan_scope"] = args.plan_scope
    if args.dry_run:
        cfg["out_root"] = _abs(str(args.out_root or "/tmp/grpo_train_dryrun"))
        cfg["_dry_run"] = True
    cfg["cases_file"] = _abs(str(cfg["cases_file"]))

    dataset_ids = ordered_case_ids(cfg["cases_file"])
    dataset_size = len(dataset_ids)
    if dataset_size == 0 and args.dry_run:
        per_step_guess = int(cfg.get("cases_per_step") or 4)
        need = int(cfg.get("cases") or 0) or per_step_guess * args.dry_run_steps
        dataset_ids = ["dry_case_%03d" % i for i in range(need)]
        dataset_size = len(dataset_ids)
    if dataset_size == 0:
        raise SystemExit("no cases in %s" % cfg["cases_file"])

    scope = str(cfg.get("plan_scope") or "smoke")
    dry_steps = int(args.dry_run_steps) if args.dry_run_steps else 5
    if args.dry_run:
        plan = resolve_plan(scope, cfg.get("cases"), dry_steps,
                            args.cases_per_step, cfg, dataset_size)
        plan["max_steps"] = dry_steps
        plan["cases"] = min(plan["cases_per_step"] * dry_steps,
                            dataset_size or plan["cases"])
        plan["requested_cases"] = plan["cases"]
        plan["epoch_fraction"] = (plan["cases"] / float(dataset_size)
                                  if dataset_size else None)
    else:
        plan = resolve_plan(scope, cfg.get("cases"), args.max_steps,
                            args.cases_per_step, cfg, dataset_size)

    run_root = pick_run_root(args, cfg)
    os.makedirs(run_root, exist_ok=True)
    dump_resolved_config(cfg, os.path.join(run_root, "config_resolved.yaml"))
    state_path = os.path.join(run_root, "train_state.json")
    progress_path = os.path.join(run_root, "train_progress.jsonl")
    state = read_json(state_path)
    started_at = utcnow()
    if state is None:
        state = new_state(cfg, run_root, plan, cfg["cases_file"], dataset_ids)
        atomic_write_json(state_path, state)
        log("new run at %s" % run_root)
    else:
        if int(state.get("version", 1)) < 2:
            raise SystemExit("state %s is version %s; start a fresh run"
                             % (state_path, state.get("version")))
        started_at = state.get("created_at", started_at)
        saved_plan = state.get("plan") or {}
        requested = {k: plan[k] for k in ("scope", "cases", "max_steps",
                                          "cases_per_step")}
        if args.dry_run:
            if args.dry_run_steps:
                saved_plan["max_steps"] = int(args.dry_run_steps)
            state["plan"] = saved_plan
        elif any(saved_plan.get(k) != v for k, v in requested.items()):
            log("resume uses saved plan %s (CLI scale for a new plan ignored)"
                % json.dumps({k: saved_plan.get(k) for k in requested}))
        state["config"] = cfg
        state["status"] = "running"
        plan = state["plan"]
        if int(plan["cases_per_step"]) <= 0:
            raise SystemExit("saved plan has cases_per_step=0; cannot resume")
        log("resume %s at step %d (consumed %d/%d cases)"
            % (run_root, state["completed_steps"],
               len(state["consumed_case_ids"]), plan["cases"]))
    print_plan(plan, cfg["cases_file"])

    if not args.dry_run and plan["max_steps"] > 1 and not resume_from_supported():
        raise SystemExit(
            "train_planner_policy_step.py does not expose --resume-from yet; multi-step "
            "chaining needs: --resume-from <adapter_dir>. Add that flag or "
            "run with --dry-run to test the orchestrator.")

    py = python_bin(cfg)
    per_step = int(plan["cases_per_step"])
    target_steps = int(plan["max_steps"])
    try:
        for step in range(int(state["completed_steps"]), target_steps):
            consumed = list(state["consumed_case_ids"])
            offset = len(consumed)
            if offset >= plan["cases"]:
                log("plan coverage reached at %d cases before step %d; stop"
                    % (offset, step))
                break
            slice_ids = dataset_ids[offset:offset + per_step]
            if not slice_ids:
                raise SystemExit("empty case slice at offset %d" % offset)
            dup = set(slice_ids) & set(consumed)
            if dup:
                raise SystemExit("case overlap on resume: %s" % sorted(dup))

            step_dir = os.path.join(run_root, "steps", "step_%03d" % step)
            os.makedirs(step_dir, exist_ok=True)
            clean_step_dir(step_dir)
            prev_adapter = state.get("adapter")
            adapter_in = None
            if prev_adapter:
                adapter_in = os.path.join(run_root, prev_adapter)
                if not os.path.isdir(adapter_in):
                    raise SystemExit("resume adapter missing: %s" % adapter_in)

            t0 = time.time()
            if args.dry_run:
                adapter_out = dry_step(cfg, step_dir, step, slice_ids,
                                       args.dry_step_seconds, adapter_in,
                                       adapter_in)
            else:
                cmd = build_step_cmd(cfg, py, step_dir, offset, len(slice_ids),
                                     step, adapter_in)
                rc = stream_cmd(cmd, os.path.join(step_dir, "run.log"), step)
                if rc != 0:
                    state["status"] = "failed"
                    state["updated_at"] = utcnow()
                    atomic_write_json(state_path, state)
                    write_summary(run_root, state, started_at)
                    log("step %d failed rc=%d; state kept at completed=%d"
                        % (step, rc, state["completed_steps"]))
                    return rc
                adapter_out = find_adapter(step_dir)
                if not adapter_out:
                    raise SystemExit("step %d produced no adapter in %s"
                                     % (step, step_dir))
            wall = round(time.time() - t0, 3)

            art = step_artifacts(step_dir)
            sampled = art["case_ids"] or slice_ids
            m = art["metrics"]
            record = {
                "step": step,
                "seed": int(cfg["seed"]) + step,
                "group_size": int(cfg["group_size"]),
                "offset": offset,
                "case_ids": sampled,
                "n_cases": len(sampled),
                "n_images": art["n_images"],
                "reward_mean": art["mean_reward"],
                "reward_std": m.get("std_reward"),
                "parse_fail_rate": m.get("parse_fail_rate"),
                "gen_seconds": m.get("policy_gen_seconds", m.get("gen_seconds")),
                "flux_seconds": m.get("flux_wall_seconds",
                                      m.get("flux_seconds")),
                "policy_logprob_seconds": m.get("policy_logprob_seconds"),
                "step_seconds_reported": m.get("step_seconds"),
                "wall_seconds": wall,
                "resumed_from": (os.path.relpath(adapter_in, run_root)
                                 if adapter_in else None),
                "adapter": os.path.relpath(adapter_out, run_root),
            }
            state["steps"].append(record)
            state["consumed_case_ids"] = consumed + list(sampled)
            state["completed_steps"] = step + 1
            state["next_step"] = step + 1
            state["adapter"] = record["adapter"]
            state["updated_at"] = utcnow()

            every = int(cfg["save_every"])
            if every > 0 and (step + 1) % every == 0:
                dst = os.path.join(run_root, "adapter_step%03d" % step)
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                shutil.copytree(adapter_out, dst)
                record["checkpoint"] = os.path.relpath(dst, run_root)
                log("checkpoint -> %s" % dst)

            atomic_write_json(state_path, state)
            progress = {k: record.get(k) for k in (
                "step", "wall_seconds", "reward_mean", "reward_std",
                "parse_fail_rate", "gen_seconds", "flux_seconds",
                "n_cases", "n_images", "adapter")}
            progress["ts"] = utcnow()
            progress["consumed_total"] = len(state["consumed_case_ids"])
            append_jsonl(progress_path, progress)
            summ = write_summary(run_root, state, started_at)
            frac = summ["epoch_fraction_done"]
            log("step %d done wall=%.2fs reward=%s cases=%d images=%d "
                "epoch=%s"
                % (step, wall, record["reward_mean"], record["n_cases"],
                   record["n_images"],
                   "?" if frac is None else "%.1f%%" % (frac * 100.0)))
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        state["updated_at"] = utcnow()
        atomic_write_json(state_path, state)
        write_summary(run_root, state, started_at)
        sig = _SIG.get("signum")
        log("INTERRUPTED signal=%s at step %d; resume with --resume"
            % (sig, state["completed_steps"]))
        return 128 + int(sig or 2)

    state["status"] = "done"
    state["updated_at"] = utcnow()
    atomic_write_json(state_path, state)
    summary = write_summary(run_root, state, started_at)
    proj = summary.get("projection") or {}
    if proj.get("available"):
        for sc in proj["scales"]:
            log("projection %4d cases (%s%%) -> %d steps, %s h"
                % (sc["cases"], sc["pct_of_dataset"], sc["steps"],
                   sc["estimated_hours"]))
    log("DONE steps=%d cases=%d images=%d state=%s"
        % (state["completed_steps"], len(state["consumed_case_ids"]),
           sum(s.get("n_images", 0) for s in state["steps"]), state_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())