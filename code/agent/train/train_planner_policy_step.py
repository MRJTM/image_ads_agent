#!/usr/bin/env python3
"""多卡 / 多机 GRPO 核心运行入口（支持 train / sample / rollout / acceptance / bench 五种模式）。

核心作用：
  负责组装整个 agent RL 训练与调试运行时：GPU 角色切分（默认 ``0:policy,1-7:flux``）、
  数据集加载与防验证集泄漏检查、``PlannerPolicy`` 加载与断点续训、可选 ``VllmRollout`` 启动/热更新
  与多机 ``FedAvgSync`` 组合、FLUX 多副本池或 ``PlanRM`` 离线打分器初始化、就绪探针、
  验证回调、``RunGuard`` / ``PolicyGuard`` 双层熔断保护以及完整训练主循环。

输入：
  - CLI 参数与配套环境变量（含 ``--cases``、``--reward-mode``、``--rollout-backend``、``--overlap``、
    ``--async-rollout``、``--cases-per-step``、``--num-nodes``、``--sync-every``、``--resume-from`` 等）。
  - 离线 case 缓存（默认 ``tmp/output/rl/_dataset_cache/train_cases.json``，训练模式严格拒绝验证集路径；
    坏样本黑名单读取 ``BAD_CASES_FILE``）。

输出：
  - 单机写入 ``<out_root>/<run_name>/``，多机每 rank 写入 ``<out_root>/<run_name>/rank<r>/``：
    ``settings.json``、``settings_history.jsonl``、``step_metrics.jsonl``（多机同时原子追加到根目录共享文件）、
    ``samples.jsonl``、``sm_trace.jsonl``、``adapter_stepNNN/``、``adapter_best/``（含 ``BEST.json``）、
    ``summary.json``，以及熔断时的 ``DEGENERATE_STOP`` / ``INFRA_STOP`` / ``NO_VLLM_STOP`` 标记。
  - 返回非零退出码（``RC_DEGENERATE=7`` / ``RC_INFRA=8`` / ``RC_NO_VLLM=6``）供外层调度脚本识别异常中止。

训练数据流与执行路径总览（``--mode train``）：
  1. **奖励数据来源**：
     - 离线/纯文本路径（``--reward-mode plan_rm``）：不启动 FLUX，挂载 ``PlanRM`` 直接对 plan 文本打分；
     - 在线图片路径（``carousel`` / ``per-image-mean``）：启动 ``FLUX`` 多卡副本池渲染图片 ->
       ``score_carousel`` 算 CTR -> ``apply_relevance_gate`` 相关性硬门控（启动前先跑双探针）。
  2. **三种 Rollout 执行模式**：
     - 同步串行（``--overlap 0`` 且 ``cases_per_step=0, num_nodes=1``）：走 ``run_serial`` -> ``GRPOTrainer.run``；
     - 步内流水线（``--overlap 1, --async-rollout 0``）：走 ``scheduler.run`` 或 ``run_multinode`` -> ``scheduler.run_step``；
     - 跨步异步双缓冲（``--overlap 1, --async-rollout 1``）：在 ``scheduler.run_step`` 中联动 ``AsyncRollout`` 预取下一步。
  3. **监控与熔断体系**：
     - ``MetricsCollector`` 通过 monkey-patch ``run_step`` 采集逐 token KL（写入 ``m["kl"]``），
       驱动 ``grpo_mod.adapt_kl_coef`` 与 ``PolicyGuard``；
     - ``RunGuard`` 监控利用率/吞吐/NaN/门控/信任域/基建故障，``PolicyGuard`` 监控滑动窗口坏步率/KL/中文漂移/验证回退；
     - ``guard_resume`` 保证策略坍缩（``kind == "policy"``）后再次续训时自动回退 ``adapter_best`` 并归档坍缩轨迹。

与其他模块的关系：
  - 被 ``code/agent/train/train_planner_policy.py``（逐子进程编排）及各训练启动 shell 脚本直接调用；
  - 集成调用 ``PlannerPolicy``、``PlanRM``、``GRPOTrainer``、``scheduler``、``train_planner_policy_multinode``、
    ``vllm_backend``、``RolloutEngine``、``score_carousel``、``val_eval`` 与 ``metrics``。
"""
from __future__ import annotations

import argparse
import json
import itertools
import math
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from code.agent.inference import planner  # noqa: E402
from code.reward import score_carousel  # noqa: E402
from code.agent.model.planner_policy import PlannerPolicy, find_qwen_dir  # noqa: E402
from code.agent.inference.rollout import FluxClient, RolloutEngine  # noqa: E402
from code.agent.trainer.planner_policy_trainer import parse_plan, run as grpo_run  # noqa: E402
from code.agent.trainer import planner_policy_trainer as grpo_mod  # noqa: E402
from code.agent.trainer import scheduler as sched_mod  # noqa: E402
from code.agent.eval import metrics as metrics_mod  # noqa: E402
from code.agent.train import train_planner_policy_multinode as mn_mod  # noqa: E402
# Neutral runtime helpers shared with inference/eval (they must not import this entry).
from code.agent.runtime import (  # noqa: E402,F401
    Heartbeat,
    auto_flux_replicas,
    baseline_sm,
    gpu_stats,
    load_resume_adapter,
    log,
    parse_gpu_plan,
    print_gpu_inventory,
    print_memory,
    start_flux_clients,
)
from code.agent.inference.vllm_backend import (  # noqa: E402
    AdapterSync,
    VllmPolicy,
    VllmRollout,
    _cuda_index,
)


def check_ctr_backend_for_reward_mode(reward_mode: str) -> None:
    """防误配校验：``plan_rm`` 模式不经过图片 CTR 打分器，若同时设置了 ``SCORE_CTR_BACKEND`` 则立刻报错退出。"""
    val = os.environ.get("SCORE_CTR_BACKEND", "").strip()
    if reward_mode == "plan_rm" and val:
        raise SystemExit(
            f"SCORE_CTR_BACKEND={val!r} is set but --reward-mode plan_rm never uses the image CTR scorer "
            "(PlanRM scores plan text only); it would have no effect. Unset SCORE_CTR_BACKEND for plan_rm runs.")


def _adapter_step_from_path(path: Optional[str]) -> Optional[int]:
    """Step index encoded in an ``adapter_stepNNN`` directory name, else None.

    Used to resume the per-step case cursor from ``--resume-from`` alone
    (P0-3): a re-submit that points at the newest checkpoint must continue at
    the next step, not replay from step 0.
    """
    if not path:
        return None
    base = os.path.basename(os.path.normpath(os.path.abspath(str(path))))
    if base == "adapter_best":
        # round4 P1-E: the entry falls back to adapter_best when no complete
        # adapter_stepNNN survives; its step lives in BEST.json.
        try:
            with open(os.path.join(str(path), "BEST.json"),
                      encoding="utf-8") as f:
                return int(json.load(f)["step"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
    if not base.startswith("adapter_step"):
        return None
    try:
        return int(base[len("adapter_step"):])
    except ValueError:
        return None


class IdlePad:
    """``plan_rm`` 模式下（无 FLUX 副本）为闲置 GPU 启动轻量矩阵计算占位，避免整节点因闲卡 0% SM 被回收。

    仅在显式设置 ``PLAN_RM_PAD_IDLE=1`` 时启用，不影响图片渲染路径。
    """

    SCRIPT = os.path.join(REPO_ROOT, "code/reward/ctr/script/gpu_heartbeat.py")

    def __init__(self, gpu_ids: List[int], logdir: str,
                 size: int = 8192, sleep: float = 0.06):
        self.gpu_ids = [int(g) for g in gpu_ids]
        self.logdir = logdir
        self.size = int(size)
        self.sleep = float(sleep)
        self.procs: List[Any] = []

    def start(self) -> None:
        """为每张闲置 GPU 单独拉起一个绑定 ``CUDA_VISIBLE_DEVICES`` 的占位子进程。"""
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
        """优雅终止并回收所有闲卡占位子进程（超时则强杀）。"""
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


def run_serial(policy: PlannerPolicy, rollout: RolloutEngine,
               cases: List[Dict[str, Any]], out_dir: str, args,
               sampler=None, sync_fn=None) -> List[Dict[str, Any]]:
    """兼容旧版同步串行训练路径（``overlap=0``）：透传调用 ``grpo_run`` 并在步外补记 SM 时间窗统计。"""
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
    """判断单步是否完全失去有效学习信号（奖励退化熔断判据）。

    - 图片路径（含 ``img_fail_rate``）：策略责任渲染失败率 >= 0.5，或非基建突发下的 ``adv_spread ≈ 0``；
      基建突发（``img_infra_fail_rate > RL_UTIL_IMG_INFRA_MAX``）归属 ``RunGuard`` 的 ``img_infra``，不误判为策略退化。
    - ``plan_rm`` 路径：``max(parse_fail_rate, unscored_rate) >= fail_rate`` 且 ``adv_spread < adv_spread_tol``。
    注：``floor`` 仅保留签名兼容，不再参与阈值比较（因动态组 floor 会随合规样本移动）。
    """
    del floor  # kept only for call-site/signature compatibility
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
    ifr = m.get("img_fail_rate")
    if ifr is not None:
        # round5 (round4_review P1-F): an infra burst (FLUX / relevance down)
        # is not a degenerate POLICY.  Rows carrying the round4 split use the
        # policy share of render failures only, and a step whose infra share
        # exceeds RL_UTIL_IMG_INFRA_MAX (0.5) does not count a zero advantage
        # spread (masked samples have advantage 0 by construction) -- that
        # step belongs to RunGuard's infra-kind ``img_infra`` criterion.
        try:
            pol = m.get("img_fail_rate_policy")
            fail = float(pol) if pol is not None else float(ifr)
            infra_burst = False
            if m.get("img_infra_fail_rate") is not None:
                try:
                    imax = float(os.environ.get("RL_UTIL_IMG_INFRA_MAX", 0.5))
                except (TypeError, ValueError):
                    imax = 0.5
                infra_burst = (imax > 0 and
                               float(m.get("img_infra_fail_rate")) > imax)
            return fail >= 0.5 or (abs(adv_spread) < tol and not infra_burst)
        except (TypeError, ValueError):
            return False
    return max(pf, unscored) >= fail_rate and adv_spread < adv_spread_tol


def _median(xs: Sequence[float]) -> float:
    o = sorted(float(x) for x in xs)
    n = len(o)
    if n == 0:
        return 0.0
    return o[n // 2] if n % 2 else 0.5 * (o[n // 2 - 1] + o[n // 2])


def _slope(ys: Sequence[float]) -> float:
    """Least-squares slope of ``ys`` against 0..n-1 (0.0 for n < 2)."""
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def sm_all_gpus(m: Dict[str, Any]) -> Optional[float]:
    """从单步指标中提取所有已采样 GPU 的平均 SM 利用率（优先 ``sm_gpu<i>_mean``，回退 ``sm_mean_per_gpu``）。"""
    vals = []
    for k, v in m.items():
        if k.startswith("sm_gpu") and k.endswith("_mean") and k[6:-5].isdigit():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv >= 0:
                vals.append(fv)
    if not vals:
        per = m.get("sm_mean_per_gpu") or {}
        if isinstance(per, dict):
            for v in per.values():
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if fv >= 0:
                    vals.append(fv)
    return (sum(vals) / len(vals)) if vals else None


class RunGuard:
    """F5 运行态熔断器：按连续超限步数（``patience``）监控 GPU 利用率、吞吐、学习停滞、NaN、门控、信任域与基建故障。

    覆盖 9 条独立熔断规则（各维护独立连击计数 ``streaks``，前 ``warmup`` 步免检 ``low_sm`` / ``slow_step`` / ``no_learning``）：
      - ``low_sm`` / ``slow_step`` / ``no_learning`` / ``nan_skip`` / ``gate_fail`` / ``rel_gate`` / ``img_infra``；
      - ``tis_trust``：监控 ``mismatch_kl_p95``、``tis_clip_frac``、``behavior_clip_frac``、``behavior_ratio_p99``，
        区分图片路径默认阈值（``TRUST_DEFAULTS_IMG``）与 plan_rm 默认阈值（``TRUST_DEFAULTS_PLAN``，仅显式设 env 时启用）；
      - ``fedavg_skip``：按 FedAvg 轮次统计连续跳过次数。
    """

    def __init__(self, patience: int = 5, warmup: int = 10,
                 min_sm: float = 25.0, slow_factor: float = 2.0,
                 slow_window: int = 20, lora_eps: float = 1e-5,
                 trend_window: int = 20, gate_fail_max: float = 0.5,
                 fedavg_skip_rounds: int = 2, rel_err_max: float = 0.2,
                 mismatch_p95_max: Optional[float] = None,
                 tis_clip_max: Optional[float] = None,
                 behavior_clip_max: Optional[float] = None,
                 behavior_ratio_p99_max: Optional[float] = None,
                 trust_explicit: bool = False,
                 img_infra_max: float = 0.5):
        self.patience = int(patience)
        self.warmup = int(warmup)
        self.min_sm = float(min_sm)
        self.slow_factor = float(slow_factor)
        self.slow_window = int(slow_window)
        self.lora_eps = float(lora_eps)
        self.trend_window = int(trend_window)
        self.gate_fail_max = float(gate_fail_max)
        self.fedavg_skip_rounds = int(fedavg_skip_rounds)
        self.rel_err_max = float(rel_err_max)
        # round4: tis_trust thresholds.  ``None`` = not set explicitly -> the
        # per-line default (TRUST_DEFAULTS_IMG on image rows, calibrated on the
        # 12-01 smoke; TRUST_DEFAULTS_PLAN, the unchanged pre-round4 values,
        # on plan-RM rows).  An explicit value applies to both lines.
        self._trust_explicit_vals: Dict[str, Optional[float]] = {
            "mismatch_p95_max": mismatch_p95_max,
            "tis_clip_max": tis_clip_max,
            "behavior_clip_max": behavior_clip_max,
            "behavior_ratio_p99_max": behavior_ratio_p99_max}
        self.mismatch_p95_max = self.thr("mismatch_p95_max", True)
        self.tis_clip_max = self.thr("tis_clip_max", True)
        self.behavior_clip_max = self.thr("behavior_clip_max", True)
        self.behavior_ratio_p99_max = self.thr("behavior_ratio_p99_max", True)
        # round4 (round3_verify P2): a FLUX/relevance outage is an INFRA stop,
        # never a policy-kind degen_window.
        self.img_infra_max = float(img_infra_max)
        # round3 P1-D: tis_trust is uncalibrated; it applies to image rows
        # by default and to plan-RM rows only when one of its env vars is set.
        self.trust_explicit = bool(trust_explicit)
        self.seen = 0
        self.step_secs: List[float] = []
        self.rewards: List[float] = []
        self.streaks: Dict[str, int] = {k: 0 for k in (
            "low_sm", "slow_step", "no_learning", "nan_skip", "gate_fail",
            "rel_gate", "tis_trust", "img_infra")}
        self.fedavg_skip_streak = 0

    # round4: smoke-calibrated (tmp/output/rl/imgctr_smoke_r3_20261201_w873d:
    # behavior_clip_frac mean 0.053-0.058 max 0.069, ratio_p99 max 1.83,
    # mismatch_kl_p95 max 0.093).  Plan-RM keeps the pre-round4 values.
    TRUST_DEFAULTS_IMG = {"mismatch_p95_max": 0.12, "tis_clip_max": 0.05,
                          "behavior_clip_max": 0.1,
                          "behavior_ratio_p99_max": 2.5}
    TRUST_DEFAULTS_PLAN = {"mismatch_p95_max": 0.05, "tis_clip_max": 0.05,
                           "behavior_clip_max": 0.05,
                           "behavior_ratio_p99_max": 2.0}

    def thr(self, name: str, img: bool) -> float:
        """按当前是否为图片路径（``img``）解析指定 ``tis_trust`` 阈值（显式环境变量优先于分线默认值）。"""
        v = self._trust_explicit_vals.get(name)
        if v is not None:
            return float(v)
        return float((self.TRUST_DEFAULTS_IMG if img
                      else self.TRUST_DEFAULTS_PLAN)[name])

    @classmethod
    def from_env(cls) -> "RunGuard":
        """从 ``RL_UTIL_*`` 与 ``RL_FEDAVG_SKIP_ROUNDS`` 环境变量构造 ``RunGuard`` 实例。"""
        e = os.environ

        def _f(k: str, d: float) -> float:
            try:
                return float(e.get(k, d))
            except (TypeError, ValueError):
                return d

        def _opt(k: str) -> Optional[float]:
            raw = str(e.get(k, "") or "").strip()
            if not raw:
                return None
            try:
                return float(raw)
            except ValueError:
                return None
        return cls(patience=int(_f("RL_UTIL_PATIENCE", 5)),
                   warmup=int(_f("RL_UTIL_WARMUP", 10)),
                   min_sm=_f("RL_UTIL_MIN_SM_MEAN", 25.0),
                   slow_factor=_f("RL_UTIL_SLOW_FACTOR", 2.0),
                   slow_window=int(_f("RL_UTIL_SLOW_WINDOW", 20)),
                   lora_eps=_f("RL_UTIL_LORA_EPS", 1e-5),
                   trend_window=int(_f("RL_UTIL_TREND_WINDOW", 20)),
                   gate_fail_max=_f("RL_UTIL_GATE_FAIL_MAX", 0.5),
                   fedavg_skip_rounds=int(_f("RL_FEDAVG_SKIP_ROUNDS", 2)),
                   rel_err_max=_f("RL_UTIL_REL_ERR_MAX", 0.2),
                   mismatch_p95_max=_opt("RL_UTIL_MISMATCH_KL_P95_MAX"),
                   tis_clip_max=_opt("RL_UTIL_TIS_CLIP_MAX"),
                   behavior_clip_max=_opt("RL_UTIL_BEHAVIOR_CLIP_MAX"),
                   behavior_ratio_p99_max=_opt("RL_UTIL_BEHAVIOR_RATIO_P99_MAX"),
                   img_infra_max=_f("RL_UTIL_IMG_INFRA_MAX", 0.5),
                   trust_explicit=any(
                       str(e.get(k, "")).strip() != "" for k in (
                           "RL_UTIL_MISMATCH_KL_P95_MAX", "RL_UTIL_TIS_CLIP_MAX",
                           "RL_UTIL_BEHAVIOR_CLIP_MAX",
                           "RL_UTIL_BEHAVIOR_RATIO_P99_MAX")))

    def update(self, m: Dict[str, Any]) -> Optional[str]:
        """输入单步指标字典 ``m``，原地写入 ``guard_*`` 审计字段；触发任一熔断规则时返回停止原因字符串。"""
        self.seen += 1
        warm = self.seen <= self.warmup
        hits: Dict[str, bool] = {}

        sm = sm_all_gpus(m)
        if sm is not None:
            m.setdefault("sm_mean_all_gpus", round(sm, 1))
        hits["low_sm"] = bool(not warm and self.min_sm > 0 and sm is not None
                              and sm < self.min_sm)

        try:
            ss = float(m.get("step_seconds") or 0.0)
        except (TypeError, ValueError):
            ss = 0.0
        prev = self.step_secs[-self.slow_window:] if self.slow_window > 0 else []
        base = _median(prev) if len(prev) >= 5 else 0.0
        hits["slow_step"] = bool(not warm and self.slow_factor > 0 and base > 0
                                 and ss > self.slow_factor * base)
        if base > 0:
            m["guard_step_seconds_median"] = round(base, 2)
        if ss > 0:
            self.step_secs.append(ss)

        try:
            self.rewards.append(float(m.get("mean_reward")))
        except (TypeError, ValueError):
            pass
        window = self.rewards[-self.trend_window:] if self.trend_window > 0 else []
        slope = _slope(window)
        m["guard_reward_slope"] = round(slope, 6)
        delta = m.get("lora_norm_delta")
        try:
            frozen = delta is not None and abs(float(delta)) < self.lora_eps
        except (TypeError, ValueError):
            frozen = False
        hits["no_learning"] = bool(not warm and self.lora_eps > 0 and frozen
                                   and len(window) >= 3 and slope <= 0)

        hits["nan_skip"] = bool(int(m.get("nan_skip") or 0))
        try:
            gfr = float(m.get("gate_fail_rate") or 0.0)
        except (TypeError, ValueError):
            gfr = 0.0
        hits["gate_fail"] = bool(self.gate_fail_max > 0 and gfr > self.gate_fail_max)

        # 20261201: a degraded relevance gate (fail-open) must be stoppable.
        # Only rows that carry the fields (image path, IMG_REL_GATE on) count.
        rel_hit = False
        if "rel_gate_active" in m:
            try:
                rel_hit = int(m.get("rel_gate_active")) == 0
            except (TypeError, ValueError):
                rel_hit = False
            try:
                rer = float(m.get("rel_error_rate") or 0.0)
            except (TypeError, ValueError):
                rer = 0.0
            rel_hit = rel_hit or (self.rel_err_max > 0 and rer > self.rel_err_max)
        hits["rel_gate"] = bool(rel_hit)

        def _fv(k: str) -> Optional[float]:
            v = m.get(k)
            try:
                return None if v is None else float(v)
            except (TypeError, ValueError):
                return None
        mk95 = _fv("mismatch_kl_p95")
        tcf = _fv("tis_clip_frac")
        bcf = _fv("behavior_clip_frac")
        br99 = _fv("behavior_ratio_p99")
        img_row = "img_fail_rate" in m
        trust_on = img_row or self.trust_explicit
        t_mk = self.thr("mismatch_p95_max", img_row)
        t_tc = self.thr("tis_clip_max", img_row)
        t_bc = self.thr("behavior_clip_max", img_row)
        t_br = self.thr("behavior_ratio_p99_max", img_row)
        hits["tis_trust"] = bool(trust_on and (
            (t_mk > 0 and mk95 is not None and mk95 > t_mk)
            or (t_tc > 0 and tcf is not None and tcf > t_tc)
            or (t_bc > 0 and bcf is not None and bcf > t_bc)
            or (t_br > 0 and br99 is not None and br99 > t_br)))
        # round4: image rows only -- share of samples whose render/relevance
        # failed for infrastructure reasons (masked from the loss).
        iif = _fv("img_infra_fail_rate")
        hits["img_infra"] = bool(img_row and self.img_infra_max > 0
                                 and iif is not None
                                 and iif > self.img_infra_max)

        reason = None
        for k, hit in hits.items():
            self.streaks[k] = self.streaks[k] + 1 if hit else 0
            if self.streaks[k]:
                m[f"guard_{k}_streak"] = self.streaks[k]
            if (reason is None and self.patience > 0
                    and self.streaks[k] >= self.patience):
                reason = f"{k} x{self.streaks[k]}"

        if m.get("fedavg_mode") == "fedavg":
            if int(m.get("fedavg_skipped") or 0):
                self.fedavg_skip_streak += 1
            else:
                self.fedavg_skip_streak = 0
            m["guard_fedavg_skip_streak"] = self.fedavg_skip_streak
            if (reason is None and self.fedavg_skip_rounds > 0
                    and self.fedavg_skip_streak >= self.fedavg_skip_rounds):
                reason = f"fedavg_skip x{self.fedavg_skip_streak} rounds"
        return reason


# ---------------------------------------------------------------------------
# 20261201 review P0-3: policy-collapse stop conditions.
#
# The 11-30 img run collapsed at step 610-650 (parse_fail up to 0.91, KL
# 0.78/token, val_cjk 0.84 -> 0.36) and only stopped on ``low_sm``: the
# reward breaker needs 5 CONSECUTIVE bad steps and the noisy collapse kept
# resetting it, and nothing looked at KL, language or val.  PolicyGuard adds:
#
#   degen_window  >= RL_DEGEN_WINDOW_MIN (5) of the last RL_DEGEN_WINDOW (10)
#                 steps have parse+gate+policy-render failure >
#                 RL_DEGEN_BAD_RATE (0.3 since round4; was 0.1, which the
#                 12-01 smoke tripped on healthy steps) -- a sliding window,
#                 noise cannot reset it; infra render failures excluded.  On the
#                 11-30 run this first fires at step 585 and never before
#   kl_high       kl > RL_STOP_KL_MAX (0.3/token) for RL_STOP_KL_PATIENCE (5)
#   plan_cjk      training-side plan_cjk_p50 < RL_STOP_PLAN_CJK_MIN (0.6) for
#                 RL_STOP_CJK_PATIENCE (5) steps
#   val_regress   val_reward_abs (else val_reward) below the best seen by more
#                 than RL_STOP_VAL_DROP (1.0) for RL_STOP_VAL_PATIENCE (2)
#                 consecutive val passes
#   val_cjk       val_cjk < RL_STOP_VAL_CJK_MIN (0.6) for RL_STOP_VAL_PATIENCE
#                 consecutive val passes
#
# Defaults apply to IMAGE-path rows only (rows carrying ``img_fail_rate``);
# on plan-RM rows every criterion is off unless its env var is set
# explicitly, so the plan-ctr line keeps its behaviour.  A threshold <= 0
# disables a criterion.
# ---------------------------------------------------------------------------
POLICY_STOP_PREFIXES = ("reward degenerate", "degen_window", "kl_high",
                        "plan_cjk", "val_regress", "val_cjk", "gate_fail",
                        "tis_trust")


def stop_kind(reason: Optional[str]) -> str:
    """将停止原因归类为 ``"policy"``（权重疑似坍缩，续训禁止继续沿用）或 ``"infra"``（可安全从最新步恢复）。"""
    r = str(reason or "")
    return "policy" if r.startswith(POLICY_STOP_PREFIXES) else "infra"


class PolicyGuard:
    """策略坍缩专用守卫（P0-3）：监控滑窗坏步率、token KL 飙升、中文漂移与验证集回退。

    默认规则仅对图片路径（含 ``img_fail_rate``）生效；``plan_rm`` 路径仅在显式配置对应环境变量时启用：
      - ``degen_window``：最近 ``RL_DEGEN_WINDOW`` 步中不健康率超标达到 ``RL_DEGEN_WINDOW_MIN`` 次（防抖动清零）；
      - ``kl_high``：由 ``MetricsCollector`` 注入的 ``kl`` 连续超上限；
      - ``plan_cjk``：训练侧 ``plan_cjk_p50`` 连续低于下限；
      - ``val_regress`` / ``val_cjk``：验证奖励相对历史最优回撤超限或验证 CJK 占比过低。
    """
    DEFAULTS = {
        "RL_DEGEN_WINDOW": 10.0, "RL_DEGEN_WINDOW_MIN": 5.0,
        # round4: 0.3 (smoke-calibrated: unhealthy max 0.28 on a healthy
        # 50-step run).  Image rows only -- plan rows need the env set.
        "RL_DEGEN_BAD_RATE": 0.3, "RL_STOP_KL_MAX": 0.3,
        "RL_STOP_KL_PATIENCE": 5.0, "RL_STOP_PLAN_CJK_MIN": 0.6,
        "RL_STOP_CJK_PATIENCE": 5.0, "RL_STOP_VAL_DROP": 1.0,
        "RL_STOP_VAL_CJK_MIN": 0.6, "RL_STOP_VAL_PATIENCE": 2.0,
    }

    def __init__(self, env: Optional[Dict[str, str]] = None):
        e = os.environ if env is None else env
        self.vals: Dict[str, float] = {}
        self.explicit: Dict[str, bool] = {}
        for k, d in self.DEFAULTS.items():
            raw = e.get(k)
            try:
                v = float(raw) if raw not in (None, "") else d
                self.explicit[k] = raw not in (None, "")
            except (TypeError, ValueError):
                v, self.explicit[k] = d, False
            self.vals[k] = v
        self.window: List[bool] = []
        self.kl_streak = 0
        self.cjk_streak = 0
        self.val_streak = 0
        self.val_cjk_streak = 0
        self.best_val: Optional[float] = None

    from_env = classmethod(lambda cls: cls())

    def _thr(self, k: str, img: bool) -> float:
        """Image rows: default/explicit value.  Plan rows: explicit only."""
        return self.vals[k] if (img or self.explicit[k]) else 0.0

    @staticmethod
    def _f(m: Dict[str, Any], k: str) -> Optional[float]:
        v = m.get(k)
        try:
            v = None if v is None else float(v)
        except (TypeError, ValueError):
            return None
        return v if (v is not None and math.isfinite(v)) else None

    @staticmethod
    def unhealthy_rate(m: Dict[str, Any]) -> float:
        """汇总单步策略责任不健康占比（``parse_fail + gate_fail + policy_render_fail``，剔除基建故障）。"""
        def g(k):
            try:
                return float(m.get(k) or 0.0)
            except (TypeError, ValueError):
                return 0.0
        pf, gf, ifr = g("parse_fail_rate"), g("gate_fail_rate"), g("img_fail_rate")
        if "img_fail_rate_policy" in m:
            # round4: render failures the POLICY caused only; infra failures
            # (FLUX/relevance down) go to RunGuard's infra-kind img_infra.
            return pf + gf + g("img_fail_rate_policy")
        if "img_partial_n" in m:
            # 20261201 rows: img_fail_rate is render-only, disjoint from pf/gf
            return pf + gf + ifr
        # older rows counted parse failures inside img_fail_rate
        return max(pf, ifr) + gf

    def update(self, m: Dict[str, Any]) -> Optional[str]:
        """更新策略坍缩监控窗口与连击计数，原地写入 ``guard_*`` 字段；命中条件时返回停止原因。"""
        img = "img_fail_rate" in m
        reason: Optional[str] = None

        w = int(self._thr("RL_DEGEN_WINDOW", img))
        wmin = int(self._thr("RL_DEGEN_WINDOW_MIN", img))
        bad_rate = self._thr("RL_DEGEN_BAD_RATE", img)
        if w > 0 and wmin > 0 and bad_rate > 0:
            self.window.append(self.unhealthy_rate(m) > bad_rate)
            self.window = self.window[-w:]
            nbad = sum(self.window)
            m["guard_degen_window_bad"] = nbad
            if nbad >= wmin:
                reason = reason or f"degen_window {nbad}/{len(self.window)} steps unhealthy>{bad_rate:g}"

        kl_max = self._thr("RL_STOP_KL_MAX", img)
        kl = self._f(m, "kl")
        if kl_max > 0 and kl is not None:
            self.kl_streak = self.kl_streak + 1 if kl > kl_max else 0
            if self.kl_streak:
                m["guard_kl_streak"] = self.kl_streak
            if self.kl_streak >= max(1, int(self.vals["RL_STOP_KL_PATIENCE"])):
                reason = reason or f"kl_high x{self.kl_streak} (kl={kl:.3f}>{kl_max:g})"

        cjk_min = self._thr("RL_STOP_PLAN_CJK_MIN", img)
        cjk = self._f(m, "plan_cjk_p50")
        if cjk_min > 0 and cjk is not None:
            self.cjk_streak = self.cjk_streak + 1 if cjk < cjk_min else 0
            if self.cjk_streak:
                m["guard_plan_cjk_streak"] = self.cjk_streak
            if self.cjk_streak >= max(1, int(self.vals["RL_STOP_CJK_PATIENCE"])):
                reason = reason or f"plan_cjk x{self.cjk_streak} (p50={cjk:.3f}<{cjk_min:g})"

        vpat = max(1, int(self.vals["RL_STOP_VAL_PATIENCE"]))
        vkey = "val_reward_abs" if m.get("val_reward_abs") is not None else "val_reward"
        vv = self._f(m, vkey)
        drop = self._thr("RL_STOP_VAL_DROP", img)
        if drop > 0 and vv is not None:
            if self.best_val is None or vv > self.best_val:
                self.best_val = vv
            self.val_streak = (self.val_streak + 1
                               if vv < self.best_val - drop else 0)
            m["guard_val_best"] = round(self.best_val, 4)
            if self.val_streak >= vpat:
                reason = reason or (f"val_regress x{self.val_streak} ({vkey}="
                                    f"{vv:.3f} < best {self.best_val:.3f}-{drop:g})")
        vcjk_min = self._thr("RL_STOP_VAL_CJK_MIN", img)
        vcjk = self._f(m, "val_cjk")
        if vcjk_min > 0 and vcjk is not None:
            self.val_cjk_streak = self.val_cjk_streak + 1 if vcjk < vcjk_min else 0
            if self.val_cjk_streak >= vpat:
                reason = reason or f"val_cjk x{self.val_cjk_streak} ({vcjk:.3f}<{vcjk_min:g})"
        return reason


# Exit codes main() returns when a guard stops the run (entry: RUN_FAILED).
RC_DEGENERATE = 7       # reward / utilisation / learning-signal breaker
RC_INFRA = 8            # vLLM kept dying (respawn budget exhausted)
RC_NO_VLLM = 6          # RL_REQUIRE_VLLM=1 but the engine never came up

# P0-3: monotonic per-invocation counter so two run_multinode() calls in the
# same process/second still get distinct run_ids (a real re-submit is a new
# PID, but a test or an in-process restart must not splice segments either).
_RUN_SEQ = itertools.count(1)


def _write_stop_marker(dirs: Sequence[str], payload: Dict[str, Any],
                       name: str = "DEGENERATE_STOP") -> None:
    for d in dict.fromkeys(dirs):
        try:
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError:
            pass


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


def _auto_flag(name: str, auto_value: bool) -> bool:
    raw = str(os.environ.get(name, "auto")).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return bool(auto_value)


def _read_best(rank_dir: str) -> Optional[float]:
    try:
        with open(os.path.join(rank_dir, "adapter_best", "BEST.json"),
                  encoding="utf-8") as f:
            return float(json.load(f)["score"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_best(policy, trainer, rank_dir: str, step: int, score: float,
               metric: str, save_state: bool) -> str:
    """Write ``adapter_best`` atomically (tmp dir + rename) with BEST.json."""
    final = os.path.join(rank_dir, "adapter_best")
    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    policy.save_adapter(tmp)
    if save_state and hasattr(trainer, "save_train_state"):
        trainer.save_train_state(tmp, step)
    with open(os.path.join(tmp, "BEST.json"), "w", encoding="utf-8") as f:
        json.dump({"step": int(step), "score": float(score), "metric": metric,
                   "time": time.time()}, f)
    old = final + ".old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.isdir(final):
        os.replace(final, old)
    os.replace(tmp, final)
    shutil.rmtree(old, ignore_errors=True)
    log(f"[rl.ckpt] adapter_best <- step {step} ({metric}={score:.4f})")
    return final


def _abandon_adapters_after(rank_dir: str, best_step: int, ts: str
                            ) -> List[str]:
    """Move ``adapter_stepNNN`` with NNN > best_step into abandoned_<ts>/."""
    moved: List[str] = []
    try:
        names = os.listdir(rank_dir)
    except OSError:
        return moved
    dest = os.path.join(rank_dir, f"abandoned_{ts}")
    for name in sorted(names):
        if not name.startswith("adapter_step"):
            continue
        tail = name[len("adapter_step"):]
        if not tail.isdigit() or int(tail) <= best_step:
            continue
        os.makedirs(dest, exist_ok=True)
        try:
            os.replace(os.path.join(rank_dir, name), os.path.join(dest, name))
            moved.append(name)
        except OSError as e:
            log(f"[rl.resume] could not move {name}: {e!r}")
    return moved


def _write_settings(rank_dir: str, args, trainer, **extra: Any) -> None:
    """round4: ``settings.json`` with the EFFECTIVE knobs of this launch.

    The LR actually used (after any entry-level override) and where it came
    from (``RL_LR_SOURCE``, exported by train_planner_policy_debug.sh), the resolved
    LR schedule, KL, clip and guard thresholds.  One file per launch segment
    (``settings.json`` is overwritten; ``settings_history.jsonl`` appends).
    """
    e = os.environ
    rows = {k: e.get(k) for k in (
        "RL_LR_WARMUP_STEPS", "RL_LR_DECAY", "RL_LR_DECAY_STEPS",
        "RL_LR_DECAY_STEPS_FORCE", "RL_LR_MIN_RATIO", "RL_KL_TARGET", "RL_BEHAVIOR_CLIP",
        "RL_BEHAVIOR_CLIP_EPS", "RL_DUAL_CLIP_C", "RL_VAL_EVERY",
        "RL_RESET_BEST", "RL_RESUME_ON_DEGENERATE", "RL_FINAL_VAL")}
    img = bool(extra.pop("img_line", False))
    rg = RunGuard.from_env()
    pg = PolicyGuard.from_env()
    payload: Dict[str, Any] = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pid": os.getpid(),
        "reward_path": "image" if img else "plan_rm",
        "lr": float(getattr(trainer, "lr", getattr(args, "lr", 0.0)) or 0.0),
        "lr_arg": getattr(args, "lr", None),
        "lr_source": e.get("RL_LR_SOURCE") or "args",
        "lr_override_file": e.get("RL_LR_OVERRIDE_FILE_USED") or None,
        "lr_at_start": (grpo_mod.lr_at(int(extra.get("start_step") or 0),
                                       float(getattr(trainer, "lr", 0.0) or 0.0),
                                       int(extra.get("lr_decay_steps") or 0))
                        if hasattr(grpo_mod, "lr_at") else None),
        "kl_coef": float(getattr(trainer, "kl_coef", 0.0) or 0.0),
        "ref_kl": int(bool(getattr(trainer, "ref_kl", False))),
        "eps": getattr(args, "eps", None),
        "group_size": getattr(args, "group_size", None),
        "cases_per_step": getattr(args, "cases_per_step", None),
        "resume_from": getattr(args, "resume_from", None),
        "env": rows,
        "guard_img_defaults": {
            "RL_DEGEN_BAD_RATE": pg._thr("RL_DEGEN_BAD_RATE", True),
            "behavior_clip_max": rg.thr("behavior_clip_max", True),
            "behavior_ratio_p99_max": rg.thr("behavior_ratio_p99_max", True),
            "mismatch_p95_max": rg.thr("mismatch_p95_max", True),
            "tis_clip_max": rg.thr("tis_clip_max", True),
            "img_infra_max": rg.img_infra_max,
        },
    }
    payload.update({k: v for k, v in extra.items() if k != "guard"})
    try:
        with open(os.path.join(rank_dir, "settings.json"), "w",
                  encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1, default=str)
        with open(os.path.join(rank_dir, "settings_history.jsonl"), "a",
                  encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    except OSError as ex:  # noqa: BLE001 - bookkeeping only
        log(f"[rl.settings] could not write settings.json: {ex!r}")
    log(f"[rl.settings] lr={payload['lr']} source={payload['lr_source']} "
        f"decay={rows.get('RL_LR_DECAY')} horizon={extra.get('lr_decay_steps')} "
        f"max_steps={extra.get('max_steps')}")


def _materialize_best_as_step(rank_dir: str, best_step: int) -> Optional[str]:
    """round4 P1-E: copy ``adapter_best`` to ``adapter_step{best_step:03d}``.

    After a fallback the best step's own adapter has usually been pruned long
    ago, so until the resumed run writes its first new checkpoint there is no
    ``adapter_step*`` at all: a restart in that window made the entry log
    "PHASE_RESUME none" and restart from step 0 on base weights (and, being a
    fresh run, overwrite adapter_best at step 0).  With the copy in place the
    entry / find_resume_point pick it like any other checkpoint
    (start_step = best_step + 1, weights + train_state from best).
    Written via tmp dir + rename; an existing complete dir is kept.
    """
    src = os.path.join(rank_dir, "adapter_best")
    dst = os.path.join(rank_dir, f"adapter_step{int(best_step):03d}")
    if best_step < 0 or not os.path.isdir(src):
        return None
    if os.path.isfile(os.path.join(dst, "adapter_config.json")) and not \
            os.path.exists(os.path.join(dst, "DEGENERATE_STOP")):
        return dst
    tmp = dst + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        shutil.copytree(src, tmp)
        for junk in ("DEGENERATE_STOP",):
            try:
                os.remove(os.path.join(tmp, junk))
            except OSError:
                pass
        shutil.rmtree(dst, ignore_errors=True)
        os.replace(tmp, dst)
    except OSError as e:
        log(f"[rl.resume] could not materialize adapter_best -> {dst}: {e!r}")
        shutil.rmtree(tmp, ignore_errors=True)
        return None
    log(f"[rl.resume] adapter_best copied to {dst} (restart-safe resume point)")
    return dst


def _initial_best(rank_dir: str, resumed: bool) -> Optional[float]:
    """round4 P1-E: the score a run's adapter_best must beat.

    A resumed run inherits BEST.json (as before).  A fresh run ALSO keeps an
    existing BEST.json by default, so a restart that (for whatever reason)
    begins at step 0 can never replace a good best with step-0 weights;
    ``RL_RESET_BEST=1`` lets a deliberate fresh run in a reused dir start a new
    best from scratch (the round3 P2-11 use case).
    """
    disk = _read_best(rank_dir)
    if resumed:
        return disk
    if disk is None:
        return None
    if str(os.environ.get("RL_RESET_BEST", "0")).strip().lower() in (
            "1", "true", "yes", "on"):
        log(f"[rl.ckpt] RL_RESET_BEST=1: ignoring existing adapter_best "
            f"score={disk:.4f} in {rank_dir}")
        return None
    log(f"[rl.ckpt] WARNING fresh run found adapter_best score={disk:.4f} in "
        f"{rank_dir}: it is only replaced by a better val (RL_RESET_BEST=1 to "
        f"start a new best)")
    return disk


def _save_step_adapter(policy, trainer, adir: str, step: int,
                       save_state: bool) -> None:
    """round3 P1-B: an existing ``adapter_stepNNN`` (e.g. left by an abandoned
    trajectory) is removed first, so a stale DEGENERATE_STOP / train_state.pt
    can never leak into the new checkpoint.  A torn save is still caught by
    the entry's completeness check (config + weights)."""
    if os.path.isdir(adir):
        shutil.rmtree(adir, ignore_errors=True)
    policy.save_adapter(adir)
    if save_state and hasattr(trainer, "save_train_state") and os.path.isdir(adir):
        trainer.save_train_state(adir, step)


def _read_marker(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.loads(f.read().strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return None


def guard_resume(args, out_dir: str, rank_dir: str) -> None:
    """续训防坍缩守卫（P0-3）：检测到 ``kind == "policy"`` 的 ``DEGENERATE_STOP`` 时阻止沿用坍缩权重。

    由 ``RL_RESUME_ON_DEGENERATE`` 控制（图片路径默认 ``best``，plan_rm 默认 ``allow``）：
      - ``best``：将 ``args.resume_from`` 改指向 ``adapter_best``、游标置为 ``best_step + 1``，
        把坍缩后的 ``adapter_step*`` 移入 ``abandoned_<ts>/``，并物化 ``adapter_step{best}`` 供重启续训；
      - ``refuse``：直接 ``SystemExit``；``allow``：打印警告后放行。
    """
    src = getattr(args, "resume_from", None)
    if not src:
        return
    marks = []
    for d in dict.fromkeys([rank_dir, out_dir, src]):
        mk = _read_marker(os.path.join(d, "DEGENERATE_STOP"))
        if mk is not None:
            kind = mk.get("kind") or stop_kind(mk.get("reason"))
            if kind == "policy":
                marks.append((d, mk))
    if not marks:
        return
    default = "allow" if getattr(args, "reward_mode", "") == "plan_rm" else "best"
    mode = str(os.environ.get("RL_RESUME_ON_DEGENERATE", default)).strip().lower()
    why = "; ".join(f"{d}: {mk.get('reason')}" for d, mk in marks)
    if mode == "allow":
        log(f"[rl.resume] WARNING resuming from {src} despite DEGENERATE_STOP "
            f"({why}) -- RL_RESUME_ON_DEGENERATE=allow")
        return
    best = os.path.join(rank_dir, "adapter_best")
    if mode == "best" and os.path.isfile(os.path.join(best, "BEST.json")) \
            and os.path.abspath(src) != os.path.abspath(best):
        with open(os.path.join(best, "BEST.json"), encoding="utf-8") as f:
            b = json.load(f)
        args.resume_from = best
        args.start_step = int(b.get("step", -1)) + 1
        ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        # round3 P1-B: the collapsed trajectory's adapters (step > best) are
        # moved out of the way, otherwise (a) _prune_step_adapters keeps the
        # numerically-newest -- the OLD 640/650 -- and deletes every new
        # checkpoint the resumed run writes, and (b) RESUME/find_resume_point
        # would pick the marked 650 again after the next restart.
        moved = _abandon_adapters_after(rank_dir, int(b.get("step", -1)), ts)
        if moved:
            log(f"[rl.resume] moved {len(moved)} post-best adapter(s) to "
                f"{os.path.join(rank_dir, 'abandoned_' + ts)}: {moved}")
        # round4 P1-E: give the entry a resume point before the first new
        # checkpoint exists (best's own adapter_stepNNN is usually pruned).
        _materialize_best_as_step(rank_dir, int(b.get("step", -1)))
        for d, _mk in marks:
            if d == src:
                continue  # the collapsed adapter keeps its marker
            try:
                os.replace(os.path.join(d, "DEGENERATE_STOP"),
                           os.path.join(d, f"DEGENERATE_STOP.resolved_{ts}"))
            except OSError:
                pass
        log(f"[rl.resume] DEGENERATE_STOP ({why}): falling back to "
            f"adapter_best step={b.get('step')} {b.get('metric')}="
            f"{b.get('score')} -> start_step={args.start_step}")
        return
    if mode == "best" and os.path.abspath(src) == os.path.abspath(best):
        return
    raise SystemExit(
        f"[rl.resume] refusing to resume from {src}: run stopped on a policy "
        f"collapse ({why}) and no adapter_best is available "
        f"(RL_RESUME_ON_DEGENERATE={mode}; set =allow to override)")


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


def _vllm_handle(policy) -> Any:
    """The VllmRollout behind a VllmPolicy facade (None for the HF backend)."""
    try:
        return object.__getattribute__(policy, "_rollout")
    except AttributeError:
        return None


def _ensure_vllm_alive(vr, state: Dict[str, Any]) -> Optional[str]:
    """F3: restart a dead engine before the step instead of sampling into it.

    Returns an error string once ``RL_VLLM_MAX_RESPAWNS`` (default 2) is used
    up or a restart itself fails; the caller then stops with RC_INFRA.
    """
    if vr is None or vr.alive():
        return None
    limit = int(os.environ.get("RL_VLLM_MAX_RESPAWNS", "2") or 0)
    if state["respawns"] >= limit:
        return f"vLLM dead and respawn budget ({limit}) exhausted"
    state["respawns"] += 1
    log(f"[vllm] engine dead before step; RESPAWN #{state['respawns']}")
    t0 = time.time()
    try:
        vr.restart()
        vr.warmup()
    except Exception as e:  # noqa: BLE001
        return f"vLLM respawn failed: {type(e).__name__}: {e}"[:400]
    state["respawn_seconds"] = round(time.time() - t0, 1)
    log(f"[vllm] respawn OK in {state['respawn_seconds']}s")
    return None


def _default_val_every(rollout: Any) -> str:
    """R3: the validation cadence default follows the reward path.

    Image path (``plan_rm is None``): every 100 steps, so an 8-GPU long run
    does not spend a third of its wall clock on val.  Plan path: every 20
    steps, exactly the pre-round2 behaviour.
    """
    from code.agent.eval import val_eval as _val_mod
    if getattr(rollout, "plan_rm", None) is not None:
        return str(_val_mod.VAL_EVERY_DEFAULT_PLAN)
    return str(_val_mod.VAL_EVERY_DEFAULT_IMG)


def run_multinode(policy, rollout, cases: List[Dict[str, Any]], out_dir: str,
                  rank_dir: str, args, sampler=None, sync_fn=None
                  ) -> List[Dict[str, Any]]:
    """长驻按步游标主循环（同时服务单机 ``cases_per_step > 0`` 与多机数据并行）。

    每步按游标取不相交切片 ``cases[step*cps : (step+1)*cps]``，串联执行：
      vLLM 存活探活/重启 -> ``sync_fn(step)``（单步热加载或周期 FedAvg）-> 动态学习率 ``set_step_lr`` ->
      ``sched_mod.run_step``（含步内流水线及可选 ``ASYNC_ROLLOUT=1`` 跨步双缓冲）-> 自适应 KL 调节 ->
      周期/末步验证与 ``adapter_best`` 原子保存 -> 毒样本拉黑 + 三层熔断（``is_degenerate_step`` /
      ``RunGuard`` / ``PolicyGuard``）-> checkpoint 落盘/裁剪 -> O(1) 原子追加本 rank 与共享指标行。
    若触发熔断，将非零退出码写回 ``args.stop_rc`` 并立刻跳出循环。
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
    start_step = max(0, int(getattr(args, "start_step", 0) or 0))
    log(f"[multi-node] rank={rank}/{num_nodes} start cases={total} "
        f"cases_per_step={cps} steps={max_steps} start_step={start_step} "
        f"sync_every={args.sync_every}")

    trainer = grpo_mod.GRPOTrainer(policy, rollout, rank_dir, lr=args.lr,
                                   eps=args.eps, kl_coef=args.kl_coef)
    # C1: run_step must not append its own row; this loop writes the single,
    # complete row once (O_APPEND) after every field is known.
    trainer.defer_metrics_row = True
    _klc = float(getattr(trainer, "kl_coef", args.kl_coef) or 0.0)
    log(f"[rl.kl] kl_coef={_klc} ref_kl={int(bool(getattr(trainer, 'ref_kl', False)))} "
        f"(F1: KL anchor {'ON' if _klc else 'OFF'})")
    # 20261201 review P0-3: checkpoint policy.  ``auto`` = on for the image
    # path, off for plan-RM (plan-ctr keeps its exact behaviour).
    img_line = (rollout is not None
                and getattr(rollout, "plan_rm", None) is None)
    save_state = _auto_flag("RL_SAVE_TRAIN_STATE", img_line)
    save_best = _auto_flag("RL_SAVE_BEST", img_line)
    final_val = _auto_flag("RL_FINAL_VAL", img_line)
    try:
        keep_last = max(1, int(os.environ.get("RL_KEEP_LAST", "2") or 2))
    except ValueError:
        keep_last = 2
    # round3 (review P2-11): only a RESUMED run inherits the previous best;
    # a fresh run in a reused dir must not be blocked by an old score.
    # round4 P1-E: a fresh run keeps an existing BEST.json unless
    # RL_RESET_BEST=1 (a restart that fell back to step 0 must not overwrite
    # a good adapter_best with step-0 weights).
    best_val = _initial_best(rank_dir, bool(getattr(args, "resume_from", None)))
    if (getattr(args, "resume_from", None)
            and str(os.environ.get("RL_RESUME_TRAIN_STATE", "1")).strip()
            not in ("0", "false", "no", "off")
            and hasattr(trainer, "load_train_state")):
        ts = os.path.join(args.resume_from, "train_state.pt")
        if os.path.isfile(ts):
            st = trainer.load_train_state(ts)
            _klc = float(getattr(trainer, "kl_coef", _klc) or 0.0)
            log(f"[rl.resume] TRAIN_STATE restored from {ts} "
                f"(step={st.get('step')} kl_coef={_klc})")
        else:
            log(f"[rl.resume] no train_state.pt in {args.resume_from}: fresh "
                f"AdamW moments / RNG (adapter weights only)")
    pguard = PolicyGuard.from_env()
    from code.agent.eval import val_eval as _val_mod
    # round4: the LR horizon follows the real number of steps (grpo
    # lr_decay_horizon); an explicit RL_LR_DECAY_STEPS that disagrees is
    # ignored (unless RL_LR_DECAY_STEPS_FORCE=1) and logged.
    lr_decay_steps = grpo_mod.lr_decay_horizon(max_steps)
    _decay_raw = str(os.environ.get("RL_LR_DECAY_STEPS", "") or "").strip()
    try:
        _decay_set = int(float(_decay_raw)) if _decay_raw else 0
    except ValueError:
        _decay_set = 0
    if (str(os.environ.get("RL_LR_DECAY", "none")).strip().lower()
            in ("linear", "cosine") and _decay_set and _decay_set != max_steps):
        log(f"[rl.lr] WARNING RL_LR_DECAY_STEPS={_decay_set} != max_steps="
            f"{max_steps}: using horizon={lr_decay_steps} "
            f"(RL_LR_DECAY_STEPS_FORCE=1 to honour the explicit value)")
    val_file = os.environ.get("RL_VAL_CASES_FILE", "").strip()
    # R3: the cadence default follows the reward path -- 100 on the image path
    # (an 8-GPU run must not spend a third of its wall clock on val), 20 on the
    # plan path (unchanged pre-round2 behaviour).  An explicit env always wins.
    val_every = int(os.environ.get("RL_VAL_EVERY") or _default_val_every(rollout))
    val_group_size = int(os.environ.get("RL_VAL_GROUP_SIZE", "4") or 4)
    val_cases = _val_mod.load_val_cases(val_file, rank=rank, num_nodes=num_nodes)
    if val_cases:
        log(f"[rl.val] enabled: {len(val_cases)} val cases on rank={rank}, "
            f"every={val_every} steps"
            f"{f' + final step {max_steps - 1}' if final_val else ''}, "
            f"G={val_group_size}")
    else:
        log(f"[rl.val] DISABLED (RL_VAL_CASES_FILE={val_file!r} -> 0 cases)")
    history: List[Dict[str, Any]] = []
    metrics_path = os.path.join(rank_dir, "step_metrics.jsonl")
    _write_settings(rank_dir, args, trainer, max_steps=max_steps,
                    start_step=start_step, lr_decay_steps=lr_decay_steps,
                    val_every=val_every, val_n=len(val_cases or []),
                    img_line=img_line, best_val=best_val, guard=None)
    # P0-3: step_metrics.jsonl is append-only, so a re-submit into the same
    # run dir would splice a second step=0.. segment onto the first and read as
    # a regression.  Every row carries a run_id that changes per process
    # (timestamp + pid + per-invocation seq), so watch/overview can split the
    # segments cleanly even when two runs share a pid and a wall-clock second.
    run_id = (f"{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"
              f"_{os.getpid()}_{next(_RUN_SEQ)}")
    shared_metrics = (num_nodes > 1
                      and os.path.abspath(rank_dir) != os.path.abspath(out_dir))
    backend_info = dict(getattr(args, "backend_info", {}) or {})
    vr = _vllm_handle(policy)
    vstate: Dict[str, Any] = {"respawns": 0}
    prev_ctr = vr.counters_snapshot() if vr is not None else {}
    guard = RunGuard.from_env()
    sm_flush_every = int(os.environ.get("RL_SM_FLUSH_STEPS", "20") or 0)
    prev_write_secs: Optional[float] = None
    degenerate = 0
    args.stop_rc = 0

    def _stop(step: int, reason: str, rc: int, m: Dict[str, Any],
              marker: str = "DEGENERATE_STOP") -> None:
        args.stop_rc = rc
        m["guard_stop"] = reason
        log(f"[rl.guard] {marker} step={step} rank={rank}: {reason}; "
            f"stopping with rc={rc}")
        _write_stop_marker([out_dir, rank_dir], {
            "step": step, "rank": rank, "reason": reason, "rc": rc,
            "kind": stop_kind(reason),
            "mean_reward": m.get("mean_reward"),
            "parse_fail_rate": m.get("parse_fail_rate"),
            "sm_mean_all_gpus": m.get("sm_mean_all_gpus"),
            "time": time.time()}, name=marker)

    for step in range(start_step, max_steps):
        chunk = cases[step * cps:(step + 1) * cps]
        if not chunk:
            log(f"[multi-node] rank={rank} shard exhausted at step {step}")
            break
        t_iter = time.time()                      # C3: whole iteration
        infra = _ensure_vllm_alive(vr, vstate)
        if infra:
            m = {"step": step, "rank": rank, "vllm_respawns": vstate["respawns"]}
            _stop(step, infra, RC_INFRA, m, marker="INFRA_STOP")
            mn_mod.append_row(metrics_path, m)
            break
        norm_before = policy.lora_norm()
        sync_seconds = 0.0
        sync_detail: Dict[str, Any] = {}
        if sync_fn is not None:
            sync_seconds = float(sync_fn(step) or 0.0)
            sync_detail = dict(getattr(sync_fn, "last_detail", {}) or {})
        t0 = time.time()
        next_chunk = cases[(step + 1) * cps:(step + 2) * cps]
        if step + 1 >= max_steps:
            next_chunk = []
        _seed = None if args.seed is None else args.seed + 1000 * step
        # 20261201 review P0-2: optional warmup/decay (constant by default).
        _lr_now = (trainer.set_step_lr(step, max_steps)
                   if hasattr(trainer, "set_step_lr") else args.lr)
        _klc = float(getattr(trainer, "kl_coef", _klc) or 0.0)
        m = sched_mod.run_step(
            trainer, chunk, step, args.group_size, args.imgs_per_plan,
            temperature=args.temperature, top_p=args.top_p,
            seed=_seed,
            overlap=bool(args.overlap),
            case_batch=min(max(1, int(args.case_batch)), len(chunk)),
            policy_batch=args.policy_batch, sampler=sampler,
            next_cases=(next_chunk or None),
            next_step=(step + 1 if next_chunk else None),
            next_seed=(None if args.seed is None
                       else args.seed + 1000 * (step + 1)))
        m.pop("_defer_write", None)
        norm_after = policy.lora_norm()
        m["rank"] = rank
        m["num_nodes"] = num_nodes
        m["run_id"] = run_id
        m["epoch"] = step * cps // max(1, total)
        m["case_offset"] = step * cps
        m["sync_seconds"] = round(sync_seconds, 2)
        if sync_detail:
            if sync_detail.get("mode") == "fedavg":
                m["fedavg_mode"] = "fedavg"
                m["fedavg_skipped"] = int(bool(sync_detail.get("skipped")))
                m["fedavg_ranks"] = len(sync_detail.get("ranks") or [])
                m["fedavg_seconds"] = sync_detail.get("sync_seconds")
            else:
                # M3: single-node AdapterSync is not a FedAvg round.
                m["vllm_adapter_mode"] = sync_detail.get("mode")
                m["vllm_adapter_load_seconds"] = sync_detail.get("load_seconds")
                m["vllm_adapter_save_seconds"] = sync_detail.get("save_seconds")
                m["vllm_sync_seconds"] = sync_detail.get("sync_seconds")
        m["lora_norm_before"] = round(norm_before, 9)
        m["lora_norm_after"] = round(norm_after, 9)
        m["lora_norm_delta"] = round(norm_after - norm_before, 9)
        m["lr"] = _lr_now
        m["kl_coef"] = _klc
        # 20261201 review P0-2: adaptive KL (RL_KL_TARGET>0; off by default).
        if hasattr(trainer, "kl_coef"):
            _kln = grpo_mod.adapt_kl_coef(_klc, m.get("kl"))
            if _kln != _klc:
                trainer.kl_coef = _kln
                m["kl_coef_next"] = _kln
        m["ref_kl"] = int(bool(getattr(trainer, "ref_kl", False)))
        # F6: every silent degradation is a field, every step.
        m.update(backend_info)
        if vr is not None:
            cur = vr.counters_snapshot()
            m["vllm_alive"] = int(bool(vr.alive()))
            m["vllm_eager"] = int(bool(vr.enforce_eager))
            m["logprob_truncated"] = int(cur.get("logprob_truncated", 0)
                                         - prev_ctr.get("logprob_truncated", 0))
            m["vllm_no_token_ids"] = int(cur.get("no_token_ids", 0)
                                         - prev_ctr.get("no_token_ids", 0))
            prev_ctr = cur
        else:
            m["vllm_alive"] = 0
            m["logprob_truncated"] = 0
        m["vllm_respawns"] = vstate["respawns"]
        if step == start_step:
            m["cases_file"] = os.path.abspath(str(args.cases))
            m["n_cases"] = int(getattr(args, "n_cases_all", total) or total)
            m["resumed_from"] = getattr(args, "resume_from", None)
            m["start_step"] = start_step
        # round4: the last step always gets a val (and a checkpoint below),
        # whatever RL_VAL_EVERY is, so every run ends on a measured model.
        # RL_FINAL_VAL=auto: image line on, plan-RM off (unchanged).
        is_last = final_val and step == max_steps - 1
        if val_cases and (_val_mod.should_eval(step, val_every)
                          or (is_last and val_every > 0)):
            vm = _val_mod.eval_val_shard(
                policy, rollout, val_cases, step=step,
                group_size=val_group_size, temperature=args.temperature,
                top_p=args.top_p, seed=args.seed,
                kl_coef=args.kl_coef, ref_kl=bool(getattr(trainer, "ref_kl", False)),
                imgs_per_plan=args.imgs_per_plan,
                out_dir=rank_dir)
            m.update(vm)
            # 20261201 review P0-3: keep the best adapter by val_reward_abs
            # (checkpoint-comparable), else val_reward.
            _vs = vm.get("val_reward_abs")
            if _vs is None:
                _vs = vm.get("val_reward")
            if save_best and _vs is not None and (
                    best_val is None or float(_vs) > best_val):
                best_val = float(_vs)
                _save_best(policy, trainer, rank_dir, step, best_val,
                           "val_reward_abs" if vm.get("val_reward_abs")
                           is not None else "val_reward", save_state)
                m["best_saved"] = 1
            if best_val is not None:
                m["val_best"] = round(best_val, 4)
            print(f"[rl.val] step={step} rank={rank} n={vm.get('val_cases')} "
                  f"val_reward={vm.get('val_reward')} val_score={vm.get('val_score')} "
                  f"val_pf={vm.get('val_parse_fail')} val_cjk={vm.get('val_cjk')} "
                  f"val_tok={vm.get('val_tokens')} val_kl={vm.get('val_kl')} "
                  f"sec={vm.get('val_seconds')}", flush=True)

        # ---- guards: blacklist poison cases, stop a dead run ----------------
        bad = m.pop("bad_cases", None) or []
        if bad:
            # Only cases whose sampling failed twice with a case-level error
            # reach here; infra failures are in infra_errors (F3).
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
        stop_reason = None
        if patience > 0 and degenerate >= patience:
            stop_reason = (f"reward degenerate x{degenerate} (every plan on the "
                           f"{floor:g} floor / zero advantage)")
        util_reason = guard.update(m)       # F5 (+M6 gate, F2 fedavg skips)
        policy_reason = pguard.update(m)    # 20261201 review P0-3
        # round5 (round4_review P1-F): an infra-kind img_infra stop wins over
        # the policy-kind breakers fired on the same step, so a FLUX outage
        # never triggers the resume fallback to adapter_best.
        if util_reason and util_reason.startswith("img_infra"):
            stop_reason = util_reason
        stop_reason = stop_reason or util_reason or policy_reason

        # ---- checkpoint (C2) -------------------------------------------------
        t_ck = time.time()
        saved = False
        # SAVE_EVERY=10 must write steps 0/10/20, not 9/19/29: an off-by-one
        # here meant the first checkpoint landed on step 9 and every later
        # one carried the "step+1" name, so resume-by-step never matched.
        if (int(args.save_every) > 0
                and (step % int(args.save_every) == 0 or step == 0
                     or is_last or stop_reason is not None)):
            _adir = os.path.join(rank_dir, f"adapter_step{step:03d}")
            _save_step_adapter(policy, trainer, _adir, step, save_state)
            saved = True
            if stop_reason is not None:
                # 20261201 review P0-3: the checkpoint written AT a guard
                # stop carries the reason, so nobody resumes/evaluates it as
                # a healthy model by accident.
                _write_stop_marker([_adir], {
                    "step": step, "reason": stop_reason,
                    "kind": stop_kind(stop_reason), "time": time.time()})
        m["ckpt_seconds"] = round(time.time() - t_ck, 2)
        t_pr = time.time()
        if saved:
            _prune_step_adapters(rank_dir, keep=keep_last)
        if step >= 2:
            shutil.rmtree(os.path.join(args.rollout_root,
                                       f"step_{step - 2:03d}"),
                          ignore_errors=True)
        if sampler is not None and sm_flush_every > 0 and (step + 1) % sm_flush_every == 0:
            try:
                sampler.flush()
            except Exception as e:  # noqa: BLE001 - telemetry only
                log(f"[rl.sched] sm flush failed: {e!r}")
        m["prune_seconds"] = round(time.time() - t_pr, 2)
        if prev_write_secs is not None:
            m["metrics_write_seconds_prev"] = prev_write_secs
        if stop_reason:
            _stop(step, stop_reason, RC_DEGENERATE, m)
        # C3: wall_seconds covers sync + step + val + ckpt + prune (only the
        # O(1) append below is outside; it is reported on the next row).
        m["wall_seconds"] = round(time.time() - t_iter, 2)
        m["step_wall_seconds"] = round(time.time() - t0, 2)
        t_w = time.time()
        mn_mod.append_row(metrics_path, m)
        if shared_metrics:
            mn_mod.append_shared_row(out_dir, m)
        prev_write_secs = round(time.time() - t_w, 3)
        history.append(m)
        print("[rl.mn] " + grpo_mod.GRPOTrainer.format_metrics(m), flush=True)
        print(f"[rl.mn] step={step} rank={rank} case_offset={m['case_offset']} "
              f"sync={m['sync_seconds']}s wall={m['wall_seconds']}s "
              f"kl={m.get('kl')} sm_all={m.get('sm_mean_all_gpus')} "
              f"nan_skip={m.get('nan_skip')} infra={m.get('infra_error_n')} "
              f"fedavg_skipped={m.get('fedavg_skipped')} "
              f"lora_norm {norm_before:.9f} -> {norm_after:.9f}", flush=True)
        if stop_reason:
            break
    buf = getattr(trainer, "_async_rollout", None)
    if buf is not None:
        buf.close()
    return history


DEFAULT_BAD_CASES_FILE = os.path.join(REPO_ROOT, "tmp", "logs", "bad_cases.txt")


def load_bad_case_ids(path: Optional[str] = None) -> set:
    """读取已拉黑的毒样本 ``carousel_id`` 集合（图像损坏/验证码页等，跳过不再采样）。"""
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
    import importlib
    paths = {os.path.abspath(planner.DEFAULT_CASES)}
    for mod_name in ("code.agent.data.dataset",):
        try:
            mod = importlib.import_module(mod_name)
            p = getattr(mod, "VAL_CASES", "") or getattr(mod, "IMG_BASE", "")
            if p and os.path.abspath(p).endswith(".json"):
                paths.add(os.path.abspath(p))
        except Exception as exc:  # noqa: BLE001 - optional module
            log(f"[WARN] optional dataset module load failed ({mod_name}): {exc!r}")
    return paths


def default_cases_path() -> Optional[str]:
    """未传 ``--cases`` 时按优先级定位默认训练集缓存路径（找不到返回 ``None`` 由调用方报错退出）。"""
    import importlib
    cands: List[str] = [os.path.join(REPO_ROOT, "tmp/output", "rl",
                                     "_dataset_cache", "train_cases.json")]
    try:
        ds = importlib.import_module("code.agent.data.dataset")
        for attr in ("TRAIN_CASES", "CACHE_JSON"):
            v = getattr(ds, attr, "")
            if v:
                cands.append(str(v))
    except Exception as exc:  # noqa: BLE001 - optional module
        log(f"[WARN] optional dataset module load failed (code.agent.data.dataset): {exc!r}")
    for p in cands:
        if p and os.path.isfile(p):
            return p
    return None


def select_cases(path: str, limit: int, offset: int,
                 mode: Optional[str] = None) -> List[Dict[str, Any]]:
    """加载 case 列表并过滤黑名单与切片；训练模式下强制拒绝指向验证集的路径（除非显式 ``ALLOW_VAL_TRAIN=1``）。"""
    mode = (mode or os.environ.get("MODE") or "train").strip().lower()
    allow = str(os.environ.get("ALLOW_VAL_TRAIN", "")).strip().lower() in (
        "1", "true", "yes", "on")
    ap = os.path.abspath(str(path)) if path else ""
    flat = ap.replace(os.sep, "/")
    is_val = ("image_gen_baseline" in flat) or (ap in _val_case_files())
    if is_val and mode == "train" and not allow:
        raise SystemExit(
            f"--cases points at the validation split ({path}); refusing to "
            f"train on it. Use tmp/output/rl/_dataset_cache/train_cases.json, or "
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

def mode_sample(policy: PlannerPolicy, cases: List[Dict[str, Any]], args) -> int:
    """纯策略采样冒烟模式：对选中 case 采样 ``G`` 条 plan 并打印 JSON 解析结果与每图 prompt 词数。"""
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


def mode_rollout(policy: Optional[PlannerPolicy], flux_clients: List[FluxClient],
                 cases: List[Dict[str, Any]], args) -> int:
    """单条 rollout 调试模式：加载给定 ``--plan-json`` 或采样 1 条合法 plan -> FLUX 生图 -> CTR 打分并检查产出文件。"""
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


def _lora_snapshot(policy: PlannerPolicy) -> Dict[str, Any]:
    return {n: p.detach().clone()
            for n, p in policy.model.named_parameters() if p.requires_grad}


def _lora_restore(policy: PlannerPolicy, snap: Dict[str, Any]) -> None:
    import torch
    with torch.no_grad():
        for n, p in policy.model.named_parameters():
            if n in snap:
                p.copy_(snap[n])
    policy.model.eval()


def _stats_row(hist: List[Dict[str, Any]], k: str):
    return [h.get(k) for h in hist]


def mode_bench(policy: PlannerPolicy, flux_clients: List[FluxClient],
               cases: List[Dict[str, Any]], args, out_dir: str) -> int:
    """单进程基准测试模式：依次验证 (1) logprob 批算数值等价性、(2) 同 seed 下 batch=1 vs G 奖励一致性、(3) 2 步性能与显存稳定性。"""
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


def mode_acceptance(policy: PlannerPolicy, flux_clients: List[FluxClient],
                    cases: List[Dict[str, Any]], args, out_dir: str) -> int:
    """端到端验收模式：单次加载模型连续跑通采样解析、单计划生图+CTR、单步 GRPO 与 4 case/2 步完整流程并输出 ``acceptance.json``。"""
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
    """CLI 主入口：解析参数与防误配校验 -> 节点发现/断点恢复 -> 加载策略/vLLM/FLUX/PlanRM -> 分发五种模式并在 ``finally`` 清理全部子进程。"""
    ap = argparse.ArgumentParser(description="Multi-GPU GRPO debug runner")
    ap.add_argument("--mode",
                    choices=["train", "sample", "rollout", "acceptance", "bench"],
                    default="train")
    ap.add_argument("--cases", default=None,
                    help="cases.json path; default: the built training cache "
                         "tmp/output/rl/_dataset_cache/train_cases.json "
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
    ap.add_argument("--lora-dropout", type=float,
                    default=float(os.environ.get("LORA_DROPOUT", "0.0")),
                    help="P1-3: 0 by default so the vLLM/HF old-vs-new logprob "
                         "ratio is not polluted by adapter dropout; "
                         "LORA_DROPOUT=0.05 restores the old value")
    ap.add_argument("--train-vision", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--kl-coef", type=float,
                    default=float(os.environ.get("KL_COEF", "0.0")),
                    help="KL anchor coefficient; defaults to KL_COEF env so "
                         "the PHASES launcher forwards it without an explicit "
                         "flag (P0-1: silently 0 for a whole run before)")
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
    ap.add_argument("--out-root", default=os.path.join(REPO_ROOT, "tmp/output", "rl"))
    ap.add_argument("--run-name", default=None,
                    help="output subdir under --out-root; default: a UTC "
                         "timestamp so a re-submit never appends to the old "
                         "step_metrics.jsonl (P0-3)")
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--resume-from", default=None,
                    help="peft LoRA adapter dir to load before training "
                         "(step chaining; missing/invalid path aborts). When "
                         "--start-step is omitted, the step in the "
                         "adapter_stepNNN dir name drives the case cursor "
                         "(P0-3 resume)")
    ap.add_argument("--start-step", type=int, default=None,
                    help="first step index of the per-step case cursor "
                         "(default: inferred from --resume-from, else 0)")
    ap.add_argument("--auto-resume", type=int, choices=[0, 1],
                    default=int(os.environ.get("RL_AUTO_RESUME", "0") or 0),
                    help="C4: resume weights + step/case cursor from the newest "
                         "adapter_stepNNN every rank has (cursor loop only)")
    ap.add_argument("--overlap", type=int, choices=[0, 1],
                    default=int(os.environ.get("OVERLAP", "1")),
                    help="1: pipeline policy sampling with flux rendering")
    ap.add_argument("--async-rollout", type=int, choices=[0, 1],
                    default=int(os.environ.get("ASYNC_ROLLOUT", "0")),
                    help="1: also prefetch the NEXT step's sampling+renders "
                         "behind this step's update (1-step stale, off by "
                         "default; see code/agent/data/async_buffer.py)")
    ap.add_argument("--policy-batch", type=int,
                    default=int(os.environ.get("POLICY_BATCH", "0")),
                    help="plans per generate call; 0=all G, 1=legacy serial loop")
    # B1 Fix #1: default the case batch to the number of cases a step
    # actually consumes (CASES_PER_STEP) so a step's plans are fanned to FLUX
    # in one wave; the old fixed 2 left cases queued behind the pool when
    # CASES_PER_STEP > 2.  CASE_BATCH (env or flag) still wins so the old
    # behaviour is one variable away.
    _cps_default = int(os.environ.get("CASES_PER_STEP", "0") or 0)
    _cb_env = os.environ.get("CASE_BATCH")
    _cb_default = (int(_cb_env) if _cb_env not in (None, "")
                   else (_cps_default if _cps_default > 0 else 2))
    ap.add_argument("--case-batch", type=int,
                    default=_cb_default,
                    help="cases sampled before fanning all their plans to FLUX "
                         "(default: CASES_PER_STEP when set, else 2; "
                         "CASE_BATCH overrides)")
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
                    help="hf: PlannerPolicy.sample decode loop (default); vllm: "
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
                    default=float(os.environ.get("VLLM_GPU_UTIL", "0.30")),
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
    # P0-3: auto-timestamp the run dir when --run-name is not given, and let
    # --resume-from alone drive the case cursor (step in dir name + 1) unless
    # --start-step was passed explicitly.  --auto-resume still overrides both
    # below once it has found the newest step every rank shares.
    if not args.run_name:
        args.run_name = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    if args.start_step is None:
        _inferred = _adapter_step_from_path(args.resume_from)
        args.start_step = _inferred + 1 if _inferred is not None else 0
    args.start_step = max(0, int(args.start_step or 0))
    args.stop_rc = 0

    # A platform/launcher SIGTERM must run the finally-blocks below (stop the
    # guarded vLLM engine, flush the SM trace) instead of killing the
    # interpreter outright and orphaning the engine on its card.
    try:
        import signal as _signal

        def _on_term(signum, _frame):
            raise SystemExit(128 + int(signum))
        _signal.signal(_signal.SIGTERM, _on_term)
    except (ValueError, OSError):  # not the main thread / unsupported
        pass

    # Step-to-step double buffer (code/agent/data/async_buffer.py).  The scheduler
    # reads ASYNC_ROLLOUT from the environment; keep the flag authoritative so
    # --async-rollout 0 can turn a preset env var back off.
    os.environ["ASYNC_ROLLOUT"] = "1" if int(args.async_rollout) else "0"
    # round3 P1-C/D: which reward line this process trains; line-gated
    # defaults (VLLM_STRICT=auto) read it.
    os.environ["RL_REWARD_PATH"] = ("plan_rm" if args.reward_mode == "plan_rm"
                                    else "image")

    # 20261201 review P0-2: old_lp is recomputed in eval() (no dropout) while
    # new_lp runs in train(); with LoRA dropout > 0 the PPO ratio becomes pure
    # dropout noise and TIS/clip act on it.  RL forbids dropout unless the
    # owner explicitly opts in.
    if (args.mode == "train" and float(args.lora_dropout or 0.0) > 0.0
            and str(os.environ.get("RL_ALLOW_LORA_DROPOUT", "0")).strip().lower()
            not in ("1", "true", "yes", "on")):
        raise SystemExit(
            f"--lora-dropout={args.lora_dropout} > 0 is not allowed in RL "
            "train mode (old_lp is computed without dropout, new_lp with it, "
            "so ratio/TIS would measure dropout noise); use 0.0 or set "
            "RL_ALLOW_LORA_DROPOUT=1 to override")

    if not args.cases:
        resolved = default_cases_path()
        if not resolved:
            raise SystemExit(
                "no --cases given and no training cache found at "
                "tmp/output/rl/_dataset_cache/train_cases.json; build it with "
                "`python code/agent/data/dataset.py --build` or pass --cases <file>")
        args.cases = resolved
        log(f"[rl.cases] --cases not set; using {resolved}")

    check_ctr_backend_for_reward_mode(args.reward_mode)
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

    # C4: resume (weights + step/case cursor) for the per-step cursor loop.
    if args.mode == "train" and args.auto_resume:
        rp = mn_mod.find_resume_point(out_dir, rank_dir, args.num_nodes)
        if rp is not None:
            args.resume_from = rp["adapter"]
            args.start_step = int(rp["start_step"])
            log(f"[rl.resume] RESUME rank={rank} from={rp['adapter']} "
                f"start_step={args.start_step} "
                f"case_offset={args.start_step * max(1, args.cases_per_step)}")
        else:
            log(f"[rl.resume] NO_RESUME_POINT rank={rank}: no adapter_stepNNN "
                f"shared by all {args.num_nodes} rank(s); fresh start")
    elif args.mode == "train" and args.resume_from:
        # C4: single-rank RESUME=1 passes --resume-from while AUTO_RESUME is
        # off; that IS a resume, so the old unconditional NO_RESUME line lied.
        log(f"[rl.resume] RESUME_FROM rank={rank} from={args.resume_from} "
            f"start_step={args.start_step} (auto-resume off)")
    elif args.mode == "train":
        log("[rl.resume] NO_RESUME (auto-resume off; a restart begins at "
            "step 0 / case 0)")
    if args.mode == "train":
        guard_resume(args, out_dir, rank_dir)
    requested_backend = args.rollout_backend
    hf_fallback_reason = ""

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
    policy: Optional[PlannerPolicy] = None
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
            policy = PlannerPolicy(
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
            elif args.mode == "train" and args.num_nodes > 1:
                # P1-4: ranks must start from byte-identical LoRA weights.
                mn_mod.log_adapter_fingerprint(
                    policy, out_dir, rank, args.num_nodes)

        if need_policy and args.rollout_backend == "vllm":
            usable_py, why = mn_mod.vllm_usable(args.vllm_venv)
            if not usable_py:
                log(f"[vllm] VLLM_UNAVAILABLE ({why}); falling back to "
                    f"--rollout-backend hf for this run")
                args.rollout_backend = "hf"
                hf_fallback_reason = f"vllm_unavailable: {why}"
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
            vllm_model = args.vllm_model or os.environ.get(
                "VLLM_MODEL", "/mnt/local/localcache00/qwen3vl8b")
            # B3: an explicit path is a request, not evidence that it exists.
            # A stale VLLM_MODEL (e.g. /tmp/qwen3vl8b from an older pod
            # image) used to skip this check and kill all 4 engines with
            # NO_VLLM_STOP (rc=6). Fall back to the policy's weight dir --
            # train_planner_policy_debug.sh already points QWEN_VL_DIR at whatever was
            # actually staged -- and make the fallback visible in the log.
            if not os.path.isdir(vllm_model):
                log(f"[vllm] VLLM_MODEL_FALLBACK requested={vllm_model!r} "
                    f"is not a directory; using policy.model_dir="
                    f"{policy.model_dir}")
                vllm_model = policy.model_dir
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
                    # M5: eager is a constructor argument of THIS engine only;
                    # the process env is left alone so a later respawn goes
                    # back to CUDA graphs.  vllm_eager=1 lands in every row.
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
                        shared=(vllm_device == policy_gpu),
                        # M5: eager for this attempt only. Later respawns go
                        # back to the CUDA-graph fast path (restart_eager), and
                        # only fall back to eager again if that fails.
                        enforce_eager=True, restart_eager=False)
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
                    hf_fallback_reason = (f"eager_retry_failed: "
                                          f"{type(e2).__name__}: {e2}")[:300]
            if vllm is not None:
                policy = VllmPolicy(policy, vllm)  # type: ignore[assignment]
                log(f"rollout= vllm port={args.vllm_port} "
                    f"device=cuda:{vllm_device} shared={vllm_device == policy_gpu} "
                    f"util={args.vllm_gpu_util} model={vllm_model} "
                    f"ready={t_ready:.1f}s warmup={t_warm:.1f}s")
                args.vllm_gpu_util_effective = vllm.guard.gpu_util
                if args.mode == "train":
                    # On-policy: before step s load the adapter saved after s-1.
                    adapter_sync = AdapterSync(
                        policy._policy, vllm, out_dir=rank_dir,
                        resume_from=args.resume_from, readonly=False,
                        start_step=args.start_step)

                    def _sync(step: int, _adapter=adapter_sync) -> float:
                        secs = float(_adapter(step) or 0.0)
                        _sync.last_detail = dict(_adapter.last_detail or {})
                        return secs

                    _sync.last_detail = {}
                    sync_fn = _sync
                    log(f"rollout= vllm sync=per-step (on-policy) "
                        f"adapter_dir={rank_dir}/adapter_stepNNN "
                        f"local_hotload_dir={adapter_sync.local_dir}")

        # F6: what actually runs, recorded on every step row.
        args.backend_info = {
            "vllm_backend_requested": requested_backend,
            "vllm_backend_used": args.rollout_backend,
            "hf_fallback": int(requested_backend == "vllm"
                               and args.rollout_backend != "vllm"),
        }
        if hf_fallback_reason:
            args.backend_info["hf_fallback_reason"] = hf_fallback_reason
        if vllm is not None:
            args.backend_info.update({
                "vllm_eager": int(bool(vllm.enforce_eager)),
                "vllm_gpu_util_requested": args.vllm_gpu_util,
                "vllm_gpu_util_effective": vllm.guard.gpu_util,
                "vllm_port": int(args.vllm_port),
                "vllm_max_num_seqs": int(os.environ.get("VLLM_MAX_NUM_SEQS", "40") or 40),
            })
        log(f"[rl.backend] {json.dumps(args.backend_info, ensure_ascii=False)}")
        if (args.backend_info["hf_fallback"] and args.mode == "train"
                and str(os.environ.get("RL_REQUIRE_VLLM", "0")).strip().lower()
                in ("1", "true", "yes", "on")):
            log(f"[rl.guard] NO_VLLM_STOP: RL_REQUIRE_VLLM=1 but the run fell "
                f"back to HF ({hf_fallback_reason}); refusing a ~4x slower "
                f"silent run")
            _write_stop_marker([out_dir, rank_dir], {
                "rank": rank, "reason": hf_fallback_reason, "rc": RC_NO_VLLM},
                name="NO_VLLM_STOP")
            return RC_NO_VLLM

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
                    detail = dict(_fed.last_detail or {})
                    if detail.get("skipped") and _base is not None:
                        # F2: a skipped round never calls sync_adapter, so the
                        # engine would sample step s with step s-2's adapter.
                        # Fall back to the ordinary per-step local sync so
                        # vLLM always holds the newest local weights. Keep the
                        # fedavg detail (skipped=1 stays visible to RunGuard)
                        # and add where the adapter actually came from.
                        secs += float(_base(step) or 0.0)
                        base_detail = dict(
                            getattr(_base, "last_detail", {}) or {})
                        detail["adapter_sync_seconds"] = base_detail.get(
                            "sync_seconds")
                        detail["adapter_sync_mode"] = base_detail.get("mode")
                        detail["adapter_sync_adapter"] = base_detail.get(
                            "adapter")
                        detail["fedavg_fallback_adapter_sync"] = 1
                        log(f"[multi-node] fedavg step={step} skipped; fell "
                            f"back to local adapter sync")
                    _sync_fed.last_detail = detail
                elif _base is not None:
                    secs = float(_base(step) or 0.0)
                    _sync_fed.last_detail = dict(
                        getattr(_base, "last_detail", {}) or {})
                else:
                    # B2: multi-node HF mode has no per-step AdapterSync, so a
                    # non-boundary step has nothing to report. Without this
                    # reset the daemon kept advertising the previous FedAvg
                    # round's detail ({"mode": "fedavg", ...}) on every step,
                    # so one skipped round tripped fedavg_skip x2 one step
                    # early and mislabelled all non-boundary rows.
                    _sync_fed.last_detail = {}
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
                    from code.agent.model.plan_rm import PlanRM
                    t_rm = time.time()
                    scorer = PlanRM(ckpt=args.plan_rm_ckpt)
                    warm = scorer.warmup()
                    engine.plan_rm = scorer
                    print(f"[rl.load] plan_rm_seconds={time.time() - t_rm:.1f} "
                          f"ckpt={os.path.relpath(scorer.ckpt, REPO_ROOT)} "
                          f"device={scorer.device} "
                          f"warmup={warm}s", flush=True)
                else:
                    # 20261201: image path -- prove the relevance gate can
                    # judge BEFORE step 0 (raises in the default fail mode).
                    probe = sched_mod.relevance_readiness_probe()
                    bi = getattr(args, "backend_info", None)
                    if isinstance(bi, dict):
                        bi["rel_gate_probe_active"] = probe.get(
                            "rel_gate_active")
                        bi["rel_gate_on_error"] = probe.get(
                            "rel_gate_on_error")
                    # 20261202: same for the CTR scorer (big2 default or
                    # SCORE_CTR_BACKEND=v3 bundle + OCR): a missing bundle /
                    # bad backend value must stop the run before step 0,
                    # not after `patience` steps of -25 infra rewards.
                    cprobe = score_carousel.ctr_readiness_probe(
                        device=args.ctr_device)
                    if isinstance(bi, dict):
                        bi["ctr_backend"] = cprobe.get("ctr_backend")
                        bi["ctr_model"] = cprobe.get("ctr_model")
                        bi["ctr_probe_seconds"] = cprobe.get(
                            "ctr_probe_seconds")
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
                        if args.num_nodes > 1:
                            bar = mn_mod.start_barrier(
                                out_dir, rank, args.num_nodes,
                                timeout=float(os.environ.get(
                                    "RL_START_BARRIER_TIMEOUT", "2400")))
                            args.backend_info.update(bar)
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
                              ensure_ascii=False, indent=2, default=str)
                # F3: a guard stop (DEGENERATE_STOP / INFRA_STOP) is a failed
                # run, never rc=0 -> ALL_DONE.
                rc = int(getattr(args, "stop_rc", 0) or 0)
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