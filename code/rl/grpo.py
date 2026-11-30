#!/usr/bin/env python3
"""GRPO main loop: sample G plans -> render -> CTR reward -> group-relative
advantage -> PPO-clip update of the LoRA adapter.

One "step" processes every selected case once.  For each case the G completions
form a group; rewards are standardized inside the group:

    adv_i = (r_i - mean(r)) / (std(r) + 1e-6)

Only LoRA parameters receive gradients.  There is no KL term by default
(--kl-coef 0); the code keeps the option for later experiments.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

AGENT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "code", "agent")
if AGENT_DIR not in sys.path:
    sys.path.insert(0, AGENT_DIR)

try:  # script mode (python code/rl/grpo.py) vs package mode
    from .policy import Policy
    from .rollout import RolloutEngine
except ImportError:  # pragma: no cover
    from policy import Policy
    from rollout import RolloutEngine

try:
    import planner
except ImportError:  # planner is loaded by policy/rollout already
    planner = None


def gpu_stats() -> Dict[int, Dict[str, float]]:
    """{index: {util, mem_used, mem_total}} from nvidia-smi; {} on failure."""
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


def parse_plan(text: str, candidates: List[Dict[str, Any]]):
    """(plan, errors); reuses planner's tolerant JSON extraction/validation."""
    obj = planner.extract_json_object(text)
    return planner.validate_plan(obj, candidates)


def group_advantages(rewards: List[float]) -> List[float]:
    import numpy as np

    r = np.asarray(rewards, dtype=np.float64)
    if r.size == 0:
        return []
    std = float(r.std())
    mean = float(r.mean())
    return [float((x - mean) / (std + 1e-6)) for x in r]


class GRPOTrainer:
    def __init__(self, policy: Policy, rollout: RolloutEngine, out_dir: str,
                 lr: float = 1e-6, eps: float = 0.2, kl_coef: float = 0.0,
                 max_grad_norm: float = 1.0):
        self.policy = policy
        self.rollout = rollout
        self.out_dir = out_dir
        self.lr = float(lr)
        self.eps = float(eps)
        self.kl_coef = float(kl_coef)
        self.ref_kl = (
            str(os.environ.get("RL_REF_KL", "0")).strip().lower()
            in ("1", "true", "yes", "on")
        )
        self._current_ref_lp = None
        self.max_grad_norm = float(max_grad_norm)
        os.makedirs(out_dir, exist_ok=True)
        params = policy.trainable_parameters()
        if not params:
            raise RuntimeError("no trainable parameters (LoRA not attached?)")
        self.params = params
        self.optimizer = policy.torch.optim.AdamW(params, lr=self.lr)

    # ------------------------------------------------------------------
    def _plan_loss(self, new_lp, old_lp, adv, total_tokens: int,
                   loss_scale: float):
        """PPO-clip objective for one completion (with optional ref-model KL)."""
        import torch

        ref_lp = getattr(self, "_current_ref_lp", None)
        n = min(int(new_lp.shape[0]), int(old_lp.shape[0]))
        if ref_lp is not None:
            n = min(n, int(ref_lp.shape[0]))
        if n == 0:
            return None, None
        new_lp = new_lp[:n]
        old_lp = old_lp[:n]
        ratio = torch.exp((new_lp - old_lp).clamp(-20.0, 20.0))
        a = float(adv)
        surr1 = ratio * a
        surr2 = torch.clamp(ratio, 1.0 - self.eps, 1.0 + self.eps) * a
        per_token = -torch.min(surr1, surr2)
        if self.kl_coef:
            anchor = ref_lp[:n] if ref_lp is not None else old_lp
            logr = (anchor - new_lp).clamp(-20.0, 20.0)
            per_token = per_token + self.kl_coef * (torch.exp(logr) - logr - 1.0)
        loss_i = per_token.sum() * (loss_scale / float(total_tokens))
        return loss_i, float(ratio.mean().detach().item())

    def _case_loss(self, sample_bundle: Dict[str, Any],
                   rewards: List[float], parse_ok: List[bool],
                   loss_scale: float) -> Dict[str, Any]:
        """Accumulate gradients for one case group; returns debug stats."""
        import torch

        # Poison-case bundles (scheduler._sample_group's except-branch) carry
        # no "inputs" key and all-empty token_ids; a bare ``sample_bundle["inputs"]``
        # used to raise KeyError here and crash the whole step (F4), which also
        # meant the bad-case blacklist write (run after run_step returns) never
        # ran.  Treat this as a fully skipped case: zero loss, zero advantages,
        # no backward -- the step survives and the caller still gets a chance
        # to blacklist the case.
        if "inputs" not in sample_bundle or not any(
                s.get("token_ids") for s in sample_bundle.get("samples", [])):
            return {
                "loss": 0.0,
                "advantages": [0.0] * len(rewards),
                "ratio_mean": 0.0,
                "tokens": 0,
                "skipped": len(rewards),
                "logprob_seconds": 0.0,
            }

        inputs = sample_bundle["inputs"]
        samples = sample_bundle["samples"]
        advs = group_advantages(rewards)
        lengths = [max(1, len(s["token_ids"])) for s in samples]
        total_tokens = max(1, sum(lengths))
        loss_val = 0.0
        ratio_means: List[float] = []
        skipped = 0
        nonfinite = 0
        logprob_seconds = 0.0

        batched = (bool(getattr(self.policy, "logprob_batch", False))
                   and hasattr(self.policy, "completion_logprobs_batch")
                   and len(samples) > 1)
        use_ref_kl = bool(self.kl_coef and self.ref_kl)
        ref_lps = None
        if use_ref_kl and batched and hasattr(self.policy, "ref_completion_logprobs_batch"):
            t_ref = time.time()
            ref_lps = self.policy.ref_completion_logprobs_batch(
                inputs, [s["token_ids"] for s in samples])
            logprob_seconds += time.time() - t_ref

        self.policy.train()
        prompt_len = int(inputs["input_ids"].shape[1])
        if hasattr(self.policy, "log_mem"):
            self.policy.log_mem(
                "case_loss_start", completions=len(samples),
                prompt_len=prompt_len,
                maxlen=max((len(s["token_ids"]) for s in samples), default=0),
                total_tokens=total_tokens)
        if batched:
            t_lp = time.time()
            new_lps = self.policy.completion_logprobs_batch(
                inputs, [s["token_ids"] for s in samples])
            logprob_seconds += time.time() - t_lp
            terms = []
            try:
                for idx_s, (s, adv, new_lp) in enumerate(zip(samples, advs, new_lps)):
                    if not s["token_ids"]:
                        skipped += 1
                        continue
                    old_lp = torch.tensor(s["old_logprobs"], dtype=torch.float32,
                                          device=self.policy.device)
                    self._current_ref_lp = (
                        ref_lps[idx_s] if ref_lps is not None else None
                    )
                    loss_i, rm = self._plan_loss(new_lp, old_lp, adv,
                                                 total_tokens, loss_scale)
                    if loss_i is None:
                        skipped += 1
                        continue
                    lv = float(loss_i.detach().item())
                    if not math.isfinite(lv):
                        # F4: one NaN completion must not poison the whole
                        # case's backward; the step-level guard
                        # (scheduler.apply_update) is the backstop for NaN
                        # that only shows up in the gradients.
                        skipped += 1
                        nonfinite += 1
                        continue
                    terms.append(loss_i)
                    loss_val += lv
                    ratio_means.append(rm)
            finally:
                self._current_ref_lp = None
            if terms:
                # Same sum-of-per-completion losses, one backward for the batch.
                torch.autograd.backward(sum(terms))
            del terms, new_lps, ref_lps
            if hasattr(self.policy, "log_mem"):
                self.policy.log_mem("case_loss_backward_done")
        else:
            t_lp = time.time()
            try:
                for s, adv in zip(samples, advs):
                    ids = s["token_ids"]
                    if not ids:
                        skipped += 1
                        continue
                    old_lp = torch.tensor(s["old_logprobs"], dtype=torch.float32,
                                          device=self.policy.device)
                    if use_ref_kl and hasattr(self.policy, "ref_completion_logprobs"):
                        self._current_ref_lp = self.policy.ref_completion_logprobs(
                            inputs, ids)
                    else:
                        self._current_ref_lp = None
                    new_lp = self.policy.completion_logprobs(inputs, ids)
                    loss_i, rm = self._plan_loss(new_lp, old_lp, adv,
                                                 total_tokens, loss_scale)
                    if loss_i is None:
                        skipped += 1
                        continue
                    lv = float(loss_i.detach().item())
                    if not math.isfinite(lv):
                        skipped += 1
                        nonfinite += 1
                        del new_lp, loss_i
                        continue
                    loss_i.backward()
                    loss_val += lv
                    ratio_means.append(rm)
                    del new_lp, loss_i
            finally:
                self._current_ref_lp = None
            logprob_seconds += time.time() - t_lp
            if hasattr(self.policy, "log_mem"):
                self.policy.log_mem("case_loss_backward_done")

        if not torch.isfinite(torch.tensor(loss_val)):
            loss_val = float("nan")
        return {
            "loss": loss_val,
            "advantages": advs,
            "ratio_mean": (sum(ratio_means) / len(ratio_means)) if ratio_means else 0.0,
            "tokens": total_tokens,
            "skipped": skipped,
            "nonfinite_terms": nonfinite,
            "logprob_seconds": round(logprob_seconds, 3),
        }

    # ------------------------------------------------------------------
    def run_step(self, step: int, cases: List[Dict[str, Any]],
                 group_size: int, imgs_per_plan: int,
                 temperature: float = 1.0, top_p: float = 0.95,
                 seed: Optional[int] = None) -> Dict[str, Any]:
        import torch

        t_step = time.time()
        stats = {
            "step": step, "cases": len(cases), "group_size": group_size,
            "rewards": [], "advantages": [], "parse_ok": [],
            "gen_seconds": 0.0, "flux_seconds": 0.0, "ctr_seconds": 0.0,
            "policy_logprob_seconds": 0.0,
            "tokens": 0, "loss": 0.0, "ratio_mean": [],
        }
        sample_rows: List[Dict[str, Any]] = []
        # Loss is normalized per case group and averaged over cases.
        loss_scale = 1.0 / max(1, len(cases))

        for ci, case in enumerate(cases):
            cid = str(case.get("carousel_id"))
            t_gen = time.time()
            bundle = self.policy.sample(
                case, group_size=group_size, temperature=temperature,
                top_p=top_p, seed=(None if seed is None else seed + ci))
            stats["gen_seconds"] += time.time() - t_gen

            rewards: List[float] = []
            plan_oks: List[bool] = []
            for g, s in enumerate(bundle["samples"]):
                plan, errs = parse_plan(s["text"], bundle["candidates"])
                ok = plan is not None
                plan_oks.append(ok)
                if plan is not None:
                    rec = self.rollout.run_plan(
                        case, plan, step=step, plan_idx=g,
                        imgs_per_plan=imgs_per_plan)
                else:
                    rec = {
                        "case_id": cid, "step": step, "plan_idx": g,
                        "plan_text": "", "images": [], "rewards": [],
                        "errors": ["parse_fail: " + "; ".join(errs)[:500]],
                        "reward": 0.0, "score": None,
                        "flux_seconds": 0.0, "ctr_seconds": 0.0,
                        "parse_fail": True,
                    }
                rewards.append(float(rec["reward"]))
                stats["flux_seconds"] += float(rec.get("flux_seconds") or 0.0)
                stats["ctr_seconds"] += float(rec.get("ctr_seconds") or 0.0)
                row = dict(rec)
                row.update({
                    "plan_ok": ok,
                    "plan_errors": errs[:10],
                    "completion": s["text"][:4000],
                    "tokens": len(s["token_ids"]),
                    "old_logprob_sum": round(float(sum(s["old_logprobs"])), 4),
                    "gen_seconds": s.get("gen_seconds"),
                })
                sample_rows.append(row)

            stats["rewards"].extend(rewards)
            stats["parse_ok"].extend(plan_oks)
            advs = group_advantages(rewards)
            stats["advantages"].extend(advs)

            try:
                res = self._case_loss(bundle, rewards, plan_oks, loss_scale)
            except torch.OutOfMemoryError:
                if hasattr(self.policy, "log_mem"):
                    self.policy.log_mem(
                        "OOM case", case=cid,
                        completions=len(bundle["samples"]),
                        prompt_len=int(bundle["inputs"]["input_ids"].shape[1]),
                        maxlen=max((len(s["token_ids"])
                                    for s in bundle["samples"]), default=0),
                        total_tokens=sum(len(s["token_ids"])
                                         for s in bundle["samples"]))
                raise
            stats["tokens"] += res["tokens"]
            stats["loss"] += res["loss"]
            stats["policy_logprob_seconds"] += res.get("logprob_seconds", 0.0)
            stats["ratio_mean"].append(res["ratio_mean"])
            del bundle
            torch.cuda.empty_cache()

        if self.params:
            torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        rews = stats["rewards"]
        advs = stats["advantages"]
        stats["mean_reward"] = sum(rews) / len(rews) if rews else 0.0
        if len(rews) > 1:
            mu = stats["mean_reward"]
            stats["std_reward"] = (sum((r - mu) ** 2 for r in rews) / len(rews)) ** 0.5
        else:
            stats["std_reward"] = 0.0
        stats["adv_spread"] = (max(advs) - min(advs)) if advs else 0.0
        stats["parse_fail_rate"] = (
            sum(1 for x in stats["parse_ok"] if not x) / len(stats["parse_ok"])
            if stats["parse_ok"] else 0.0)
        stats["ratio_mean"] = (
            sum(stats["ratio_mean"]) / len(stats["ratio_mean"])
            if stats["ratio_mean"] else 0.0)
        gpus = gpu_stats()
        stats["sm_util_gpu0"] = gpus.get(0, {}).get("util", -1.0)
        stats["sm_util_gpu1"] = gpus.get(1, {}).get("util", -1.0)
        stats["mem_gpu0"] = gpus.get(0, {}).get("mem_used", -1.0)
        stats["mem_gpu1"] = gpus.get(1, {}).get("mem_used", -1.0)
        stats["step_seconds"] = round(time.time() - t_step, 2)

        with open(os.path.join(self.out_dir, "samples.jsonl"), "a",
                  encoding="utf-8") as f:
            for row in sample_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        clean = {k: v for k, v in stats.items()
                 if k not in ("rewards", "advantages", "parse_ok")}
        clean["rewards"] = [round(x, 4) for x in rews]
        with open(os.path.join(self.out_dir, "step_metrics.jsonl"), "a",
                  encoding="utf-8") as f:
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")
        return clean

    # ------------------------------------------------------------------
    @staticmethod
    def format_metrics(m: Dict[str, Any]) -> str:
        return (
            "step={step} mean_reward={mean_reward:.4f} std_reward={std_reward:.4f} "
            "adv_spread={adv_spread:.3f} parse_fail_rate={parse_fail_rate:.2f} "
            "loss={loss:.6f} lr={lr:.1e} ratio_mean={ratio_mean:.4f} "
            "tokens={tokens} gen_seconds={gen_seconds:.1f} "
            "policy_logprob_seconds={policy_logprob_seconds:.1f} "
            "flux_seconds={flux_seconds:.1f} ctr_seconds={ctr_seconds:.1f} "
            "sm_util_gpu0={sm_util_gpu0:.0f} sm_util_gpu1={sm_util_gpu1:.0f} "
            "mem_gpu0={mem_gpu0:.0f}MiB mem_gpu1={mem_gpu1:.0f}MiB "
            "step_seconds={step_seconds:.1f}"
        ).format(**m)


def run(policy: Policy, rollout: RolloutEngine, cases: List[Dict[str, Any]],
        out_dir: str, max_steps: int, group_size: int, imgs_per_plan: int,
        lr: float = 1e-6, eps: float = 0.2, kl_coef: float = 0.0,
        temperature: float = 1.0, top_p: float = 0.95,
        save_every: int = 1, seed: Optional[int] = None,
        sync_fn: Optional[Any] = None) -> List[Dict[str, Any]]:
    """Serial GRPO loop; ``sync_fn(step)`` runs before each step (rollout
    weight refresh) and is reported as ``sync_seconds`` on the step row."""
    trainer = GRPOTrainer(policy, rollout, out_dir, lr=lr, eps=eps,
                          kl_coef=kl_coef)
    history: List[Dict[str, Any]] = []
    for step in range(int(max_steps)):
        norm_before = policy.lora_norm()
        sync_seconds = 0.0
        sync_detail: Dict[str, Any] = {}
        if sync_fn is not None:
            sync_seconds = float(sync_fn(step) or 0.0)
            sync_detail = dict(getattr(sync_fn, "last_detail", {}) or {})
        t0 = time.time()
        m = trainer.run_step(step, cases, group_size, imgs_per_plan,
                             temperature=temperature, top_p=top_p,
                             seed=(None if seed is None else seed + 1000 * step))
        m["sync_seconds"] = round(sync_seconds, 2)
        if sync_detail:
            m["vllm_sync_seconds"] = sync_detail.get("sync_seconds")
            m["vllm_adapter_load_seconds"] = sync_detail.get("load_seconds")
            m["vllm_adapter"] = sync_detail.get("adapter")
            m["vllm_adapter_mode"] = sync_detail.get("mode")
        norm_after = policy.lora_norm()
        m["lora_norm_before"] = round(norm_before, 9)
        m["lora_norm_after"] = round(norm_after, 9)
        m["lora_norm_delta"] = round(norm_after - norm_before, 9)
        m["lr"] = lr
        m["wall_seconds"] = round(time.time() - t0, 2)
        # step_metrics.jsonl was written inside run_step; refresh its last
        # line so the LoRA-norm / wall-time fields are persisted too.
        metrics_path = os.path.join(out_dir, "step_metrics.jsonl")
        with open(metrics_path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        if lines:
            lines[-1] = json.dumps(m, ensure_ascii=False)
            with open(metrics_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        history.append(m)
        print("[rl.grpo] " + GRPOTrainer.format_metrics(m), flush=True)
        print(f"[rl.grpo] lora_norm {norm_before:.9f} -> {norm_after:.9f} "
              f"(delta {norm_after - norm_before:+.9f})", flush=True)
        if save_every and (step + 1) % int(save_every) == 0:
            policy.save_adapter(os.path.join(out_dir, f"adapter_step{step:03d}"))
    return history