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


def penalized_advantages(rewards: List[float],
                         penalties: Optional[List[float]] = None,
                         mask: Optional[List[bool]] = None) -> List[float]:
    """Group-normalized advantages minus a per-sample ABSOLUTE penalty.

    20261201 review P0-1: inside a group, a failed sample sits only ~0.26σ
    below the mean when one legit plan survives, and an all-failed group has
    advantage 0 for every sample (no gradient against the collapse).  The
    penalty is added AFTER normalization, so it is not normalized away:
    every failed sample gets at least ``-penalty`` (σ units) and an all-failed
    group still pushes every one of its completions down.  ``penalties=None``
    (or all zeros) is exactly ``group_advantages``.
    """
    # 20261201 round3 P1-A: ``mask[i] is False`` = infrastructure failure
    # (FLUX/relevance down): advantage 0, no penalty, and the sample does
    # not enter the group mean/std -- the other samples see exactly the
    # group they would have formed without it.
    n = len(rewards)
    keep = [i for i in range(n) if mask is None or i >= len(mask) or mask[i]]
    base = group_advantages([rewards[i] for i in keep])
    advs = [0.0] * n
    for j, i in enumerate(keep):
        pen = float(penalties[i]) if penalties and i < len(penalties) else 0.0
        advs[i] = base[j] - pen
    return advs


def _dual_clip_c(behaviour: bool) -> Optional[float]:
    """Dual-clip constant: RL_DUAL_CLIP_C if set (0 = off), else 3.0 under
    the behaviour-policy clip and off otherwise (plan-ctr unchanged)."""
    raw = os.environ.get("RL_DUAL_CLIP_C")
    if raw not in (None, ""):
        try:
            c = float(raw)
        except ValueError:
            c = 3.0
        return c if c > 1.0 else None
    return 3.0 if behaviour else None


def _ratio_summary(obs) -> Dict[str, Any]:
    """p99/max of the behaviour ratio over one case's tokens (empty if none)."""
    if not obs:
        return {}
    import torch
    r = torch.cat([o.reshape(-1) for o in obs])
    if r.numel() == 0:
        return {}
    return {"behavior_ratio_p99": float(torch.quantile(r, 0.99).item()),
            "behavior_ratio_max": float(r.max().item())}


def _env_flag3(name: str, default: str = "auto") -> str:
    raw = str(os.environ.get(name, default)).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return "on"
    if raw in ("0", "false", "no", "off"):
        return "off"
    return "auto"


def lr_decay_horizon(total_steps: int) -> int:
    """round4: decay horizon = total_steps unless explicitly forced."""
    try:
        env = int(float(os.environ.get("RL_LR_DECAY_STEPS", 0) or 0))
    except (TypeError, ValueError):
        env = 0
    force = str(os.environ.get("RL_LR_DECAY_STEPS_FORCE", "0")).strip().lower() \
        in ("1", "true", "yes", "on")
    total = int(total_steps or 0)
    if env > 0 and (force or total <= 0):
        return env
    return total


def lr_at(step: int, base_lr: float, total_steps: int) -> float:
    """20261201 review P0-2: optional warmup + decay (default: constant).

    RL_LR_WARMUP_STEPS (0)        linear warmup from base_lr/warmup to base_lr
    RL_LR_DECAY (none)            none | linear | cosine, after warmup
    RL_LR_DECAY_STEPS (0)         decay horizon.  round4: the horizon is
                                  ``total_steps`` (max_steps) whenever that is
                                  known; RL_LR_DECAY_STEPS is only used when
                                  total_steps is 0, or with
                                  RL_LR_DECAY_STEPS_FORCE=1 (a copied smoke
                                  value of 50 left a 300-step run at the floor
                                  LR for 250 steps)
    RL_LR_MIN_RATIO (0.1)         floor as a fraction of base_lr
    With every variable unset this returns ``base_lr`` for every step.
    """
    def _i(k: str, d: int) -> int:
        try:
            return int(float(os.environ.get(k, d)))
        except (TypeError, ValueError):
            return d

    def _f(k: str, d: float) -> float:
        try:
            return float(os.environ.get(k, d))
        except (TypeError, ValueError):
            return d
    base = float(base_lr)
    warm = max(0, _i("RL_LR_WARMUP_STEPS", 0))
    mode = str(os.environ.get("RL_LR_DECAY", "none")).strip().lower()
    step = max(0, int(step))
    if warm and step < warm:
        return base * float(step + 1) / float(warm)
    if mode not in ("linear", "cosine"):
        return base
    horizon = lr_decay_horizon(total_steps)
    span = max(1, horizon - warm)
    t = min(1.0, max(0.0, float(step - warm) / float(span)))
    floor = min(1.0, max(0.0, _f("RL_LR_MIN_RATIO", 0.1)))
    if mode == "linear":
        frac = 1.0 - t
    else:
        frac = 0.5 * (1.0 + math.cos(math.pi * t))
    return base * (floor + (1.0 - floor) * frac)


def adapt_kl_coef(coef: float, kl: Optional[float]) -> float:
    """20261201 review P0-2: adaptive KL coefficient (default: off).

    RL_KL_TARGET (0 = off)   per-token KL target; above 1.5x target the
                             coefficient doubles, below target/1.5 it halves
    RL_KL_COEF_MIN (0.01)    lower bound; also the start value when coef=0
    RL_KL_COEF_MAX (1.0)     upper bound
    """
    try:
        target = float(os.environ.get("RL_KL_TARGET", "0") or 0.0)
    except ValueError:
        target = 0.0
    if target <= 0.0 or kl is None:
        return float(coef)
    try:
        lo = float(os.environ.get("RL_KL_COEF_MIN", "0.01"))
        hi = float(os.environ.get("RL_KL_COEF_MAX", "1.0"))
        kl = float(kl)
    except (TypeError, ValueError):
        return float(coef)
    if not math.isfinite(kl):
        return float(coef)
    c = max(lo, float(coef))
    if kl > 1.5 * target:
        c = c * 2.0
    elif kl < target / 1.5:
        c = c / 2.0
    return min(hi, max(lo, c))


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
        # P1-3: old_lp came from vLLM while new_lp was computed in train mode
        # (LoRA dropout), so even the first update had ratio != 1.  Recomputing
        # old_lp with HF in eval/no_grad makes the first ratio exactly 1; the
        # vLLM/HF difference then only enters as a detached truncated
        # importance weight (TIS) on the per-token loss.
        self.recompute_old_lp = str(
            os.environ.get("RL_RECOMPUTE_OLD_LP", "1")).strip().lower() not in (
                "0", "false", "no", "off")
        self.tis_cap = float(os.environ.get("RL_TIS_CAP", "2.0"))
        # P0-1: the TIS weight itself, separable from the old_lp recompute
        # (``RL_TIS=0`` keeps the eval/no_grad recompute -> ratio == 1 but
        # leaves the per-token loss unweighted).
        self.use_tis = str(
            os.environ.get("RL_TIS", "1")).strip().lower() not in (
                "0", "false", "no", "off")
        self._last_mismatch_kl = 0.0
        self._last_tis_clip_frac = 0.0
        self._last_tis_tokens = 0
        # 20261201 review P0-2: with old_lp recomputed on the current weights
        # and one optimizer step per batch, ratio == 1 and PPO clip never
        # fires -- the trust region is gone.  RL_BEHAVIOR_CLIP clips the
        # ratio against the BEHAVIOUR policy that actually sampled the tokens
        # (vLLM, one step stale): R = pi_theta / pi_vLLM.  That is the classic
        # PPO trust region; it subsumes the TIS correction (R already carries
        # p_HF/p_vLLM), so TIS weighting is not applied on top.  Default
        # ``auto`` = on for the image path (rollout.plan_rm is None), off for
        # plan-RM so the plan-ctr line is unchanged.
        _bc = _env_flag3("RL_BEHAVIOR_CLIP", "auto")
        self.behavior_clip = (_bc == "on" or (
            _bc == "auto" and getattr(rollout, "plan_rm", None) is None
            and rollout is not None))
        try:
            self.behavior_eps = float(os.environ.get(
                "RL_BEHAVIOR_CLIP_EPS", "") or self.eps)
        except ValueError:
            self.behavior_eps = self.eps
        self._last_clip_tokens = 0
        self._last_clipped = 0
        params = policy.trainable_parameters()
        if not params:
            raise RuntimeError("no trainable parameters (LoRA not attached?)")
        self.params = params
        self.optimizer = policy.torch.optim.AdamW(params, lr=self.lr)
        # P1-4: FedAvg drops the AdamW moments after it swaps in merged weights.
        try:
            try:
                from . import multinode as _mn
            except ImportError:
                import multinode as _mn
            _mn.register_optimizer(self.optimizer)
        except Exception as e:  # noqa: BLE001 - never block training on this
            print(f"[rl.grpo] optimizer registry unavailable: {e!r}", flush=True)

    # ------------------------------------------------------------------
    def set_step_lr(self, step: int, total_steps: int) -> float:
        """Apply ``lr_at`` to every param group; returns the lr in use."""
        lr = lr_at(step, self.lr, total_steps)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        return lr

    def train_state(self, step: int) -> Dict[str, Any]:
        """Optimizer + schedule + RNG state for a resumable checkpoint."""
        import random
        torch = self.policy.torch
        rng: Dict[str, Any] = {"python": random.getstate(),
                               "torch": torch.get_rng_state()}
        try:
            import numpy as np
            rng["numpy"] = np.random.get_state()
        except Exception:  # noqa: BLE001
            pass
        try:
            if torch.cuda.is_available():
                rng["cuda"] = torch.cuda.get_rng_state_all()
        except Exception:  # noqa: BLE001
            pass
        return {"version": 1, "step": int(step),
                "optimizer": self.optimizer.state_dict(),
                "sched": {"base_lr": self.lr,
                          "lr": self.optimizer.param_groups[0]["lr"],
                          "kl_coef": self.kl_coef,
                          "env": {k: os.environ.get(k) for k in (
                              "RL_LR_WARMUP_STEPS", "RL_LR_DECAY",
                              "RL_LR_DECAY_STEPS", "RL_LR_MIN_RATIO",
                              "RL_KL_TARGET")}},
                "rng": rng}

    def save_train_state(self, out_dir: str, step: int) -> str:
        torch = self.policy.torch
        path = os.path.join(out_dir, "train_state.pt")
        tmp = path + ".tmp"
        torch.save(self.train_state(step), tmp)
        os.replace(tmp, path)
        return path

    def load_train_state(self, path: str) -> Dict[str, Any]:
        """Restore optimizer / kl_coef / RNG from ``save_train_state``."""
        import random
        torch = self.policy.torch
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.optimizer.load_state_dict(st["optimizer"])
        sched = st.get("sched") or {}
        if sched.get("kl_coef") is not None:
            self.kl_coef = float(sched["kl_coef"])
        rng = st.get("rng") or {}
        try:
            if "python" in rng:
                random.setstate(rng["python"])
            if "torch" in rng:
                torch.set_rng_state(rng["torch"])
            if "numpy" in rng:
                import numpy as np
                np.random.set_state(rng["numpy"])
            if "cuda" in rng and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng["cuda"])
        except Exception as e:  # noqa: BLE001 - RNG is best effort
            print(f"[rl.grpo] rng restore partial: {e!r}", flush=True)
        return st

    def _plan_loss(self, new_lp, old_lp, adv, total_tokens: int,
                   loss_scale: float, tis=None):
        """PPO-clip objective for one completion (optional ref-model KL/TIS)."""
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
        eps = float(getattr(self, "_cur_eps", None) or self.eps)
        surr1 = ratio * a
        surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * a
        obj = torch.min(surr1, surr2)
        # 20261201 round3 P0-A: dual-clip.  For a<0 the PPO min() leaves the
        # weight R unbounded (R=148 on one mis-paired token dominated the whole
        # step); bound the objective below by c*a, so a negative-advantage
        # token's gradient weight is at most c.  Active with the behaviour
        # clip (default c=3) or when RL_DUAL_CLIP_C is set explicitly.
        dual_c = getattr(self, "_cur_dual_c", None)
        if dual_c and a < 0:
            obj = torch.max(obj, torch.full_like(obj, float(dual_c) * a))
        per_token = -obj
        with torch.no_grad():
            r_d = ratio.detach()
            if a > 0:
                n_clip = int((r_d > 1.0 + eps).sum().item())
            elif a < 0:
                n_clip = int((r_d < 1.0 - eps).sum().item())
                if dual_c:
                    n_clip += int((r_d > float(dual_c)).sum().item())
            else:
                n_clip = 0
            if getattr(self, "_cur_dual_c", None) is not None or getattr(
                    self, "_cur_eps", None) is not None:
                # behaviour-ratio distribution (all tokens, any sign of a)
                _obs = getattr(self, "_ratio_obs", None)
                if _obs is not None:
                    _obs.append(r_d.float().cpu())
        self._last_clipped = int(getattr(self, "_last_clipped", 0)) + n_clip
        self._last_clip_tokens = int(getattr(self, "_last_clip_tokens", 0)) + int(n)
        if tis is not None:
            # P1-3: detached truncated importance weight; no gradient flows
            # through the vLLM/HF logprob ratio.
            per_token = per_token * tis[:n].to(per_token.device).float()
        if self.kl_coef:
            anchor = ref_lp[:n] if ref_lp is not None else old_lp
            logr = (anchor - new_lp).clamp(-20.0, 20.0)
            per_token = per_token + self.kl_coef * (torch.exp(logr) - logr - 1.0)
        loss_i = per_token.sum() * (loss_scale / float(total_tokens))
        return loss_i, float(ratio.mean().detach().item())

    def _olds_and_tis(self, sample: Dict[str, Any], hf_old_lp):
        """(old_lp for the ratio, detached TIS weights, log-ratio).

        ``hf_old_lp`` is the HF eval-mode recomputation of the same tokens; if
        it is missing (switch off, fake policy in tests) the vLLM values are
        used exactly as before.  The sample came from vLLM (q) while the
        trainer is HF (p), so the TIS weight is p/q = exp(log p_HF - log p_vLLM)
        (Yao et al.: min(pi_train/pi_sampler, C)).  The returned ``log_ratio``
        is that same log(p_HF) - log(p_vLLM); the caller reports the mismatch
        as its negation, mean(log p_vLLM - log p_HF), i.e. the k1 estimate of
        KL(q||p).
        """
        import torch

        vllm_lp = torch.tensor(sample["old_logprobs"], dtype=torch.float32,
                               device=self.policy.device)
        if hf_old_lp is None:
            return vllm_lp, None, None
        hf = hf_old_lp.detach().to(vllm_lp.device).float()
        n = min(int(vllm_lp.shape[0]), int(hf.shape[0]))
        if n == 0:
            return vllm_lp, None, None
        log_w = (hf[:n] - vllm_lp[:n]).clamp(-20.0, 20.0)
        tis = None
        if self.use_tis:
            tis = torch.exp(log_w).clamp(max=max(1.0, float(self.tis_cap)))
            tis = tis.detach()
        return hf[:n], tis, log_w.detach()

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
            self._last_mismatch_kl = 0.0
            self._last_tis_clip_frac = 0.0
            self._last_tis_tokens = 0
            return {
                "loss": 0.0,
                "advantages": [0.0] * len(rewards),
                "ratio_mean": 0.0,
                "tokens": 0,
                "skipped": len(rewards),
                "nonfinite_terms": 0,
                "logprob_seconds": 0.0,
                "mismatch_kl": 0.0,
                "tis_clip_frac": 0.0,
                "tis_tokens": 0,
            }

        inputs = sample_bundle["inputs"]
        samples = sample_bundle["samples"]
        # 20261201 review P0-1: scheduler attaches per-sample absolute
        # failure penalties on the image path (empty/None elsewhere).
        adv_mask = sample_bundle.get("_adv_mask")
        advs = penalized_advantages(rewards,
                                    sample_bundle.get("_adv_penalty"),
                                    adv_mask)
        self._last_clipped = 0
        self._last_clip_tokens = 0
        self._ratio_obs = []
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

        # P1-3: recompute old_lp with the trainer itself (eval + no_grad) before
        # switching to train mode.  On the first update this makes ratio == 1
        # and the residual vLLM/HF gap becomes a detached TIS weight.
        hf_old_lps = None
        mismatch_sum = 0.0
        clip_sum = 0.0
        tis_tokens = 0
        # 20261201: per-completion mismatch_kl so the step can report a p95
        # (the token-weighted mean hides a few badly mis-paired samples).
        mk_samples: List[float] = []
        can_recompute = (
            bool(getattr(self, "recompute_old_lp", False))
            and hasattr(self.policy, "eval")
            and hasattr(self.policy, "completion_logprobs"))
        if can_recompute:
            self.policy.eval()
            t_old = time.time()
            try:
                with torch.no_grad():
                    if batched:
                        hf_old_lps = self.policy.completion_logprobs_batch(
                            inputs, [s["token_ids"] for s in samples])
                    else:
                        hf_old_lps = [
                            (self.policy.completion_logprobs(
                                inputs, s["token_ids"]) if s["token_ids"] else None)
                            for s in samples]
            except Exception as e:  # noqa: BLE001 - degrade to the old path
                hf_old_lps = None
                print(f"[rl.grpo] old_lp recompute failed ({e!r}); using vLLM "
                      f"logprobs", flush=True)
            logprob_seconds += time.time() - t_old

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
                    if not s["token_ids"] or (adv_mask is not None
                                              and idx_s < len(adv_mask)
                                              and not adv_mask[idx_s]):
                        skipped += 1
                        continue
                    hf_old = (hf_old_lps[idx_s]
                              if hf_old_lps is not None
                              and idx_s < len(hf_old_lps) else None)
                    old_lp, tis, log_w = self._olds_and_tis(s, hf_old)
                    if getattr(self, "behavior_clip", False) and log_w is not None:
                        # ratio vs the behaviour policy: hf_old - log_w is
                        # exactly the vLLM logprob of these tokens.
                        old_lp = old_lp[:int(log_w.shape[0])] - log_w
                        tis = None
                        self._cur_eps = getattr(self, "behavior_eps", self.eps)
                        self._cur_dual_c = _dual_clip_c(True)
                    else:
                        self._cur_eps = None
                        self._cur_dual_c = _dual_clip_c(False)
                    if log_w is not None and log_w.numel():
                        # mismatch_kl is mean(vLLM - HF) = mean(-log_w).
                        mismatch_sum += float(-log_w.sum().item())
                        mk_samples.append(float(-log_w.mean().item()))
                        if tis is not None:
                            clip_sum += float((torch.exp(log_w)
                                               > max(1.0, self.tis_cap)).sum().item())
                        tis_tokens += int(log_w.numel())
                    self._current_ref_lp = (
                        ref_lps[idx_s] if ref_lps is not None else None
                    )
                    loss_i, rm = self._plan_loss(new_lp, old_lp, adv,
                                                 total_tokens, loss_scale,
                                                 tis=tis)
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
            del terms, new_lps, ref_lps, hf_old_lps
            if hasattr(self.policy, "log_mem"):
                self.policy.log_mem("case_loss_backward_done")
        else:
            t_lp = time.time()
            try:
                for idx_s, (s, adv) in enumerate(zip(samples, advs)):
                    ids = s["token_ids"]
                    if not ids or (adv_mask is not None
                                   and idx_s < len(adv_mask)
                                   and not adv_mask[idx_s]):
                        skipped += 1
                        continue
                    hf_old = (hf_old_lps[idx_s]
                              if hf_old_lps is not None
                              and idx_s < len(hf_old_lps) else None)
                    old_lp, tis, log_w = self._olds_and_tis(s, hf_old)
                    if getattr(self, "behavior_clip", False) and log_w is not None:
                        # ratio vs the behaviour policy: hf_old - log_w is
                        # exactly the vLLM logprob of these tokens.
                        old_lp = old_lp[:int(log_w.shape[0])] - log_w
                        tis = None
                        self._cur_eps = getattr(self, "behavior_eps", self.eps)
                        self._cur_dual_c = _dual_clip_c(True)
                    else:
                        self._cur_eps = None
                        self._cur_dual_c = _dual_clip_c(False)
                    if log_w is not None and log_w.numel():
                        # mismatch_kl is mean(vLLM - HF) = mean(-log_w).
                        mismatch_sum += float(-log_w.sum().item())
                        mk_samples.append(float(-log_w.mean().item()))
                        if tis is not None:
                            clip_sum += float((torch.exp(log_w)
                                               > max(1.0, self.tis_cap)).sum().item())
                        tis_tokens += int(log_w.numel())
                    if use_ref_kl and hasattr(self.policy, "ref_completion_logprobs"):
                        self._current_ref_lp = self.policy.ref_completion_logprobs(
                            inputs, ids)
                    else:
                        self._current_ref_lp = None
                    new_lp = self.policy.completion_logprobs(inputs, ids)
                    loss_i, rm = self._plan_loss(new_lp, old_lp, adv,
                                                 total_tokens, loss_scale,
                                                 tis=tis)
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
        self._last_tis_tokens = tis_tokens
        self._last_mismatch_kl = (mismatch_sum / tis_tokens) if tis_tokens else 0.0
        self._last_tis_clip_frac = (clip_sum / tis_tokens) if tis_tokens else 0.0
        return {
            "loss": loss_val,
            "advantages": advs,
            "ratio_mean": (sum(ratio_means) / len(ratio_means)) if ratio_means else 0.0,
            "tokens": total_tokens,
            "skipped": skipped,
            "nonfinite_terms": nonfinite,
            "logprob_seconds": round(logprob_seconds, 3),
            # P1-1: also in the dict so scheduler (overlap path) can aggregate
            # without racing on the per-trainer ``_last_*`` fields.
            "mismatch_kl": self._last_mismatch_kl,
            "tis_clip_frac": self._last_tis_clip_frac,
            "tis_tokens": tis_tokens,
            "mismatch_kl_samples": mk_samples,
            "clip_tokens": int(self._last_clip_tokens),
            "clipped_tokens": int(self._last_clipped),
            "behavior_clip": int(bool(getattr(self, "behavior_clip", False))),
            **_ratio_summary(getattr(self, "_ratio_obs", None)),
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
            "mismatch_kl": 0.0, "tis_clip_frac": 0.0,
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
            n_tis = int(res.get("tis_tokens", 0) or 0)
            if n_tis:
                stats["_mk_sum"] = stats.get("_mk_sum", 0.0) + (
                    float(res.get("mismatch_kl", 0.0)) * n_tis)
                stats["_cf_sum"] = stats.get("_cf_sum", 0.0) + (
                    float(res.get("tis_clip_frac", 0.0)) * n_tis)
                stats["_tis_tokens"] = stats.get("_tis_tokens", 0) + n_tis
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
        n_tis_all = int(stats.pop("_tis_tokens", 0) or 0)
        mk_sum = float(stats.pop("_mk_sum", 0.0) or 0.0)
        cf_sum = float(stats.pop("_cf_sum", 0.0) or 0.0)
        if n_tis_all:
            stats["mismatch_kl"] = round(mk_sum / n_tis_all, 6)
            stats["tis_clip_frac"] = round(cf_sum / n_tis_all, 6)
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
        m = dict(m)
        m.setdefault("mismatch_kl", 0.0)
        m.setdefault("tis_clip_frac", 0.0)
        return (
            "step={step} mean_reward={mean_reward:.4f} std_reward={std_reward:.4f} "
            "adv_spread={adv_spread:.3f} parse_fail_rate={parse_fail_rate:.2f} "
            "loss={loss:.6f} lr={lr:.1e} ratio_mean={ratio_mean:.4f} "
            "mismatch_kl={mismatch_kl:.5f} tis_clip_frac={tis_clip_frac:.3f} "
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