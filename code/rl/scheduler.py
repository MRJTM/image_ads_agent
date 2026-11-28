#!/usr/bin/env python3
"""Rollout scheduler: overlap GPU0 policy work with FLUX rendering.

FLUX runs as a pool of N replica processes (one per GPU, GPU1..N-1).  A case's
G plans are fanned out to distinct replicas; each plan keeps its replica for
both images and returns its reward as before, so the per-group advantage and
the PPO-clip loss are computed on exactly the same numbers.

The GRPO loop used to run strictly serial per case:

    policy.sample(G plans)  [GPU0]
      -> flux render 2 imgs/plan  [GPU1]
      -> CTR score              [GPU0]
      -> _case_loss backward    [GPU0]

so GPU0 sat at ~8% SM for the whole 320s render phase.  With ``overlap`` the
GPU0 worker thread (a single-thread executor: policy sampling and backward must
never run concurrently on the same module) samples case i+1 while the main
thread renders case i's plans on GPU1:

    GPU0 thread:  sample0 | sample1 | sample2 | sample3 | loss3 ...
    main thread:          | flux0   | flux1   | flux2   | flux3
    GPU0 thread:            (loss_i queued right after the sample that is
                             already running -- same executor, so serialized)

Math is untouched: rewards come from ``RolloutEngine`` exactly as before,
advantages/loss from ``GRPOTrainer._case_loss`` (grpo.py), the same
``clip_grad_norm_`` + ``optimizer.step()`` tail.

``SmSampler`` samples nvidia-smi on a background thread so every step carries
its own SM-utilization / memory curve; the per-step summary includes the raw
min, a 5s rolling min, the p10, and the fraction of samples >= 40% SM.

``ContentGuard`` (off by default, ``PLAN_CONTENT_GUARD=1`` to arm) adds an
env-gated CJK-ratio / minimum-length penalty on top of the plan-RM score.  It
exists because a 223-step plan_rm run kept parse_fail ~= 0 and no reward on the
floor while the plans switched from Chinese to English around step 150 (cjk_med
0.89 -> 0.00).  With the guard off every reward and metric is bit-identical to
the pre-guard behavior; see tmp/logs/content_guard_README.md.
"""
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

GROUND = 40.0  # SM% target from the acceptance criteria


# ---------------------------------------------------------------------------
# nvidia-smi sampling
# ---------------------------------------------------------------------------
def _query_gpus() -> Dict[int, Dict[str, float]]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10)
    except Exception:  # noqa: BLE001 - sampling must never kill a run
        return {}
    stats: Dict[int, Dict[str, float]] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            stats[idx] = {"util": float(parts[1]), "mem_used": float(parts[2]),
                          "mem_total": float(parts[3])}
        except ValueError:
            continue
    return stats


def _summ(xs: List[float], win: float = 5.0, thr: float = GROUND,
          ts: Optional[List[float]] = None) -> Dict[str, float]:
    """min / mean / p10 / min-over-`win`-second-window / fraction>=thr."""
    if not xs:
        return {"n": 0}
    order = sorted(xs)
    p10 = order[max(0, int(round(0.1 * (len(order) - 1))))]
    roll_min = min(xs)
    if ts and len(ts) == len(xs):
        j = 0
        roll_min = float("inf")
        for i in range(len(xs)):
            while ts[i] - ts[j] > win:
                j += 1
            roll_min = min(roll_min, sum(xs[j:i + 1]) / (i + 1 - j))
    return {
        "n": len(xs),
        "min": round(min(xs), 1),
        "min_roll5s": round(float(roll_min), 1),
        "p10": round(float(p10), 1),
        "mean": round(sum(xs) / len(xs), 1),
        "max": round(max(xs), 1),
        "frac_ge40": round(sum(1 for v in xs if v >= thr) / len(xs), 3),
    }


class SmSampler:
    """Background nvidia-smi sampler; per-step windows are marked by the caller."""

    def __init__(self, out_dir: Optional[str] = None, interval: float = 0.5,
                 enabled: bool = True):
        self.out_dir = out_dir
        self.interval = float(interval)
        self.enabled = bool(enabled)
        self.trace: List[Tuple[float, Dict[int, Dict[str, float]]]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = time.time()

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="sm-sampler",
                                        daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            st = _query_gpus()
            if st:
                with self._lock:
                    self.trace.append((time.time(), st))
            self._stop.wait(self.interval)

    def stop(self, dump: bool = True) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        if dump:
            self.dump()

    def dump(self) -> None:
        if not self.out_dir:
            return
        path = os.path.join(self.out_dir, "sm_trace.jsonl")
        with self._lock:
            rows = list(self.trace)
        with open(path, "w", encoding="utf-8") as f:
            for t, st in rows:
                f.write(json.dumps({"t": round(t, 3),
                                    "gpus": {str(k): v for k, v in st.items()}})
                        + "\n")
        print(f"[rl.sched] sm trace -> {path} ({len(rows)} samples)", flush=True)

    # ------------------------------------------------------------------
    def window(self, t0: float, t1: float) -> Dict[str, Any]:
        with self._lock:
            rows = [(t, st) for t, st in self.trace if t0 <= t <= t1]
        res: Dict[str, Any] = {"window_seconds": round(t1 - t0, 1), "gpus": {}}
        for gpu in sorted({i for _, st in rows for i in st}):
            ts = [t for t, st in rows if gpu in st]
            util = [st[gpu]["util"] for _, st in rows if gpu in st]
            mem = [st[gpu]["mem_used"] for _, st in rows if gpu in st]
            d = _summ(util, ts=ts)
            d["mem_peak"] = round(max(mem), 0) if mem else -1.0
            d["mem_mean"] = round(sum(mem) / len(mem), 0) if mem else -1.0
            res["gpus"][str(gpu)] = d
        return res


# ---------------------------------------------------------------------------
# plan_rm content guard (CJK ratio + minimum length)
# ---------------------------------------------------------------------------
# The plan-RM only ever saw plan text, and its reward carries a weak "shorter /
# less Chinese is fine" component (measured corr(reward, cjk) ~= -0.05..-0.11 on
# outputs/rl/planrm_guard_base_20261126/samples.jsonl).  KL(0.02) penalizes the
# sampler, not monotone drift, so over ~150 steps the policy slid out of Chinese
# (cjk_med 0.89 -> 0.00) while parse_fail stayed ~0 and no reward was on the
# floor: a legitimate-looking run whose content silently changed language.
#
# The guard is a pure reward-side shaping term, OFF by default (every env default
# is 0/false), so an unset environment reproduces the old reward bit for bit:
#
#   penalty = CJK_PENALTY * max(0, CJK_MIN - cjk_ratio) / CJK_MIN
#           + LEN_PENALTY * max(0, MIN_CHARS - n_chars)   / MIN_CHARS
#
# cjk_ratio = #CJK chars / #non-whitespace chars, n_chars = #non-whitespace chars.
_CJK_RANGES = (
    (0x3400, 0x4DBF),    # CJK ext A
    (0x4E00, 0x9FFF),    # CJK unified ideographs
    (0xF900, 0xFAFF),    # CJK compatibility ideographs
    (0x20000, 0x2FA1F),  # CJK ext B..F / compatibility supplement
)


def _is_cjk_char(ch: str) -> bool:
    o = ord(ch)
    for lo, hi in _CJK_RANGES:
        if lo <= o <= hi:
            return True
    return False


def _finite(v: Any) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def plan_content_stats(text: Optional[str]) -> Dict[str, Any]:
    """Non-whitespace char count and CJK ratio of a plan string.

    Whitespace (including newlines/tabs) is not counted on either side, so a
    plan indented by pretty-printed JSON scores the same as a compact one.
    Empty / all-whitespace text => ``cjk_ratio`` 0.0 (the worst case) and 0
    chars, which the guard then punishes with both terms.
    """
    s = text or ""
    chars = [c for c in s if not c.isspace()]
    n = len(chars)
    cjk = sum(1 for c in chars if _is_cjk_char(c))
    return {"chars": n, "cjk": cjk, "cjk_ratio": (cjk / n) if n else 0.0}


_TRUE = ("1", "true", "yes", "on")


class ContentGuard:
    """Configurable reward-side content guard for the plan_rm branch.

    Defaults are: disabled, and every penalty coefficient/keypoint at its
    documented value, so ``ContentGuard.from_env()`` on a clean environment is
    exactly the pre-guard behavior.
    """

    ENV_KEYS = ("PLAN_CONTENT_GUARD", "PLAN_CJK_MIN", "PLAN_CJK_PENALTY",
                "PLAN_MIN_CHARS", "PLAN_LEN_PENALTY")

    def __init__(self, enabled: bool = False, cjk_min: float = 0.5,
                 cjk_penalty: float = 10.0, min_chars: int = 60,
                 len_penalty: float = 3.0):
        self.enabled = bool(enabled)
        self.cjk_min = min(1.0, max(0.0, float(cjk_min)))
        self.cjk_penalty = max(0.0, float(cjk_penalty))
        self.min_chars = max(0, int(min_chars))
        self.len_penalty = max(0.0, float(len_penalty))

    # -- construction ---------------------------------------------------
    @classmethod
    def from_env(cls, env: Optional[Dict[str, str]] = None) -> "ContentGuard":
        e = os.environ if env is None else env

        def _num(key: str, default: float) -> float:
            raw = e.get(key)
            if raw is None or not str(raw).strip():
                return default
            try:
                return float(str(raw).strip())
            except (TypeError, ValueError):
                # A typo must not kill a 200-step run: fall back + warn.
                print(f"[rl.guard] bad {key}={raw!r}; using {default}",
                      flush=True)
                return default

        raw_flag = str(e.get("PLAN_CONTENT_GUARD", "0")).strip().lower()
        return cls(
            enabled=raw_flag in _TRUE,
            cjk_min=_num("PLAN_CJK_MIN", 0.5),
            cjk_penalty=_num("PLAN_CJK_PENALTY", 10.0),
            min_chars=_num("PLAN_MIN_CHARS", 60),
            len_penalty=_num("PLAN_LEN_PENALTY", 3.0),
        )

    # -- scoring ---------------------------------------------------------
    def penalty(self, text: Optional[str]) -> float:
        """>= 0 reward penalty; identically 0.0 while the guard is disabled."""
        if not self.enabled:
            return 0.0
        st = plan_content_stats(text)
        pen = 0.0
        if self.cjk_min > 0.0:
            short = max(0.0, self.cjk_min - float(st["cjk_ratio"]))
            pen += self.cjk_penalty * short / self.cjk_min
        if self.min_chars > 0:
            short = max(0.0, float(self.min_chars) - float(st["chars"]))
            pen += self.len_penalty * short / float(self.min_chars)
        return pen

    def as_dict(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "cjk_min": self.cjk_min,
                "cjk_penalty": self.cjk_penalty, "min_chars": self.min_chars,
                "len_penalty": self.len_penalty}


def apply_content_guard(reward: float, plan_text: Optional[str],
                        guard: Optional[ContentGuard] = None
                        ) -> Tuple[float, float]:
    """Return ``(shaped_reward, penalty)``; guard off => reward untouched."""
    if guard is None or not guard.enabled:
        return float(reward), 0.0
    pen = float(guard.penalty(plan_text))
    return float(reward) - pen, pen


# ---------------------------------------------------------------------------
# F1 (code review): hard content gate on top of the soft ContentGuard penalty.
#
# plan-RM's text tower is English CLIP with max_length=64: a garbage
# completion like "R0lineflatlineR1line..." gets a HIGHER RM score (median
# +1.64) than a normal Chinese plan (p50 -0.94).  The soft ContentGuard
# penalty alone cannot out-shape that -- a reward hack that scores +1.64
# before a ~10-point penalty still beats a legitimate plan around -0.94.
# This gate runs BEFORE plan_rm.score_case_plans and keeps those plans out of
# the RM entirely; they fall through to the F2 group floor instead.  On by
# default (``PLAN_GATE=0`` to disable, e.g. for an A/B run without the gate).
# ---------------------------------------------------------------------------
_GATE_WORD_RE = re.compile(r"[A-Za-z]{3,}")
# A long run with no whitespace/punctuation (``R0lineflatlineR1line...``) is the
# signature of the token-salad reward hack, never of a real Chinese prompt.
_GATE_SALAD_RE = re.compile(r"[A-Za-z0-9]{24,}")
_GATE_FALSY = ("0", "false", "no", "off")


def gate_cjk_ratio(text: Optional[str]) -> float:
    """CJK ratio for the gate: whitespace, punctuation (P*) and symbols (S*)
    are dropped from the denominator, so a normal Chinese plan full of
    full-width commas is not penalised for its punctuation.  Deliberately a
    separate function: ``plan_content_stats`` (ContentGuard / val_eval) keeps
    its own definition."""
    n = 0
    cjk = 0
    for c in text or "":
        if c.isspace() or unicodedata.category(c)[0] in ("P", "S"):
            continue
        n += 1
        if _is_cjk_char(c):
            cjk += 1
    return (cjk / n) if n else 0.0


def _prompt_fragment_reason(prompt: str, min_words: int = 5) -> Optional[str]:
    """Why a per-image prompt is a fragment (None = fine)."""
    n_chars = sum(1 for c in prompt if not c.isspace())
    if n_chars < 20:
        return f"{n_chars} chars < 20"
    if _GATE_SALAD_RE.search(prompt):
        return "unbroken alnum run >= 24"
    if (gate_cjk_ratio(prompt) < 0.3
            and len(_GATE_WORD_RE.findall(prompt)) < min_words):
        return "neither chinese (cjk<0.3) nor english (<5 words)"
    return None


class PlanGate:
    """Hard pass/fail content gate for one sampled (plan, completion) pair."""

    ENV_KEYS = ("PLAN_GATE", "PLAN_GATE_CJK", "PLAN_GATE_MIN_CHARS",
                "PLAN_GATE_MIN_TOKENS", "PLAN_GATE_MIN_WORDS")

    def __init__(self, enabled: bool = True, cjk_min: float = 0.70,
                 min_chars: int = 60, min_tokens: int = 200,
                 min_words: int = 5):
        self.enabled = bool(enabled)
        self.cjk_min = min(1.0, max(0.0, float(cjk_min)))
        self.min_chars = max(0, int(min_chars))
        self.min_tokens = max(0, int(min_tokens))
        self.min_words = max(0, int(min_words))

    @classmethod
    def from_env(cls, env: Optional[Dict[str, str]] = None) -> "PlanGate":
        e = os.environ if env is None else env

        def _num(key: str, default, cast):
            raw = e.get(key)
            if raw is None or not str(raw).strip():
                return default
            try:
                return cast(str(raw).strip())
            except (TypeError, ValueError):
                print(f"[rl.gate] bad {key}={raw!r}; using {default}",
                      flush=True)
                return default

        # Only an explicit 0/false/no/off disables the gate; an exported
        # empty string (or any typo) keeps the safe default: ON.
        raw_flag = str(e.get("PLAN_GATE", "1")).strip().lower()
        return cls(
            enabled=raw_flag not in _GATE_FALSY,
            cjk_min=_num("PLAN_GATE_CJK", 0.70, float),
            min_chars=_num("PLAN_GATE_MIN_CHARS", 60, int),
            min_tokens=_num("PLAN_GATE_MIN_TOKENS", 200, int),
            min_words=_num("PLAN_GATE_MIN_WORDS", 5, int),
        )

    def check(self, plan: Optional[Dict[str, Any]], token_ids: List[Any]
              ) -> Tuple[bool, Optional[str]]:
        """``(ok, reason)``; ``ok`` is always True while the gate is disabled."""
        if not self.enabled:
            return True, None
        if not isinstance(plan, dict):
            return False, "gate: no plan"
        plan_text = plan.get("plan") or ""
        st = plan_content_stats(plan_text)
        if st["chars"] < self.min_chars:
            return False, f"gate: chars {st['chars']} < {self.min_chars}"
        cjk_r = gate_cjk_ratio(plan_text)
        if cjk_r < self.cjk_min:
            return False, f"gate: cjk_ratio(no punct) {cjk_r:.3f} < {self.cjk_min}"
        if len(token_ids or []) < self.min_tokens:
            return False, f"gate: tokens {len(token_ids or [])} < {self.min_tokens}"
        imgs = plan.get("imgs") or {}
        if isinstance(imgs, dict):
            for key, spec in imgs.items():
                prompt = (spec.get("prompt") or "") if isinstance(spec, dict) else ""
                why = _prompt_fragment_reason(str(prompt), self.min_words)
                if why:
                    return False, f"gate: {key}.prompt is a fragment ({why})"
        return True, None

    def as_dict(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "cjk_min": self.cjk_min,
                "min_chars": self.min_chars, "min_tokens": self.min_tokens,
                "min_words": self.min_words}


# ---------------------------------------------------------------------------
# Pipelined step (same math as GRPOTrainer.run_step)
# ---------------------------------------------------------------------------
def _sample_task(policy, case: Dict[str, Any], group_size: int,
                 temperature: float, top_p: float, seed: Optional[int],
                 policy_batch: Optional[int] = None
                 ) -> Tuple[Dict[str, Any], float]:
    t0 = time.time()
    bundle = policy.sample(case, group_size=group_size,
                           temperature=temperature, top_p=top_p, seed=seed,
                           batch_size=policy_batch)
    return bundle, time.time() - t0


def _sample_group(policy, cases_group: List[Dict[str, Any]], base_ci: int,
                  step: int, group_size: int, temperature: float, top_p: float,
                  seed: Optional[int], policy_batch: Optional[int]
                  ) -> Tuple[List[Dict[str, Any]], float]:
    """Sample every case in a group on GPU0 (one batched generate per case)."""
    out: List[Dict[str, Any]] = []
    t0 = time.time()
    for j, case in enumerate(cases_group):
        s = None if seed is None else int(seed) + 1000 * int(step) + base_ci + j
        try:
            bundle = policy.sample(case, group_size=group_size,
                                   temperature=temperature, top_p=top_p, seed=s,
                                   batch_size=policy_batch)
        except Exception as e:  # noqa: BLE001 - one poison case must not kill the step
            # Reference-image decode failures (e.g. PngImagePlugin text chunk
            # overflow, captcha pages) used to escape to the step level and
            # park training on the same case forever.  Replace the bundle with
            # G empty samples: they parse-fail, take fail_reward and the step
            # moves on.
            cid = str(case.get("carousel_id"))
            print(f"[rl.sched] sample failed for case {cid}: "
                  f"{type(e).__name__}: {e}"[:400], flush=True)
            bundle = {
                "samples": [{"text": "", "token_ids": [], "old_logprobs": []}
                            for _ in range(int(group_size))],
                "candidates": {}, "prompt_len": 0,
                "sample_error": f"{type(e).__name__}: {e}"[:300],
                "case_id": cid,
            }
        out.append(bundle)
    return out, time.time() - t0


def _render_task(rollout, case: Dict[str, Any], plan: Dict[str, Any],
                 step: int, plan_idx: int, imgs_per_plan: int) -> Dict[str, Any]:
    """Render one plan on whichever flux replica is idle (never raises)."""
    try:
        return rollout.render_plan(case, plan, step=step, plan_idx=plan_idx,
                                   imgs_per_plan=imgs_per_plan)
    except Exception as e:  # noqa: BLE001 - a render must not kill the step
        return {"case_id": str(case.get("carousel_id")), "step": step,
                "plan_idx": plan_idx, "plan_text": "", "images": [],
                "image_records": [], "rewards": [], "errors": [
                    f"render exception: {type(e).__name__}: {e}"[:400]],
                "reward": 0.0, "score": None, "flux_seconds": 0.0,
                "ctr_seconds": 0.0}


def _record_bad_case_immediately(case_id: str, error: str) -> None:
    """Append one poison-case id to BAD_CASES_FILE the moment it's detected.

    run_debug._record_bad_cases only runs after run_step returns the
    ``bad_cases`` list; before the _case_loss "inputs" guard (grpo.py) that
    return never happened because the step crashed first, so the blacklist
    write never landed and the next launch resampled the same poison case.
    This writes immediately, as a second, redundant path, as soon as the
    sample_error is seen -- independent of whether the rest of the step
    survives.  No BAD_CASES_FILE env var set => skip (no default path here;
    run_debug.py's post-step write still owns the default-path behavior).
    """
    path = os.environ.get("BAD_CASES_FILE", "").strip()
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{case_id}\t{str(error or '')[:120]}\n")
    except OSError as e:  # noqa: BLE001 - bookkeeping must never kill a step
        print(f"[rl.guard] could not append bad case immediately: {e}",
              flush=True)


def fail_reward_for(rollout) -> float:
    """Reward assigned to a plan that failed to parse or failed to render.

    A parse failure must score BELOW any real plan, otherwise GRPO learns the
    cheapest degenerate output.  The two reward paths have different scales:

      plan_rm  : RM logits around -2, so the -10 floor is far below any plan and
                 keeps its historical ``PLAN_RM_FAIL_REWARD`` value.
      image    : CTR rewards sit around +-8 (median slightly negative), so the
                 old 0.0 ranked a failure *mid-group* and got reward-hacked.
                 Its own floor ``IMG_FAIL_REWARD`` (default -20) puts it at the
                 bottom where it belongs.

    Env defaults are chosen so an unset environment reproduces the old plan-rm
    number exactly; the image default is only reached when ``plan_rm`` is None.
    """
    if getattr(rollout, "plan_rm", None) is not None:
        return float(os.environ.get("PLAN_RM_FAIL_REWARD", "-10.0"))
    return float(os.environ.get("IMG_FAIL_REWARD", "-20.0"))


def run_step(trainer, cases: List[Dict[str, Any]], step: int, group_size: int,
             imgs_per_plan: int, temperature: float = 1.0,
             top_p: float = 0.95, seed: Optional[int] = None,
             overlap: bool = True, case_batch: int = 1,
             policy_batch: Optional[int] = None,
             sampler: Optional[SmSampler] = None) -> Dict[str, Any]:
    """One GRPO step; ``overlap`` pipelines sampling of group i+1 with flux of i.

    ``case_batch`` cases are sampled back-to-back on GPU0, then all of their
    ``case_batch * G`` plans render at once across the FLUX replica pool.  With
    G=4 and the default case_batch=2 that is 8 plans for 7 replicas, so no flux
    card idles.  ``case_batch=1`` reproduces the previous per-case pipeline.

    Plans are fanned out to every FLUX replica in ``rollout``; each plan keeps
    its replica for both images.  Rewards are collected in plan order, so the
    GRPO math sees exactly the same per-case group it saw with one replica.
    """
    import torch

    from grpo import group_advantages, parse_plan

    policy = trainer.policy
    rollout = trainer.rollout
    # Invalid or empty plans must score BELOW any real plan, otherwise GRPO
    # learns the cheapest degenerate output.  plan_rm keeps its -10 floor; the
    # image path uses IMG_FAIL_REWARD (default -20) because CTR rewards are
    # ~+-8 and the old 0.0 ranked a failure mid-group (reward hacking).
    # Set by run_debug for --reward-mode plan_rm: score plans directly, no FLUX.
    plan_rm = getattr(rollout, "plan_rm", None)
    fail_reward = fail_reward_for(rollout)
    # Content guard (CJK ratio / min length).  Off by default; only ever applied
    # in the plan_rm branch, so image mode and an unset environment are
    # bit-for-bit the old behavior.
    guard = ContentGuard.from_env()
    guard_on = bool(guard.enabled and plan_rm is not None)
    guard_pens: List[float] = []
    guard_cjks: List[float] = []
    # F1 hard content gate; only meaningful in the plan_rm branch.  On by
    # default (see PlanGate docstring); PLAN_GATE=0 disables it.
    gate = PlanGate.from_env()
    gate_on = bool(gate.enabled and plan_rm is not None)
    gate_fail_n = 0
    n_unscored = 0               # B2: samples with no shaped RM score
    floors: List[float] = []     # B2: per-case group floors (plan_rm only)
    t_step = time.time()
    cb = max(1, int(case_batch))
    stats: Dict[str, Any] = {
        "step": step, "cases": len(cases), "group_size": group_size,
        "case_batch": cb, "policy_batch": policy_batch,
        "rewards": [], "advantages": [], "parse_ok": [],
        "gen_seconds": 0.0, "policy_gen_seconds": 0.0,
        "policy_logprob_seconds": 0.0,
        "flux_seconds": 0.0, "ctr_seconds": 0.0, "plan_rm_seconds": 0.0,
        "tokens": 0, "loss": 0.0, "ratio_mean": [], "overlap": int(bool(overlap)),
        "fail_reward_used": fail_reward, "flux_respawns": 0,
    }
    sample_rows: List[Dict[str, Any]] = []
    loss_scale = 1.0 / max(1, len(cases))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    marks: Dict[str, float] = {"step_start": t_step}
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu0")
    n_replicas = max(1, int(getattr(rollout, "n_replicas", 1)))
    render_pool = ThreadPoolExecutor(max_workers=n_replicas,
                                     thread_name_prefix="flux")
    groups = [cases[i:i + cb] for i in range(0, len(cases), cb)]
    pending = None
    loss_futs: List[Tuple[int, Any]] = []
    t_first_render: Optional[float] = None
    t_last_render: Optional[float] = None

    try:
        if overlap and groups:
            pending = pool.submit(_sample_group, policy, groups[0], 0, step,
                                  group_size, temperature, top_p, seed,
                                  policy_batch)
        for gi, group in enumerate(groups):
            base_ci = gi * cb
            t_wait = time.time()
            if overlap:
                bundles, gen_secs = pending.result()
            else:
                bundles, gen_secs = _sample_group(
                    policy, group, base_ci, step, group_size, temperature,
                    top_p, seed, policy_batch)
            stats["gen_seconds"] += gen_secs
            stats["policy_gen_seconds"] = stats["gen_seconds"]
            stats["gen_wait_seconds"] = stats.get("gen_wait_seconds", 0.0) + (
                time.time() - t_wait)
            marks.setdefault("first_sample_end", time.time())
            if gi == len(groups) - 1:
                # No sampling work left on GPU0 after this point.
                marks["last_sample_end"] = time.time()
            if overlap and gi + 1 < len(groups):
                # GPU0 keeps sampling while this group's plans render on FLUX.
                pending = pool.submit(_sample_group, policy, groups[gi + 1],
                                      base_ci + cb, step, group_size,
                                      temperature, top_p, seed, policy_batch)

            # Parse every sample of every case first, then submit all renders
            # so case_batch*G plans hit the replica pool at once.
            prepared: List[Tuple[int, Dict[str, Any], Dict[str, Any], List[Any]]] = []
            all_futs: List[Optional[Any]] = []
            for j, (case, bundle) in enumerate(zip(group, bundles)):
                parsed: List[Tuple[bool, Optional[Dict[str, Any]], List[str]]] = []
                for s in bundle["samples"]:
                    plan, errs = parse_plan(s["text"], bundle["candidates"])
                    parsed.append((plan is not None, plan, errs))
                for g, (ok, plan, _errs) in enumerate(parsed):
                    if plan is None:
                        all_futs.append(None)
                        continue
                    if plan_rm is not None:
                        # No render: the plan text itself is the reward input.
                        all_futs.append(None)
                        continue
                    if t_first_render is None:
                        t_first_render = time.time()
                        marks.setdefault("first_flux_start", t_first_render)
                    all_futs.append(render_pool.submit(
                        _render_task, rollout, case, plan, step, g, imgs_per_plan))
                prepared.append((base_ci + j, case, bundle, parsed))

            fi = 0
            for ci, case, bundle, parsed in prepared:
                cid = str(case.get("carousel_id"))
                if bundle.get("sample_error"):
                    # Poison case (image decode / bad reference): keep it in
                    # the metrics and hand the id to the caller so the run can
                    # blacklist it for the next launch.
                    stats.setdefault("bad_cases", []).append(
                        {"case_id": cid, "error": bundle["sample_error"]})
                    # Also write it out right now, not after the step
                    # finishes: a poison case must not be able to lose its
                    # own blacklist entry by crashing the rest of the step.
                    _record_bad_case_immediately(cid, bundle["sample_error"])
                rewards: List[float] = []
                plan_oks: List[bool] = []
                plan_scores: Dict[int, Optional[float]] = {}
                gate_oks: Dict[int, bool] = {}
                gate_reasons: Dict[int, str] = {}
                if plan_rm is not None:
                    # One batched forward for this case's G plans (no images).
                    marks.setdefault("first_flux_start", time.time())
                    # F1: hard content gate runs BEFORE the RM ever sees the
                    # plan -- a reward-hacked plan (English/token-salad) must
                    # never reach score_case_plans, let alone outscore a real
                    # Chinese plan.
                    for g, (ok, plan, _e) in enumerate(parsed):
                        if ok and plan is not None and gate_on:
                            tok_ids = bundle["samples"][g].get("token_ids") or []
                            gok, greason = gate.check(plan, tok_ids)
                        else:
                            gok, greason = True, None
                        gate_oks[g] = gok
                        if not gok:
                            gate_reasons[g] = greason or "gate: failed"
                            gate_fail_n += 1
                    valid = [(g, plan) for g, (ok, plan, _e) in enumerate(parsed)
                             if ok and plan is not None and gate_oks.get(g, True)]
                    if valid:
                        t_rm = time.time()
                        try:
                            vals = plan_rm.score_case_plans(
                                case, [p for _g, p in valid])
                        except Exception as exc:  # noqa: BLE001
                            # One bad case must not kill the whole run: treat
                            # its plans as unscored (-> group floor).
                            print(f"[rl.plan_rm] score failed: {exc!r}",
                                  flush=True)
                            vals = [None] * len(valid)
                        if (not isinstance(vals, (list, tuple))
                                or len(vals) != len(valid)):
                            print(f"[rl.plan_rm] bad score result "
                                  f"({type(vals).__name__}, "
                                  f"len={len(vals) if hasattr(vals, '__len__') else '?'}"
                                  f" vs {len(valid)} plans); treating as unscored",
                                  flush=True)
                            vals = [None] * len(valid)
                        stats["plan_rm_seconds"] += time.time() - t_rm
                        plan_scores = {g: v for (g, _p), v in zip(valid, vals)}

                # F2: group floor.  Collect every "legit" shaped reward in
                # this case's group -- parsed ok, past the T3 gate, and
                # actually scored by the RM -- then floor everything else
                # (parse failure / gate failure / RM miss) strictly below the
                # worst legit plan.  An empty legit set (whole group failed)
                # falls back to the historical PLAN_RM_FAIL_REWARD constant.
                shaped_by_g: Dict[int, float] = {}
                pen_by_g: Dict[int, float] = {}
                floor = fail_reward
                if plan_rm is not None:
                    for g, (ok, plan, _e) in enumerate(parsed):
                        if not (ok and plan is not None
                                and gate_oks.get(g, True)):
                            continue
                        v = plan_scores.get(g)
                        # None / NaN / inf => unscored (-> floor): a NaN must
                        # never reach min() and spread through the floor.
                        if v is None or not _finite(v):
                            continue
                        plan_text = plan.get("plan") or ""
                        pen = 0.0
                        if guard_on:
                            # Shaping term on top of the unshaped RM score; a
                            # plan with too little Chinese is pushed strictly
                            # below any Chinese plan of similar RM quality.
                            pen = float(guard.penalty(plan_text))
                            st = plan_content_stats(plan_text)
                            guard_pens.append(pen)
                            guard_cjks.append(float(st["cjk_ratio"]))
                        shaped_by_g[g] = float(v) - pen
                        pen_by_g[g] = pen
                    # Clamp: margin <= 0 would break max(fail) < min(legit).
                    margin = max(1e-3, _env_float("PLAN_RM_FAIL_MARGIN", 1.0))
                    floor = ((min(shaped_by_g.values()) - margin)
                              if shaped_by_g else
                              float(os.environ.get("PLAN_RM_FAIL_REWARD", "-10.0")))

                for g, s in enumerate(bundle["samples"]):
                    ok, plan, errs = parsed[g]
                    plan_oks.append(ok)
                    fut = all_futs[fi]
                    fi += 1
                    if plan_rm is not None:
                        if g in shaped_by_g:
                            plan_text = plan.get("plan") or ""
                            pen = pen_by_g.get(g, 0.0)
                            v = plan_scores.get(g)
                            rec = {
                                "case_id": cid, "step": step, "plan_idx": g,
                                "plan_text": plan_text[:1000],
                                "images": [], "image_records": [], "rewards": [],
                                "errors": [],
                                "reward": shaped_by_g[g],
                                "score": round(float(v), 6),
                                "flux_seconds": 0.0, "ctr_seconds": 0.0,
                            }
                            if guard_on:
                                rec["content_penalty"] = round(pen, 6)
                        else:
                            # Unscored for one of three reasons: parse
                            # failure, T3 gate rejection, or the RM batch
                            # call failing/omitting this index -- all three
                            # land on the same per-case floor (T2).
                            reasons: List[str] = []
                            plan_text = ""
                            if not ok:
                                reasons.append(
                                    "parse_fail: " + "; ".join(errs)[:400])
                            elif not gate_oks.get(g, True):
                                reasons.append(gate_reasons.get(
                                    g, "gate: failed"))
                                plan_text = (plan.get("plan") or "")[:1000]
                            else:
                                reasons.append(
                                    "plan_rm: empty plan/prompt text")
                                plan_text = (plan.get("plan") or "")[:1000]
                            if bundle.get("sample_error"):
                                reasons.append(
                                    "sample_error: " + bundle["sample_error"])
                            rec = {
                                "case_id": cid, "step": step, "plan_idx": g,
                                "plan_text": plan_text,
                                "images": [], "image_records": [], "rewards": [],
                                "errors": reasons,
                                "reward": floor,
                                "score": (round(float(plan_scores[g]), 6)
                                          if _finite(plan_scores.get(g))
                                          else None),
                                "flux_seconds": 0.0, "ctr_seconds": 0.0,
                                "floor_reward": round(floor, 6),
                            }
                            if not ok:
                                rec["parse_fail"] = True
                            if ok and not gate_oks.get(g, True):
                                rec["gate_fail"] = True
                    elif fut is not None:
                        rec = fut.result()
                        t_last_render = time.time()
                        rec = rollout.finish_plan(case, rec)
                    else:
                        _err = "; ".join(errs)[:500]
                        if bundle.get("sample_error"):
                            _err = ("sample_error: " + bundle["sample_error"]
                                    + " | " + _err)
                        rec = {
                            "case_id": cid, "step": step, "plan_idx": g,
                            "plan_text": "", "images": [], "rewards": [],
                            "errors": ["parse_fail: " + _err],
                            "reward": fail_reward, "score": None,
                            "flux_seconds": 0.0, "ctr_seconds": 0.0,
                            "parse_fail": True,
                        }
                    marks.setdefault("first_flux_start", time.time() - (
                        rec.get("flux_seconds") or 0.0))
                    marks["last_flux_end"] = time.time()
                    rewards.append(float(rec["reward"]))
                    stats["flux_seconds"] += float(rec.get("flux_seconds") or 0.0)
                    stats["ctr_seconds"] += float(rec.get("ctr_seconds") or 0.0)
                    row = dict(rec)
                    row.update({
                        "plan_ok": ok,
                        "plan_errors": errs[:10],
                        "completion": s["text"][:4000],
                        "tokens": len(s["token_ids"]),
                        "old_logprob_sum": round(
                            float(sum(s.get("old_logprobs") or [])), 4),
                        "gen_seconds": s.get("gen_seconds"),
                    })
                    if guard_on:
                        # Every row carries the field, including parse failures
                        # (0.0: no plan text was ever scored).
                        row.setdefault("content_penalty", 0.0)
                    sample_rows.append(row)

                stats["rewards"].extend(rewards)
                stats["parse_ok"].extend(plan_oks)
                stats["advantages"].extend(group_advantages(rewards))

                if plan_rm is not None:
                    n_unscored += sum(
                        1 for g in range(len(bundle["samples"]))
                        if g not in shaped_by_g)
                    floors.append(floor)

                if overlap:
                    # Serialized behind the sampling task already running on GPU0.
                    loss_futs.append((ci, pool.submit(
                        trainer._case_loss, bundle, rewards, plan_oks,
                        loss_scale)))
                else:
                    res = trainer._case_loss(bundle, rewards, plan_oks,
                                             loss_scale)
                    stats["tokens"] += res["tokens"]
                    stats["loss"] += res["loss"]
                    stats["policy_logprob_seconds"] += res.get(
                        "logprob_seconds", 0.0)
                    if res.get("tokens", 0) > 0:
                        stats["ratio_mean"].append(res["ratio_mean"])
                del bundle

        for _ci, fut in loss_futs:
            res = fut.result()
            stats["tokens"] += res["tokens"]
            stats["loss"] += res["loss"]
            stats["policy_logprob_seconds"] += res.get("logprob_seconds", 0.0)
            if res.get("tokens", 0) > 0:
                stats["ratio_mean"].append(res["ratio_mean"])
    finally:
        render_pool.shutdown(wait=True)
        pool.shutdown(wait=True)
    marks["last_loss_end"] = time.time()

    if trainer.params:
        torch.nn.utils.clip_grad_norm_(trainer.params, trainer.max_grad_norm)
        trainer.optimizer.step()
        trainer.optimizer.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        stats["mem_peak_torch_mib"] = round(
            torch.cuda.max_memory_allocated() / 2 ** 20, 0)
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
    if guard_on:
        # Only written when the guard is armed: an unset environment must not
        # change a single metric field.
        stats["content_penalty_mean"] = round(
            sum(guard_pens) / len(guard_pens), 6) if guard_pens else 0.0
        stats["cjk_ratio_mean"] = round(
            sum(guard_cjks) / len(guard_cjks), 4) if guard_cjks else 0.0
    if plan_rm is not None:
        # B2: the circuit breaker must see EVERY unscored sample (parse
        # failure + gate rejection + RM miss/NaN), not just parse failures.
        n_all = len(stats["parse_ok"])
        stats["unscored_rate"] = (round(n_unscored / n_all, 4)
                                  if n_all else 0.0)
        stats["floor_min"] = round(min(floors), 6) if floors else 0.0
        stats["floor_mean"] = (round(sum(floors) / len(floors), 6)
                               if floors else 0.0)
    if gate_on:
        # Only written when the gate is armed (default on in plan_rm mode);
        # an unset environment / image mode must not change a single field.
        stats["gate_fail_n"] = gate_fail_n
        n_total = len(stats["parse_ok"])
        stats["gate_fail_rate"] = round(gate_fail_n / n_total, 4) if n_total else 0.0
    stats["ratio_mean"] = (
        sum(stats["ratio_mean"]) / len(stats["ratio_mean"])
        if stats["ratio_mean"] else 0.0)
    from grpo import gpu_stats
    gpus = gpu_stats()
    stats["sm_util_gpu0"] = gpus.get(0, {}).get("util", -1.0)
    stats["sm_util_gpu1"] = gpus.get(1, {}).get("util", -1.0)
    stats["mem_gpu0"] = gpus.get(0, {}).get("mem_used", -1.0)
    stats["mem_gpu1"] = gpus.get(1, {}).get("mem_used", -1.0)
    marks["step_end"] = time.time()
    stats["step_seconds"] = round(marks["step_end"] - t_step, 2)
    stats["drain_seconds"] = round(
        marks["step_end"] - marks["last_sample_end"], 2)
    stats["flux_replicas_config"] = n_replicas
    if t_first_render is not None and t_last_render is not None:
        stats["flux_wall_seconds"] = round(t_last_render - t_first_render, 2)
    if plan_rm is None and hasattr(rollout, "replica_report"):
        reps = rollout.replica_report(reset=True)
        stats["flux_replicas"] = reps
        stats["flux_respawns"] = int(sum(int(r.get("respawns") or 0)
                                        for r in reps))
        print("[rl.sched] flux replicas: " + " | ".join(
            f"#{r['replica']} {r['device']} plans={r['plans']} "
            f"imgs={r['images']} busy={r['busy_seconds']:.1f}s "
            f"img_mean={(r['image_seconds'] / max(1, r['images'])):.2f}s "
            f"respawns={r.get('respawns', 0)}"
            for r in reps), flush=True)

    if sampler is not None and sampler.enabled:
        w = sampler.window(t_step, marks["step_end"])
        stats["sm"] = w
        gpu_ids = sorted(int(k) for k in w["gpus"])
        stats["gpu_ids"] = gpu_ids
        for gi in gpu_ids:
            g = w["gpus"].get(str(gi), {})
            stats[f"sm_gpu{gi}_min"] = g.get("min", -1)
            stats[f"sm_gpu{gi}_min_roll5s"] = g.get("min_roll5s", -1)
            stats[f"sm_gpu{gi}_p10"] = g.get("p10", -1)
            stats[f"sm_gpu{gi}_mean"] = g.get("mean", -1)
            stats[f"sm_gpu{gi}_frac40"] = g.get("frac_ge40", -1)
            stats[f"mem_peak_gpu{gi}"] = g.get("mem_peak", -1)
        flux_ids = [i for i in gpu_ids if i != 0]
        if flux_ids:
            stats["sm_flux_mean"] = round(sum(
                w["gpus"][str(i)].get("mean", 0.0) for i in flux_ids)
                / len(flux_ids), 1)
            stats["mem_peak_flux_max"] = max(
                w["gpus"][str(i)].get("mem_peak", 0.0) for i in flux_ids)
        # Window where reward work is actually running (first render/score ..
        # last sample): this is where GPU0 must not idle.
        ow_start = marks["first_flux_start"]
        if plan_rm is not None and marks["last_sample_end"] < ow_start:
            ow_start = marks["last_sample_end"]
        ow = sampler.window(ow_start, marks["last_sample_end"])
        stats["sm_overlap"] = ow
        for gi in gpu_ids:
            g = ow["gpus"].get(str(gi), {})
            stats[f"sm_gpu{gi}_min_overlap"] = g.get("min", -1)
            stats[f"sm_gpu{gi}_mean_overlap"] = g.get("mean", -1)
            stats[f"sm_gpu{gi}_frac40_overlap"] = g.get("frac_ge40", -1)
        with open(os.path.join(trainer.out_dir, "sm_steps.jsonl"), "a",
                  encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "marks": {
                k: round(v, 3) for k, v in marks.items()}}, ensure_ascii=False)
                + "\n")

    with open(os.path.join(trainer.out_dir, "samples.jsonl"), "a",
              encoding="utf-8") as f:
        for row in sample_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    clean = {k: v for k, v in stats.items()
             if k not in ("rewards", "advantages", "parse_ok")}
    clean["rewards"] = [round(x, 4) for x in rews]
    with open(os.path.join(trainer.out_dir, "step_metrics.jsonl"), "a",
              encoding="utf-8") as f:
        f.write(json.dumps(clean, ensure_ascii=False) + "\n")
    return clean


# ---------------------------------------------------------------------------
def run(policy, rollout, cases: List[Dict[str, Any]], out_dir: str,
        max_steps: int, group_size: int, imgs_per_plan: int,
        lr: float = 1e-6, eps: float = 0.2, kl_coef: float = 0.0,
        temperature: float = 1.0, top_p: float = 0.95, save_every: int = 1,
        seed: Optional[int] = None, overlap: bool = True,
        case_batch: int = 1, policy_batch: Optional[int] = None,
        sampler: Optional[SmSampler] = None,
        sync_fn: Optional[Any] = None) -> List[Dict[str, Any]]:
    """Pipelined replacement for ``grpo.run`` (train mode only).

    ``sync_fn(step) -> seconds`` (optional) runs *before* the step so the
    rollout engine can pick up fresh weights; its cost is reported separately
    as ``sync_seconds`` and is not part of ``step_seconds``.
    """
    from grpo import GRPOTrainer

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
        m = run_step(trainer, cases, step, group_size, imgs_per_plan,
                     temperature=temperature, top_p=top_p, seed=seed,
                     overlap=overlap, case_batch=case_batch,
                     policy_batch=policy_batch, sampler=sampler)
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
        metrics_path = os.path.join(out_dir, "step_metrics.jsonl")
        with open(metrics_path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        if lines:
            lines[-1] = json.dumps(m, ensure_ascii=False)
            with open(metrics_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        history.append(m)
        print("[rl.sched] " + GRPOTrainer.format_metrics(m), flush=True)
        print(f"[rl.sched] policy_gen={m.get('policy_gen_seconds')}s "
              f"policy_logprob={m.get('policy_logprob_seconds')}s "
              f"case_batch={m.get('case_batch')} "
              f"policy_batch={m.get('policy_batch')}", flush=True)
        print(f"[rl.sched] sm gpu0 min={m.get('sm_gpu0_min')} "
              f"min_roll5s={m.get('sm_gpu0_min_roll5s')} "
              f"p10={m.get('sm_gpu0_p10')} mean={m.get('sm_gpu0_mean')} "
              f"frac>=40={m.get('sm_gpu0_frac40')} | "
              f"overlap-window gpu0 min={m.get('sm_gpu0_min_overlap')} "
              f"mean={m.get('sm_gpu0_mean_overlap')} | "
              f"flux gpus mean={m.get('sm_flux_mean')} | "
              f"replicas={m.get('flux_replicas_config')} "
              f"flux_wall={m.get('flux_wall_seconds')}s | "
              f"drain={m.get('drain_seconds')}s "
              f"mem_peak gpu0={m.get('mem_peak_gpu0')}MiB "
              f"flux_max={m.get('mem_peak_flux_max')}MiB", flush=True)
        for gi in m.get("gpu_ids") or []:
            print(f"[rl.sched] gpu{gi} sm mean={m.get(f'sm_gpu{gi}_mean')} "
                  f"min={m.get(f'sm_gpu{gi}_min')} "
                  f"frac>=40={m.get(f'sm_gpu{gi}_frac40')} "
                  f"mem_peak={m.get(f'mem_peak_gpu{gi}')}MiB", flush=True)
        print(f"[rl.sched] lora_norm {norm_before:.9f} -> {norm_after:.9f} "
              f"(delta {norm_after - norm_before:+.9f})", flush=True)
        if m.get("sync_seconds"):
            print(f"[rl.sched] sync_seconds={m['sync_seconds']}s "
                  f"(excluded from step_seconds)", flush=True)
        # Save on the step number itself (0/10/20 for save_every=10) so the
        # adapter filename matches the step it was trained on; the old
        # (step+1)%N wrote steps 9/19/29.
        if int(save_every or 0) > 0 and (
                step % int(save_every) == 0 or step == 0):
            policy.save_adapter(os.path.join(out_dir, f"adapter_step{step:03d}"))
    return history