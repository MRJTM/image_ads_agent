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

try:  # package mode (code.rl.scheduler) vs script mode (python code/rl/*.py)
    from .async_buffer import AsyncRollout, async_enabled
except ImportError:  # pragma: no cover
    from async_buffer import AsyncRollout, async_enabled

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
    """Background nvidia-smi sampler; per-step windows are marked by the caller.

    C7: samples are appended to ``sm_trace.jsonl`` incrementally (every
    ``flush_every`` samples, and whenever ``flush()`` is called) instead of
    only on a clean ``stop()``: a platform kill used to lose the whole trace.
    Memory keeps only the last ``keep_seconds`` (step windows are minutes).
    """

    def __init__(self, out_dir: Optional[str] = None, interval: float = 0.5,
                 enabled: bool = True, flush_every: Optional[int] = None,
                 keep_seconds: Optional[float] = None):
        self.out_dir = out_dir
        self.interval = float(interval)
        self.enabled = bool(enabled)
        self.trace: List[Tuple[float, Dict[int, Dict[str, float]]]] = []
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = time.time()
        self.flush_every = int(flush_every if flush_every is not None
                               else os.environ.get("RL_SM_FLUSH_EVERY", "100"))
        self.keep_seconds = float(keep_seconds if keep_seconds is not None
                                  else os.environ.get("RL_SM_KEEP_SECONDS", "3600"))
        self._unflushed = 0          # samples in self.trace not yet on disk
        self.flushed_total = 0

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
                self.add_sample(time.time(), st)
            self._stop.wait(self.interval)

    def add_sample(self, t: float, st: Dict[int, Dict[str, float]]) -> None:
        with self._lock:
            self.trace.append((t, st))
            self._unflushed += 1
            due = self.flush_every > 0 and self._unflushed >= self.flush_every
        if due:
            self.flush()

    def flush(self) -> int:
        """Append not-yet-written samples to sm_trace.jsonl; trim memory."""
        if not self.out_dir:
            return 0
        path = os.path.join(self.out_dir, "sm_trace.jsonl")
        with self._io_lock:
            with self._lock:
                n = min(self._unflushed, len(self.trace))
                rows = self.trace[len(self.trace) - n:] if n else []
                self._unflushed = 0
                if self.keep_seconds > 0 and self.trace:
                    cut = self.trace[-1][0] - self.keep_seconds
                    if self.trace[0][0] < cut:
                        self.trace = [r for r in self.trace if r[0] >= cut]
            if not rows:
                return 0
            body = "".join(
                json.dumps({"t": round(t, 3),
                            "gpus": {str(k): v for k, v in st.items()}}) + "\n"
                for t, st in rows)
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                             0o644)
                try:
                    os.write(fd, body.encode("utf-8"))
                finally:
                    os.close(fd)
            except OSError as e:  # noqa: BLE001 - sampling must never kill a run
                print(f"[rl.sched] sm trace flush failed: {e}", flush=True)
                return 0
            self.flushed_total += len(rows)
            return len(rows)

    def stop(self, dump: bool = True) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        if dump:
            self.dump()

    def dump(self) -> None:
        if not self.out_dir:
            return
        self.flush()
        path = os.path.join(self.out_dir, "sm_trace.jsonl")
        print(f"[rl.sched] sm trace -> {path} ({self.flushed_total} samples "
              f"appended incrementally)", flush=True)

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


# ---------------------------------------------------------------------------
# B1 Fix #3: image-path content gate, applied BEFORE the FLUX render.
#
# The plan-RM gate above checks Chinese layout text; an image plan's payload
# is English prompts, so it needs its own checks.  A plan whose prompt is not
# English, is badly under/over-long, invents a price, or throws away every
# candidate reference image is a bad render we can skip entirely -- rendering
# it burns a FLUX slot and then teaches the policy from a garbage image.
# ---------------------------------------------------------------------------
_IMG_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")
_IMG_PRICE_RE = re.compile(r"\b(discount|free|off)\b", re.IGNORECASE)


def _img_gate_enabled() -> bool:
    return (str(os.environ.get("IMG_GATE", "1")).strip().lower()
            not in _GATE_FALSY)


def img_gate_reason(plan: Optional[Dict[str, Any]], case: Dict[str, Any],
                    n_candidates: int = 0) -> Optional[str]:
    """Why an image-path plan fails the pre-render gate, or None if it passes."""
    if not isinstance(plan, dict):
        return "gate: no plan"
    imgs = plan.get("imgs") or {}
    if not isinstance(imgs, dict) or not imgs:
        return "gate: no imgs"
    product = case.get("product") or {}
    price = product.get("price") if isinstance(product, dict) else None
    has_price = price not in (None, "", [], {})
    max_cjk = _env_float("IMG_GATE_MAX_CJK", 0.10)
    min_words = int(_env_float("IMG_GATE_MIN_WORDS", 25))
    max_words = int(_env_float("IMG_GATE_MAX_WORDS", 220))
    # 20261201 review P0-1: the ``plan`` field reached no reward at all on the
    # image path (CTR sees images only), so it drifted to English / copied
    # prompt text.  It must be mostly Chinese (punctuation excluded).
    # IMG_GATE_PLAN_CJK_MIN=0 disables the check.
    plan_cjk_min = _env_float("IMG_GATE_PLAN_CJK_MIN", 0.5)
    if plan_cjk_min > 0:
        ptxt = str(plan.get("plan") or "")
        pc = gate_cjk_ratio(ptxt)
        if pc < plan_cjk_min:
            return (f"gate: plan field not Chinese ({pc:.2f} cjk < "
                    f"{plan_cjk_min:.2f})")
    all_empty_refs = True
    for key, spec in imgs.items():
        if not isinstance(spec, dict):
            return f"gate: {key} is not an object"
        prompt = str(spec.get("prompt") or "")
        if not prompt.strip():
            return f"gate: {key}.prompt empty"
        cjk = gate_cjk_ratio(prompt)
        if cjk > max_cjk:
            return f"gate: {key}.prompt non-English ({cjk:.2f} cjk > {max_cjk:.2f})"
        n_words = len(_IMG_WORD_RE.findall(prompt))
        if n_words < min_words:
            return f"gate: {key}.prompt {n_words} words < {min_words}"
        if max_words and n_words > max_words:
            return f"gate: {key}.prompt {n_words} words > {max_words}"
        if not has_price and (_IMG_PRICE_RE.search(prompt)
                              or "$" in prompt or "%" in prompt):
            return (f"gate: {key}.prompt claims price/discount but "
                    "product.price is empty")
        refs = spec.get("ref")
        if refs:
            all_empty_refs = False
    if n_candidates > 0 and all_empty_refs:
        return "gate: all ref=[] despite candidate reference images"
    return None


# ---------------------------------------------------------------------------
# B1 Fix #4: relevance hard gate on the image path.
#
# A rendered plan whose images are "低相关" to the query is off-brand even if
# CTR likes it.  ``score_relevance`` (code/reward/score_carousel.py) gives the
# 高/中/低 label; a 低相关 plan is floored just above the group floor so it can
# never outrank a legit plan.  IMG_REL_GATE=0 restores the old behaviour.
# ---------------------------------------------------------------------------
_REWARD_MOD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reward")
_REL_FN_CACHE: Dict[str, Any] = {"tried": False, "fn": None}


def _img_rel_gate_enabled() -> bool:
    return (str(os.environ.get("IMG_REL_GATE", "1")).strip().lower()
            not in _GATE_FALSY)


def _relevance_fn():
    """Lazy import of ``score_relevance``; None if the model stack is absent."""
    if _REL_FN_CACHE["tried"]:
        return _REL_FN_CACHE["fn"]
    _REL_FN_CACHE["tried"] = True
    try:
        import sys as _sys
        if _REWARD_MOD_DIR not in _sys.path:
            _sys.path.insert(0, _REWARD_MOD_DIR)
        import score_carousel  # type: ignore
        _REL_FN_CACHE["fn"] = score_carousel.score_relevance
    except Exception as exc:  # noqa: BLE001 - gate is best-effort
        print(f"[rl.rel_gate] score_relevance unavailable: {exc!r}",
              flush=True)
        _REL_FN_CACHE["fn"] = None
    return _REL_FN_CACHE["fn"]


def plan_relevance_pass(rel_fn, case: Dict[str, Any],
                        rec: Dict[str, Any]) -> bool:
    """True when a rendered plan's images are not 低相关 (errors count as pass)."""
    imgs = [p for p in (rec.get("images") or []) if os.path.isfile(p)]
    if not imgs:
        return True
    try:
        r = rel_fn(case, imgs)
    except Exception as exc:  # noqa: BLE001 - never kill a step on the model
        print(f"[rl.rel_gate] score_relevance raised: {exc!r}", flush=True)
        return True
    if not isinstance(r, dict) or r.get("error"):
        return True
    return r.get("label") != "低相关"


# ---------------------------------------------------------------------------
# 20261201 修复img-ctr_reward口径: relevance gate must not fail open silently.
#
# The legacy ``plan_relevance_pass`` above treats "model missing / raised /
# returned error" as PASS, so a broken gate let every 低相关 plan keep its CTR
# reward with no trace in the metrics.  The training and validation paths now
# go through ``apply_relevance_gate`` instead:
#
#   IMG_REL_GATE_ON_ERROR=fail     (default) any unavailability / exception /
#                                  error result raises RelGateError -> the run
#                                  stops (fail-fast).
#   IMG_REL_GATE_ON_ERROR=degrade  the sample keeps its CTR reward but is
#                                  tagged ``rel_pass=None``; the step row
#                                  carries ``rel_gate_active`` (0 when the
#                                  gate is unavailable) and ``rel_error_rate``
#                                  so RunGuard (RL_UTIL_REL_ERR_MAX) can stop.
#
# ``relevance_readiness_probe`` runs once at startup (run_debug) on a
# synthetic image so a missing ckpt/stack is found before step 0.
# ---------------------------------------------------------------------------
class RelGateError(RuntimeError):
    """Relevance gate is configured on but cannot judge (fail-fast mode)."""

    rl_fatal = True


_REL_LABELS = ("高相关", "中相关", "低相关")


def rel_gate_on_error() -> str:
    """``fail`` (alias ``stop``; default) or ``degrade``."""
    raw = str(os.environ.get("IMG_REL_GATE_ON_ERROR", "fail")).strip().lower()
    return "degrade" if raw in ("degrade", "pass", "warn") else "fail"


def rel_unjudged_policy() -> str:
    """What a DEGRADED (unjudged) render earns: ``floor`` (default,
    fail-closed: it can never outrank a judged legit plan) or ``ctr``
    (fail-open, the pre-20261201 behaviour, opt-in only)."""
    raw = str(os.environ.get("IMG_REL_UNJUDGED", "floor")).strip().lower()
    return "ctr" if raw in ("ctr", "open", "pass") else "floor"


def _rec_scored_images(rec: Dict[str, Any]) -> List[str]:
    """The images the CTR scorer actually used for this rec (see rollout).

    ``scored_images`` is written by ``RolloutEngine.score_plan``; recs from
    fakes/legacy code fall back to "files that exist".
    """
    imgs = rec.get("scored_images")
    if imgs is None:
        imgs = rec.get("images") or []
    return [p for p in imgs if os.path.isfile(p)]


def relevance_check(rel_fn, case: Dict[str, Any], rec: Dict[str, Any]
                    ) -> Tuple[Optional[bool], Optional[str]]:
    """``(passed, error)``; ``passed`` is None whenever the gate could not judge."""
    imgs = _rec_scored_images(rec)
    if not imgs:
        return None, "no scored image to judge"
    try:
        r = rel_fn(case, imgs)
    except Exception as exc:  # noqa: BLE001 - classified by the caller
        return None, f"score_relevance raised: {type(exc).__name__}: {exc}"[:300]
    if not isinstance(r, dict):
        return None, f"score_relevance returned {type(r).__name__}"
    if r.get("error"):
        return None, f"score_relevance error: {r.get('error')}"[:300]
    if r.get("label") not in _REL_LABELS:
        return None, f"score_relevance bad label {r.get('label')!r}"
    return r.get("label") != "低相关", None


def apply_relevance_gate(case: Dict[str, Any], img_recs: Dict[int, Dict[str, Any]],
                         rel_fn_getter=None) -> Dict[str, Any]:
    """Run the relevance gate over one case's CTR-scored renders (in place).

    Sets ``rec["rel_pass"]`` (True/False, or None when degraded) on every rec
    with a CTR score.  Returns per-case counters.  Shared verbatim by
    ``run_step`` (training) and ``val_eval`` (validation).
    """
    out = {"rel_enabled": _img_rel_gate_enabled(), "rel_gate_active": 1,
           "rel_checked": 0, "rel_rejects": 0, "rel_errors": 0}
    if not out["rel_enabled"]:
        out["rel_gate_active"] = 0
        return out
    todo = [g for g, r in sorted(img_recs.items()) if r.get("score") is not None]
    if not todo:
        return out
    mode = rel_gate_on_error()
    rel_fn = (rel_fn_getter or _relevance_fn)()
    if rel_fn is None:
        msg = ("relevance gate IMG_REL_GATE=1 but score_relevance is "
               "unavailable")
        if mode == "fail":
            raise RelGateError(msg + " (set IMG_REL_GATE=0 to disable or "
                               "IMG_REL_GATE_ON_ERROR=degrade to continue)")
        print(f"[rl.rel_gate] DEGRADED: {msg}", flush=True)
        out["rel_gate_active"] = 0
        for g in todo:
            img_recs[g]["rel_pass"] = None
            img_recs[g]["rel_error"] = "unavailable"
        out["rel_errors"] = len(todo)
        out["rel_checked"] = len(todo)
        return out
    for g in todo:
        rec = img_recs[g]
        passed, err = relevance_check(rel_fn, case, rec)
        out["rel_checked"] += 1
        if err is not None:
            if mode == "fail":
                raise RelGateError(
                    f"case={case.get('carousel_id')} plan={g}: {err}")
            print(f"[rl.rel_gate] DEGRADED case={case.get('carousel_id')} "
                  f"plan={g}: {err}", flush=True)
            rec["rel_pass"] = None
            rec["rel_error"] = err
            out["rel_errors"] += 1
            continue
        rec["rel_pass"] = bool(passed)
        if not passed:
            out["rel_rejects"] += 1
    return out


def write_rel_probe_image(path: str) -> str:
    """Write the readiness-probe PNG: 256x256 seeded RGB noise (~196 KB).

    A solid-colour PNG compresses to ~156 bytes, below the 1024-byte floor in
    ``score_carousel._valid_image``, so the probe could never pass (smoke r3,
    2026-12-01).  Noise does not compress, which keeps it well above 1 KB.
    """
    import random
    from PIL import Image  # type: ignore
    rng = random.Random(20261201)
    data = bytes(rng.getrandbits(8) for _ in range(256 * 256 * 3))
    Image.frombytes("RGB", (256, 256), data).save(path)
    return path


def relevance_readiness_probe(rel_fn_getter=None, device: Optional[str] = None
                              ) -> Dict[str, Any]:
    """Startup check that the relevance gate can actually judge an image.

    Runs ``score_relevance`` on a synthetic 256x256 noise PNG.  Returns a status
    dict; in fail-fast mode (default) a not-ready gate raises RelGateError.
    No-op (``{"rel_gate_active": 0}``) when IMG_REL_GATE=0.
    """
    if not _img_rel_gate_enabled():
        return {"rel_gate_active": 0, "rel_probe": "disabled"}
    import tempfile
    t0 = time.time()
    err: Optional[str] = None
    label = None
    rel_fn = (rel_fn_getter or _relevance_fn)()
    if rel_fn is None:
        err = "score_relevance unavailable (import failed)"
    else:
        try:
            from PIL import Image  # type: ignore
            with tempfile.TemporaryDirectory(prefix="rel_probe_") as td:
                p = write_rel_probe_image(os.path.join(td, "probe.png"))
                r = rel_fn({"carousel_id": "__rel_probe__",
                            "query": "red shoes"}, [p])
            if not isinstance(r, dict):
                err = f"probe returned {type(r).__name__}"
            elif r.get("error"):
                err = f"probe error: {r.get('error')}"
            elif r.get("label") not in _REL_LABELS:
                err = f"probe bad label {r.get('label')!r}"
            else:
                label = r.get("label")
        except Exception as exc:  # noqa: BLE001
            err = f"probe raised {type(exc).__name__}: {exc}"
    st = {"rel_gate_active": int(err is None), "rel_probe_label": label,
          "rel_probe_error": err,
          "rel_probe_seconds": round(time.time() - t0, 2),
          "rel_gate_on_error": rel_gate_on_error()}
    print(f"[rl.rel_gate] readiness probe: {st}", flush=True)
    if err is not None and rel_gate_on_error() == "fail":
        raise RelGateError(f"relevance gate not ready: {err} (set "
                           "IMG_REL_GATE=0 to disable or "
                           "IMG_REL_GATE_ON_ERROR=degrade to continue)")
    return st


# Image-path sample statuses (one per plan), shared by train and val.
IMG_STATUS_OK = "ok"                    # complete render, CTR score, relevant
IMG_STATUS_REL_FAIL = "rel_fail"        # 低相关 -> floor + IMG_REL_FAIL_BONUS
IMG_STATUS_REL_UNJUDGED = "rel_unjudged"  # gate degraded -> floor (default)
IMG_STATUS_RENDER_FAIL = "render_fail"  # no usable image / CTR None
IMG_STATUS_PARTIAL = "render_partial"   # fewer than expected images ok
IMG_STATUS_RENDER_ERROR = "render_error"  # render future raised
IMG_STATUS_GATE_FAIL = "gate_fail"      # pre-render IMG_GATE rejection
IMG_STATUS_PARSE_FAIL = "parse_fail"    # completion did not parse
IMG_FAIL_STATUSES = (IMG_STATUS_RENDER_FAIL, IMG_STATUS_PARTIAL,
                     IMG_STATUS_RENDER_ERROR)


# 20261201 round3 P1-A: render errors the POLICY caused (nothing to render).
# Every other render error text (worker exception, pipe, timeout, CUDA,
# protocol...) is infrastructure.
_POLICY_RENDER_ERRORS = ("empty prompt", "plan has no images")
# round4/round5 (round4_review P2-b): a content/safety-filter REJECTION is also
# the policy's doing (masking it would let a policy dodge negative gradients
# with filtered prompts).  round4 matched bare substrings ("safety",
# "inappropriate", ...), which also hit infra text such as
# "OSError: [Errno 25] Inappropriate ioctl for device".  Now the worker's
# message itself (after the rollout's "<img key>: " prefix) must START with a
# filter verdict, or carry the structured marker ``SAFETY_FILTER:``; an
# exception string ("OSError: ...", "worker error: ...") never matches.
# Note: flux_worker / code/image_gen have no safety filter today, so this
# only fires if one is added (or a test worker reports it).
_SAFETY_FILTER_RE = re.compile(
    r"^(?:safety[ _-]?filter|safety[ _-]?checker|nsfw|content[ _-]?filter"
    r"|content[ _-]?policy)\b", re.IGNORECASE)
_SAFETY_FILTER_MARKER = "SAFETY_FILTER:"


def render_error_is_safety_filter(err: str) -> bool:
    """True when a rollout render error is a worker safety-filter verdict."""
    e = str(err or "").strip()
    cands = [e]
    if ": " in e:
        cands.append(e.split(": ", 1)[1].strip())   # drop "<img key>: "
    return any(c.startswith(_SAFETY_FILTER_MARKER) or _SAFETY_FILTER_RE.match(c)
               for c in cands)


_NEUTRAL_RENDER_ERRORS = ("partial render", "no valid image generated")


def render_failure_is_infra(rec: Optional[Dict[str, Any]]) -> bool:
    """True when a failed/partial render failed for infrastructure reasons.

    "File missing" without any worker error stays a policy failure; any
    worker/exception error is infrastructure and must not be blamed on the
    plan (no -1σ penalty, not in the group statistics).
    """
    if not rec:
        return True
    errs = [str(e) for e in (rec.get("errors") or [])]
    real = [e for e in errs
            if not any(e.startswith(n) for n in _NEUTRAL_RENDER_ERRORS)]
    if not real:
        return False
    return any(not (any(pe in e for pe in _POLICY_RENDER_ERRORS)
                    or render_error_is_safety_filter(e))
               for e in real)


def img_floor_for(legit: List[float], fail_reward: float) -> float:
    """Group-dynamic image floor (B1 Fix #2): strictly below every legit plan.

    20261201 review P0-1: the gap below the worst legit plan is
    ``max(IMG_FLOOR_MARGIN, IMG_FLOOR_STD_K * std(legit))`` -- a fixed 2.0
    was "one slightly worse plan" when the legit spread is 1-6.
    ``IMG_FLOOR_STD_K=0`` restores the fixed margin.
    """
    if str(os.environ.get("IMG_DYN_FLOOR", "1")).strip().lower() in _GATE_FALSY:
        return float(fail_reward)
    if legit:
        margin = max(1e-3, _env_float("IMG_FLOOR_MARGIN", 2.0))
        k = max(0.0, _env_float("IMG_FLOOR_STD_K", 1.0))
        if k > 0 and len(legit) > 1:
            mu = sum(legit) / len(legit)
            sd = (sum((x - mu) ** 2 for x in legit) / len(legit)) ** 0.5
            margin = max(margin, k * sd)
        return min(legit) - margin
    return _env_float("IMG_EMPTY_FLOOR", -25.0)


def img_fail_adv_penalty() -> float:
    """IMG_FAIL_ADV_PENALTY (default 1.0): absolute advantage penalty (σ
    units, added after group normalization) for every non-``ok`` image-path
    sample.  0 disables (pure group-relative advantages)."""
    return max(0.0, _env_float("IMG_FAIL_ADV_PENALTY", 1.0))


def assign_img_group_rewards(n: int, parsed_ok: List[bool],
                             gate_rejects: Dict[int, str],
                             img_recs: Dict[int, Dict[str, Any]],
                             fail_reward: float
                             ) -> Tuple[List[Dict[str, Any]], float]:
    """PURE: one case's image-path outcomes -> per-plan reward + status.

    Inputs are what the sample -> gate -> render -> relevance stages left
    behind; nothing here touches a model, a file or a GPU, so training
    (``run_step``) and validation (``val_eval``) give bit-identical rewards
    for identical inputs.  Each output dict has ``reward``, ``status``,
    ``raw_score`` (unshaped CTR, None if unscored), ``rel_pass`` and
    ``floor``.  Returns ``(outcomes, floor)``.
    """
    unjudged_closed = rel_unjudged_policy() == "floor"

    def _unjudged(rec: Dict[str, Any]) -> bool:
        # rel gate was ON but could not judge (degrade mode).  rel_pass=None
        # WITHOUT rel_error means "gate off" and stays legit.
        return bool(rec.get("rel_error")) and rec.get("rel_pass") is None

    legit: List[float] = []
    for g, rec in img_recs.items():
        if (rec.get("score") is not None and rec.get("rel_pass", True) is not False
                and not (unjudged_closed and _unjudged(rec))
                and _finite(rec.get("reward"))):
            legit.append(float(rec["reward"]))
    floor = img_floor_for(legit, fail_reward)
    rel_bonus = _env_float("IMG_REL_FAIL_BONUS", 0.5)
    outs: List[Dict[str, Any]] = []
    for g in range(int(n)):
        rec = img_recs.get(g)
        o: Dict[str, Any] = {"plan_idx": g, "floor": floor, "raw_score": None,
                             "rel_pass": None, "infra": False}
        if rec is not None:
            score = rec.get("score")
            o["raw_score"] = (float(score) if score is not None
                              and _finite(score) else None)
            o["rel_pass"] = rec.get("rel_pass")
            if "score" in rec and score is None:
                o["status"] = (IMG_STATUS_PARTIAL if rec.get("render_partial")
                               else IMG_STATUS_RENDER_FAIL)
                o["reward"] = floor
                o["infra"] = render_failure_is_infra(rec)
            elif score is not None and rec.get("rel_pass", True) is False:
                o["status"] = IMG_STATUS_REL_FAIL
                o["reward"] = floor + rel_bonus
            elif score is not None and unjudged_closed and _unjudged(rec):
                # 20261201 review: a degraded gate must not be fail-open at
                # the reward level -- an unjudged render is NOT legit.
                o["status"] = IMG_STATUS_REL_UNJUDGED
                o["reward"] = floor
                o["infra"] = True     # relevance model down, not the plan
            else:
                # Legit (or a legacy rec without a ``score`` key, which keeps
                # whatever reward it carries -- historical behaviour).
                o["status"] = IMG_STATUS_OK
                o["reward"] = float(rec.get("reward") or 0.0)
        elif g in gate_rejects:
            o["status"] = IMG_STATUS_GATE_FAIL
            o["reward"] = floor
        elif g < len(parsed_ok) and parsed_ok[g]:
            # Parsed and passed the gate, but the render future raised / was
            # lost: an image failure, not a parse failure.
            o["status"] = IMG_STATUS_RENDER_ERROR
            o["reward"] = floor
            o["infra"] = True
        else:
            o["status"] = IMG_STATUS_PARSE_FAIL
            o["reward"] = floor
        outs.append(o)
    return outs, floor


def evaluate_img_group(rollout, case: Dict[str, Any], parsed_ok: List[bool],
                       gate_rejects: Dict[int, str],
                       rendered: Dict[int, Dict[str, Any]],
                       fail_reward: float, rel_fn_getter=None
                       ) -> Tuple[List[Dict[str, Any]], float,
                                  Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """render recs -> CTR (finish_plan) -> relevance gate -> pure reward.

    ``rendered`` maps plan index to the raw ``render_plan`` rec (plans that
    were gated/unparsed/lost are simply absent).  Used by BOTH the training
    step and validation, which is the whole point: one code path, one 口径.
    Returns ``(outcomes, floor, img_recs, rel_stats)``.
    """
    img_recs: Dict[int, Dict[str, Any]] = {}
    for g, rec in sorted(rendered.items()):
        img_recs[g] = rollout.finish_plan(case, rec)
    rel_stats = apply_relevance_gate(case, img_recs, rel_fn_getter)
    outs, floor = assign_img_group_rewards(
        len(parsed_ok), parsed_ok, gate_rejects, img_recs, fail_reward)
    return outs, floor, img_recs, rel_stats


class PlanGate:
    """Hard pass/fail content gate for one sampled (plan, completion) pair."""

    ENV_KEYS = ("PLAN_GATE", "PLAN_GATE_CJK", "PLAN_GATE_MIN_CHARS",
                "PLAN_GATE_MIN_TOKENS", "PLAN_GATE_MIN_WORDS",
                "PLAN_GATE_MAX_TOKENS", "PLAN_GATE_MAX_CHARS")

    def __init__(self, enabled: bool = True, cjk_min: float = 0.70,
                 min_chars: int = 60, min_tokens: int = 0,
                 min_words: int = 5, max_tokens: int = 450,
                 max_chars: int = 1200):
        self.enabled = bool(enabled)
        self.cjk_min = min(1.0, max(0.0, float(cjk_min)))
        self.min_chars = max(0, int(min_chars))
        self.min_tokens = max(0, int(min_tokens))
        self.min_words = max(0, int(min_words))
        # Upper bounds (see module docstring on the length-inflation hack):
        # a plan that pads itself long enough to risk max_new_tokens
        # truncation must be gated BEFORE it self-destructs, not after.
        # 0 disables the corresponding bound.
        self.max_tokens = max(0, int(max_tokens))
        self.max_chars = max(0, int(max_chars))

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
            min_tokens=_num("PLAN_GATE_MIN_TOKENS", 0, int),
            min_words=_num("PLAN_GATE_MIN_WORDS", 5, int),
            max_tokens=_num("PLAN_GATE_MAX_TOKENS", 450, int),
            max_chars=_num("PLAN_GATE_MAX_CHARS", 1200, int),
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
        if self.max_chars and st["chars"] > self.max_chars:
            return False, f"gate: chars {st['chars']} > {self.max_chars}"
        cjk_r = gate_cjk_ratio(plan_text)
        if cjk_r < self.cjk_min:
            return False, f"gate: cjk_ratio(no punct) {cjk_r:.3f} < {self.cjk_min}"
        n_tok = len(token_ids or [])
        if n_tok < self.min_tokens:
            return False, f"gate: tokens {n_tok} < {self.min_tokens}"
        if self.max_tokens and n_tok > self.max_tokens:
            return False, f"gate: tokens {n_tok} > {self.max_tokens}"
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
                "min_words": self.min_words, "max_tokens": self.max_tokens,
                "max_chars": self.max_chars}

    # Alias kept for callers/docs that refer to it as ``describe()``.
    describe = as_dict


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


# F3: errors that say "the sampler/engine is down", not "this case is bad".
# A case must never be blacklisted (shared BAD_CASES_FILE, skipped forever by
# every later run) because vLLM died or timed out under it.  HTTP 4xx (e.g.
# 400 context too long / undecodable image) stays a case-level error.
_INFRA_PATTERNS = (
    "vllm request", "http 5", "timed out", "timeout", "connection refused",
    "connection reset", "remotedisconnected", "remote end closed",
    "broken pipe", "not ready", "urlerror", "errno 111", "errno 104",
    "cuda error", "out of memory", "engine dead", "enginedeaderror",
)


def is_infra_error(err: Any) -> bool:
    text = (f"{type(err).__name__}: {err}" if isinstance(err, BaseException)
            else str(err or "")).lower()
    return any(p in text for p in _INFRA_PATTERNS)


def _sample_attempts() -> int:
    try:
        return max(1, int(os.environ.get("RL_SAMPLE_ATTEMPTS", "2")))
    except ValueError:
        return 2


def _sample_one(policy, case: Dict[str, Any], group_size: int,
                temperature: float, top_p: float, s: Optional[int],
                policy_batch: Optional[int]) -> Dict[str, Any]:
    """Sample one case; never raises.

    F3: a failing case is retried (``RL_SAMPLE_ATTEMPTS``, default 2) and is
    only marked ``sample_error`` (-> blacklist) when EVERY attempt failed with
    a case-level error.  If ANY attempt failed in a way that looks like
    infrastructure (vLLM down / timeout / 5xx) the bundle carries
    ``infra_error`` instead and the case is NOT blacklisted.
    """
    cid = str(case.get("carousel_id"))
    errs: List[str] = []
    exc_list: List[BaseException] = []
    for attempt in range(_sample_attempts()):
        try:
            return policy.sample(case, group_size=group_size,
                                 temperature=temperature, top_p=top_p, seed=s,
                                 batch_size=policy_batch)
        except Exception as e:  # noqa: BLE001 - one poison case must not kill the step
            if getattr(e, "rl_fatal", False):
                # 20261201: vLLM integrity violations (prompt mismatch,
                # truncated logprobs, missing token ids) are run-level, not
                # case-level: stop instead of blacklisting a healthy case.
                raise
            exc_list.append(e)
            errs.append(f"{type(e).__name__}: {e}"[:300])
            print(f"[rl.sched] sample failed for case {cid} "
                  f"(attempt {attempt + 1}): {type(e).__name__}: {e}"[:400],
                  flush=True)
    # Reference-image decode failures (e.g. PngImagePlugin text chunk
    # overflow, captcha pages) used to escape to the step level and park
    # training on the same case forever.  Replace the bundle with G empty
    # samples: they take the group floor and the step moves on.
    bundle: Dict[str, Any] = {
        "samples": [{"text": "", "token_ids": [], "old_logprobs": []}
                    for _ in range(int(group_size))],
        "candidates": {}, "prompt_len": 0, "case_id": cid,
        "sample_attempts": len(errs),
    }
    # F3 boundary: any attempt that looked like infrastructure wins. The old
    # check only inspected the LAST exception, so "attempt 1 = vLLM timeout,
    # attempt 2 = poison case" blacklisted a healthy case for good.
    if any(is_infra_error(e) for e in exc_list):
        bundle["infra_error"] = errs[-1]
    else:
        bundle["sample_error"] = errs[-1]
    return bundle


def _concurrent_sampling(policy, n: int) -> bool:
    """C9: vLLM sampling is pure HTTP; fan a group's cases out concurrently.

    Only for the vLLM facade (``policy._rollout``): the HF sampler runs on the
    policy card and must stay single-threaded.  ``RL_SAMPLE_CONCURRENT=0``
    restores the serial loop.
    """
    if n <= 1 or getattr(policy, "_rollout", None) is None:
        return False
    return str(os.environ.get("RL_SAMPLE_CONCURRENT", "1")).strip().lower() \
        not in ("0", "false", "no", "off")


def _sample_group(policy, cases_group: List[Dict[str, Any]], base_ci: int,
                  step: int, group_size: int, temperature: float, top_p: float,
                  seed: Optional[int], policy_batch: Optional[int]
                  ) -> Tuple[List[Dict[str, Any]], float]:
    """Sample every case in a group (one batched generate per case)."""
    t0 = time.time()
    seeds = [None if seed is None else int(seed) + 1000 * int(step) + base_ci + j
             for j in range(len(cases_group))]
    if _concurrent_sampling(policy, len(cases_group)):
        with ThreadPoolExecutor(max_workers=len(cases_group),
                                thread_name_prefix="vllm-req") as ex:
            futs = [ex.submit(_sample_one, policy, case, group_size,
                              temperature, top_p, seeds[j], policy_batch)
                    for j, case in enumerate(cases_group)]
            out = [f.result() for f in futs]
    else:
        out = [_sample_one(policy, case, group_size, temperature, top_p,
                           seeds[j], policy_batch)
               for j, case in enumerate(cases_group)]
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


def _buffer_for(trainer) -> Optional["AsyncRollout"]:
    """The trainer's step buffer, or None when ``ASYNC_ROLLOUT`` is off.

    Cached on the trainer so the GPU0 worker (and the prefetched slot) live
    across steps.  With the env var unset nothing is constructed and
    ``run_step`` keeps its original single-step behavior exactly.
    """
    buf = getattr(trainer, "_async_rollout", None)
    if buf is not None:
        return buf
    if not async_enabled():
        return None
    buf = AsyncRollout.from_env(getattr(trainer, "rollout", None))
    if not buf.enabled:  # from_env said off (env changed under us)
        return None
    trainer._async_rollout = buf
    return buf


def _parse_and_submit(rollout, group: List[Dict[str, Any]],
                      bundles: List[Dict[str, Any]], base_ci: int, step: int,
                      imgs_per_plan: int, plan_rm: Any, render_pool,
                      marks: Dict[str, float],
                      t_first_render: Optional[float] = None,
                      img_gate_on: bool = False
                      ) -> Tuple[List[Any], List[Optional[Any]], Optional[float]]:
    """Parse every sample of one group, then submit all renders at once.

    Split out of ``run_step`` so the async step buffer can run the exact same
    sampling+render-submission code for a *future* step (``_prefetch_step``).
    Returns ``(prepared, all_futs, t_first_render)`` where ``prepared`` is the
    list of ``(case_index, case, bundle, parsed)`` consumed by the reward loop
    and ``all_futs`` holds one render future (or None) per plan, in plan order.
    """
    from grpo import parse_plan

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
            if img_gate_on:
                greason = img_gate_reason(
                    plan, case, len(bundle.get("candidates") or []))
                if greason is not None:
                    # B1 Fix #3: reject before spending a FLUX render.
                    bundle.setdefault("_img_gate_reject", {})[g] = greason
                    all_futs.append(None)
                    continue
            if t_first_render is None:
                t_first_render = time.time()
                marks.setdefault("first_flux_start", t_first_render)
            all_futs.append(render_pool.submit(
                _render_task, rollout, case, plan, step, g, imgs_per_plan))
        prepared.append((base_ci + j, case, bundle, parsed))
    return prepared, all_futs, t_first_render


def _prefetch_step(step: int, trainer, cases: List[Dict[str, Any]],
                   group_size: int, imgs_per_plan: int, temperature: float,
                   top_p: float, seed: Optional[int], case_batch: int,
                   policy_batch: Optional[int], buf: "AsyncRollout",
                   sampled_at_step: int) -> Dict[str, Any]:
    """Sample + submit renders for a FUTURE step, on the buffer's GPU0 worker.

    ``step`` is the target step and arrives as the first positional argument
    because ``AsyncRollout.prefetch(step, fn, ...)`` submits ``fn(step, ...)``.
    ``sampled_at_step`` is the step whose update the samples are queued
    *before*, i.e. it is what makes ``staleness_steps`` exactly 1.

    Runs on the same single-thread worker that runs ``_case_loss``, so it is
    FIFO-serialized with the current step's update work: no second CUDA stream
    ever touches GPU0.  Render futures go to ``buf.render_pool`` and stay in
    flight; the consuming step resolves them per plan exactly as it does for
    the in-step pipeline.

    Anything that raises here is caught by ``AsyncRollout.take``/``wait`` and
    turns into a sync fallback for that step, never into a wrong reward.
    """
    policy = trainer.policy
    rollout = trainer.rollout
    plan_rm = getattr(rollout, "plan_rm", None)
    cb = max(1, int(case_batch))
    groups = [cases[i:i + cb] for i in range(0, len(cases), cb)]
    marks: Dict[str, float] = {}
    out: List[Any] = []
    t_first_render: Optional[float] = None
    for gi, group in enumerate(groups):
        base_ci = gi * cb
        bundles, gen_secs = _sample_group(policy, group, base_ci, step,
                                          group_size, temperature, top_p, seed,
                                          policy_batch)
        prepared, all_futs, t_first_render = _parse_and_submit(
            rollout, group, bundles, base_ci, step, imgs_per_plan, plan_rm,
            buf.render_pool, marks, t_first_render,
            img_gate_on=bool(plan_rm is None and _img_gate_enabled()))
        out.append((gen_secs, prepared, all_futs))
    return {"prepared": True, "step": int(step),
            "sampled_at_step": int(sampled_at_step), "groups": out,
            "marks": marks}


def _quantile(xs: List[float], q: float) -> float:
    order = sorted(float(x) for x in xs)
    if not order:
        return 0.0
    return order[max(0, min(len(order) - 1, int(round(q * (len(order) - 1)))))]


def _gate_parsed(gate, gate_on: bool, parsed, bundle
                 ) -> Tuple[Dict[int, bool], Dict[int, str], int]:
    """Run the hard content gate over one case's parsed samples."""
    oks: Dict[int, bool] = {}
    reasons: Dict[int, str] = {}
    n_fail = 0
    for g, (ok, plan, _e) in enumerate(parsed):
        if ok and plan is not None and gate_on:
            tok_ids = bundle["samples"][g].get("token_ids") or []
            gok, greason = gate.check(plan, tok_ids)
        else:
            gok, greason = True, None
        oks[g] = gok
        if not gok:
            reasons[g] = greason or "gate: failed"
            n_fail += 1
    return oks, reasons, n_fail


def apply_update(trainer, loss_total: Any, step: Optional[int] = None
                 ) -> Dict[str, Any]:
    """F4: clip + optimizer.step(), but never with a non-finite loss/grad.

    ``clip_grad_norm_`` returns the total norm; NaN/Inf there (or a NaN step
    loss) means at least one gradient is poisoned.  Stepping AdamW with it
    writes NaN into the LoRA weights and every later step -- the run keeps
    "working" with a dead policy.  Instead the step is skipped and flagged
    (``nan_skip=1``), and the gradients are cleared either way.
    """
    import torch

    out: Dict[str, Any] = {"nan_skip": 0, "grad_nonfinite": 0}
    params = getattr(trainer, "params", None)
    if not params:
        return out
    try:
        loss_ok = math.isfinite(float(loss_total))
    except (TypeError, ValueError):
        loss_ok = False
    gn = torch.nn.utils.clip_grad_norm_(params, trainer.max_grad_norm)
    gn_f = float(gn)
    grad_ok = math.isfinite(gn_f)
    out["grad_norm"] = round(gn_f, 6) if grad_ok else None
    if loss_ok and grad_ok:
        trainer.optimizer.step()
    else:
        out["nan_skip"] = 1
        out["grad_nonfinite"] = int(not grad_ok)
        print(f"[rl.guard] NAN_SKIP step={step} loss={loss_total} "
              f"grad_norm={gn_f}: optimizer.step() skipped, grads cleared",
              flush=True)
    trainer.optimizer.zero_grad(set_to_none=True)
    return out


def run_step(trainer, cases: List[Dict[str, Any]], step: int, group_size: int,
             imgs_per_plan: int, temperature: float = 1.0,
             top_p: float = 0.95, seed: Optional[int] = None,
             overlap: bool = True, case_batch: int = 1,
             policy_batch: Optional[int] = None,
             sampler: Optional[SmSampler] = None,
             next_cases: Optional[List[Dict[str, Any]]] = None,
             next_step: Optional[int] = None,
             next_seed: Optional[int] = None) -> Dict[str, Any]:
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

    from grpo import group_advantages, parse_plan, penalized_advantages

    policy = trainer.policy
    rollout = trainer.rollout
    plan_cjks: List[float] = []   # image path: training-side plan-field CJK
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
    case_gate_rates: List[float] = []   # M6: per-case gate failure share
    # B1 Fix #3: the image path has its own pre-render gate (English prompts).
    img_gate_on = bool(plan_rm is None and _img_gate_enabled())
    n_img_gate_rejects = 0
    n_rel_rejects = 0
    img_floors: List[float] = []
    n_unscored = 0               # B2: samples with no shaped RM score
    floors: List[float] = []     # B2: per-case group floors (plan_rm only)
    n_img_fail = 0               # image path: plans that produced no score
    n_img_partial = 0            # image path: partial renders (subset of fail)
    n_img_infra = 0              # image path: infra failures masked from loss
    n_img_fail_infra = 0         # round4: subset of n_img_fail that is infra
    n_rel_checked = 0            # relevance gate: renders judged
    n_rel_errors = 0             # relevance gate: could not judge (degrade)
    rel_active = 1               # 0 once the gate degraded in this step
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
        "mismatch_kl": 0.0, "tis_clip_frac": 0.0,
    }

    def _acc_tis(res: Dict[str, Any]) -> None:
        """P1-1: token-weighted mismatch_kl / tis_clip_frac aggregation.

        Reads the values out of ``_case_loss``'s return dict (not the
        ``_last_*`` fields), so an already-queued overlap case cannot race
        with the one currently in flight.
        """
        n = int(res.get("tis_tokens", 0) or 0)
        if not n:
            return
        if res.get("behavior_ratio_p99") is not None:
            stats.setdefault("_br99", []).append(float(res["behavior_ratio_p99"]))
            stats.setdefault("_brmax", []).append(
                float(res.get("behavior_ratio_max") or 0.0))
        if res.get("behavior_clip"):
            stats["_bc_tok"] = stats.get("_bc_tok", 0) + int(
                res.get("clip_tokens", 0) or 0)
            stats["_bc_clip"] = stats.get("_bc_clip", 0) + int(
                res.get("clipped_tokens", 0) or 0)
        stats.setdefault("_mk_samples", []).extend(
            abs(float(x)) for x in (res.get("mismatch_kl_samples") or []))
        stats["_mk_sum"] = stats.get("_mk_sum", 0.0) + float(
            res.get("mismatch_kl", 0.0)) * n
        stats["_cf_sum"] = stats.get("_cf_sum", 0.0) + float(
            res.get("tis_clip_frac", 0.0)) * n
        stats["_tis_tokens"] = stats.get("_tis_tokens", 0) + n
    sample_rows: List[Dict[str, Any]] = []
    loss_scale = 1.0 / max(1, len(cases))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    marks: Dict[str, float] = {"step_start": t_step}
    # Step-to-step double buffer (ASYNC_ROLLOUT=1, default off).  ``buf`` is
    # None unless the env var is set, so everything below takes the original
    # path when it is unset.  See code/rl/async_buffer.py.
    buf = _buffer_for(trainer)
    async_on = bool(buf is not None and buf.enabled)
    n_replicas = max(1, int(getattr(rollout, "n_replicas", 1)))
    if async_on:
        # One GPU0 worker for BOTH this step's losses and the next step's
        # prefetch sampling: two CUDA streams on GPU0 would interleave.
        # Same for the render pool: one pool of n_replicas workers means the
        # prefetched renders queue behind this step's instead of
        # oversubscribing the FLUX replicas by 2x.
        pool = buf.pool
        render_pool = buf.render_pool
    else:
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu0")
        render_pool = ThreadPoolExecutor(max_workers=n_replicas,
                                         thread_name_prefix="flux")
    # Report "overlap 1%": with the vLLM backend sampling never touches the
    # policy module (it is HTTP to another card), yet _case_loss was queued on
    # the SAME single worker behind the next group's sampling.  Give the
    # losses their own single worker so backward overlaps the next generate.
    # HF sampling (no ``_rollout``) and async mode keep the shared worker.
    loss_pool = pool
    own_loss_pool = False
    if (not async_on and getattr(policy, "_rollout", None) is not None
            and str(os.environ.get("RL_SPLIT_LOSS_POOL", "1")).strip().lower()
            not in ("0", "false", "no", "off")):
        loss_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="loss")
        own_loss_pool = True
    stats["loss_pool_split"] = int(own_loss_pool)
    groups = [cases[i:i + cb] for i in range(0, len(cases), cb)]
    # A prefetched step (sampled+submitted by the previous step) skips both
    # sampling and render submission and goes straight to rewards/losses.
    pre_groups: Optional[List[Any]] = None
    if async_on:
        payload = buf.take(step)
        if payload is not None:
            cand = list(payload.get("groups") or [])
            stats["staleness_steps"] = int(payload.get("staleness_steps", 0))
            if len(cand) == len(groups):
                pre_groups = cand
            else:
                buf.reject("group_count_mismatch")
                print(f"[rl.async] buffered step {step} has {len(cand)} groups,"
                      f" this step needs {len(groups)}; going sync", flush=True)
    t_first_render: Optional[float] = None
    t_last_render: Optional[float] = None
    if pre_groups is not None:
        # The prefetch already submitted the renders during the *previous*
        # step, so "time to first render" for this step is the moment we start
        # waiting for them.  Keeps flux_wall_seconds meaningful (and present).
        t_first_render = time.time()
        marks.setdefault("first_flux_start", t_first_render)
    pending = None
    loss_futs: List[Tuple[int, Any]] = []

    try:
        if overlap and groups and pre_groups is None:
            pending = pool.submit(_sample_group, policy, groups[0], 0, step,
                                  group_size, temperature, top_p, seed,
                                  policy_batch)
        for gi, group in enumerate(groups):
            base_ci = gi * cb
            t_wait = time.time()
            if pre_groups is not None:
                # Consuming the previous step's prefetch: sampling + render
                # submission already happened, only the render *results* are
                # awaited (per plan, below).
                gen_secs, prepared, all_futs = pre_groups[gi]
                stats["gen_seconds"] += gen_secs
                stats["policy_gen_seconds"] = stats["gen_seconds"]
                stats["gen_wait_seconds"] = stats.get("gen_wait_seconds", 0.0)
                marks.setdefault("first_sample_end", time.time())
                if gi == len(groups) - 1:
                    marks["last_sample_end"] = time.time()
            else:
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

                # Parse every sample of every case first, then submit all
                # renders so case_batch*G plans hit the replica pool at once.
                prepared, all_futs, t_first_render = _parse_and_submit(
                    rollout, group, bundles, base_ci, step, imgs_per_plan,
                    plan_rm, render_pool, marks, t_first_render,
                    img_gate_on=img_gate_on)

            if (async_on and gi == len(groups) - 1 and next_cases
                    and next_step is not None):
                # GPU0 has no more sampling to do for this step: queue the
                # NEXT step's sampling+render submission on the same single
                # worker.  It runs FIFO behind this step's remaining losses,
                # i.e. before optimizer.step(), so the prefetched plans are
                # exactly one update stale (see async_buffer.py).
                n_next = (len(next_cases) + cb - 1) // cb
                if n_next == len(groups):
                    buf.prefetch(next_step, _prefetch_step, trainer,
                                 next_cases, group_size, imgs_per_plan,
                                 temperature, top_p,
                                 (seed if next_seed is None else next_seed),
                                 cb, policy_batch, buf, step)
                else:
                    # e.g. the tail of a shard: the next chunk groups
                    # differently, so a prefetch could not be consumed.  Skip
                    # it rather than burn FLUX time on a step that must fall
                    # back to the sync path anyway.
                    print(f"[rl.async] next step {next_step} has {len(next_cases)} cases "
                          f"({n_next} groups) but this step has "
                          f"{len(groups)}; not prefetching", flush=True)

            # C6: score every case of this group with ONE text encode + ONE
            # RM forward (was: per case, and 3 CLIP calls per plan inside).
            # The gate still runs first, so a gated plan never reaches the RM.
            group_scores: Dict[int, Any] = {}
            if plan_rm is not None and hasattr(plan_rm, "score_group_plans"):
                pre_items = []
                for ci, case, bundle, parsed in prepared:
                    g_oks, g_reasons, n_fail = _gate_parsed(
                        gate, gate_on, parsed, bundle)
                    valid = [(g, plan) for g, (ok, plan, _e) in enumerate(parsed)
                             if ok and plan is not None and g_oks.get(g, True)]
                    pre_items.append((ci, case, valid, g_oks, g_reasons, n_fail))
                t_rm = time.time()
                todo = [(case, [p for _g, p in valid])
                        for _ci, case, valid, *_r in pre_items if valid]
                try:
                    flat = plan_rm.score_group_plans(todo) if todo else []
                    if len(flat) != len(todo):
                        raise ValueError(f"{len(flat)} results for {len(todo)} cases")
                except Exception as exc:  # noqa: BLE001
                    print(f"[rl.plan_rm] group score failed: {exc!r}",
                          flush=True)
                    flat = [[None] * len(p) for _c, p in todo]
                stats["plan_rm_seconds"] += time.time() - t_rm
                stats["plan_rm_calls"] = stats.get("plan_rm_calls", 0) + (
                    1 if todo else 0)
                k = 0
                for ci, case, valid, g_oks, g_reasons, n_fail in pre_items:
                    vals = None
                    if valid:
                        vals = flat[k]
                        k += 1
                    group_scores[ci] = (valid, g_oks, g_reasons, n_fail, vals)

            fi = 0
            for ci, case, bundle, parsed in prepared:
                cid = str(case.get("carousel_id"))
                n_empty = sum(1 for s_ in bundle["samples"]
                              if not s_.get("token_ids"))
                stats["empty_sample_n"] = stats.get("empty_sample_n", 0) + n_empty
                if bundle.get("infra_error"):
                    # F3: the engine failed under this case -- never blacklist.
                    stats["infra_error_n"] = stats.get("infra_error_n", 0) + 1
                    stats.setdefault("infra_errors", []).append(
                        {"case_id": cid, "error": str(bundle["infra_error"])[:200]})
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
                if plan_rm is not None and ci in group_scores:
                    marks.setdefault("first_flux_start", time.time())
                    valid, gate_oks, gate_reasons, n_fail, vals = group_scores[ci]
                    gate_fail_n += n_fail
                    case_gate_rates.append(n_fail / max(1, len(parsed)))
                    if valid:
                        if (not isinstance(vals, (list, tuple))
                                or len(vals) != len(valid)):
                            vals = [None] * len(valid)
                        plan_scores = {g: v for (g, _p), v in zip(valid, vals)}
                elif plan_rm is not None:
                    # One batched forward for this case's G plans (no images).
                    marks.setdefault("first_flux_start", time.time())
                    # F1: hard content gate runs BEFORE the RM ever sees the
                    # plan -- a reward-hacked plan (English/token-salad) must
                    # never reach score_case_plans, let alone outscore a real
                    # Chinese plan.
                    gate_oks, gate_reasons, n_fail = _gate_parsed(
                        gate, gate_on, parsed, bundle)
                    gate_fail_n += n_fail
                    case_gate_rates.append(n_fail / max(1, len(parsed)))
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
                        stats["plan_rm_calls"] = stats.get("plan_rm_calls", 0) + 1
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

                # B1 Fix #2/#4: image path.  Resolve this case's renders,
                # run the relevance hard gate, then set a *group-dynamic*
                # floor from the legit (scored and relevant) plans -- the
                # same shape as the plan-RM F2 floor, so a dead plan can
                # never outrank a real one.
                img_recs: Dict[int, Dict[str, Any]] = {}
                img_outs: List[Dict[str, Any]] = []
                img_floor = fail_reward
                if plan_rm is None:
                    # 20261201: render recs -> CTR -> relevance -> floor ->
                    # reward all go through the SAME evaluate_img_group the
                    # validation pass uses (val_eval._eval_val_shard).
                    gate_rej = bundle.get("_img_gate_reject") or {}
                    n_img_gate_rejects += len(gate_rej)
                    rendered: Dict[int, Dict[str, Any]] = {}
                    for g in range(len(bundle["samples"])):
                        fut = all_futs[fi + g]
                        if fut is None:
                            continue
                        try:
                            rec = fut.result()
                        except Exception as exc:  # noqa: BLE001
                            print(f"[rl.sched] render future raised: {exc!r}",
                                  flush=True)
                            continue
                        t_last_render = time.time()
                        rendered[g] = rec
                    img_outs, img_floor, img_recs, rel_st = evaluate_img_group(
                        rollout, case, [p[0] for p in parsed], gate_rej,
                        rendered, fail_reward, rel_fn_getter=_relevance_fn)
                    n_rel_rejects += rel_st["rel_rejects"]
                    n_rel_checked += rel_st["rel_checked"]
                    n_rel_errors += rel_st["rel_errors"]
                    if rel_st["rel_checked"]:
                        rel_active = min(rel_active,
                                         int(rel_st["rel_gate_active"]))
                    img_floors.append(img_floor)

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
                    else:
                        # Image path: the outcome was decided by the shared
                        # assign_img_group_rewards; only the row is built here.
                        o = img_outs[g]
                        st_g = o["status"]
                        if g in img_recs:
                            rec = img_recs[g]
                            rec["reward"] = o["reward"]
                            if st_g == IMG_STATUS_REL_FAIL:
                                rec["rel_fail"] = True
                        elif st_g == IMG_STATUS_GATE_FAIL:
                            # B1 Fix #3: rejected before rendering.
                            rec = {
                                "case_id": cid, "step": step, "plan_idx": g,
                                "plan_text": "",
                                "images": [], "image_records": [], "rewards": [],
                                "errors": [bundle["_img_gate_reject"][g]],
                                "reward": o["reward"], "score": None,
                                "flux_seconds": 0.0, "ctr_seconds": 0.0,
                                "gate_fail": True,
                            }
                        elif st_g == IMG_STATUS_RENDER_ERROR:
                            rec = {
                                "case_id": cid, "step": step, "plan_idx": g,
                                "plan_text": (plan.get("plan") or "")[:1000],
                                "images": [], "image_records": [], "rewards": [],
                                "errors": ["render_error: render future lost"],
                                "reward": o["reward"], "score": None,
                                "flux_seconds": 0.0, "ctr_seconds": 0.0,
                            }
                        else:
                            _err = "; ".join(errs)[:500]
                            if bundle.get("sample_error"):
                                _err = ("sample_error: " + bundle["sample_error"]
                                        + " | " + _err)
                            rec = {
                                "case_id": cid, "step": step, "plan_idx": g,
                                "plan_text": "", "images": [], "rewards": [],
                                "errors": ["parse_fail: " + _err],
                                "reward": o["reward"], "score": None,
                                "flux_seconds": 0.0, "ctr_seconds": 0.0,
                                "parse_fail": True,
                            }
                        rec["img_status"] = st_g
                        if st_g != IMG_STATUS_OK:
                            rec["floor_reward"] = round(o["floor"], 6)
                        if st_g in IMG_FAIL_STATUSES:
                            n_img_fail += 1
                            if o.get("infra"):
                                n_img_fail_infra += 1
                        if st_g == IMG_STATUS_PARTIAL:
                            n_img_partial += 1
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
                adv_pens: Optional[List[float]] = None
                adv_mask: Optional[List[bool]] = None
                if plan_rm is None and img_outs:
                    # round3 P1-A: infra failures (FLUX/relevance down) are
                    # masked out of the loss and the group statistics; only
                    # policy-caused failures get the absolute penalty.
                    adv_mask = [not o.get("infra") for o in img_outs]
                    n_img_infra += sum(1 for x in adv_mask if not x)
                    if not all(adv_mask):
                        bundle["_adv_mask"] = adv_mask
                    _pen = img_fail_adv_penalty()
                    if _pen > 0:
                        adv_pens = [(_pen if (o["status"] != IMG_STATUS_OK
                                              and not o.get("infra"))
                                     else 0.0) for o in img_outs]
                        bundle["_adv_penalty"] = adv_pens
                    for _g, (_ok, _pl, _e) in enumerate(parsed):
                        if _ok and _pl is not None:
                            plan_cjks.append(float(plan_content_stats(
                                _pl.get("plan") or "")["cjk_ratio"]))
                stats["advantages"].extend(
                    penalized_advantages(rewards, adv_pens, adv_mask))

                if plan_rm is not None:
                    n_unscored += sum(
                        1 for g in range(len(bundle["samples"]))
                        if g not in shaped_by_g)
                    floors.append(floor)

                if overlap:
                    # Serialized behind the sampling task already running on
                    # GPU0 (HF), or on its own worker (vLLM, see loss_pool).
                    loss_futs.append((ci, loss_pool.submit(
                        trainer._case_loss, bundle, rewards, plan_oks,
                        loss_scale)))
                else:
                    res = trainer._case_loss(bundle, rewards, plan_oks,
                                             loss_scale)
                    stats["tokens"] += res["tokens"]
                    stats["loss"] += res["loss"]
                    stats["nonfinite_terms"] = stats.get("nonfinite_terms", 0) + int(
                        res.get("nonfinite_terms", 0) or 0)
                    stats["policy_logprob_seconds"] += res.get(
                        "logprob_seconds", 0.0)
                    _acc_tis(res)
                    if res.get("tokens", 0) > 0:
                        stats["ratio_mean"].append(res["ratio_mean"])
                del bundle

        for _ci, fut in loss_futs:
            res = fut.result()
            stats["tokens"] += res["tokens"]
            stats["loss"] += res["loss"]
            stats["nonfinite_terms"] = stats.get("nonfinite_terms", 0) + int(
                res.get("nonfinite_terms", 0) or 0)
            stats["policy_logprob_seconds"] += res.get("logprob_seconds", 0.0)
            _acc_tis(res)
            if res.get("tokens", 0) > 0:
                stats["ratio_mean"].append(res["ratio_mean"])
    finally:
        if not async_on:
            # In async mode ``pool``/``render_pool`` are the buffer's
            # long-lived executors shared with the queued prefetch; they are
            # shut down by AsyncRollout.close() / process exit.
            render_pool.shutdown(wait=True)
            pool.shutdown(wait=True)
        if own_loss_pool:
            loss_pool.shutdown(wait=True)
    marks["last_loss_end"] = time.time()

    if async_on and next_cases and next_step is not None:
        # Block on the *sampler* only: its render futures stay in flight and
        # are awaited per plan when the next step consumes the buffer.  Doing
        # it here keeps GPU0 single-stream across clip/optimizer.step().
        buf.wait(next_step)

    stats.update(apply_update(trainer, stats.get("loss", 0.0), step=step))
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
    if plan_rm is None:
        # Image path only: share of this step's plans that produced no score
        # (render failed / CTR None / CTR raised).  The plan-rm path must stay
        # field-for-field identical, so it never writes this key.
        n_all = len(stats["parse_ok"])
        stats["img_fail_rate"] = (round(n_img_fail / n_all, 4)
                                  if n_all else 0.0)
        # B1 Fix #3/#4: pre-render gate rejections and relevance-gate
        # rejections, plus the group-dynamic floor actually used.
        if img_gate_on:
            stats["gate_fail_n"] = n_img_gate_rejects
            stats["gate_fail_rate"] = (round(n_img_gate_rejects / n_all, 4)
                                       if n_all else 0.0)
        stats["img_partial_n"] = n_img_partial
        stats["img_infra_fail_n"] = n_img_infra
        # round4 (round3_verify P2): split render failures by cause.  The
        # policy guard's degen_window reads only the policy share; an infra
        # burst is RunGuard's infra-kind ``img_infra`` criterion.
        stats["img_fail_rate_policy"] = (
            round((n_img_fail - n_img_fail_infra) / n_all, 4) if n_all else 0.0)
        stats["img_infra_fail_rate"] = (round(n_img_infra / n_all, 4)
                                        if n_all else 0.0)
        _iw = _env_float("IMG_INFRA_WARN_RATE", 0.1)
        if n_all and _iw > 0 and n_img_infra / n_all > _iw:
            print(f"[rl.sched] WARNING step={step} img_infra_fail_rate="
                  f"{n_img_infra / n_all:.3f} > {_iw:g} (masked from the "
                  f"loss; check FLUX/relevance workers)", flush=True)
        if plan_cjks:
            # 20261201 review P0-3: training-side plan-field CJK (same
            # definition as val_cjk) so a language drift can stop the run.
            stats["plan_cjk_p50"] = round(_quantile(plan_cjks, 0.5), 4)
            stats["plan_cjk_mean"] = round(sum(plan_cjks) / len(plan_cjks), 4)
        stats["img_fail_adv_penalty"] = img_fail_adv_penalty()
        if _img_rel_gate_enabled():
            stats["rel_reject_n"] = n_rel_rejects
            stats["rel_reject_rate"] = (round(n_rel_rejects / n_all, 4)
                                        if n_all else 0.0)
            # 20261201: an explicitly-visible gate state.  rel_gate_active=0
            # / rel_error_rate>0 only ever happen under
            # IMG_REL_GATE_ON_ERROR=degrade (fail mode raises instead) and
            # are what RunGuard's rel_gate criterion stops on.
            stats["rel_gate_active"] = int(rel_active)
            stats["rel_error_n"] = n_rel_errors
            stats["rel_error_rate"] = (round(n_rel_errors / n_rel_checked, 4)
                                       if n_rel_checked else 0.0)
        if img_floors:
            stats["img_floor_min"] = round(min(img_floors), 6)
            stats["img_floor_p50"] = round(_quantile(img_floors, 0.5), 6)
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
        if case_gate_rates:
            # M6: distribution over the step's cases, not just the pooled mean.
            stats["gate_fail_rate_case_p50"] = round(_quantile(case_gate_rates, 0.5), 4)
            stats["gate_fail_rate_case_p90"] = round(_quantile(case_gate_rates, 0.9), 4)
            stats["gate_fail_rate_case_max"] = round(max(case_gate_rates), 4)
    tok_lens = [int(r.get("tokens") or 0) for r in sample_rows]
    if tok_lens:
        # M6: length collapse shows in the low tail long before the mean.
        stats["plan_tokens_p10"] = _quantile(tok_lens, 0.1)
        stats["plan_tokens_p50"] = _quantile(tok_lens, 0.5)
        stats["plan_tokens_p90"] = _quantile(tok_lens, 0.9)
    stats.setdefault("infra_error_n", 0)
    stats.setdefault("empty_sample_n", 0)
    n_tis_all = int(stats.pop("_tis_tokens", 0) or 0)
    mk_sum = float(stats.pop("_mk_sum", 0.0) or 0.0)
    cf_sum = float(stats.pop("_cf_sum", 0.0) or 0.0)
    mk_samples = stats.pop("_mk_samples", None) or []
    _br99 = stats.pop("_br99", None) or []
    _brmax = stats.pop("_brmax", None) or []
    if _br99:
        # round3 P0-A: conservative step p99 = worst case-level p99.
        stats["behavior_ratio_p99"] = round(max(_br99), 4)
        stats["behavior_ratio_max"] = round(max(_brmax), 4)
    _bc_tok = int(stats.pop("_bc_tok", 0) or 0)
    _bc_clip = int(stats.pop("_bc_clip", 0) or 0)
    if _bc_tok:
        # 20261201 review P0-2: share of tokens whose gradient the
        # behaviour-policy clip zeroed (the trust region actually binding).
        stats["behavior_clip_frac"] = round(_bc_clip / _bc_tok, 6)
    if n_tis_all:
        stats["mismatch_kl"] = round(mk_sum / n_tis_all, 6)
        stats["tis_clip_frac"] = round(cf_sum / n_tis_all, 6)
    if mk_samples:
        # 20261201 review P0-2: with RL_RECOMPUTE_OLD_LP the PPO ratio is ~1
        # and clip never fires, so the vLLM/HF gap is the trust signal:
        # p95/max over completions of |mean(log p_vLLM - log p_HF)|.
        stats["mismatch_kl_p95"] = round(_quantile(mk_samples, 0.95), 6)
        stats["mismatch_kl_max"] = round(max(mk_samples), 6)
    stats["ratio_mean"] = (
        sum(stats["ratio_mean"]) / len(stats["ratio_mean"])
        if stats["ratio_mean"] else 0.0)
    if async_on:
        # Buffer counters + the trust-band check on the importance ratio.  Only
        # written in async mode: an unset ASYNC_ROLLOUT adds zero fields.
        buf.note_ratio(stats["ratio_mean"])
        stats.update(buf.stats())
        stats.setdefault("staleness_steps", 0)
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
        sm_means = [float(w["gpus"][str(i)].get("mean", -1)) for i in gpu_ids
                     if w["gpus"][str(i)].get("mean", -1) not in (-1, None)]
        if sm_means:
            # D9: the 8-card average the platform reclaims on, and the
            # idlest card, as two plain numbers.
            stats["sm_mean_all_gpus"] = round(sum(sm_means) / len(sm_means), 1)
            stats["sm_min_gpu"] = round(min(sm_means), 1)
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
    if stats["step_seconds"] > 0 and stats.get("tokens"):
        clean["tokens_per_second"] = round(stats["tokens"] / stats["step_seconds"], 1)
    if getattr(trainer, "defer_metrics_row", False):
        # C1: the caller (run_multinode / run) owns the single, final append
        # of this row; writing it here too meant a read-all/rewrite-all of
        # the whole file every step to patch the last line.
        clean["_defer_write"] = True
    else:
        with open(os.path.join(trainer.out_dir, "step_metrics.jsonl"), "a",
                  encoding="utf-8") as f:
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")
    return clean


def _append_metrics_row(path: str, row: Dict[str, Any]) -> None:
    """C1: single O_APPEND write of one complete row (see multinode.append_row)."""
    line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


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
    trainer.defer_metrics_row = True     # C1: this loop appends the row once
    history: List[Dict[str, Any]] = []
    for step in range(int(max_steps)):
        norm_before = policy.lora_norm()
        sync_seconds = 0.0
        sync_detail: Dict[str, Any] = {}
        if sync_fn is not None:
            sync_seconds = float(sync_fn(step) or 0.0)
            sync_detail = dict(getattr(sync_fn, "last_detail", {}) or {})
        t0 = time.time()
        has_next = step + 1 < int(max_steps)
        m = run_step(trainer, cases, step, group_size, imgs_per_plan,
                     temperature=temperature, top_p=top_p, seed=seed,
                     overlap=overlap, case_batch=case_batch,
                     policy_batch=policy_batch, sampler=sampler,
                     next_cases=(cases if has_next else None),
                     next_step=(step + 1 if has_next else None))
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
        m.pop("_defer_write", None)
        t_ck = time.time()
        if int(save_every or 0) > 0 and (
                step % int(save_every) == 0 or step == 0):
            policy.save_adapter(os.path.join(out_dir, f"adapter_step{step:03d}"))
        m["ckpt_seconds"] = round(time.time() - t_ck, 2)
        m["wall_seconds"] = round(time.time() - t0, 2)
        _append_metrics_row(os.path.join(out_dir, "step_metrics.jsonl"), m)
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
        # (The adapter save above is on the step number itself, 0/10/20 for
        # save_every=10, so the filename matches the step it was trained on.)
    buf = getattr(trainer, "_async_rollout", None)
    if buf is not None:
        buf.close()
    return history