#!/usr/bin/env python3
"""Step-to-step double buffering for the GRPO rollout (off by default).

The in-step pipeline in ``scheduler.run_step``already overlaps GPU0 sampling of
group i+1 with the FLUX render of group i, but the tail of a step is still
serial: the last case's CTR score -> logprob/backward -> optimizer step must
finish before the next step can start its own sampling, and no FLUX card has
anything to do meanwhile.

``ASYNC_ROLLOUT=1`` adds one slot of double buffering around the whole step.
The prefetch (sampling + render *submission* of step N+1) is queued on the same
single-thread GPU0 worker that runs step N's ``_case_loss`` calls, so it runs
FIFO *after* the losses but *before* ``optimizer.step()``:

    GPU0 worker:  sample(N) .. loss(N) .. | sample(N+1) submit renders(N+1)
    main thread:  ... rewards(N) ...      | wait sampler(N+1) | step(N) update
    FLUX cards :  render(N)               | render(N+1) --------------------->

so step N+1 starts with its plans already sampled and its renders already in
flight, instead of paying sample+render again from a standing start.

Correctness: the prefetched plans of step N+1 were sampled by the policy as it
was *before* step N's ``optimizer.step()``, i.e. they are exactly one update
stale (``staleness_steps == 1``).  ``GRPOTrainer._case_loss`` recomputes
``new_logprobs`` with the current policy and forms ``ratio = exp(new_lp-old_lp)``
-- precisely the importance weight for one step of off-policy data -- and the
existing PPO clip bounds it.  The GRPO math is untouched; only *when* sampling
and rendering run changes.  ``staleness_steps`` and ``ratio_mean`` are recorded
and a ratio outside ``[ASYNC_RATIO_LO, ASYNC_RATIO_HI]`` (default 0.9..1.1) is
warned about, so drift is visible without inventing a new algorithm.

Failure policy: any exception raised by the prefetch task (sampling, plan
parsing, render submission) or an empty payload drops the slot; the consuming
step then takes the plain synchronous path.  A broken prefetch can only cost
time, never correctness.  Per-case sample errors and per-plan render errors are
already contained below this layer by ``_sample_group`` / ``_render_task``.

With ``ASYNC_ROLLOUT`` unset/0 ``AsyncRollout.from_env()`` returns a disabled
instance, ``scheduler._buffer_for`` returns None, and ``run_step`` is
bit-for-bit the pre-buffer code.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Optional

_TRUE = ("1", "true", "yes", "on")
FALSE_STRINGS = ("", "0", "false", "no", "off")


def async_enabled(env: Optional[Dict[str, str]] = None) -> bool:
    """``ASYNC_ROLLOUT`` in (1, true, yes, on); anything else (incl. unset) off."""
    e = os.environ if env is None else env
    return str(e.get("ASYNC_ROLLOUT", "0")).strip().lower() in _TRUE


class AsyncRollout:
    """One-slot buffer of prefetched (sampled + render-submitted) step rollouts.

    The buffer owns the two executors a buffered step needs to outlive the step
    itself: ``pool`` (max_workers=1, GPU0 -- sampling and ``_case_loss`` must
    never run concurrently on the same module) and ``render_pool`` (one worker
    per FLUX replica).  Both are created lazily and shut down by :meth:`close`.
    """

    ENV_KEYS = ("ASYNC_ROLLOUT", "ASYNC_RATIO_LO", "ASYNC_RATIO_HI",
                "ASYNC_MAX_STALENESS")

    def __init__(self, enabled: bool = True,
                 pool: Optional[ThreadPoolExecutor] = None,
                 render_pool: Optional[ThreadPoolExecutor] = None,
                 n_replicas: int = 1, ratio_lo: float = 0.9,
                 ratio_hi: float = 1.1, max_staleness: int = 1):
        self.enabled = bool(enabled)
        self._pool = pool
        self._render_pool = render_pool
        self.n_replicas = max(1, int(n_replicas))
        self.ratio_lo = float(ratio_lo)
        self.ratio_hi = float(ratio_hi)
        self.max_staleness = max(1, int(max_staleness))
        self._slot: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()
        self.prefetched = 0      # prefetch tasks submitted
        self.reused = 0          # steps served from the buffer
        self.dropped = 0         # slots thrown away (replaced / failed / stale)
        self.fallbacks = 0       # take() returned None
        self.ratio_out = 0       # note_ratio() outside the band
        self.last_ratio: Optional[float] = None
        self.last_drop_reason = ""

    # -- construction ----------------------------------------------------
    @classmethod
    def from_env(cls, rollout: Any = None,
                 env: Optional[Dict[str, str]] = None,
                 **kw: Any) -> "AsyncRollout":
        e = os.environ if env is None else env

        def _num(key: str, default: float) -> float:
            raw = e.get(key)
            if raw is None or not str(raw).strip():
                return default
            try:
                return float(str(raw).strip())
            except (TypeError, ValueError):
                print(f"[rl.async] bad {key}={raw!r}; using {default}",
                      flush=True)
                return default

        n_rep = max(1, int(getattr(rollout, "n_replicas", 1) or 1))
        return cls(
            enabled=async_enabled(e),
            n_replicas=n_rep,
            ratio_lo=_num("ASYNC_RATIO_LO", 0.9),
            ratio_hi=_num("ASYNC_RATIO_HI", 1.1),
            max_staleness=int(_num("ASYNC_MAX_STALENESS", 1)),
            **kw,
        )

    # -- executors -------------------------------------------------------
    @property
    def pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1,
                                            thread_name_prefix="gpu0")
        return self._pool

    @property
    def render_pool(self) -> ThreadPoolExecutor:
        if self._render_pool is None:
            self._render_pool = ThreadPoolExecutor(
                max_workers=self.n_replicas, thread_name_prefix="flux")
        return self._render_pool

    # -- slot ------------------------------------------------------------
    def prefetch(self, step: int, fn: Callable[..., Any], *args: Any,
                 **kwargs: Any) -> bool:
        """Start ``fn(step, *args, **kwargs)`` on the GPU0 worker; never blocks.

        ``fn`` must sample one whole step and submit its renders, returning the
        payload consumed by ``run_step`` (see ``scheduler._prefetch_step``).
        A slot already holding another step is replaced and counted as dropped
        (its renders still run to completion; they are simply never scored).
        """
        if not self.enabled:
            return False
        with self._lock:
            if self._slot is not None:
                self.dropped += 1
                self.last_drop_reason = (f"replaced(buffered="
                                         f"{self._slot.get('step')})")
            self._slot = {"step": int(step), "payload": None, "error": None,
                          "fut": self.pool.submit(fn, int(step), *args,
                                                  **kwargs)}
            self.prefetched += 1
        return True

    def _resolve(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Materialize a slot's payload once (sampling only; renders in flight)."""
        if item.get("payload") is not None or item.get("error"):
            return item
        try:
            payload = item["fut"].result()
        except Exception as e:  # noqa: BLE001 - fall back to the sync path
            item["error"] = f"prefetch_error: {type(e).__name__}: {e}"
            return item
        if not isinstance(payload, dict) or not payload.get("prepared"):
            item["error"] = "empty_prefetch"
            return item
        item["payload"] = payload
        return item

    def wait(self, step: int) -> bool:
        """Block until the prefetched *sampler* for ``step`` is done.

        Renders stay in flight.  Called before ``optimizer.step()`` so the
        prefetch's GPU0 work is finished and cannot race the update.  The
        resolved payload is kept for the next ``take()``; a failure drops the
        slot and returns False.
        """
        with self._lock:
            item = self._slot
            if item is None or int(item["step"]) != int(step):
                return False
            item = self._resolve(item)
            if item.get("error"):
                self._slot = None
                self.dropped += 1
                self.last_drop_reason = str(item["error"])
                err = self.last_drop_reason
            else:
                return True
        print(f"[rl.async] prefetch for step {step} failed ({err}); "
              f"the step will fall back to the sync path", flush=True)
        return False

    def take(self, step: int) -> Optional[Dict[str, Any]]:
        """Claim the prefetched rollout for ``step`` (None => caller goes sync)."""
        with self._lock:
            item = self._slot
            self._slot = None
        if item is None:
            self.fallbacks += 1
            self.last_drop_reason = "no_pending"
            return None
        if int(item["step"]) != int(step):
            self.dropped += 1
            self.fallbacks += 1
            self.last_drop_reason = (
                f"step_mismatch(buffered={item['step']} want={step})")
            print(f"[rl.async] dropping buffered step {item['step']} "
                  f"(wanted {step})", flush=True)
            return None
        item = self._resolve(item)
        if item.get("error"):
            self.dropped += 1
            self.fallbacks += 1
            self.last_drop_reason = str(item["error"])
            print(f"[rl.async] prefetch for step {step} failed "
                  f"({item['error']}); falling back to sync", flush=True)
            return None
        payload = item["payload"]
        staleness = int(step) - int(payload.get("sampled_at_step", step))
        if staleness > self.max_staleness or staleness < 0:
            self.dropped += 1
            self.fallbacks += 1
            self.last_drop_reason = f"stale({staleness})"
            print(f"[rl.async] buffered step {step} is {staleness} updates "
                  f"stale (> {self.max_staleness}); falling back to sync",
                  flush=True)
            return None
        payload["staleness_steps"] = staleness
        self.reused += 1
        return payload

    def drop(self, reason: str = "") -> None:
        with self._lock:
            if self._slot is not None:
                self._slot = None
                self.dropped += 1
                if reason:
                    self.last_drop_reason = reason

    def reject(self, reason: str) -> None:
        """Undo a ``take()`` that turned out to be unusable for this step.

        ``take`` claims (and counts) the payload before ``run_step`` can check
        that its shape matches the step it was asked for; when it does not, the
        claim is given back so ``async_reused`` keeps meaning "steps actually
        scored from the buffer".
        """
        with self._lock:
            self.reused = max(0, self.reused - 1)
            self.dropped += 1
            self.last_drop_reason = reason

    # -- monitoring ------------------------------------------------------
    def note_ratio(self, ratio_mean: Any) -> bool:
        """Record ``ratio_mean``; warn when it leaves the trust band.

        One stale update should keep the importance ratio near 1.  A ratio far
        outside ``[ratio_lo, ratio_hi]`` means the policy moved under the
        prefetched data; the clipped PPO objective still keeps the step sane,
        but the run should be inspected (lower lr, or turn ASYNC_ROLLOUT off).
        """
        try:
            v = float(ratio_mean)
        except (TypeError, ValueError):
            return True
        self.last_ratio = v
        lo, hi = self.ratio_lo, self.ratio_hi
        if v < lo or v > hi:
            self.ratio_out += 1
            print(f"[rl.async] WARNING ratio_mean={v:.4f} outside "
                  f"[{lo}, {hi}] (stale rollout; clip still applies)",
                  flush=True)
            return False
        return True

    def stats(self) -> Dict[str, Any]:
        return {"async_rollout": int(self.enabled),
                "async_prefetched": self.prefetched,
                "async_reused": self.reused,
                "async_dropped": self.dropped,
                "async_fallbacks": self.fallbacks,
                "async_ratio_out": self.ratio_out,
                "async_last_ratio": self.last_ratio,
                "async_last_drop": self.last_drop_reason}

    def close(self) -> None:
        with self._lock:
            self._slot = None
        for ex in (self._render_pool, self._pool):
            if ex is not None:
                ex.shutdown(wait=False)
        self._render_pool = None
        self._pool = None