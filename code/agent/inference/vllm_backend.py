#!/usr/bin/env python3
"""vLLM rollout backend for the GRPO loop (sampling only, on-policy LoRA).

Why this exists
---------------
HF's per-token decode loop spends ~40s on a G=16 group; vLLM 0.11.1 hot-loads
the current LoRA and batches the same group in ~3s.  Only the *sampling* moves:
gradients, the optimizer and ``completion_logprobs`` stay in peft/HF, so the
PPO ratio is still computed under the current parameters.

Weight freshness
----------------
vLLM 0.11.1 supports ``POST /v1/load_lora_adapter`` for Qwen3-VL (0.11.0 did
not: MM profiling assert / 75GiB first request).  Before every training step
the adapter saved by the previous step is loaded by name (0.2s class), and the
next request uses ``model=<that name>``.  Sampling is therefore ON-POLICY:
step ``s`` samples with exactly the weights training produced at ``s-1``.
``--max-loras 2`` lets us keep the old adapter until the new one is loaded;
the sync unloads it immediately after so a third step never exceeds the cap.

Prompt construction is delegated to ``Policy.build_prompt`` / ``Policy.encode``
so the tokenized prompt is byte-identical to the HF path; ``VllmPolicy``
compares the HF prompt length with vLLM's ``prompt_token_ids`` and warns on a
mismatch (a mismatch would silently corrupt the reward/ratio pairing).
"""
from __future__ import annotations

import base64
import io
import json
import os
import hashlib
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence

_AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GUARD = os.path.join(_AGENT_DIR, "script", "launch_vllm_guarded.sh")
# P2 validated this exact venv (torch 2.9.0+cu128 / transformers 4.57.6 /
# vllm 0.11.1).  0.11.0 cannot serve Qwen3-VL LoRA without OOM; do not regress.
DEFAULT_VLLM_PY = "/mnt/local/localcache00/venv_vllm2/bin/python"

# First start off bytenas FUSE can spend minutes importing torch/vllm; the entry
# stages the venv to local NVMe, but keep a generous ceiling for the fallback.
_READY_TIMEOUT_DEFAULT = float(os.environ.get("VLLM_READY_TIMEOUT", "900"))
DEFAULT_VLLM_MODEL = "/mnt/local/localcache00/qwen3vl8b"
DEFAULT_LORA_ARGS = "--enable-lora --max-loras 2 --max-lora-rank 16"

log = lambda msg: print(msg, flush=True)  # noqa: E731


def _cuda_index(value: Any) -> int:
    return int(str(value).split(":")[-1])


_FALSY = ("", "0", "false", "no", "off")


def env_flag(name: str, default: str = "0") -> bool:
    """M4: tolerant boolean env parse ("true"/"1"/"on" -> True).

    ``float(os.environ["VLLM_ENFORCE_EAGER"])`` used to raise ValueError on
    "true" before the engine was ever started.
    """
    raw = os.environ.get(name)
    if raw is None:
        raw = default
    return str(raw).strip().lower() not in _FALSY


def eager_from_env() -> bool:
    """Single source of truth for the eager default (F6: python == shell == 0)."""
    return env_flag("VLLM_ENFORCE_EAGER", "0")


def global_sweep_enabled() -> bool:
    """False under the local 4-rank launcher: never pkill other ranks' engines."""
    return env_flag("VLLM_GLOBAL_SWEEP", "1")


class VllmIntegrityError(RuntimeError):
    """vLLM returned data that breaks the old/new logprob pairing.

    ``rl_fatal`` makes scheduler._sample_one / val_eval re-raise it instead of
    turning it into a per-case sample_error (which would blacklist a healthy
    case and keep training on mis-paired ratios).
    """

    rl_fatal = True


def strict_integrity() -> bool:
    """VLLM_STRICT: prompt mismatch / truncated logprobs / missing token ids
    stop the run, and the prompt is checked on every request.

    round3 P1-C/D: default ``auto`` = on for the image line only
    (``RL_REWARD_PATH=image``, exported by train_planner_policy_step.main); the plan-ctr line
    (``RL_REWARD_PATH=plan_rm``, or unset) keeps the old warn-and-count,
    first-request-only behaviour.  ``VLLM_STRICT=1``/``0`` forces either way.
    """
    raw = str(os.environ.get("VLLM_STRICT", "auto")).strip().lower()
    if raw in ("", "auto"):
        return str(os.environ.get("RL_REWARD_PATH", "")).strip().lower() == "image"
    return raw not in _FALSY


# ---------------------------------------------------------------------------
# Engine lifecycle (always through the guarded launcher)
# ---------------------------------------------------------------------------
class VllmGuard:
    """Start/stop ``launch_vllm_guarded.sh`` and wait for the OpenAI API to answer."""

    def __init__(self, device: int, port: int, guard_script: str = DEFAULT_GUARD,
                 gpu_util: float = 0.40, max_seconds: int = 7200,
                 log_dir: str = "/tmp/vllm_guard",
                 shared: bool = False,
                 extra_args: str = "",
                 vllm_py: Optional[str] = None,
                 max_gpu_gb: Optional[float] = None,
                 enforce_eager: Optional[bool] = None,
                 restart_eager: Optional[bool] = None):
        self.device = int(device)
        self.port = int(port)
        self.guard_script = guard_script
        self.gpu_util = float(gpu_util)
        self.max_seconds = int(max_seconds)
        self.log_dir = log_dir
        self.shared = bool(shared)
        # M5: eager is an explicit constructor argument now; the retry path
        # used to set os.environ["VLLM_ENFORCE_EAGER"]="1" for the rest of the
        # process, so every later restart silently stayed in eager mode.
        self.enforce_eager = (eager_from_env() if enforce_eager is None
                              else bool(enforce_eager))
        # M5: `enforce_eager=True` is a one-shot rescue for the first start of
        # this engine. `restart()` relaunches with the mode the caller really
        # asked for (normally CUDA graphs) unless restart_eager says otherwise,
        # so one failed capture never pins every respawn to eager forever.
        self.restart_eager = (self.enforce_eager if restart_eager is None
                              else bool(restart_eager))
        self.requested_gpu_util = float(gpu_util)
        # CUDA-graph capture needs ~44 GB on an 8B-VL model (measured: 0.40 dies
        # during capture, 0.55 succeeds).  On an exclusive card we can always
        # afford that, so bump instead of silently losing the fast path; when the
        # card is shared with the policy we leave the caller's budget alone.
        # The effective value is reported (vllm_gpu_util_effective) so a 0.30
        # request that got bumped is visible in step_metrics.
        if (not self.shared and not self.enforce_eager
                and self.gpu_util < 0.55
                and not env_flag("VLLM_GPU_UTIL_STRICT", "0")):
            log(f"gpu_util {self.gpu_util:.2f} -> 0.55 (exclusive card + CUDA graphs)")
            self.gpu_util = 0.55
        self.extra_args = (extra_args if extra_args is not None
                           else os.environ.get("VLLM_EXTRA_ARGS", ""))
        if not self.extra_args.strip():
            self.extra_args = DEFAULT_LORA_ARGS
        self.vllm_py = vllm_py or os.environ.get("VLLM_PY", DEFAULT_VLLM_PY)
        self.max_gpu_gb = max_gpu_gb
        self._proc: Optional[subprocess.Popen] = None
        self.model_dir: Optional[str] = None

    # -- helpers -------------------------------------------------------
    def _base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _port_open(self, timeout: float = 1.0) -> bool:
        import socket

        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout):
                return True
        except OSError:
            return False

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def guard_log(self) -> Optional[str]:
        try:
            names = sorted(
                (n for n in os.listdir(self.log_dir)
                 if n.startswith(f"vllm_gpu{self.device}_")),
                key=lambda n: os.path.getmtime(os.path.join(self.log_dir, n)))
            if not names:
                return None
            return os.path.join(self.log_dir, names[-1])
        except OSError:
            return None

    def _log_tail(self, n: int = 25) -> str:
        path = self.guard_log()
        if not path:
            return "<no guard log>"
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return "".join(f.readlines()[-n:])
        except OSError:
            return "<unreadable guard log>"

    # -- lifecycle -----------------------------------------------------
    def start(self, model_dir: str, ready_timeout: Optional[float] = None) -> float:
        ready_timeout = float(ready_timeout or _READY_TIMEOUT_DEFAULT)
        """Launch the guarded engine on ``model_dir``; return ready seconds."""
        if self.alive():
            raise RuntimeError("vLLM is already running; stop() it first")
        if self._port_open():
            raise RuntimeError(
                f"port {self.port} already in use; another server is running")

        # vLLM caps itself at util*80G of *total* memory; the guard adds the
        # policy's baseline (shared card) or uses an absolute cap otherwise.
        engine_cap = self.max_gpu_gb or max(28.0, self.gpu_util * 80.0 + 8.0)

        os.makedirs(self.log_dir, exist_ok=True)
        env = os.environ.copy()
        env.update({
            "VLLM_PY": self.vllm_py,
            "GPU_UTIL": f"{self.gpu_util:.3f}",
            "MAX_GPU_GB": f"{engine_cap:.1f}",
            "LOGDIR": self.log_dir,
            "VLLM_EXTRA_ARGS": self.extra_args,
            # Runtime register/unregister is what makes the 0.2s hot swap
            # possible; without it /v1/load_lora_adapter returns 400.
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
            # F6: always explicit, so the shell can never pick its own default.
            "VLLM_ENFORCE_EAGER": "1" if self.enforce_eager else "0",
        })
        if self.shared:
            env["ALLOW_SHARED"] = "1"
        cmd = ["bash", self.guard_script, str(self.device), str(model_dir),
               str(self.port), str(self.max_seconds)]
        log(f"[vllm] start device={self.device} port={self.port} "
            f"util={self.gpu_util} eager={int(self.enforce_eager)} "
            f"shared={self.shared} vram_cap={engine_cap:.0f}G "
            f"lora_args={self.extra_args!r} model={model_dir}")
        self._proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL)
        self.model_dir = model_dir
        t0 = time.time()
        self.wait_ready(ready_timeout)
        return time.time() - t0

    def wait_ready(self, timeout: Optional[float] = None) -> None:
        timeout = float(timeout or _READY_TIMEOUT_DEFAULT)
        t0 = time.time()
        url = self._base_url() + "/v1/models"
        while time.time() - t0 < timeout:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"launch_vllm_guarded.sh exited rc={self._proc.returncode}; "
                    f"log tail:\n{self._log_tail()}")
            try:
                with urllib.request.urlopen(url, timeout=5) as r:
                    if r.status == 200:
                        log(f"[vllm] ready in {time.time() - t0:.1f}s")
                        return
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(2.0)
        raise RuntimeError(
            f"vLLM on port {self.port} not ready after {timeout:.0f}s; "
            f"log tail:\n{self._log_tail()}")

    def stop(self, wait: float = 90.0) -> None:
        if self._proc is None:
            return
        t0 = time.time()
        try:
            self._proc.terminate()
            self._proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            log("[vllm] guard ignored SIGTERM; killing")
            try:
                self._proc.kill()
            except OSError:
                pass
        except OSError:
            pass
        # The guard's trap reaps the engine group; give it a moment, then
        # sweep the port and (only if still bound) the engine core.
        while time.time() - t0 < 30 and self._port_open():
            time.sleep(1.0)
        if self._port_open():
            if global_sweep_enabled():
                log(f"[vllm] WARN port {self.port} still open; sweeping EngineCore")
                subprocess.run(["pkill", "-9", "-f", "VLLM::EngineCore"],
                               capture_output=True)
                time.sleep(2.0)
            else:
                # Local multi-rank: the other engines on this pod are alive and
                # healthy; only this guard's process group may be killed (the
                # guard's EXIT trap already did that).
                log(f"[vllm] WARN port {self.port} still open; global sweep "
                    f"disabled (VLLM_GLOBAL_SWEEP=0), leaving other engines")
        log(f"[vllm] stopped ({(time.time() - t0):.1f}s)")
        self._proc = None


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def _image_data_url(img: Any) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _openai_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """planner messages (PIL parts) -> OpenAI chat messages (data URLs)."""
    out: List[Dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": msg["role"], "content": content})
            continue
        parts: List[Dict[str, Any]] = []
        for part in content or []:
            kind = part.get("type")
            if kind == "text":
                parts.append({"type": "text", "text": part["text"]})
            elif kind == "image":
                parts.append({"type": "image_url",
                              "image_url": {"url": _image_data_url(part["image"])}})
            else:
                raise ValueError(f"unsupported message part: {kind!r}")
        out.append({"role": msg["role"], "content": parts})
    return out


class VllmRollout:
    """Chat-completions sampler that keeps the HF prompt construction intact.

    ``model_dir`` is the directory the *engine* loads.  On a worker pod this
    should be the node-local copy (``/mnt/local/localcache00/qwen3vl8b``); the
    policy's shared-disk path would take hours to load over FUSE.
    """

    def __init__(self, model_dir: str, port: int, venv_py: Optional[str] = None,
                 gpu_id: int = 0, *, prompt_builder: Optional[
                     Callable[[Dict[str, Any]], Any]] = None,
                 served_name: str = "qwen3vl8b", timeout: Optional[float] = None,
                 gpu_util: float = 0.40, guard_script: str = DEFAULT_GUARD,
                 shared: bool = False, max_seconds: int = 7200,
                 log_dir: str = "/tmp/vllm_guard", gen_timeout: float = 900.0,
                 extra_args: str = "", max_gpu_gb: Optional[float] = None,
                 enforce_eager: Optional[bool] = None,
                 restart_eager: Optional[bool] = None):
        self.initial_model_dir = model_dir
        self.port = int(port)
        self.timeout = float(timeout if timeout is not None
                             else _READY_TIMEOUT_DEFAULT)
        self.gen_timeout = float(gen_timeout)
        self.prompt_builder = prompt_builder
        self.served_name = served_name
        self.model_name = served_name
        self.adapter_name: Optional[str] = None
        self.adapter_seconds: Dict[str, float] = {}
        self.prompt_checks = 0
        # F6: silent-degradation counters (cumulative; run_multinode reports
        # the per-step delta).  Guarded by a lock because C9 samples the cases
        # of one group concurrently.
        self._ctr_lock = threading.Lock()
        self.counters: Dict[str, int] = {"logprob_truncated": 0,
                                         "no_token_ids": 0,
                                         "prompt_mismatch": 0,
                                         "requests": 0}
        # 20261201: first integrity violation (VLLM_STRICT=1) is latched so
        # every later request re-raises it; a retry / async-fallback path can
        # never quietly resume on a broken engine.
        self.integrity_error: Optional[str] = None
        self.guard = VllmGuard(
            device=_cuda_index(gpu_id), port=port, guard_script=guard_script,
            gpu_util=gpu_util, max_seconds=max_seconds, log_dir=log_dir,
            shared=shared, extra_args=extra_args, vllm_py=venv_py,
            max_gpu_gb=max_gpu_gb, enforce_eager=enforce_eager,
            restart_eager=restart_eager)

    def _bump(self, key: str, n: int = 1) -> None:
        with self._ctr_lock:
            self.counters[key] = self.counters.get(key, 0) + int(n)

    def counters_snapshot(self) -> Dict[str, int]:
        with self._ctr_lock:
            return dict(self.counters)

    def integrity_violation(self, kind: str, detail: str) -> None:
        """Count one integrity violation; raise (and latch) when strict."""
        self._bump(kind)
        msg = f"[vllm] {kind.upper()} {detail}"
        log(msg)
        if strict_integrity():
            with self._ctr_lock:
                if self.integrity_error is None:
                    self.integrity_error = msg
            raise VllmIntegrityError(
                msg + " (VLLM_STRICT=1: stopping; old/new logprob pairing "
                "is broken)")

    @property
    def enforce_eager(self) -> bool:
        return bool(self.guard.enforce_eager)

    # -- engine --------------------------------------------------------
    def start(self, model_dir: Optional[str] = None) -> float:
        return self.guard.start(model_dir or self.initial_model_dir, self.timeout)

    def stop(self, wait: float = 90.0) -> None:
        self.guard.stop(wait=wait)

    def restart(self, model_dir: Optional[str] = None) -> float:
        """Stop + start; the fresh engine has no adapter loaded (F3 respawn).

        M5: an eager start is a one-shot rescue, not a permanent mode. The
        respawn runs with ``guard.restart_eager`` (the mode the caller
        originally asked for, i.e. CUDA graphs). Only if that start fails do
        we fall back to eager and pin it, so a genuine CUDA-graph limitation
        costs one extra attempt instead of being retried on every respawn.
        """
        self.stop()
        self.adapter_name = None
        self.model_name = self.served_name
        md = model_dir or self.guard.model_dir or self.initial_model_dir
        want = bool(self.guard.restart_eager)
        if bool(self.guard.enforce_eager) == want:
            return self.start(md)
        self.guard.enforce_eager = want
        try:
            return self.start(md)
        except Exception as e:  # noqa: BLE001
            if want:
                raise
            log(f"[vllm] respawn without CUDA graphs failed "
                f"({type(e).__name__}: {e}); retrying with --enforce-eager")
            self.guard.enforce_eager = True
            self.guard.restart_eager = True
            try:
                self.stop()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(15.0)
            return self.start(md)

    def alive(self) -> bool:
        return self.guard.alive()

    def _request(self, path: str, payload: Dict[str, Any],
                 timeout: Optional[float] = None) -> Dict[str, Any]:
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(
                    req, timeout=timeout or self.gen_timeout) as r:
                raw = r.read().decode()
                if not raw.strip():
                    return {}
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    # load/unload_lora_adapter answer with plain text
                    # ("Success: LoRA adapter 'x' added successfully.").
                    return {"_raw": raw[:1000]}
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:2000]
            raise RuntimeError(f"vLLM HTTP {e.code} on {path}: {body}") from e
        except (urllib.error.URLError, OSError) as e:
            raise RuntimeError(
                f"vLLM request {path} failed: {e!r}; guard log:\n"
                f"{self.guard._log_tail()}") from e

    def _model_names(self) -> List[str]:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/v1/models", timeout=10) as r:
                body = json.loads(r.read().decode())
            return [str(m.get("id")) for m in (body.get("data") or [])]
        except (urllib.error.URLError, OSError, ValueError):
            return []

    def warmup(self) -> float:
        """One tiny request so the first real sample skips JIT/profiling cost."""
        t0 = time.time()
        self._request("/v1/chat/completions", {
            "model": self.served_name,
            "messages": [{"role": "user", "content": "hi"}],
            "n": 1, "temperature": 0.0, "max_tokens": 1,
        })
        secs = time.time() - t0
        log(f"[vllm] warmup {secs:.1f}s")
        return secs

    # -- LoRA hot swap -------------------------------------------------
    def load_adapter(self, adapter_dir: str, name: str) -> float:
        """Register ``adapter_dir`` as ``name``; subsequent requests use it."""
        path = os.path.abspath(os.path.expanduser(str(adapter_dir)))
        if not os.path.isdir(path):
            raise FileNotFoundError(f"adapter dir not found: {path}")
        t0 = time.time()
        res = self._request("/v1/load_lora_adapter",
                            {"lora_name": str(name), "lora_path": path},
                            timeout=max(60.0, self.timeout))
        secs = time.time() - t0
        self.adapter_name = str(name)
        self.model_name = str(name)
        self.adapter_seconds[str(name)] = round(secs, 3)
        log(f"[vllm] load_lora name={name} {secs:.3f}s "
            f"({str(res)[:120]}) path={path}")
        return secs

    def unload_adapter(self, name: Optional[str] = None) -> float:
        """Best-effort unregister; 404 means it was never loaded."""
        target = str(name or self.adapter_name or "")
        if not target:
            return 0.0
        t0 = time.time()
        try:
            self._request("/v1/unload_lora_adapter",
                          {"lora_name": target}, timeout=60.0)
            log(f"[vllm] unload_lora name={target} "
                f"{time.time() - t0:.3f}s")
        except RuntimeError as e:
            if "HTTP 404" not in str(e):
                log(f"[vllm] unload_lora name={target} ignored: {e}")
        if self.model_name == target:
            self.model_name = self.served_name
        if self.adapter_name == target:
            self.adapter_name = None
        return time.time() - t0

    def sync_adapter(self, adapter_dir: str, name: str) -> float:
        """Unload the previous adapter (max-loras=2) then load ``name``.

        Returns the wall time of the whole swap; the load itself is what the
        acceptance criterion measures (0.2s class, ≤0.5s expected).
        """
        t0 = time.time()
        if self.adapter_name and self.adapter_name != name:
            self.unload_adapter(self.adapter_name)
        self.load_adapter(adapter_dir, name)
        names = self._model_names()
        if names and name not in names:
            raise RuntimeError(
                f"load_lora_adapter returned but {name!r} is absent from "
                f"/v1/models ({names})")
        secs = time.time() - t0
        log(f"[vllm] sync_adapter name={name} total={secs:.3f}s "
            f"(load={self.adapter_seconds.get(name)}s)")
        return secs

    def use_base(self) -> float:
        """Drop the active adapter and sample from the served base model."""
        t0 = time.time()
        if self.adapter_name:
            self.unload_adapter(self.adapter_name)
        self.model_name = self.served_name
        return time.time() - t0

    # -- sampling ------------------------------------------------------
    def sample_case(self, case: Dict[str, Any], group_size: int = 4,
                    temperature: float = 1.0, top_p: float = 0.95,
                    max_new_tokens: int = 1024,
                    seed: Optional[int] = None) -> Dict[str, Any]:
        """Draw G completions for one case through the OpenAI chat API.

        Returns ``samples=[{ids, logprobs, text}]``.  The prompt is built by
        the same ``Policy.build_prompt`` callback the HF path uses.
        """
        if self.prompt_builder is None:
            raise ValueError("VllmRollout needs prompt_builder="
                             "Policy.build_prompt before sampling")
        if self.integrity_error is not None and strict_integrity():
            raise VllmIntegrityError(
                "earlier integrity violation: " + self.integrity_error)
        messages, images, candidates = self.prompt_builder(case)
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": _openai_messages(messages),
            "n": int(group_size),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_new_tokens),
            "logprobs": True,
            "top_logprobs": 0,     # required by vLLM to emit chosen logprobs
            "return_token_ids": True,
        }
        if seed is not None:
            payload["seed"] = int(seed) & 0x7FFFFFFF
        t0 = time.time()
        self._bump("requests")
        resp = self._request("/v1/chat/completions", payload)
        secs = time.time() - t0
        if "choices" not in resp:
            raise RuntimeError(
                f"chat/completions returned no choices: {str(resp)[:800]}")

        prompt_ids = resp.get("prompt_token_ids") or []
        choices = sorted(resp.get("choices") or [],
                         key=lambda c: c.get("index", 0))
        if len(choices) != int(group_size):
            log(f"[vllm] WARN asked n={group_size} got {len(choices)} choices")
        samples: List[Dict[str, Any]] = []
        for ch in choices:
            ids = ch.get("token_ids")
            lp_content = ((ch.get("logprobs") or {}).get("content") or [])
            if ids is None:
                # Old server: no ids.  Ratios need token ids, so degrade
                # loudly instead of silently pairing the wrong tokens.
                self.integrity_violation(
                    "no_token_ids",
                    f"case={case.get('carousel_id')} choice without "
                    "token_ids; text-only sample")
                ids = []
                lps: List[float] = []
            else:
                ids = [int(t) for t in ids]
                lps = [float(x.get("logprob", 0.0)) for x in lp_content]
                if len(lps) != len(ids):
                    n = min(len(lps), len(ids))
                    self.integrity_violation(
                        "logprob_truncated",
                        f"case={case.get('carousel_id')} logprob/token "
                        f"mismatch {len(lps)} vs {len(ids)}; truncating to {n}")
                    ids, lps = ids[:n], lps[:n]
            samples.append({
                "index": int(ch.get("index", len(samples))),
                "text": (ch.get("message") or {}).get("content") or "",
                "ids": ids,
                "logprobs": lps,
                "finish_reason": ch.get("finish_reason"),
                "gen_seconds": round(secs / max(1, len(choices)), 3),
            })
        return {
            "case_id": str(case.get("carousel_id")),
            "messages": messages,
            "images": images,
            "candidates": candidates,
            "prompt_len": len(prompt_ids) or None,
            "prompt_token_ids": prompt_ids,
            "served_model": self.model_name,
            "samples": samples,
            "gen_seconds": round(secs, 2),
        }


# ---------------------------------------------------------------------------
# Policy facade: identical surface, sampling via vLLM
# ---------------------------------------------------------------------------
class VllmPolicy:
    """Wrap ``Policy`` so ``.sample`` goes to vLLM; everything else delegates."""

    def __init__(self, policy: Any, rollout: VllmRollout):
        self._policy = policy
        self._rollout = rollout
        rollout.prompt_builder = policy.build_prompt
        self._prompt_checked = False
        # C9: scheduler samples one group's cases on 2 threads. The HF
        # tokenizer/processor is shared state; the current transformers build
        # only borrows it, but a future padding/truncation path would raise
        # `RuntimeError: Already borrowed` -- an error that is NOT in
        # _INFRA_PATTERNS and would blacklist a healthy case. Two lines of
        # lock make that impossible.
        self._encode_lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)

    def _prompt_violation(self, kind: str, detail: str) -> None:
        fn = getattr(self._rollout, "integrity_violation", None)
        if callable(fn):
            fn(kind, detail)  # raises under VLLM_STRICT=1
        else:
            log(f"[vllm] {kind.upper()} {detail}")
            if strict_integrity():
                raise VllmIntegrityError(f"[vllm] {kind.upper()} {detail}")

    def sample(self, case: Dict[str, Any], group_size: int = 4,
               temperature: float = 1.0, top_p: float = 0.95,
               seed: Optional[int] = None,
               batch_size: Optional[int] = None) -> Dict[str, Any]:
        """Same return shape as ``Policy.sample`` (inputs + samples + ...)."""
        res = self._rollout.sample_case(
            case, group_size=group_size, temperature=temperature,
            top_p=top_p, max_new_tokens=self._policy.max_new_tokens, seed=seed)
        with self._encode_lock:
            inputs = self._policy.encode(res["messages"], res["images"])
        hf_len = int(inputs["input_ids"].shape[1])
        vllm_len = res.get("prompt_len")
        # 20261201: checked on EVERY request (it is a cheap list compare), not
        # only the first one; under VLLM_STRICT=1 (default) any mismatch stops
        # the run via VllmIntegrityError.  VLLM_STRICT=0 keeps the old
        # first-request-only warning.
        strict = strict_integrity()
        if vllm_len and (strict or not self._prompt_checked):
            first = not self._prompt_checked
            self._prompt_checked = True
            if int(vllm_len) != hf_len:
                self._prompt_violation(
                    "prompt_mismatch",
                    f"hf={hf_len} vllm={vllm_len} case={res.get('case_id')} "
                    f"-- reward/logprob pairing is suspect")
            elif first:
                per_sample = [len(s["ids"]) for s in res["samples"]]
                log(f"[vllm] PROMPT_MATCH tokens={hf_len} "
                    f"completion_tokens={per_sample}")
            ids = res.get("prompt_token_ids") or []
            if ids:
                hf_ids = inputs["input_ids"][0].tolist()
                n = min(len(ids), len(hf_ids))
                diff = [i for i in range(n) if int(ids[i]) != int(hf_ids[i])]
                if diff:
                    i = diff[0]
                    self._prompt_violation(
                        "prompt_id_diff",
                        f"at {i} vllm={ids[i]} hf={hf_ids[i]} "
                        f"({len(diff)}/{n} differ) case={res.get('case_id')}")
        samples = [{
            "index": int(s.get("index", i)),
            "text": s["text"],
            "token_ids": list(s["ids"]),
            "old_logprobs": list(s["logprobs"]),
            "finish_reason": s.get("finish_reason"),
            "gen_seconds": s.get("gen_seconds"),
        } for i, s in enumerate(res["samples"])]
        return {
            "case_id": res["case_id"],
            "inputs": inputs,
            "prompt_len": hf_len,
            "prompt_text": inputs.get("_prompt_text", ""),
            "candidates": res["candidates"],
            "samples": samples,
        }


def default_local_adapter_dir(out_dir: str) -> Optional[str]:
    """Node-local scratch for per-step hot-load adapters (C2).

    ``RL_ADAPTER_LOCAL_DIR`` overrides; ``RL_ADAPTER_LOCAL_DIR=off`` keeps the
    legacy shared-disk behavior.  The default is unique per rank dir so four
    local ranks never share it.
    """
    raw = os.environ.get("RL_ADAPTER_LOCAL_DIR")
    if raw is not None and raw.strip().lower() in ("off", "0", "none", ""):
        return None
    tag = hashlib.md5(os.path.abspath(out_dir).encode()).hexdigest()[:12]
    root = raw.strip() if raw else os.path.join(tempfile.gettempdir(),
                                                "rl_adapters")
    return os.path.join(root, tag)


# ---------------------------------------------------------------------------
# On-policy adapter sync: previous step's adapter -> hot load
# ---------------------------------------------------------------------------
class AdapterSync:
    """Load step ``s-1``'s adapter into the running engine before step ``s``.

    The scheduler saves ``<out_dir>/adapter_stepNNN`` after training step NNN,
    so step ``s`` samples with exactly those weights.  Step 0 has no previous
    checkpoint: it uses ``--resume-from`` when given, otherwise the base model
    (an untouched LoRA is the identity).

    Adapter directories live under the shared run root (``tmp/output/rl/<run>/``);
    rank0 is the only writer.  Multi-node peer ranks must never call this with
    ``RL_ADAPTER_READONLY=1``.

    C2: when the scheduler did NOT checkpoint step ``s-1`` (``SAVE_EVERY>1``),
    the hot-load copy goes to node-local disk (``local_dir``; vLLM runs on the
    same pod and only needs to read it) instead of 167 MB/step over bytenas.
    Only the newest ``keep_local`` local copies are kept.
    """

    def __init__(self, policy: Any, rollout: VllmRollout, out_dir: str,
                 resume_from: Optional[str] = None,
                 save_fn: Optional[Callable[[str], None]] = None,
                 readonly: bool = False,
                 local_dir: Optional[str] = None,
                 keep_local: int = 2,
                 start_step: int = 0):
        self.policy = policy
        self.rollout = rollout
        self.out_dir = out_dir
        self.resume_from = os.path.abspath(os.path.expanduser(
            str(resume_from))) if resume_from else None
        # Round2 R4: the first step of a resumed run.  ``sync(step)`` there must
        # load ``resume_from`` rather than assume "step-1 is already in place"
        # (that adapter can live under another run dir, and a read-only peer
        # rank cannot produce it), so keep the boundary explicit.
        self.start_step = max(0, int(start_step or 0))
        self.save_fn = save_fn or policy.save_adapter
        self.readonly = bool(readonly or os.environ.get("RL_ADAPTER_READONLY") == "1")
        self.last_detail: Dict[str, Any] = {}
        if local_dir is None:
            local_dir = default_local_adapter_dir(out_dir)
        self.local_dir = local_dir or None
        self.keep_local = max(1, int(keep_local))

    def adapter_dir(self, step: int) -> str:
        # train_planner_policy.py writes steps/step_NNN/adapter_step000; the train_planner_policy_step
        # scheduler writes <out_dir>/adapter_stepNNN.  Prefer the former so a
        # 4x8 run shares exactly what rank0's train.py produced.
        per_step = os.path.join(self.out_dir, "steps", f"step_{step:03d}",
                                "adapter_step000")
        if os.path.isdir(per_step):
            return per_step
        return os.path.join(self.out_dir, f"adapter_step{step:03d}")

    def _ensure_adapter(self, step: int) -> tuple[Optional[str], float]:
        """Return (dir, save_seconds) for the weights trained at ``step``."""
        path = self.adapter_dir(step)
        if os.path.isfile(os.path.join(path, "adapter_config.json")):
            return path, 0.0
        if self.readonly:
            raise RuntimeError(
                f"adapter for step {step} missing at {path} and this rank is "
                f"read-only; rank0 must produce it first")
        if self.local_dir:
            path = os.path.join(self.local_dir, f"adapter_step{step:03d}")
        t0 = time.time()
        self.save_fn(path)
        if self.local_dir:
            self._prune_local()
        return path, time.time() - t0

    def _prune_local(self) -> None:
        try:
            hits = sorted((d for d in os.listdir(self.local_dir)
                           if d.startswith("adapter_step")),
                          key=lambda d: int(d[len("adapter_step"):] or 0))
        except (OSError, ValueError):
            return
        for name in hits[:-self.keep_local]:
            shutil.rmtree(os.path.join(self.local_dir, name), ignore_errors=True)

    def __call__(self, step: int) -> float:
        t0 = time.time()
        mode = "base"
        path: Optional[str] = None
        save_secs = 0.0
        load_secs = 0.0
        name: Optional[str] = None
        if step <= 0 or (self.resume_from and step == self.start_step):
            # R4: the first step of a resumed run is the resume step, not
            # "the newest adapter is already loaded".  Falling through to
            # ``_ensure_adapter(step-1)`` here would look for a step that may
            # not exist in this dir (or refuse on a read-only rank).
            if self.resume_from:
                path, mode = self.resume_from, "resume"
            else:
                self.rollout.use_base()
        else:
            path, save_secs = self._ensure_adapter(step - 1)
            mode = "step"
        if path is not None:
            name = f"step{step:03d}"
            load_secs = self.rollout.sync_adapter(path, name)
        total = time.time() - t0
        self.last_detail = {
            "step": int(step), "mode": mode, "adapter": path, "name": name,
            "save_seconds": round(save_secs, 3), "load_seconds": round(load_secs, 3),
            "sync_seconds": round(total, 3),
        }
        log(f"[rl.sync] step={step} mode={mode} adapter={path} "
            f"save={save_secs:.3f}s load={load_secs:.3f}s total={total:.3f}s")
        return total