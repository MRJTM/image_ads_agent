#!/usr/bin/env python3
"""Per-step debug metrics for the GRPO loop.

This module only *observes*: it wraps ``GRPOTrainer._plan_loss`` and the
``run_step`` entrypoints, then derives richer artifacts from what the loop
already produces.  GRPO math, reward computation and sampling are untouched.

Artifacts written under a run directory (``outputs/rl/<run>``):

  step_metrics.jsonl   one enriched row per step (C1: appended once by the
                       training loop when it defers the write; otherwise the
                       last line is replaced atomically via tmp+os.replace)
  cases.jsonl          one row per case x plan
  viz/viz_manifest.json cumulative groups for the visualization page

The collector is deliberately tolerant: a missing artifact or unsupported
backend yields ``None`` for that field instead of failing the run.
"""
from __future__ import annotations

import functools
import json
import math
import os
import re
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "code", "agent"),
           os.path.join(REPO_ROOT, "code", "rl"),
           os.path.join(REPO_ROOT, "code", "reward")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DUP_THRESHOLD = 0.85  # normalized-token Jaccard at/above this counts as a duplicate


def _atomic_write(path: str, text: str) -> None:
    """C1: never leave a half-written metrics file behind (tmp + os.replace)."""
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _r(x: Any, nd: int = 4) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _mean(xs: Sequence[float]) -> Optional[float]:
    return float(sum(xs) / len(xs)) if xs else None


def _std(xs: Sequence[float]) -> Optional[float]:
    if len(xs) < 1:
        return None
    mu = sum(xs) / len(xs)
    return float((sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Pearson correlation; None when undefined (n<2 or zero variance)."""
    n = min(len(xs), len(ys))
    if n < 2:
        return None
    x = [float(v) for v in xs[:n]]
    y = [float(v) for v in ys[:n]]
    mx, my = sum(x) / n, sum(y) / n
    vx = sum((v - mx) ** 2 for v in x)
    vy = sum((v - my) ** 2 for v in y)
    if vx <= 0 or vy <= 0:
        return None
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return cov / (vx ** 0.5 * vy ** 0.5)


_TOKEN_RE = re.compile(r"[0-9A-Za-z_一-鿿]+")


def _norm_tokens(text: str) -> set:
    return set(t.lower() for t in _TOKEN_RE.findall(text or ""))


def jaccard(a: str, b: str) -> float:
    ta, tb = _norm_tokens(a), _norm_tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def duplicate_rate(texts: Sequence[str], threshold: float = DUP_THRESHOLD) -> Optional[float]:
    """Fraction of within-group plan pairs at/above the similarity threshold."""
    if len(texts) < 2:
        return 0.0 if texts else None
    pairs = same = 0
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            pairs += 1
            if jaccard(texts[i], texts[j]) >= threshold:
                same += 1
    return same / pairs if pairs else None


def _abs(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(REPO_ROOT, path))


def _load_jsonl_since(path: str, offset: int) -> Tuple[List[Dict[str, Any]], int]:
    """Read complete JSONL lines appended after ``offset``; return (rows, new_offset)."""
    if not os.path.isfile(path):
        return [], offset
    rows: List[Dict[str, Any]] = []
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    consumed = len(data)
    if data and not data.endswith(b"\n"):
        # Do not consume a half-written trailing line; leave it for next time.
        consumed = data.rfind(b"\n") + 1
        data = data[:consumed]
    for line in data.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows, offset + consumed


# ---------------------------------------------------------------------------
# Ratio / clip / KL tap
# ---------------------------------------------------------------------------
class _RatioTap:
    """Thread-safe accumulator fed by the wrapped ``_plan_loss``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.ratios_mean: List[float] = []
            self.ratio_max: float = 0.0
            self.clipped: int = 0
            self.tokens: int = 0
            self.kl_sum: float = 0.0
            self.kl_tokens: int = 0

    def add(self, new_lp, old_lp, eps: float, kl_coef: float,
            ref_lp=None) -> None:
        try:
            import torch
        except Exception:  # noqa: BLE001
            return
        n = min(int(new_lp.shape[0]), int(old_lp.shape[0]))
        if ref_lp is not None:
            n = min(n, int(ref_lp.shape[0]))
        if n <= 0:
            return
        with torch.no_grad():
            diff = (new_lp[:n].detach().float() - old_lp[:n].detach().float())
            diff = torch.clamp(diff, -20.0, 20.0)
            ratio = torch.exp(diff)
            rmax = float(ratio.max().item())
            rmean = float(ratio.mean().item())
            lo, hi = 1.0 - float(eps), 1.0 + float(eps)
            clipped = int(((ratio < lo) | (ratio > hi)).sum().item())
            kl_sum = 0.0
            if kl_coef:
                if ref_lp is not None:
                    logr = (ref_lp[:n].detach().float()
                            - new_lp[:n].detach().float()).clamp(-20.0, 20.0)
                else:
                    logr = -diff
                kl = torch.exp(logr) - logr - 1.0
                kl_sum = float(kl.sum().item())
        with self._lock:
            self.ratios_mean.append(rmean)
            self.ratio_max = max(self.ratio_max, rmax)
            self.clipped += clipped
            self.tokens += n
            self.kl_sum += kl_sum
            self.kl_tokens += n

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ratio_mean": _r(_mean(self.ratios_mean)),
                "ratio_max": _r(self.ratio_max),
                "clip_frac": _r(self.clipped / self.tokens) if self.tokens else None,
                "kl": _r(self.kl_sum / self.kl_tokens) if self.kl_tokens else 0.0,
            }


_TAP = _RatioTap()
_TAP_INSTALLED = False


def install_ratio_tap() -> None:
    """Wrap ``GRPOTrainer._plan_loss`` once per process to observe ratios."""
    global _TAP_INSTALLED
    if _TAP_INSTALLED:
        return
    try:
        try:
            from . import grpo as grpo_mod
        except ImportError:
            import grpo as grpo_mod
    except Exception as e:  # noqa: BLE001 - metrics must not break training
        print(f"[rl.metrics] ratio tap disabled: {e!r}", flush=True)
        return
    cls = grpo_mod.GRPOTrainer
    orig = cls._plan_loss
    if getattr(orig, "_rl_metrics_tapped", False):
        _TAP_INSTALLED = True
        return

    @functools.wraps(orig)
    def _wrapped(self, new_lp, old_lp, adv, total_tokens, loss_scale,
                 tis=None, **kwargs):
        # P1-3 adds an optional detached TIS weight; forward it verbatim so the
        # tap never changes the loss (and never breaks the call signature).
        out = orig(self, new_lp, old_lp, adv, total_tokens, loss_scale,
                   tis=tis, **kwargs)
        _TAP.add(new_lp, old_lp, float(self.eps), float(self.kl_coef),
                 ref_lp=getattr(self, "_current_ref_lp", None))
        return out

    _wrapped._rl_metrics_tapped = True  # type: ignore[attr-defined]
    cls._plan_loss = _wrapped
    _TAP_INSTALLED = True


# ---------------------------------------------------------------------------
# Collector
# ---------------------------------------------------------------------------
class MetricsCollector:
    """Enrich each step and persist cases / viz artifacts.

    ``cases`` is the full selected-case list (used for site/query/ref_images);
    per-plan data is read back from ``samples.jsonl`` so the training code does
    not need a second return channel.
    """

    def __init__(self, run_dir: str, run_name: Optional[str] = None,
                 cases: Optional[Sequence[Dict[str, Any]]] = None,
                 group_size: int = 4, imgs_per_plan: int = 2,
                 enabled: bool = True):
        self.run_dir = os.path.abspath(run_dir)
        self.run_name = run_name or os.path.basename(self.run_dir)
        self.enabled = bool(enabled)
        self.group_size = int(group_size)
        self.imgs_per_plan = int(imgs_per_plan)
        self.cases = list(cases or [])
        self.cases_by_id = {str(c.get("carousel_id")): c for c in self.cases}
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "viz"), exist_ok=True)
        self.samples_path = os.path.join(self.run_dir, "samples.jsonl")
        self.metrics_path = os.path.join(self.run_dir, "step_metrics.jsonl")
        self.cases_path = os.path.join(self.run_dir, "cases.jsonl")
        self.viz_path = os.path.join(self.run_dir, "viz", "viz_manifest.json")
        try:
            self._samples_offset = os.path.getsize(self.samples_path)
        except OSError:
            self._samples_offset = 0
        self._groups: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._steps: List[int] = []
        self._last_step: Optional[int] = None
        self._cand_cache: Dict[str, List[Dict[str, Any]]] = {}

    # -- wiring ----------------------------------------------------------
    def install(self) -> "MetricsCollector":
        install_ratio_tap()
        return self

    def wrap_run_step(self, fn):
        """Wrap a serial (bound) or module-level ``run_step`` callable."""
        @functools.wraps(fn)
        def _wrapped(*args, **kwargs):
            _TAP.reset()
            out = fn(*args, **kwargs)
            try:
                return self.enrich(out)
            except Exception as e:  # noqa: BLE001 - never kill training
                import traceback
                print(f"[rl.metrics] enrich failed: {e!r}", flush=True)
                traceback.print_exc()
                return out

        return _wrapped

    def patch_module(self, module, attr: str = "run_step") -> None:
        setattr(module, attr, self.wrap_run_step(getattr(module, attr)))

    def patch_class(self, cls, attr: str = "run_step") -> None:
        setattr(cls, attr, self.wrap_run_step(getattr(cls, attr)))

    # -- per-step enrichment --------------------------------------------
    def _read_step_rows(self, step: int) -> List[Dict[str, Any]]:
        rows, self._samples_offset = _load_jsonl_since(
            self.samples_path, self._samples_offset)
        return [r for r in rows if int(r.get("step", -1)) == int(step)]

    def _case_meta(self, case_id: str) -> Dict[str, Any]:
        case = self.cases_by_id.get(str(case_id), {})
        url = case.get("final_url") or case.get("url") or ""
        site = ""
        try:
            from urllib.parse import urlparse
            site = urlparse(url).netloc or ""
        except Exception:  # noqa: BLE001
            site = ""
        refs: List[str] = []
        for c in self._candidates(case_id):
            ap = _abs(c.get("local_path"))
            if ap:
                refs.append(ap)
        return {"site": site, "query": str(case.get("query") or ""),
                "ref_images": refs}

    def _candidates(self, case_id: str) -> List[Dict[str, Any]]:
        if case_id in self._cand_cache:
            return self._cand_cache[case_id]
        case = self.cases_by_id.get(str(case_id))
        try:
            import planner
            cands = planner.build_candidates(case) if case else []
        except Exception:  # noqa: BLE001
            cands = []
        self._cand_cache[case_id] = cands
        return cands

    def _plan_of(self, row: Dict[str, Any]):
        try:
            import planner
            obj = planner.extract_json_object(row.get("completion") or "")
            plan, _errs = planner.validate_plan(
                obj, self._candidates(str(row.get("case_id"))))
            if plan is not None:
                return plan
        except Exception:  # noqa: BLE001
            pass
        return None

    @staticmethod
    def _image_paths(row: Dict[str, Any]) -> List[str]:
        out: List[str] = []
        for ir in row.get("image_records") or []:
            p = ir.get("persist_path") or ir.get("path")
            ap = _abs(p)
            if ap and os.path.isfile(ap):
                out.append(ap)
        if not out:
            for p in row.get("images") or []:
                ap = _abs(p)
                if ap and os.path.isfile(ap):
                    out.append(ap)
        return out

    def _plan_view(self, row: Dict[str, Any]) -> Dict[str, Any]:
        plan = self._plan_of(row)
        prompts: List[str] = []
        if plan:
            for key in sorted(plan.get("imgs") or {}):
                spec = plan["imgs"][key] or {}
                prompt = str(spec.get("prompt") or "") if isinstance(spec, dict) else ""
                if prompt:
                    prompts.append(prompt)
        images = self._image_paths(row)
        render_seconds = sum(float(ir.get("seconds") or 0.0)
                             for ir in row.get("image_records") or [])
        return {
            "plan": plan,
            "prompts": prompts,
            "images": images,
            "prompt_words": sum(len(p.split()) for p in prompts),
            "render_seconds": render_seconds,
            "tokens": int(row.get("tokens") or 0),
            "reward": float(row.get("reward") or 0.0),
            "parse_ok": bool(row.get("plan_ok", plan is not None)),
            "plan_idx": int(row.get("plan_idx") or 0),
            "case_id": str(row.get("case_id")),
            "step": int(row.get("step") or 0),
            "completion": row.get("completion") or "",
        }

    @staticmethod
    def _group_advs(rewards: Sequence[float]) -> List[float]:
        if not rewards:
            return []
        mu = sum(rewards) / len(rewards)
        var = sum((r - mu) ** 2 for r in rewards) / len(rewards)
        std = var ** 0.5
        return [(r - mu) / (std + 1e-6) for r in rewards]

    def _resource_fields(self, m: Dict[str, Any]) -> Dict[str, Any]:
        sm = m.get("sm") or {}
        gpus = sm.get("gpus") or {}
        peak: Dict[str, float] = {}
        sm_mean: Dict[str, float] = {}
        frac: Dict[str, float] = {}
        for gid in sorted(gpus, key=lambda x: int(x)):
            g = gpus[gid] or {}
            if g.get("mem_peak", -1) not in (-1, None):
                peak[gid] = g["mem_peak"]
            if g.get("mean", -1) not in (-1, None):
                sm_mean[gid] = g["mean"]
            if g.get("frac_ge40", -1) not in (-1, None):
                frac[gid] = g["frac_ge40"]
        # Fallback for serial runs: per-step nvidia-smi snapshot fields.
        if not sm_mean:
            for key, val in m.items():
                m2 = re.fullmatch(r"sm_util_gpu(\d+)", key)
                if m2 and val not in (-1, -1.0, None):
                    sm_mean[m2.group(1)] = val
                m3 = re.fullmatch(r"mem_peak_gpu(\d+)", key)
                if m3 and val not in (-1, -1.0, None):
                    peak[m3.group(1)] = val
        return {
            "peak_mem_mib_per_gpu": peak or None,
            "sm_mean_per_gpu": sm_mean or None,
            "sm_frac_ge_40": frac or None,
        }

    def enrich(self, m: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled or not isinstance(m, dict):
            return m
        step = int(m.get("step", len(self._steps)))
        raw = self._read_step_rows(step)
        views = [self._plan_view(r) for r in raw]

        by_case: Dict[str, List[Dict[str, Any]]] = {}
        for v in views:
            by_case.setdefault(v["case_id"], []).append(v)
        for cid, vs in by_case.items():
            vs.sort(key=lambda x: x["plan_idx"])

        rewards = [v["reward"] for v in views]
        p_ok = [v["parse_ok"] for v in views]
        tokens = [v["tokens"] for v in views]
        img_counts = [len(v["images"]) for v in views]
        prompt_words = [v["prompt_words"] for v in views if v["parse_ok"]]
        dup_rates = [duplicate_rate([" ".join(v["prompts"]) or v["completion"]
                                     for v in vs])
                     for vs in by_case.values()]
        dup_rates = [d for d in dup_rates if d is not None]
        ratios = _TAP.summary()

        m.update({
            "cases": int(m.get("cases") or len(by_case)),
            "plans": len(views),
            "images": sum(img_counts),
            "elapsed": _r(m.get("step_seconds"), 2),
            "gen_seconds": _r(m.get("gen_seconds"), 2),
            "logprob_seconds": _r(m.get("policy_logprob_seconds"), 3),
            "flux_seconds": _r(m.get("flux_seconds"), 2),
            "ctr_seconds": _r(m.get("ctr_seconds"), 2),
            "drain_seconds": _r(m.get("drain_seconds"), 2),
            "step_seconds": _r(m.get("step_seconds"), 2),
            "mean_reward": _r(_mean(rewards)),
            "std_reward": _r(_std(rewards)),
            "reward_min": _r(min(rewards)) if rewards else None,
            "reward_max": _r(max(rewards)) if rewards else None,
            "adv_spread": _r(max(self._group_advs(rewards)) -
                             min(self._group_advs(rewards))
                             if rewards else None),
            "loss": _r(m.get("loss"), 6),
            "ratio_mean": _r(m.get("ratio_mean")),
            "ratio_max": ratios.get("ratio_max"),
            "clip_frac": ratios.get("clip_frac"),
            "kl": ratios.get("kl", 0.0),
            "lora_norm_before": m.get("lora_norm_before"),
            "lora_norm_after": m.get("lora_norm_after"),
            "lora_delta": m.get("lora_norm_delta"),
            "parse_fail_rate": _r(1.0 - (sum(1 for x in p_ok if x) / len(p_ok))
                                  if p_ok else None),
            "plan_tokens_mean": _r(_mean(tokens)),
            "prompt_words_mean": _r(_mean(prompt_words)) if prompt_words else None,
            "dup_rate": _r(_mean(dup_rates)),
            "corr_reward_vs_tokens": _r(pearson(rewards, tokens)),
            "corr_reward_vs_imgs": _r(pearson(rewards, img_counts)),
            "ctr_mean": _r(_mean(rewards)),
            "ctr_std": _r(_std(rewards)),
        })
        m.update(self._resource_fields(m))

        self._write_cases(step, by_case)
        self._merge_viz(step, by_case)
        if not m.get("_defer_write"):
            self._rewrite_metrics_line(m)
        if step not in self._steps:
            self._steps.append(step)
        self._last_step = step
        return m

    # -- writers ---------------------------------------------------------
    def _write_cases(self, step: int,
                     by_case: Dict[str, List[Dict[str, Any]]]) -> None:
        rows = []
        for cid, vs in by_case.items():
            advs = self._group_advs([v["reward"] for v in vs])
            for v, adv in zip(vs, advs):
                rows.append({
                    "case_id": cid,
                    "step": step,
                    "plan_idx": v["plan_idx"],
                    "tokens": v["tokens"],
                    "prompt_words": v["prompt_words"],
                    "ctr": _r(v["reward"]),
                    "adv": _r(adv),
                    "parse_ok": v["parse_ok"],
                    "images_count": len(v["images"]),
                    "images": v["images"],
                    "render_seconds": _r(v["render_seconds"], 2),
                })
        with open(self.cases_path, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _merge_viz(self, step: int,
                   by_case: Dict[str, List[Dict[str, Any]]]) -> None:
        for cid, vs in by_case.items():
            meta = self._case_meta(cid)
            rewards = [v["reward"] for v in vs]
            advs = self._group_advs(rewards)
            samples = []
            for v, adv in zip(vs, advs):
                plan_text = (v["plan"] or {}).get("plan") if v["plan"] else ""
                samples.append({
                    "plan_idx": v["plan_idx"],
                    "plan_titles": [plan_text] if plan_text else [],
                    "plan_subtitles": list(v["prompts"]),
                    "prompts": list(v["prompts"]),
                    "images": v["images"],
                    "ctr": _r(v["reward"]),
                    "adv": _r(adv),
                    "tokens": v["tokens"],
                    "parse_ok": v["parse_ok"],
                })
            self._groups[(step, cid)] = {
                "case_id": cid,
                "site": meta["site"],
                "query": meta["query"],
                "ref_images": meta["ref_images"],
                "step": step,
                "reward_mean": _r(_mean(rewards)),
                "reward_std": _r(_std(rewards)),
                "samples": samples,
            }
        groups = sorted(self._groups.values(), key=lambda g: (g["step"], g["case_id"]))
        manifest = {
            "run": self.run_name,
            "step_count": len({g["step"] for g in groups}),
            "cases_count": len({g["case_id"] for g in groups}),
            "group_size": self.group_size,
            "imgs_per_plan": self.imgs_per_plan,
            "groups": groups,
        }
        tmp = self.viz_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.viz_path)

    def _rewrite_metrics_line(self, m: Dict[str, Any]) -> None:
        line = json.dumps(m, ensure_ascii=False)
        lines: List[str] = []
        if os.path.isfile(self.metrics_path):
            with open(self.metrics_path, encoding="utf-8") as f:
                lines = [x for x in f.read().splitlines() if x.strip()]
        if lines:
            try:
                last = json.loads(lines[-1])
            except json.JSONDecodeError:
                last = {}
            if int(last.get("step", -1)) == int(m.get("step", -2)):
                lines[-1] = line
            else:
                lines.append(line)
        else:
            lines.append(line)
        _atomic_write(self.metrics_path, "\n".join(lines) + "\n")

    def finalize(self) -> None:
        """Backfill fields the caller adds after ``run_step`` returns."""
        if not os.path.isfile(self.metrics_path):
            return
        rows: List[Dict[str, Any]] = []
        with open(self.metrics_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        required = (
            "step", "cases", "plans", "images", "elapsed",
            "gen_seconds", "logprob_seconds", "flux_seconds", "ctr_seconds",
            "drain_seconds", "step_seconds", "mean_reward", "std_reward",
            "reward_min", "reward_max", "adv_spread", "loss", "ratio_mean",
            "ratio_max", "clip_frac", "kl", "lora_norm_before",
            "lora_norm_after", "lora_delta", "parse_fail_rate",
            "plan_tokens_mean", "prompt_words_mean", "dup_rate",
            "peak_mem_mib_per_gpu", "sm_mean_per_gpu", "sm_frac_ge_40",
            "corr_reward_vs_tokens", "corr_reward_vs_imgs", "ctr_mean",
            "ctr_std",
        )
        for r in rows:
            if r.get("sm_mean_per_gpu") is None:
                sm_mean = {m2.group(1): v for k, v in r.items()
                           if (m2 := re.fullmatch(r"sm_gpu(\d+)_mean", k))
                           and v not in (-1, -1.0, None)}
                frac = {m3.group(1): v for k, v in r.items()
                        if (m3 := re.fullmatch(r"sm_gpu(\d+)_frac40", k))
                        and v not in (-1, -1.0, None)}
                peak = {m4.group(1): v for k, v in r.items()
                        if (m4 := re.fullmatch(r"mem_peak_gpu(\d+)", k))
                        and v not in (-1, -1.0, None)}
                r["sm_mean_per_gpu"] = sm_mean or None
                r["sm_frac_ge_40"] = frac or None
                r["peak_mem_mib_per_gpu"] = peak or None
            if r.get("lora_delta") is None:
                d = r.get("lora_norm_delta")
                lo = _r(r.get("lora_norm_before"), 9)
                la = _r(r.get("lora_norm_after"), 9)
                if d is None and lo is not None and la is not None:
                    d = la - lo
                r["lora_delta"] = _r(d, 9)
            for k in required:
                r.setdefault(k, None)
        _atomic_write(self.metrics_path,
                      "".join(json.dumps(r, ensure_ascii=False) + "\n"
                              for r in rows))