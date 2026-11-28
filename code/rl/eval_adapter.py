#!/usr/bin/env python3
"""Paired evaluation: base policy vs a GRPO LoRA adapter on fixed cases.

One invocation evaluates ONE group (``--adapter`` empty = base).  The sampling
and reward chain is exactly the training one -- ``Policy.sample`` -> GRPO
``parse_plan`` -> ``RolloutEngine.run_plan`` (FLUX -> ``score_carousel`` CTR) --
so nothing is reimplemented here.

Stages:
  1. eval    ``--cases-file/--cases --adapter --out DIR``  -> DIR/eval.json
             images persisted under DIR/images/cases/<cid>/
  2. report  ``--report-from BASE/eval.json ADAPTER/eval.json --out DIR``
             -> DIR/eval_report.json + paired table on stdout

Example (two groups, same cases/seed):
  python code/rl/eval_adapter.py --cases 12 --out outputs/rl/grpo_eval/base
  python code/rl/eval_adapter.py --cases 12 \\
      --adapter outputs/rl/grpo_rl_epoch2_20261123/steps/step_049/adapter_step000 \\
      --out outputs/rl/grpo_eval/adapter
  python code/rl/eval_adapter.py --report-from \\
      outputs/rl/grpo_eval/base/eval.json \\
      outputs/rl/grpo_eval/adapter/eval.json --out outputs/rl/grpo_eval
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "code", "agent"),
           os.path.join(REPO_ROOT, "code", "rl"),
           os.path.join(REPO_ROOT, "code", "reward")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import planner  # noqa: E402
import run_debug  # noqa: E402  (reuse adapter loading / flux pool / gpu-plan)
from policy import Policy  # noqa: E402
from rollout import RolloutEngine  # noqa: E402


def log(msg: str) -> None:
    print(f"[rl.eval] {msg}", flush=True)


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------
def select_cases(path: str, spec: str) -> List[Dict[str, Any]]:
    """Sorted-by-carousel_id selection; ``spec`` is a count or an id list."""
    rows = list(planner.load_cases(path).values())
    rows.sort(key=lambda c: str(c.get("carousel_id")))
    spec = str(spec).strip()
    if spec in ("", "0", "all"):
        return rows
    if "," in spec:
        wanted = [x.strip() for x in spec.split(",") if x.strip()]
        by_id = {str(c.get("carousel_id")): c for c in rows}
        missing = [cid for cid in wanted if cid not in by_id]
        if missing:
            raise SystemExit(f"[rl.eval] unknown carousel_id(s): {missing}")
        return [by_id[cid] for cid in wanted]
    # A short bare number is a count; a 19-digit id is an id.
    if len(spec) <= 4 and spec.isdigit():
        return rows[:int(spec)]
    by_id = {str(c.get("carousel_id")): c for c in rows}
    if spec not in by_id:
        raise SystemExit(f"[rl.eval] unknown carousel_id: {spec}")
    return [by_id[spec]]


# ---------------------------------------------------------------------------
# GPU memory sampling
# ---------------------------------------------------------------------------
class MemSampler(threading.Thread):
    """Poll nvidia-smi and track per-GPU peak ``memory.used`` (MiB)."""

    def __init__(self, interval: float = 2.0):
        super().__init__(daemon=True)
        self.interval = float(interval)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.peak: Dict[int, float] = {}
        self.samples = 0

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,memory.used",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=10)
                with self._lock:
                    for line in out.strip().splitlines():
                        idx, used = [x.strip() for x in line.split(",")[:2]]
                        gi = int(idx)
                        self.peak[gi] = max(self.peak.get(gi, 0.0), float(used))
                    self.samples += 1
            except Exception:  # noqa: BLE001 - diagnostics only
                pass
            self._stop.wait(self.interval)

    def reset(self) -> None:
        with self._lock:
            self.peak = {}
            self.samples = 0

    def snapshot(self) -> Dict[str, float]:
        with self._lock:
            return {f"gpu{k}": round(v, 1) for k, v in sorted(self.peak.items())}

    def stop(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------------------
# eval stage
# ---------------------------------------------------------------------------
def run_group(args, cases: List[Dict[str, Any]], out_dir: str) -> int:
    import torch
    from grpo import parse_plan

    os.makedirs(out_dir, exist_ok=True)
    persist_root = os.path.join(out_dir, "images")
    group = "adapter" if args.adapter else "base"
    t_proc = time.time()

    run_debug.print_gpu_inventory()
    n_gpu = len(run_debug.gpu_stats()) or 1
    roles = run_debug.parse_gpu_plan(args.gpu_plan, n_gpu)
    policy_gpus = roles.get("policy") or [0]
    policy_device = args.policy_device or f"cuda:{policy_gpus[0]}"
    ctr_device = args.ctr_device or policy_device
    flux_devices = list(roles.get("flux") or
                        [i for i in range(n_gpu) if i != policy_gpus[0]])
    if not flux_devices:
        flux_devices = [policy_gpus[0]]
    auto_n, auto_why = run_debug.auto_flux_replicas(flux_devices)
    spec = str(args.flux_replicas).strip().lower()
    n_replicas = auto_n if spec in ("", "auto", "max", "0", "-1") else max(1, int(spec))
    replica_devices = [flux_devices[i % len(flux_devices)]
                       for i in range(n_replicas)]
    log(f"group={group} policy={policy_device} ctr={ctr_device} "
        f"flux_devices={flux_devices} replicas={n_replicas} ({auto_why})")
    log(f"cases={len(cases)} ids={[str(c.get('carousel_id')) for c in cases]}")

    hb = run_debug.Heartbeat(n_gpu, out_dir, args.hb_size, args.hb_sleep,
                             enabled=(args.heartbeat in ("auto", "on")))
    mem = MemSampler(); mem.start()
    policy: Optional[Policy] = None
    flux_clients = []
    rc = 0
    try:
        t_load = time.time()
        policy = Policy(
            model_dir=None, device=policy_device,
            lora_r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, train_vision=False,
            max_new_tokens=args.max_new_tokens,
            policy_batch=args.policy_batch,
            logprob_batch=True, logprob_chunk=0,
            grad_checkpointing=bool(args.grad_ckpt))
        policy_load_s = time.time() - t_load
        log(f"policy_load_seconds={policy_load_s:.1f} dir={policy.model_dir}")
        run_debug.print_memory("after policy")
        if args.adapter:
            run_debug.load_resume_adapter(policy, args.adapter)
            log(f"adapter loaded: {os.path.abspath(args.adapter)}")
        policy.eval()

        t_flux = time.time()
        flux_args = argparse.Namespace(
            flux_model=args.flux_model, flux_pylibs=args.flux_pylibs,
            flux_steps=args.flux_steps)
        flux_clients = run_debug.start_flux_clients(replica_devices, flux_args)
        flux_load_s = time.time() - t_flux
        log(f"flux_load_seconds={flux_load_s:.1f} replicas={len(flux_clients)}")
        run_debug.print_memory("after flux")

        engine = RolloutEngine(
            None, flux_clients=flux_clients, ctr_device=ctr_device,
            rollout_root=os.path.join(args.rollout_root, group),
            reward_mode=args.reward_mode, persist_root=persist_root)

        # Timed window starts here; padding / load peaks must not leak in.
        hb.stop()
        mem.reset()
        cuda_idx = None
        if torch.cuda.is_available() and str(policy_device).startswith("cuda"):
            cuda_idx = torch.device(policy_device).index or 0
            torch.cuda.reset_peak_memory_stats(cuda_idx)
        t_eval = time.time()
        records: List[Dict[str, Any]] = []
        for ci, case in enumerate(cases):
            cid = str(case.get("carousel_id"))
            t_case = time.time()
            rec: Dict[str, Any] = {
                "case_id": cid, "rewards": [], "mean": None, "std": None,
                "plan_tokens": [], "plan_ok": [], "plan_rewards": [],
                "plan_scores": [], "images": [], "errors": [],
                "seconds": 0.0,
            }
            try:
                bundle = policy.sample(
                    case, group_size=args.group_size,
                    temperature=args.temperature, top_p=args.top_p,
                    seed=args.seed + ci)
                for g, s in enumerate(bundle["samples"]):
                    plan, errs = parse_plan(s["text"], bundle["candidates"])
                    ok = plan is not None
                    rec["plan_ok"].append(ok)
                    rec["plan_tokens"].append(len(s["token_ids"]))
                    if ok:
                        prec = engine.run_plan(
                            case, plan, step=0, plan_idx=g,
                            imgs_per_plan=args.imgs_per_plan)
                    else:
                        prec = {"reward": 0.0, "score": None, "images": [],
                                "errors": ["parse_fail: " + "; ".join(errs)[:500]]}
                    rec["rewards"].append(float(prec["reward"]))
                    rec["plan_rewards"].append(round(float(prec["reward"]), 4))
                    rec["plan_scores"].append(prec.get("score"))
                    rec["errors"].extend(str(e)[:300] for e in prec.get("errors") or [])
                    for ir in prec.get("image_records") or []:
                        p = ir.get("persist_path") or ir.get("path")
                        if p and os.path.isfile(p):
                            rec["images"].append(p)
                    del prec
                rewards = rec["rewards"]
                rec["mean"] = round(sum(rewards) / len(rewards), 6) if rewards else None
                if len(rewards) > 1:
                    mu = sum(rewards) / len(rewards)
                    var = sum((r - mu) ** 2 for r in rewards) / len(rewards)
                    rec["std"] = round(var ** 0.5, 6)
                else:
                    rec["std"] = 0.0
                del bundle
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as e:  # noqa: BLE001 - one bad case must not abort
                rec["errors"].append(f"{type(e).__name__}: {e}"[:500])
                rec["mean"] = None
                log(f"case {cid} FAILED: {type(e).__name__}: {e}")
            rec["seconds"] = round(time.time() - t_case, 2)
            records.append(rec)
            log(f"[{ci + 1}/{len(cases)}] case={cid} mean={rec['mean']} "
                f"std={rec['std']} images={len(rec['images'])} "
                f"seconds={rec['seconds']}")
            if args.sm_trace == "on":
                run_debug.print_memory(f"case {ci + 1}")
        eval_s = time.time() - t_eval

        torch_peak = None
        if cuda_idx is not None:
            torch_peak = round(
                torch.cuda.max_memory_allocated(cuda_idx) / 2 ** 20, 1)
        result = {
            "group": group,
            "adapter": (os.path.abspath(args.adapter) if args.adapter else None),
            "meta": {
                "cases_file": os.path.abspath(args.cases_file),
                "case_ids": [r["case_id"] for r in records],
                "group_size": args.group_size,
                "imgs_per_plan": args.imgs_per_plan,
                "seed": args.seed,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_new_tokens": args.max_new_tokens,
                "gpu_plan": args.gpu_plan,
                "policy_device": policy_device,
                "ctr_device": ctr_device,
                "flux_model": args.flux_model,
                "flux_steps": args.flux_steps,
                "flux_replicas": len(flux_clients),
                "reward_mode": args.reward_mode,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_proc)),
                "policy_load_seconds": round(policy_load_s, 1),
                "flux_load_seconds": round(flux_load_s, 1),
                "eval_seconds": round(eval_s, 2),
                "wall_seconds": round(time.time() - t_proc, 2),
                "n_cases": len(records),
                "n_plans": sum(len(r["rewards"]) for r in records),
                "n_images": sum(len(r["images"]) for r in records),
                "n_parse_fail": sum(1 for r in records
                                    for ok in r["plan_ok"] if not ok),
                "peak_vram_mib": mem.snapshot(),
                "policy_peak_torch_mib": torch_peak,
                "images_root": persist_root,
            },
            "cases": records,
        }
        path = os.path.join(out_dir, "eval.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print_group_table(result)
        log(f"GROUP_DONE {group} out={path}")
    except Exception as e:  # noqa: BLE001
        rc = 1
        log(f"GROUP_FAILED {group}: {type(e).__name__}: {e}")
        raise
    finally:
        for c in flux_clients:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        mem.stop()
        hb.stop()
    return rc


def print_group_table(result: Dict[str, Any]) -> None:
    m = result["meta"]
    print(f"\n=== eval group={result['group']} adapter={result['adapter']} ===")
    print(f"{'case_id':>21}  {'mean':>8}  {'std':>7}  {'plans':>5}  "
          f"{'imgs':>4}  {'fail':>4}  {'sec':>6}")
    for r in result["cases"]:
        mstr = "None" if r["mean"] is None else f"{r['mean']:8.4f}"
        sstr = "-" if r["std"] is None else f"{r['std']:7.4f}"
        print(f"{r['case_id']:>21}  {mstr}  {sstr}  {len(r['rewards']):>5}  "
              f"{len(r['images']):>4}  {sum(1 for x in r['plan_ok'] if not x):>4}  "
              f"{r['seconds']:>6.1f}")
    vals = [r["mean"] for r in result["cases"] if r["mean"] is not None]
    print(f"overall mean of case means = {mean(vals):.4f} "
          f"| n_cases={m['n_cases']} plans={m['n_plans']} images={m['n_images']} "
          f"parse_fail={m['n_parse_fail']} eval={m['eval_seconds']:.1f}s "
          f"peak_vram={m['peak_vram_mib']} torch_peak={m['policy_peak_torch_mib']}MiB")


# ---------------------------------------------------------------------------
# report stage
# ---------------------------------------------------------------------------
def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs: Sequence[float], ddof: int = 1) -> float:
    n = len(xs)
    if n - ddof <= 0:
        return 0.0
    mu = mean(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - ddof))


def t_crit_975(df: int) -> float:
    """Two-sided 95% t critical value; scipy when present, table otherwise."""
    try:
        from scipy.stats import t as _t
        return float(_t.ppf(0.975, df))
    except Exception:  # noqa: BLE001
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
                 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
                 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
                 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
                 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
                 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}
        return table.get(int(df), 1.96)


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided sign test p-value, p=0.5."""
    if n <= 0:
        return 1.0
    k = max(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def build_report(base: Dict[str, Any], adapter: Dict[str, Any],
                 out_dir: str) -> Dict[str, Any]:
    b = {r["case_id"]: r for r in base["cases"]}
    a = {r["case_id"]: r for r in adapter["cases"]}
    order = [r["case_id"] for r in base["cases"]]
    missing = [cid for cid in order if cid not in a]
    if missing:
        log(f"WARN: adapter missing cases {missing}")
    rows = []
    diffs: List[float] = []
    for cid in order:
        rb, ra = b.get(cid), a.get(cid)
        if ra is None:
            continue
        bm = rb.get("mean")
        am = ra.get("mean")
        diff = None if (bm is None or am is None) else round(am - bm, 6)
        if diff is not None:
            diffs.append(diff)
        rows.append({
            "case_id": cid, "base_mean": bm, "adapter_mean": am,
            "diff": diff, "base_std": rb.get("std"), "adapter_std": ra.get("std"),
            "base_plan_tokens": rb.get("plan_tokens"),
            "adapter_plan_tokens": ra.get("plan_tokens"),
            "n_images_base": len(rb.get("images") or []),
            "n_images_adapter": len(ra.get("images") or []),
            "base_images": rb.get("images") or [],
            "adapter_images": ra.get("images") or [],
            "base_errors": (rb.get("errors") or [])[:5],
            "adapter_errors": (ra.get("errors") or [])[:5],
        })
    n = len(diffs)
    md = mean(diffs) if diffs else float("nan")
    sd = std(diffs, ddof=1) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else float("nan")
    tcrit = t_crit_975(n - 1) if n > 1 else float("nan")
    ci = [round(md - tcrit * se, 6), round(md + tcrit * se, 6)] if n > 1 else [None, None]
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    ties = sum(1 for d in diffs if d == 0)
    p_sign = binom_two_sided(max(wins, losses), wins + losses)
    if ci[0] is not None and ci[0] > 0:
        verdict = "adapter_better"
    elif ci[1] is not None and ci[1] < 0:
        verdict = "adapter_worse"
    else:
        verdict = "no_significant_difference"
    base_means = [r["base_mean"] for r in rows if r["base_mean"] is not None]
    adapter_means = [r["adapter_mean"] for r in rows if r["adapter_mean"] is not None]
    report = {
        "paired": {
            "n_cases": n,
            "base_mean_of_case_means": round(mean(base_means), 6) if base_means else None,
            "adapter_mean_of_case_means": (round(mean(adapter_means), 6)
                                           if adapter_means else None),
            "diff_mean": round(md, 6) if diffs else None,
            "diff_std": round(sd, 6),
            "diff_se": round(se, 6) if n > 0 else None,
            "ci95": ci,
            "t_crit": round(tcrit, 4) if n > 1 else None,
            "df": n - 1 if n > 0 else None,
            "wins": wins, "losses": losses, "ties": ties,
            "sign_test_p_two_sided": round(p_sign, 6),
            "verdict": verdict,
        },
        "rows": rows,
        "images": {
            "base_root": (base.get("meta") or {}).get("images_root"),
            "adapter_root": (adapter.get("meta") or {}).get("images_root"),
            "n_base": sum(len(r.get("base_images") or []) for r in rows),
            "n_adapter": sum(len(r.get("adapter_images") or []) for r in rows),
        },
        "base_meta": base.get("meta"),
        "adapter_meta": adapter.get("meta"),
        "adapter_path": adapter.get("adapter"),
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "eval_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print_report(report)
    log(f"REPORT_DONE out={path}")
    return report


def print_report(report: Dict[str, Any]) -> None:
    p = report["paired"]
    print("\n=== paired eval: base vs adapter ===")
    print(f"{'case_id':>21}  {'base':>9}  {'adapter':>9}  {'diff':>9}")
    for r in report["rows"]:
        fmt = lambda v: "     None" if v is None else f"{v:9.4f}"
        print(f"{r['case_id']:>21}  {fmt(r['base_mean'])}  "
              f"{fmt(r['adapter_mean'])}  {fmt(r['diff'])}")
    print("-" * 56)
    def f4(v: Optional[float], sign: bool = False) -> str:
        if v is None:
            return "None"
        return f"{v:+.4f}" if sign else f"{v:.4f}"

    print(f"{'base mean':>21}  {f4(p['base_mean_of_case_means'])}")
    print(f"{'adapter mean':>21}  {f4(p['adapter_mean_of_case_means'])}")
    lo, hi = p["ci95"]
    print(f"{'paired diff mean':>21}  {f4(p['diff_mean'], True)}  "
          f"95% CI [{f4(lo, True) if lo is not None else 'None'}, "
          f"{f4(hi, True) if hi is not None else 'None'}]")
    print(f"wins/losses/ties = {p['wins']}/{p['losses']}/{p['ties']}  "
          f"sign test p = {p['sign_test_p_two_sided']:.4f}  "
          f"verdict = {p['verdict']}  n = {p['n_cases']}")
    bm, am = report["base_meta"] or {}, report["adapter_meta"] or {}
    print(f"base:    images={bm.get('n_images')} eval={bm.get('eval_seconds')}s "
          f"wall={bm.get('wall_seconds')}s peak_vram={bm.get('peak_vram_mib')} "
          f"torch_peak={bm.get('policy_peak_torch_mib')}MiB")
    print(f"adapter: images={am.get('n_images')} eval={am.get('eval_seconds')}s "
          f"wall={am.get('wall_seconds')}s peak_vram={am.get('peak_vram_mib')} "
          f"torch_peak={am.get('policy_peak_torch_mib')}MiB")


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Paired base-vs-adapter CTR eval")
    ap.add_argument("--cases-file", default=planner.DEFAULT_CASES)
    ap.add_argument("--cases", default="12",
                    help="number of cases (sorted by carousel_id) or 'id1,id2,..'")
    ap.add_argument("--adapter", default=None,
                    help="peft LoRA adapter dir (step N); empty = base policy")
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--imgs-per-plan", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--out", required=True,
                    help="output dir: eval.json (eval) or eval_report.json (report)")
    ap.add_argument("--gpu-plan", default=os.environ.get("GPU_PLAN", "0:policy,1:flux"))
    ap.add_argument("--policy-device", default=os.environ.get("POLICY_DEVICE"))
    ap.add_argument("--ctr-device", default=os.environ.get("CTR_DEVICE", "cuda:0"))
    ap.add_argument("--flux-model", default=os.environ.get("FLUX_MODEL", "flux-3-klein"))
    ap.add_argument("--flux-steps", type=int,
                    default=int(os.environ.get("FLUX_STEPS", "16")))
    ap.add_argument("--flux-pylibs", default=os.environ.get("KLEIN_PYLIBS", ""))
    ap.add_argument("--flux-replicas", default=os.environ.get("FLUX_REPLICAS", "auto"))
    ap.add_argument("--reward-mode", choices=["carousel", "per-image-mean"],
                    default=os.environ.get("REWARD_MODE", "carousel"))
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--policy-batch", type=int,
                    default=int(os.environ.get("POLICY_BATCH", "4")))
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--grad-ckpt", type=int, choices=[0, 1],
                    default=int(os.environ.get("POLICY_GRAD_CKPT", "0")))
    ap.add_argument("--rollout-root", default=os.environ.get(
        "EVAL_ROLLOUT_ROOT", "/tmp/grpo_eval"))
    ap.add_argument("--sm-trace", choices=["on", "off"],
                    default=os.environ.get("SM_TRACE", "off"))
    ap.add_argument("--heartbeat", choices=["auto", "on", "off"],
                    default=os.environ.get("HEARTBEAT", "auto"))
    ap.add_argument("--hb-size", type=int, default=int(os.environ.get("HB_SIZE", "16384")))
    ap.add_argument("--hb-sleep", type=float,
                    default=float(os.environ.get("HB_SLEEP", "0.35")))
    ap.add_argument("--report-from", nargs=2, default=None,
                    metavar=("BASE_JSON", "ADAPTER_JSON"),
                    help="skip models; build the paired report from two eval.json")
    args = ap.parse_args()

    if args.report_from:
        base_p, adapter_p = [os.path.abspath(p) for p in args.report_from]
        with open(base_p, encoding="utf-8") as f:
            base = json.load(f)
        with open(adapter_p, encoding="utf-8") as f:
            adapter = json.load(f)
        if [r["case_id"] for r in base["cases"]] != \
                [r["case_id"] for r in adapter["cases"]]:
            log("WARN: case order differs between groups (matched by case_id)")
        build_report(base, adapter, os.path.abspath(args.out))
        return 0

    if args.adapter:
        args.adapter = os.path.abspath(os.path.expanduser(args.adapter))
        if not os.path.isdir(args.adapter):
            raise SystemExit(f"[rl.eval] adapter dir not found: {args.adapter}")
    cases = select_cases(args.cases_file, args.cases)
    if not cases:
        raise SystemExit("[rl.eval] no cases selected")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return run_group(args, cases, os.path.abspath(args.out))


if __name__ == "__main__":
    raise SystemExit(main())