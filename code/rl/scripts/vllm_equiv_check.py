#!/usr/bin/env python3
"""HF vs vLLM rollout equivalence + LoRA-effective check (P1b acceptance).

Runs three things against ONE case:
  1. HF ``Policy.sample`` G completions (its own card; vLLM not started yet).
  2. vLLM base sampling G completions; compares prompt token ids/length and
     parses every plan with the same ``grpo.parse_plan``.
  3. ``temperature=0, max_tokens=1`` first-token logprobs for base vs one or
     more adapters (``/v1/load_lora_adapter`` between calls).  P2 showed text
     can be byte-identical while weights differ, so logprobs are the evidence.

Run it under the HF venv (``$M/.venv/bin/python``); the engine is a subprocess
in ``--venv``.  HF and vLLM should sit on different cards to avoid OOM.

    python code/rl/scripts/vllm_equiv_check.py \
      --port 8128 --gpu 1 --hf-gpu 0 --group-size 16 \
      --carousel-id 7691036545385499925 \
      --adapter step049=/path/to/step_049/adapter_step000 \
      --adapter run_step000=/path/to/run/adapter_step000 \
      --out outputs/rl/<run>/vllm_equiv.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(os.path.dirname(RL_DIR))
for p in (REPO_ROOT, os.path.join(REPO_ROOT, "code", "agent"),
          os.path.join(REPO_ROOT, "code", "rl"),
          os.path.join(REPO_ROOT, "code", "reward")):
    if p not in sys.path:
        sys.path.insert(0, p)

import planner  # noqa: E402
from grpo import parse_plan  # noqa: E402
from policy import Policy  # noqa: E402
from vllm_backend import VllmRollout  # noqa: E402


def log(msg: str) -> None:
    print(f"[equiv] {msg}", flush=True)


def pick_case(path: str, cid: str):
    cases = planner.load_cases(path)
    for case in cases.values():
        if str(case.get("carousel_id")) == str(cid):
            return case
    raise SystemExit(f"case {cid} not in {path}")


def parse_rate(samples, candidates):
    oks = [parse_plan(s["text"], candidates)[0] is not None for s in samples]
    return sum(oks) / max(1, len(oks)), oks


def hf_phase(case, group_size: int, temperature: float, top_p: float,
             gpu: int, seed: int):
    log(f"HF load on cuda:{gpu}")
    t0 = time.time()
    policy = Policy(model_dir=None, device=f"cuda:{gpu}", max_new_tokens=1024,
                    policy_batch=8)
    bundle = policy.sample(case, group_size=group_size,
                           temperature=temperature, top_p=top_p, seed=seed,
                           batch_size=8)
    secs = time.time() - t0
    messages, images, candidates = policy.build_prompt(case)
    rate, oks = parse_rate(bundle["samples"], candidates)
    inputs = policy.encode(messages, images)
    out = {
        "group_size": len(bundle["samples"]),
        "seconds": round(secs, 2),
        "prompt_len": int(inputs["input_ids"].shape[1]),
        "prompt_token_ids": inputs["input_ids"][0].tolist(),
        "parse_rate": round(rate, 3),
        "parse_ok": oks,
        "sample_chars": [len(s["text"]) for s in bundle["samples"]],
    }
    log(f"HF {out['group_size']} samples in {out['seconds']}s "
        f"prompt={out['prompt_len']} parse_rate={out['parse_rate']}")
    return out, policy


def first_token_logprob(rollout: VllmRollout, case, model_name: str,
                        temperature: float = 0.0) -> dict:
    """One-token chat request; return chosen logprob + top alternatives."""
    messages, images, _ = rollout.prompt_builder(case)
    from vllm_backend import _openai_messages
    payload = {
        "model": model_name,
        "messages": _openai_messages(messages),
        "n": 1, "temperature": float(temperature), "top_p": 1.0,
        "max_tokens": 1, "logprobs": True, "top_logprobs": 5,
        "return_token_ids": True,
    }
    resp = rollout._request("/v1/chat/completions", payload)
    ch = (resp.get("choices") or [{}])[0]
    lp = ((ch.get("logprobs") or {}).get("content") or [{}])[0]
    tops = [{"token": t.get("token"), "token_id": t.get("token_id"),
             "logprob": t.get("logprob")} for t in (lp.get("top_logprobs") or [])]
    return {"model": model_name, "token": lp.get("token"),
            "token_id": (ch.get("token_ids") or [None])[0],
            "logprob": lp.get("logprob"), "top": tops}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=planner.DEFAULT_CASES)
    ap.add_argument("--carousel-id", required=True)
    ap.add_argument("--case-index", type=int, default=0,
                    help="planner.load_cases order index (HF baseline parity)")
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--hf-gpu", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=1, help="vLLM card")
    ap.add_argument("--port", type=int, default=8128)
    ap.add_argument("--venv", default=os.environ.get(
        "VLLM_PY", "/mnt/local/localcache00/venv_vllm2/bin/python"))
    ap.add_argument("--model", default=os.environ.get(
        "VLLM_MODEL", "/mnt/local/localcache00/qwen3vl8b"))
    ap.add_argument("--adapter", action="append", default=[],
                    metavar="NAME=DIR", help="repeatable; temp=0 logprob probe")
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    case = pick_case(args.cases, args.carousel_id)
    res = {"case_id": str(args.carousel_id), "started": time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "events": []}

    def ev(msg):
        res["events"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        log(msg)

    policy = None
    if not args.skip_hf:
        hf, policy = hf_phase(case, args.group_size, args.temperature,
                              args.top_p, args.hf_gpu, args.seed)
        res["hf"] = hf

    rollout = VllmRollout(
        model_dir=args.model, port=args.port, venv_py=args.venv,
        gpu_id=args.gpu, prompt_builder=None, shared=False,
        log_dir=os.path.join(os.path.dirname(os.path.abspath(args.out)),
                             "vllm_equiv_guard"))
    # build_prompt does not touch the HF model, only the processor; reuse the
    # loaded Policy when present, else load only the processor through it.
    if policy is None:
        policy = Policy(model_dir=None, device=f"cuda:{args.hf_gpu}",
                        max_new_tokens=1024, load=True)
    rollout.prompt_builder = policy.build_prompt
    try:
        ready = rollout.start()
        ev(f"engine ready in {ready:.1f}s on cuda:{args.gpu}")
        t0 = time.time()
        r = rollout.sample_case(case, group_size=args.group_size,
                                temperature=args.temperature, top_p=args.top_p,
                                max_new_tokens=policy.max_new_tokens,
                                seed=args.seed)
        secs = time.time() - t0
        rate, oks = parse_rate(r["samples"], r["candidates"])
        vocab = None
        hf = res.get("hf") or {}
        if hf.get("prompt_token_ids") and r.get("prompt_token_ids"):
            a, b = hf["prompt_token_ids"], r["prompt_token_ids"]
            n = min(len(a), len(b))
            vocab = {
                "hf_len": len(a), "vllm_len": len(b),
                "same_len": len(a) == len(b),
                "differing_ids": sum(1 for i in range(n) if a[i] != b[i]),
                "n_compared": n,
            }
        res["vllm"] = {
            "group_size": len(r["samples"]),
            "seconds": round(secs, 2),
            "per_sample_seconds": round(secs / max(1, len(r["samples"])), 3),
            "prompt_len": r.get("prompt_len"),
            "parse_rate": round(rate, 3), "parse_ok": oks,
            "sample_chars": [len(s["text"]) for s in r["samples"]],
            "prompt_vs_hf": vocab,
        }
        ev(f"vLLM {len(r['samples'])} samples in {secs:.2f}s "
           f"parse_rate={rate:.3f} prompt={r.get('prompt_len')} "
           f"vs_hf={vocab}")
        if vocab and (not vocab["same_len"] or vocab["differing_ids"]):
            ev("WARN prompt mismatch: reward/logprob pairing is suspect")

        # First-token logprob: base then each adapter.
        probes = {"base": first_token_logprob(rollout, case, rollout.served_name)}
        ev(f"first_token base logprob={probes['base']['logprob']} "
           f"token={probes['base']['token']!r}")
        for spec in args.adapter:
            if "=" not in spec:
                raise SystemExit(f"--adapter wants NAME=DIR, got {spec!r}")
            name, path = spec.split("=", 1)
            t0 = time.time()
            rollout.sync_adapter(path, name)
            sync_s = time.time() - t0
            pr = first_token_logprob(rollout, case, name)
            probes[name] = {"sync_seconds": round(sync_s, 3), **pr}
            ev(f"first_token {name} logprob={pr['logprob']} "
               f"token={pr['token']!r} sync={sync_s:.3f}s")
        res["first_token_logprobs"] = probes
        res["result"] = "OK"
    finally:
        try:
            rollout.stop()
        except Exception as e:  # noqa: BLE001
            ev(f"engine stop failed: {e!r}")
        res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        log(f"WROTE {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())