#!/usr/bin/env python
"""vLLM + 6x FLUX offline checkpoint eval for the img-ctr 300-step ablation.

Evaluates one or more checkpoints (base and/or LoRA adapters) on the 91 holdout
cases with G=16 in a single vLLM + 6-FLUX session, applying the exact same
parse, pre-render IMG_GATE, complete-render, CTR, and relevance rules as
training and in-training validation.

Reuses helpers from code/agent/eval/imgctr_ckpt_eval.py and core RL modules.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from code.agent.eval.imgctr_ckpt_eval import check_image, plan_items, strip_text_prompt, wants_text  # noqa: E402

DEFAULT_HOLDOUT = os.path.join(
    REPO_ROOT, "tmp/benchmark/20261001_20261030_feed/train_val_test/"
    "20261201_rl_cases/val_holdout_cases.json")


def log(msg: str) -> None:
    print(f"[abl300_eval] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def parse_targets(spec: str) -> List[Tuple[str, str, bool]]:
    out: List[Tuple[str, str, bool]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"target must be tag=adapter_dir[:notext] (empty for base): {part!r}")
        tag, path = part.split("=", 1)
        path = path.strip()
        notext = False
        if path.endswith(":notext"):
            notext = True
            path = path[:-len(":notext")].strip()
        out.append((tag.strip(), path, notext))
    if not out:
        raise ValueError("no targets provided")
    return out


def count_done_pairs(rows_path: str) -> set:
    done = set()
    if os.path.isfile(rows_path):
        with open(rows_path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((str(r["case_id"]), int(r["g"])))
                except Exception:  # noqa: BLE001
                    pass
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True,
                    help="comma-separated tag=adapter_dir (empty adapter_dir = base)")
    ap.add_argument("--cases", default=DEFAULT_HOLDOUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--imgs-per-plan", type=int, default=2)
    ap.add_argument("--fail-reward", type=float, default=-20.0)
    ap.add_argument("--score-device", default="cuda:0")
    ap.add_argument("--vllm-gpu", type=int, default=7)
    ap.add_argument("--vllm-port", type=int, default=8127)
    ap.add_argument("--vllm-gpu-util", type=float, default=0.55)
    ap.add_argument("--vllm-model", default=os.environ.get(
        "VLLM_MODEL", "/mnt/local/localcache00/qwen3vl8b"))
    ap.add_argument("--vllm-py", default=os.environ.get(
        "VLLM_PY", "/mnt/local/localcache00/venv_vllm2_pod/bin/python"))
    ap.add_argument("--flux-devices", default="1,2,3,4,5,6")
    ap.add_argument("--flux-model", default="flux-3-klein")
    ap.add_argument("--flux-steps", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-dir", default="/tmp/vllm_abl300_eval")
    ap.add_argument("--save-images-per-case", type=int, default=0,
                    help="persist rendered PNGs for g < N (0 = temp only, clean after scoring)")
    args = ap.parse_args()

    # Enforce exact training gate settings
    os.environ.setdefault("IMG_GATE", "1")
    os.environ.setdefault("IMG_GATE_PLAN_CJK_MIN", "0.5")
    os.environ.setdefault("IMG_REL_GATE", "1")
    os.environ.setdefault("IMG_REL_GATE_ON_ERROR", "fail")
    os.environ.setdefault("IMG_REQUIRE_ALL", "1")
    os.environ["SCORE_CLIP_DEVICE"] = args.score_device

    from code.agent.trainer.planner_policy_trainer import parse_plan
    from code.agent.model.planner_policy import PlannerPolicy
    from code.agent.inference.rollout import FluxClient, stable_seed
    from code.agent.trainer.scheduler import (
        IMG_STATUS_GATE_FAIL,
        IMG_STATUS_OK,
        IMG_STATUS_PARSE_FAIL,
        IMG_STATUS_PARTIAL,
        IMG_STATUS_REL_FAIL,
        IMG_STATUS_REL_UNJUDGED,
        IMG_STATUS_RENDER_ERROR,
        IMG_STATUS_RENDER_FAIL,
        img_gate_reason,
        plan_content_stats,
        relevance_readiness_probe,
    )
    from code.agent.eval.val_eval import load_val_cases
    from code.agent.inference.vllm_backend import VllmRollout
    from code.agent.inference import planner
    from code.agent import runtime as rt
    from code.reward import score_carousel

    targets = parse_targets(args.targets)
    cases = load_val_cases(args.cases)
    if args.limit > 0:
        cases = cases[:args.limit]
    expected_rows = len(cases) * args.group_size
    log(f"targets={[t[0] for t in targets]} cases={len(cases)} G={args.group_size} "
        f"expected_rows_per_tag={expected_rows}")

    # Filter out already-completed targets before starting heavy engines
    pending: List[Tuple[str, str, bool]] = []
    for tag, adir, notext in targets:
        tdir = os.path.join(args.out, tag)
        done_p = os.path.join(tdir, "done.json")
        rows_p = os.path.join(tdir, "samples.jsonl")
        done_set = count_done_pairs(rows_p)
        if os.path.isfile(done_p) and len(done_set) >= expected_rows:
            log(f"SKIP {tag}: already complete ({len(done_set)}/{expected_rows} rows)")
            continue
        if adir and not os.path.isdir(adir):
            raise FileNotFoundError(f"adapter dir not found for tag={tag}: {adir}")
        pending.append((tag, adir, notext))
    if not pending:
        log("ALL targets already complete; nothing to run.")
        return 0

    # 1) Readiness probe for relevance gate on score_device
    probe = relevance_readiness_probe(device=args.score_device)
    log(f"relevance readiness probe ok: {probe}")

    # 2) Build prompt helper (no HF model weights loaded)
    prompt_policy = PlannerPolicy(model_dir=args.vllm_model, device="cpu", load=False)

    # 3) Start vLLM on GPU 7 and 6 FLUX workers on GPUs 1-6 concurrently
    os.makedirs(args.log_dir, exist_ok=True)
    vllm = VllmRollout(
        model_dir=args.vllm_model,
        port=args.vllm_port,
        venv_py=args.vllm_py,
        gpu_id=args.vllm_gpu,
        prompt_builder=prompt_policy.build_prompt,
        gpu_util=args.vllm_gpu_util,
        max_seconds=43200,
        log_dir=args.log_dir,
        timeout=1800.0,
        enforce_eager=False,
    )

    flux_devs = [int(x) for x in args.flux_devices.split(",") if x.strip()]
    fl_args = SimpleNamespace(
        flux_model=args.flux_model, flux_pylibs="", flux_steps=args.flux_steps
    )
    clients: List[FluxClient] = []
    start_err: List[BaseException] = []

    def _start_flux() -> None:
        try:
            clients.extend(rt.start_flux_clients(flux_devs, fl_args))
        except BaseException as exc:  # noqa: BLE001
            start_err.append(exc)

    t_init = time.time()
    flux_thread = threading.Thread(target=_start_flux, daemon=True)
    flux_thread.start()
    try:
        vllm.start()
        vllm.warmup()
        flux_thread.join()
        if start_err:
            raise start_err[0]
        log(f"engines ready in {time.time() - t_init:.1f}s "
            f"(vllm=gpu{args.vllm_gpu}, flux={flux_devs}, score={args.score_device})")

        free: List[FluxClient] = list(clients)
        cv = threading.Condition()
        score_lock = threading.Lock()
        write_lock = threading.Lock()

        def lease() -> FluxClient:
            with cv:
                while not free:
                    cv.wait()
                return free.pop(0)

        def release(c: FluxClient) -> None:
            with cv:
                free.append(c)
                cv.notify_all()

        rollout_base = os.path.join(
            "/mnt/local/localcache00" if os.path.isdir("/mnt/local/localcache00")
            else "/tmp", f"abl300_eval_{uuid.uuid4().hex[:8]}")
        os.makedirs(rollout_base, exist_ok=True)

        try:
            for tag, adir, notext in pending:
                out_dir = os.path.join(args.out, tag)
                img_root = os.path.join(out_dir, "images")
                os.makedirs(out_dir, exist_ok=True)
                if args.save_images_per_case > 0:
                    os.makedirs(img_root, exist_ok=True)
                rows_path = os.path.join(out_dir, "samples.jsonl")
                done = count_done_pairs(rows_path)

                if adir:
                    vllm.sync_adapter(adir, name=f"eval_{tag}")
                else:
                    vllm.use_base()

                with open(os.path.join(out_dir, "eval_settings.json"), "w",
                          encoding="utf-8") as f:
                    json.dump({
                        "tag": tag, "adapter": adir or None, "notext": notext,
                        "cases": args.cases, "n_cases": len(cases),
                        "group_size": args.group_size, "seed": args.seed,
                        "temperature": args.temperature, "top_p": args.top_p,
                        "max_new_tokens": args.max_new_tokens,
                        "imgs_per_plan": args.imgs_per_plan,
                        "fail_reward": args.fail_reward,
                        "backend": "vllm",
                        "img_gate": True, "img_gate_plan_cjk_min": 0.5,
                        "img_rel_gate": True, "img_require_all": True,
                        "started_at": time.time(),
                    }, f, indent=1)

                def write_row(row: Dict[str, Any]) -> None:
                    with write_lock:
                        with open(rows_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")

                def render_and_score(case: Dict[str, Any], ci: int, g: int,
                                     sample: Dict[str, Any], plan: Dict[str, Any],
                                     cand_paths: Dict[str, str],
                                     base_row: Dict[str, Any],
                                     strip_text: bool = False) -> None:
                    cid = str(case.get("carousel_id"))
                    items = plan_items(plan, args.imgs_per_plan)
                    orig_prompts = [str(s.get("prompt") or "") for _k, s in items]
                    base_row["prompts"] = orig_prompts
                    base_row["refs"] = [list(s.get("ref") or []) for _k, s in items]
                    base_row["expected"] = len(items)
                    base_row["wants_text"] = any(wants_text(x) for x in orig_prompts)
                    base_row["notext_stripped"] = bool(strip_text)
                    rdir = os.path.join(rollout_base, tag, cid,
                                        f"p{g:02d}_{uuid.uuid4().hex[:8]}")
                    os.makedirs(rdir, exist_ok=True)
                    imgs: List[str] = []
                    errs: List[str] = []
                    t0 = time.time()
                    try:
                        if items:
                            c = lease()
                            try:
                                for k, spec in items:
                                    prompt = str(spec.get("prompt") or "").strip()
                                    if strip_text and prompt:
                                        prompt = strip_text_prompt(prompt)
                                    op = os.path.join(rdir, f"{k}.png")
                                    if not prompt:
                                        errs.append(f"{k}: empty prompt")
                                        continue
                                    try:
                                        refs = [cand_paths[r] for r in (spec.get("ref") or [])
                                                if r in cand_paths]
                                        res = c.generate(prompt, refs, op,
                                                         stable_seed(cid, g, k))
                                        if not res.get("ok"):
                                            errs.append(f"{k}: {str(res.get('error'))[:200]}")
                                    except Exception as e:  # noqa: BLE001
                                        errs.append(f"{k}: {type(e).__name__}: {e}"[:200])
                                    bad = check_image(op, t0)
                                    if bad:
                                        errs.append(f"{k}: {bad}")
                                    else:
                                        imgs.append(op)
                            finally:
                                release(c)
                        base_row["render_seconds"] = round(time.time() - t0, 2)
                        base_row["rendered_ok"] = len(imgs)
                        base_row["complete"] = bool(items) and len(imgs) == len(items)
                        base_row["render_errors"] = errs

                        if args.save_images_per_case > 0 and g < args.save_images_per_case and imgs:
                            saved = []
                            d = os.path.join(img_root, cid)
                            os.makedirs(d, exist_ok=True)
                            for j, p in enumerate(imgs, 1):
                                dst = os.path.join(d, f"p{g}_img{j}.png")
                                shutil.copy2(p, dst)
                                saved.append(os.path.relpath(dst, args.out))
                            base_row["images"] = saved

                        base_row["ctr"] = None
                        base_row["rel_score"] = None
                        base_row["rel_label"] = None
                        base_row["rel_pass"] = None
                        base_row["raw_ctr_legit"] = None
                        base_row["reward_abs"] = float(args.fail_reward)

                        if not base_row["complete"]:
                            if len(imgs) > 0:
                                base_row["status"] = IMG_STATUS_PARTIAL
                            elif errs:
                                base_row["status"] = IMG_STATUS_RENDER_ERROR
                            else:
                                base_row["status"] = IMG_STATUS_RENDER_FAIL
                        else:
                            with score_lock:
                                r = score_carousel.score_ctr(
                                    case, imgs, device=args.score_device)
                                rr = score_carousel.score_relevance(
                                    case, imgs, device=args.score_device)
                            ctr = r.get("score")
                            base_row["ctr"] = ctr
                            if r.get("error"):
                                base_row["ctr_error"] = r["error"]
                            base_row["rel_score"] = rr.get("score")
                            base_row["rel_label"] = rr.get("label")
                            if rr.get("error"):
                                base_row["rel_error"] = rr["error"]

                            if ctr is None:
                                base_row["status"] = IMG_STATUS_RENDER_FAIL
                            elif rr.get("error") or rr.get("label") not in ("高相关", "中相关", "低相关"):
                                base_row["rel_pass"] = None
                                base_row["status"] = IMG_STATUS_REL_UNJUDGED
                            elif rr.get("label") == "低相关":
                                base_row["rel_pass"] = False
                                base_row["status"] = IMG_STATUS_REL_FAIL
                            else:
                                base_row["rel_pass"] = True
                                base_row["status"] = IMG_STATUS_OK
                                base_row["raw_ctr_legit"] = float(ctr)
                                base_row["reward_abs"] = float(ctr)
                        write_row(base_row)
                    finally:
                        shutil.rmtree(rdir, ignore_errors=True)

                t_tag = time.time()
                log(f"START tag={tag} adapter={adir or '(base)'} resume_rows={len(done)}/{expected_rows}")
                pool = ThreadPoolExecutor(max_workers=max(1, len(clients)))
                futs = []
                for ci, case in enumerate(cases):
                    cid = str(case.get("carousel_id"))
                    if all((cid, g) in done for g in range(args.group_size)):
                        continue
                    s_seed = int(args.seed) + 50000 + ci
                    t_s = time.time()
                    res = vllm.sample_case(
                        case, group_size=args.group_size,
                        temperature=args.temperature, top_p=args.top_p,
                        max_new_tokens=args.max_new_tokens, seed=s_seed)
                    candidates = res["candidates"]
                    n_cand = len(candidates)
                    cand_paths = {c["id"]: c["local_path"] for c in candidates}
                    n_render = 0
                    for g, s in enumerate(res["samples"]):
                        if (cid, g) in done:
                            continue
                        text = s["text"]
                        plan, perrs = parse_plan(text, candidates)
                        row: Dict[str, Any] = {
                            "tag": tag, "case_id": cid, "case_idx": ci, "g": g,
                            "query": case.get("query"),
                            "tokens": len(s.get("ids") or []),
                            "finish_reason": s.get("finish_reason"),
                            "parse_ok": plan is not None,
                            "parse_errors": perrs[:3] if perrs else [],
                        }
                        if plan is None:
                            row.update(
                                gate_ok=False, gate_reason=None,
                                plan_text=None, cjk_ratio=None, plan_chars=None,
                                n_imgs_plan=0, prompts=[], expected=0,
                                rendered_ok=0, complete=False, render_errors=[],
                                wants_text=False, ctr=None, rel_score=None,
                                rel_label=None, rel_pass=None,
                                status=IMG_STATUS_PARSE_FAIL,
                                raw_ctr_legit=None,
                                reward_abs=float(args.fail_reward),
                            )
                            write_row(row)
                            continue

                        pt = plan.get("plan") or ""
                        st = plan_content_stats(pt)
                        row.update(
                            plan_text=pt,
                            cjk_ratio=round(float(st["cjk_ratio"]), 4),
                            plan_chars=int(st["chars"]),
                            n_imgs_plan=len(plan.get("imgs") or {}),
                        )
                        gwhy = img_gate_reason(plan, case, n_cand)
                        if gwhy is not None:
                            items = plan_items(plan, args.imgs_per_plan)
                            prompts = [str(sp.get("prompt") or "") for _k, sp in items]
                            row.update(
                                gate_ok=False, gate_reason=gwhy,
                                prompts=prompts, expected=len(items),
                                rendered_ok=0, complete=False, render_errors=[],
                                wants_text=any(wants_text(x) for x in prompts),
                                ctr=None, rel_score=None, rel_label=None,
                                rel_pass=None, status=IMG_STATUS_GATE_FAIL,
                                raw_ctr_legit=None,
                                reward_abs=float(args.fail_reward),
                            )
                            write_row(row)
                            continue

                        row["gate_ok"] = True
                        row["gate_reason"] = None
                        n_render += 1
                        futs.append(pool.submit(
                            render_and_score, case, ci, g, s, plan,
                            cand_paths, row, notext))

                    if (ci + 1) % 10 == 0 or ci == 0 or ci == len(cases) - 1:
                        log(f"[{tag}] case {ci + 1}/{len(cases)} {cid} "
                            f"sampled in {time.time() - t_s:.1f}s "
                            f"(queued_render={n_render}, elapsed={time.time() - t_tag:.0f}s)")

                for fu in futs:
                    fu.result()
                pool.shutdown(wait=True)

                final_done = count_done_pairs(rows_path)
                secs = round(time.time() - t_tag, 1)
                with open(os.path.join(out_dir, "done.json"), "w",
                          encoding="utf-8") as f:
                    json.dump({
                        "tag": tag, "adapter": adir or None,
                        "rows": len(final_done), "expected_rows": expected_rows,
                        "finished_at": time.time(), "seconds": secs,
                    }, f, indent=1)
                log(f"DONE tag={tag} rows={len(final_done)}/{expected_rows} seconds={secs}")
        finally:
            shutil.rmtree(rollout_base, ignore_errors=True)
    finally:
        for c in clients:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            vllm.stop()
        except Exception:  # noqa: BLE001
            pass
    log("ALL_TARGETS_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
