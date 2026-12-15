#!/usr/bin/env python3
"""Agent baseline entrypoint: plan -> generate -> score for the 100-case set.

Per case it writes the contract JSON immediately:
  <out-dir>/<cid>.json
  <out-dir>/<cid>/img1.png ...

Resume: a case with status ok/partial and all image files present is skipped.
Plan outputs are cached in <out-dir>/plans/<cid>.json as they arrive, so a killed
planning phase does not re-call the LLM.

Examples:
  # smoke 3 cases, images only (T2 rewards not ready)
  python3 code/agent/script/run_baseline.py --limit 3 --no-rewards --run smoke1

  # full 100-case run
  python3 code/agent/script/run_baseline.py --no-rewards --run baseline_YYYYmmdd

  # fill rewards later (score_carousel.py must exist)
  python3 code/agent/script/run_baseline.py --score-only --run smoke1

  # re-run one case with the FLUX.2-dev control model
  python3 code/agent/script/run_baseline.py --case-ids 7688059691871571231 \
      --gen-model flux-2-dev --run flux2_cmp
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from code.agent.inference import generate as gen_mod  # noqa: E402
from code.agent.inference import planner as planner_mod  # noqa: E402
from code.agent.inference import score as score_mod  # noqa: E402

BASE = os.path.join(REPO_ROOT, "tmp/output/20261111_045200_image_gen_baseline_flux-gemini")
DEFAULT_CASES = os.path.join(BASE, "cases.json")
AGENT_BASE = os.path.join(BASE, "agent_baseline")


# ---------------------------------------------------------------------------
# Paths / IO helpers
# ---------------------------------------------------------------------------

def store_path(path: str) -> str:
    """Repo-relative when inside the repo (matches cases.json), else absolute."""
    ap = os.path.abspath(path)
    try:
        rel = os.path.relpath(ap, REPO_ROOT)
        if not rel.startswith(".."):
            return rel
    except ValueError:
        pass
    return ap


def resolve_path(path: Optional[str], run_dir: Optional[str] = None) -> Optional[str]:
    if not path:
        return None
    if os.path.isabs(path):
        return path
    p = os.path.join(REPO_ROOT, path)
    if os.path.exists(p):
        return p
    if run_dir:
        p2 = os.path.join(run_dir, path)
        if os.path.exists(p2):
            return p2
    return p


def write_json_atomic(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001
        return None


def case_is_done(json_path: str, run_dir: str) -> bool:
    d = read_json(json_path)
    if not d or d.get("status") not in ("ok", "partial"):
        return False
    imgs = d.get("imgs")
    if not isinstance(imgs, dict) or not imgs:
        return False
    for rec in imgs.values():
        if not isinstance(rec, dict) or not rec.get("ok"):
            return False
        if not resolve_path(rec.get("image"), run_dir):
            return False
    return True


def plan_from_cache(case: Dict[str, Any], plan_path: str) -> Optional[Dict[str, Any]]:
    d = read_json(plan_path)
    if not d:
        return None
    plan, errs = planner_mod.validate_plan(d, planner_mod.build_candidates(case))
    if plan is None:
        print(f"[agent] ignoring invalid plan cache {plan_path}: {errs}", flush=True)
        return None
    for k in ("degraded", "degraded_reason", "planner_model", "planner_attempts", "usage"):
        if k in d:
            plan[k] = d[k]
    plan.setdefault("degraded", False)
    return plan


def cached_plan_meta(plan: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "degraded": bool(plan.get("degraded")),
        "degraded_reason": plan.get("degraded_reason"),
        "planner_model": plan.get("planner_model"),
        "planner_attempts": plan.get("planner_attempts"),
        "usage": plan.get("usage") or {},
    }


# ---------------------------------------------------------------------------
# Case selection
# ---------------------------------------------------------------------------

def load_cases(path: str) -> Dict[str, Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data
    return {c.get("url") or str(i): c for i, c in enumerate(data)}


def select_cases(cases: Dict[str, Dict[str, Any]], case_ids: Optional[List[str]],
                 limit: int, offset: int) -> List[Dict[str, Any]]:
    rows = list(cases.values())
    if case_ids:
        wanted = {str(x) for x in case_ids}
        rows = [c for c in rows if str(c.get("carousel_id")) in wanted]
        missing = wanted - {str(c.get("carousel_id")) for c in rows}
        if missing:
            print(f"[agent] WARNING case ids not found: {sorted(missing)}", flush=True)
    if offset:
        rows = rows[offset:]
    if limit:
        rows = rows[:limit]
    return rows


# ---------------------------------------------------------------------------
# Build one case JSON
# ---------------------------------------------------------------------------

def build_case_record(case: Dict[str, Any], run_name: str, gen_model: str,
                      plan: Dict[str, Any],
                      img_records: Dict[str, Dict[str, Any]],
                      rewards: Optional[Dict[str, Any]], reward_error: Optional[str],
                      timings: Dict[str, Any], gen_params: Dict[str, Any]) -> Dict[str, Any]:
    flags = [bool(v.get("ok")) for v in img_records.values()]
    if flags and all(flags):
        status = "ok"
    elif any(flags):
        status = "partial"
    else:
        status = "failed"
    errors = [f"{k}: {v.get('error')}" for k, v in img_records.items() if not v.get("ok")]
    return {
        "carousel_id": str(case.get("carousel_id")),
        "run": run_name,
        "gen_model": gen_model,
        "query": case.get("query") or "",
        "plan": plan.get("plan") or "",
        "imgs": img_records,
        "rewards": rewards,
        "status": status,
        # -- extra diagnostics (contract fields above are unchanged) ----------
        "url": case.get("final_url") or case.get("url"),
        "degraded": bool(plan.get("degraded")),
        "degraded_reason": plan.get("degraded_reason"),
        "planner": {
            "model": plan.get("planner_model"),
            "attempts": plan.get("planner_attempts"),
            "usage": plan.get("usage") or {},
        },
        "error": None if status == "ok" else ("; ".join(errors)[:1500] or "unknown"),
        "reward_error": reward_error,
        "timings": timings,
        "gen_params": gen_params,
    }


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def run_score_only(args, run_dir: str, run_name: str, cases_by_id: Dict[str, Dict[str, Any]]) -> int:
    json_files = sorted(
        p for p in os.listdir(run_dir)
        if p.endswith(".json") and p not in ("run_meta.json", "summary.json")
        and os.path.isfile(os.path.join(run_dir, p))
    )
    if args.case_ids:
        wanted = {f"{cid}.json" for cid in args.case_ids}
        json_files = [p for p in json_files if p in wanted]
    if args.limit:
        json_files = json_files[: args.limit]
    print(f"[score] {len(json_files)} cases from {run_dir}", flush=True)

    try:
        score_fn = score_mod.get_score_case()
        print("[score] score_carousel.score_case loaded", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[score] FATAL: {e}", flush=True)
        return 2

    ok = 0
    failed = 0
    for i, name in enumerate(json_files, 1):
        path = os.path.join(run_dir, name)
        d = read_json(path)
        if not d:
            print(f"[score {i}/{len(json_files)}] {name} unreadable", flush=True)
            failed += 1
            continue
        cid = str(d.get("carousel_id") or name[:-5])
        case = dict(cases_by_id.get(cid) or {
            "carousel_id": cid, "query": d.get("query") or "",
            "url": d.get("url"), "final_url": d.get("url"),
            "product": {}, "reference_images": [],
        })
        # Give the badcase judge the agent's per-image prompts as context.
        for k in ("query", "plan", "imgs", "gen_model", "run"):
            if d.get(k) not in (None, "", {}, []):
                case[k] = d[k]
        imgs = d.get("imgs") or {}
        image_paths = []
        for rec in imgs.values():
            p = resolve_path(rec.get("image"), run_dir)
            if p:
                image_paths.append(p)
        t0 = time.time()
        if not image_paths:
            rewards, err = None, "no readable images in case JSON"
        else:
            rewards, err = score_mod.score_case_safe(case, image_paths)
        secs = round(time.time() - t0, 2)
        d["rewards"] = rewards
        d["reward_error"] = err
        d.setdefault("timings", {})["score"] = secs
        write_json_atomic(path, d)
        good = rewards is not None
        ok += int(good)
        failed += int(not good)
        print(f"[score {i}/{len(json_files)}] {cid} imgs={len(imgs)} "
              f"score={secs}s ok={good}", flush=True)
    print(f"[score] done ok={ok} failed={failed}", flush=True)
    return 0 if failed == 0 else 1


def run_generation(args, run_dir: str, run_name: str, selected: List[Dict[str, Any]]) -> int:
    os.makedirs(run_dir, exist_ok=True)
    backend = getattr(args, "planner_backend", "api")
    # Cache key carries the backend: API plans must never be reused by a local
    # VLM run (or vice versa).  Legacy api plans at plans/<cid>.json still read.
    plans_dir = os.path.join(run_dir, "plans", backend)
    os.makedirs(plans_dir, exist_ok=True)
    legacy_plans_dir = os.path.join(run_dir, "plans")

    # ---- 1) select pending cases and load/reuse plans ---------------------
    pending: List[Dict[str, Any]] = []
    plans: Dict[str, Dict[str, Any]] = {}
    skipped = 0
    for case in selected:
        cid = str(case["carousel_id"])
        final_path = os.path.join(run_dir, f"{cid}.json")
        if not args.force and case_is_done(final_path, run_dir):
            skipped += 1
            continue
        pending.append(case)
        plan = None
        if not args.force:
            cache_path = os.path.join(plans_dir, f"{cid}.json")
            if backend == "api" and not os.path.exists(cache_path):
                cache_path = os.path.join(legacy_plans_dir, f"{cid}.json")
            plan = plan_from_cache(case, cache_path)
        if plan is not None:
            plans[cid] = plan

    to_plan = [c for c in pending if str(c["carousel_id"]) not in plans]
    print(f"[agent] selected={len(selected)} skipped_done={skipped} "
          f"pending={len(pending)} need_plan={len(to_plan)}", flush=True)

    if not pending:
        print("[agent] nothing to do (all cases complete); use --force to redo", flush=True)
        return 0

    if to_plan:
        def _save_plan(case: Dict[str, Any], plan: Dict[str, Any]) -> None:
            cid = str(case["carousel_id"])
            out = {"carousel_id": cid}
            out.update({k: v for k, v in plan.items() if not k.startswith("_")})
            write_json_atomic(os.path.join(plans_dir, f"{cid}.json"), out)

        print(f"[agent] planning {len(to_plan)} cases with backend="
              f"{args.planner_backend} model={args.planner_model} "
              f"(workers={args.plan_workers})", flush=True)
        if args.planner_backend == "qwen3vl" and args.plan_workers > 1:
            print("[agent] note: qwen3vl GPU generation is serialized by a lock; "
                  "workers only overlap image prep", flush=True)
        t0 = time.time()
        planned = planner_mod.plan_cases(
            to_plan, workers=args.plan_workers,
            model=args.planner_model, fallback_model=args.fallback_model,
            backend=args.planner_backend,
            planner_model_dir=args.planner_model_dir,
            planner_device=args.planner_device,
            on_done=_save_plan,
        )
        plans.update(planned)
        n_deg = sum(1 for p in planned.values() if p.get("degraded"))
        print(f"[agent] planning done in {time.time() - t0:.1f}s "
              f"degraded={n_deg}/{len(planned)}", flush=True)

    # ---- 2) optional scorer -------------------------------------------------
    score_fn = None
    if not args.no_rewards:
        try:
            score_fn = score_mod.get_score_case()
            print("[agent] rewards enabled (score_carousel.py found)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[agent] rewards unavailable, continuing without them: {e}", flush=True)

    # ---- 3) load generator once --------------------------------------------
    print(f"[agent] loading generator {args.gen_model} (steps="
          f"{args.steps or gen_mod.DEFAULT_STEPS.get(args.gen_model)})", flush=True)
    t_load = time.time()
    try:
        generator = gen_mod.create_generator(args.gen_model, steps=args.steps)
    except Exception as e:  # noqa: BLE001
        err = f"generator load failed: {e!r}"
        print(f"[agent] FATAL {err}", flush=True)
        traceback.print_exc()
        # Persist failures so the run is diagnosable; status=failed means a
        # later invocation retries these cases.
        for case in pending:
            cid = str(case["carousel_id"])
            plan = plans.get(cid) or planner_mod.fallback_plan(
                case, planner_mod.build_candidates(case), err)
            rec = build_case_record(
                case, run_name, args.gen_model, plan, {},
                None, err, {"gen": 0.0, "score": 0.0, "total": 0.0},
                {"steps": args.steps, "width": gen_mod.WIDTH,
                 "height": gen_mod.HEIGHT, "seed_base": args.seed_base})
            rec["error"] = err
            write_json_atomic(os.path.join(run_dir, f"{cid}.json"), rec)
        generator_unavailable = True
    else:
        generator_unavailable = False
        print(f"[agent] generator ready in {time.time() - t_load:.1f}s", flush=True)

    if generator_unavailable:
        return 3

    # ---- 4) generate + score per case --------------------------------------
    done_ok = 0
    done_partial = 0
    done_failed = 0
    gen_seconds: List[float] = []
    img_seconds: List[float] = []

    # flux-2-dev single-GPU mode needs all prompt embeds up front.
    all_specs: List[Dict[str, Any]] = []
    for case in pending:
        cid = str(case["carousel_id"])
        plan = plans[cid]
        cands = {c["id"]: c for c in planner_mod.build_candidates(case)}
        for key, spec in plan["imgs"].items():
            all_specs.append({
                "cid": cid, "key": key, "prompt": spec["prompt"],
                "ref_paths": [cands[r]["local_path"] for r in spec["ref"] if r in cands],
            })
    if args.gen_model == "flux-2-dev":
        try:
            generator.prepare([s["prompt"] for s in all_specs])
        except Exception as e:  # noqa: BLE001
            print(f"[agent] FATAL prompt-embed precompute failed: {e!r}", flush=True)
            generator.close()
            return 3
    spec_index = {(s["cid"], s["key"]): i for i, s in enumerate(all_specs)}

    t_run = time.time()
    for i, case in enumerate(pending, 1):
        cid = str(case["carousel_id"])
        plan = plans[cid]
        case_dir = os.path.join(run_dir, cid)
        os.makedirs(case_dir, exist_ok=True)
        cands = {c["id"]: c for c in planner_mod.build_candidates(case)}
        img_records: Dict[str, Dict[str, Any]] = {}
        t_gen = time.time()
        for key, spec in plan["imgs"].items():
            ref_ids = spec.get("ref") or []
            ref_paths = [cands[r]["local_path"] for r in ref_ids if r in cands]
            out_path = os.path.join(case_dir, f"{key}.png")
            seed = gen_mod.make_seed(cid, key, base=args.seed_base)
            result = generator.generate(
                spec["prompt"], ref_paths, out_path, seed,
                prompt_index=spec_index.get((cid, key)),
            )
            attempts = 1
            while not result["ok"] and attempts <= args.img_retries:
                print(f"[agent] {cid}/{key} failed ({result['error']}); "
                      f"retry {attempts}/{args.img_retries}", flush=True)
                result = generator.generate(
                    spec["prompt"], ref_paths, out_path,
                    seed + attempts, prompt_index=spec_index.get((cid, key)))
                attempts += 1
            img_seconds.append(float(result.get("seconds") or 0.0))
            img_records[key] = {
                "prompt": spec["prompt"],
                "ref": ref_ids,
                "ref_paths": [store_path(p) for p in ref_paths],
                "image": store_path(out_path) if result["ok"] else None,
                "ok": bool(result["ok"]),
                "error": result.get("error"),
                "seconds": result.get("seconds"),
                "refs_used": result.get("refs_used"),
            }
        gen_s = round(time.time() - t_gen, 2)
        gen_seconds.append(gen_s)

        rewards = None
        reward_error = None
        score_s = 0.0
        if score_fn is not None:
            t_score = time.time()
            image_paths = [os.path.join(case_dir, f"{k}.png")
                           for k, v in img_records.items() if v.get("ok")]
            case_for_score = dict(case)
            case_for_score["imgs"] = img_records
            if image_paths:
                rewards, reward_error = score_mod.score_case_safe(case_for_score, image_paths)
            else:
                reward_error = "no successfully generated image"
            score_s = round(time.time() - t_score, 2)

        rec = build_case_record(
            case, run_name, args.gen_model, plan, img_records, rewards, reward_error,
            {"gen": gen_s, "score": score_s, "total": round(time.time() - t_gen, 2)},
            {"steps": generator.steps, "width": gen_mod.WIDTH,
             "height": gen_mod.HEIGHT, "seed_base": args.seed_base,
             "ref_quality": case.get("ref_quality")},
        )
        write_json_atomic(os.path.join(run_dir, f"{cid}.json"), rec)
        if rec["status"] == "ok":
            done_ok += 1
        elif rec["status"] == "partial":
            done_partial += 1
        else:
            done_failed += 1
        print(f"[agent {i}/{len(pending)}] {cid} imgs={len(img_records)} "
              f"gen={gen_s}s score={score_s}s ok={rec['status'] == 'ok'}", flush=True)

    generator.close()

    total_s = round(time.time() - t_run, 2)
    summary = {
        "run": run_name,
        "gen_model": args.gen_model,
        "cases_selected": len(selected),
        "cases_skipped_done": skipped,
        "cases_processed": len(pending),
        "status_ok": done_ok,
        "status_partial": done_partial,
        "status_failed": done_failed,
        "degraded_plans": sum(1 for p in plans.values() if p.get("degraded")),
        "gen_seconds_total": round(sum(gen_seconds), 2),
        "gen_seconds_mean_per_case": round(sum(gen_seconds) / max(1, len(gen_seconds)), 2),
        "img_seconds_total": round(sum(img_seconds), 2),
        "img_seconds_mean": round(sum(img_seconds) / max(1, len(img_seconds)), 2),
        "img_count": len(img_seconds),
        "generation_wall_seconds": total_s,
        "rewards_enabled": score_fn is not None,
    }
    write_json_atomic(os.path.join(run_dir, "summary.json"), summary)
    print(f"[agent] ALL_DONE processed={len(pending)} ok={done_ok} "
          f"partial={done_partial} failed={done_failed} wall={total_s}s", flush=True)
    print(f"[agent] mean gen per case {summary['gen_seconds_mean_per_case']}s, "
          f"per image {summary['img_seconds_mean']}s", flush=True)
    return 0 if done_failed == 0 else 1


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Agent baseline: plan -> generate -> score")
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--limit", type=int, default=0, help="0 = all selected cases")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--case-ids", nargs="*", default=None)
    ap.add_argument("--gen-model", default="flux-3-klein",
                    choices=["flux-3-klein", "flux-2-dev",
                             "minimax-h3", "minimax-h3-image"])
    ap.add_argument("--steps", type=int, default=None,
                    help="defaults: klein=16, flux2=50")
    ap.add_argument("--seed-base", type=int, default=20261115)
    ap.add_argument("--img-retries", type=int, default=1)
    ap.add_argument("--run", default=None, help="run directory name")
    ap.add_argument("--out-dir", default=None, help="override the whole run directory")
    ap.add_argument("--planner-model", default=planner_mod.DEFAULT_MODEL)
    ap.add_argument("--fallback-model", default=planner_mod.FALLBACK_MODEL)
    ap.add_argument("--planner-backend", choices=list(planner_mod.PLANNER_BACKENDS),
                    default="api")
    ap.add_argument("--planner-model-dir", default=planner_mod.DEFAULT_PLANNER_MODEL_DIR,
                    help="local weights dir for --planner-backend qwen3vl")
    ap.add_argument("--planner-device", default=planner_mod.DEFAULT_PLANNER_DEVICE,
                    help="device index as seen after CUDA_VISIBLE_DEVICES")
    ap.add_argument("--plan-workers", type=int, default=4)
    ap.add_argument("--no-rewards", action="store_true",
                    help="skip the three reward models (T2 may not be ready)")
    ap.add_argument("--score-only", action="store_true",
                    help="only (re)score an existing run")
    ap.add_argument("--force", action="store_true",
                    help="ignore completed JSONs and cached plans")
    args = ap.parse_args()

    run_name = args.run or time.strftime("run_%Y%m%d_%H%M%S", time.gmtime())
    run_dir = args.out_dir or os.path.join(AGENT_BASE, run_name)
    run_name = os.path.basename(os.path.abspath(run_dir)) if args.out_dir else run_name
    os.makedirs(run_dir, exist_ok=True)

    cases = load_cases(args.cases)
    cases_by_id = {str(c.get("carousel_id")): c for c in cases.values()}
    selected = select_cases(cases, args.case_ids, args.limit, args.offset)
    if not selected:
        print("[agent] no cases selected", flush=True)
        return 2

    if args.score_only:
        return run_score_only(args, run_dir, run_name, cases_by_id)

    write_json_atomic(os.path.join(run_dir, "run_meta.json"), {
        "run": run_name,
        "cases": args.cases,
        "gen_model": args.gen_model,
        "steps": args.steps,
        "planner_model": args.planner_model,
        "planner_backend": args.planner_backend,
        "planner_model_dir": (args.planner_model_dir
                              if args.planner_backend == "qwen3vl" else None),
        "planner_device": (args.planner_device
                           if args.planner_backend == "qwen3vl" else None),
        "fallback_model": args.fallback_model,
        "case_ids": [str(c["carousel_id"]) for c in selected],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "no_rewards": args.no_rewards,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    print(f"[agent] run={run_name} dir={run_dir} cases={len(selected)} "
          f"gen_model={args.gen_model} rewards={'off' if args.no_rewards else 'auto'}",
          flush=True)
    return run_generation(args, run_dir, run_name, selected)


if __name__ == "__main__":
    raise SystemExit(main())
