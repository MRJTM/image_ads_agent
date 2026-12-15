#!/usr/bin/env python
"""Offline checkpoint eval for the img-ctr RL line (base vs adapter).

Evaluation only: it never trains and never writes into a training run dir.

For every case of the fixed validation file (RL_VAL_CASES_FILE, loaded with
val_eval.load_val_cases so the case objects are byte-identical to the
in-training val), draw G plans with the HF policy (same per-case seed formula
as val_eval: seed + 50000 + case_index, plan g -> +g), render each parsed plan
with FLUX into a fresh per-run directory, and score:

  * raw CTR       score_carousel.score_ctr on the rendered images (no shaping,
                  no floor).  Only plans whose expected images were ALL
                  rendered OK in THIS run are scored; partial renders are kept
                  as rows with ctr=None and complete=False.
  * relevance     score_carousel.score_relevance (query x images) score/label;
                  rel_pass = label != 低相关 (same rule as the training gate).
  * plan stats    parse ok, CJK ratio / chars of the plan text, completion
                  tokens, number of images requested.

Images are persisted under <out>/<tag>/images/<cid>/p<g>_img<k>.png and every
row goes to <out>/<tag>/samples.jsonl (append, resumable by (cid, g)).

Usage (one process per checkpoint, on a GPU worker):
  python3 -m code.agent.eval.imgctr_ckpt_eval --tag base --policy-device cuda:0 \
      --flux-devices 2,3,4 --out <run_dir>
  python3 -m code.agent.eval.imgctr_ckpt_eval --tag step640 \
      --adapter tmp/output/rl/.../adapter_step640 --policy-device cuda:1 \
      --flux-devices 5,6,7 --out <run_dir>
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
from typing import Any, Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DEFAULT_VAL = os.path.join(
    REPO_ROOT, "tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json")


def log(msg: str) -> None:
    print(f"[ckpt_eval] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _img_no(key: str) -> int:
    digits = "".join(c for c in str(key) if c.isdigit())
    return int(digits) if digits else 0


def plan_items(plan: Dict[str, Any], imgs_per_plan: int):
    imgs = plan.get("imgs") or {}
    if not isinstance(imgs, dict):
        return []
    keys = sorted(imgs.keys(), key=_img_no)
    if imgs_per_plan > 0:
        keys = keys[:imgs_per_plan]
    return [(k, imgs[k]) for k in keys if isinstance(imgs[k], dict)]


_TEXT_SENT = None


def strip_text_prompt(prompt: str) -> str:
    """Drop every sentence that asks for on-image text; force a text-free image."""
    import re
    global _TEXT_SENT
    if _TEXT_SENT is None:
        _TEXT_SENT = re.compile(
            r"text|overlay|font|headline|caption|typograph|letter|word|slogan|"
            r"title|label|logo|['\"\u201c\u2018]", re.I)
    parts = re.split(r"(?<=[.;!?])\s+", prompt.strip())
    kept = [x for x in parts if not _TEXT_SENT.search(x)]
    return (" ".join(kept).strip() + " No text, no letters, no words, "
            "no typography anywhere in the image.").strip()


def wants_text(prompt: str) -> bool:
    import re
    return bool(re.search(r"['\"\u201c\u2018][^'\"\u201d\u2019]{2,}['\"\u201d\u2019]", prompt)
                or (re.search(r"overlay|headline|caption|bold (white )?text|text reading|text:", prompt, re.I)
                    and not re.search(r"\bno (visible |overlay )?text\b", prompt, re.I)))


def check_image(path: str, t0: float) -> str:
    """'' if path is a fresh, openable, non-empty image written after t0."""
    if not os.path.isfile(path):
        return "missing"
    st = os.stat(path)
    if st.st_size <= 0:
        return "empty"
    if st.st_mtime < t0 - 1:
        return "stale"
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            w, h = im.size
        if w < 64 or h < 64:
            return f"tiny {w}x{h}"
    except Exception as e:  # noqa: BLE001
        return f"unreadable {type(e).__name__}"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--cases", default=os.environ.get("RL_VAL_CASES_FILE", DEFAULT_VAL))
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--policy-batch", type=int, default=4)
    ap.add_argument("--imgs-per-plan", type=int, default=2)
    ap.add_argument("--policy-device", default="cuda:0")
    ap.add_argument("--flux-devices", default="1")
    ap.add_argument("--flux-model", default="flux-3-klein")
    ap.add_argument("--flux-steps", type=int, default=8)
    ap.add_argument("--rollout-root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-relevance", action="store_true")
    ap.add_argument("--text-ablation", type=int, default=1,
                    help="for complete plans whose prompts ask for on-image text, "
                         "re-render with text stripped (same seed/refs) and score")
    args = ap.parse_args()

    from code.agent.model.planner_policy import PlannerPolicy
    from code.agent.inference.rollout import FluxClient, stable_seed
    from code.agent.trainer.planner_policy_trainer import parse_plan
    from code.agent.trainer.scheduler import plan_content_stats
    from code.agent.eval.val_eval import load_val_cases
    from code.agent import runtime as rt
    from code.reward import score_carousel
    from code.agent.inference import planner

    out_dir = os.path.join(args.out, args.tag)
    img_root = os.path.join(out_dir, "images")
    os.makedirs(img_root, exist_ok=True)
    rows_path = os.path.join(out_dir, "samples.jsonl")
    done = set()
    if os.path.isfile(rows_path):
        for line in open(rows_path, encoding="utf-8"):
            try:
                r = json.loads(line)
                done.add((r["case_id"], int(r["g"])))
            except Exception:  # noqa: BLE001
                pass
    rollout_root = args.rollout_root or os.path.join(
        "/mnt/local/localcache00" if os.path.isdir("/mnt/local/localcache00")
        else "/tmp", f"ckpt_eval_{args.tag}_{uuid.uuid4().hex[:8]}")
    os.makedirs(rollout_root, exist_ok=True)

    cases = load_val_cases(args.cases)
    if args.limit > 0:
        cases = cases[:args.limit]
    log(f"tag={args.tag} adapter={args.adapter or '(none: base)'} "
        f"cases={len(cases)} G={args.group_size} seed={args.seed} "
        f"rollout_root={rollout_root} resume_rows={len(done)}")
    with open(os.path.join(out_dir, "eval_settings.json"), "w") as f:
        json.dump({**vars(args), "rollout_root": rollout_root,
                   "n_cases": len(cases), "started_at": time.time()}, f, indent=1)

    t_load = time.time()
    policy = PlannerPolicy(model_dir=None, device=args.policy_device,
                    max_new_tokens=args.max_new_tokens,
                    policy_batch=args.policy_batch)
    if args.adapter:
        rt.load_resume_adapter(policy, args.adapter)
    log(f"policy loaded in {time.time() - t_load:.1f}s dir={policy.model_dir}")

    devs = [int(x) for x in args.flux_devices.split(",") if x.strip()]
    fl_args = SimpleNamespace(flux_model=args.flux_model, flux_pylibs="",
                              flux_steps=args.flux_steps)
    clients: List[FluxClient] = rt.start_flux_clients(devs, fl_args)
    free: List[FluxClient] = list(clients)
    cv = threading.Condition()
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

    def render_and_score(case, ci, g, sample, plan, perrs) -> None:
        cid = str(case.get("carousel_id"))
        text = sample["text"]
        row: Dict[str, Any] = {
            "tag": args.tag, "case_id": cid, "case_idx": ci, "g": g,
            "query": case.get("query"), "completion": text,
            "tokens": len(sample.get("token_ids") or []),
            "parse_ok": plan is not None, "parse_errors": perrs[:3] if perrs else [],
        }
        if plan is None:
            row.update(plan_text=None, cjk_ratio=None, plan_chars=None,
                       n_imgs_plan=0, expected=0, rendered_ok=0, complete=False,
                       ctr=None, rel_score=None, rel_label=None, rel_pass=None)
        else:
            pt = plan.get("plan") or ""
            st = plan_content_stats(pt)
            items = plan_items(plan, args.imgs_per_plan)
            row.update(plan_text=pt, cjk_ratio=round(st["cjk_ratio"], 4),
                       plan_chars=st["chars"],
                       n_imgs_plan=len(plan.get("imgs") or {}),
                       prompts=[str(s.get("prompt") or "") for _k, s in items],
                       expected=len(items))
            cand_paths = {c["id"]: c["local_path"]
                          for c in planner.build_candidates(case)}
            rdir = os.path.join(rollout_root, cid, f"p{g:02d}_{uuid.uuid4().hex[:8]}")
            os.makedirs(rdir, exist_ok=True)
            imgs, errs = [], []
            t0 = time.time()
            if items:
                c = lease()
                try:
                    for k, spec in items:
                        prompt = str(spec.get("prompt") or "").strip()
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
            row["render_seconds"] = round(time.time() - t0, 2)
            row["rendered_ok"] = len(imgs)
            row["complete"] = bool(items) and len(imgs) == len(items)
            row["render_errors"] = errs
            saved = []
            for j, p in enumerate(imgs, 1):
                d = os.path.join(img_root, cid)
                os.makedirs(d, exist_ok=True)
                dst = os.path.join(d, f"p{g}_img{j}.png")
                shutil.copy2(p, dst)
                saved.append(os.path.relpath(dst, args.out))
            row["images"] = saved
            row["ctr"] = row["rel_score"] = row["rel_label"] = row["rel_pass"] = None
            if row["complete"]:
                r = score_carousel.score_ctr(case, imgs, device=args.policy_device)
                row["ctr"] = r.get("score")
                if r.get("error"):
                    row["ctr_error"] = r["error"]
                if not args.no_relevance:
                    rr = score_carousel.score_relevance(case, imgs,
                                                        device=args.policy_device)
                    row["rel_score"] = rr.get("score")
                    row["rel_label"] = rr.get("label")
                    row["rel_pass"] = (None if rr.get("error") or rr.get("label") is None
                                       else rr.get("label") != "低相关")
                    if rr.get("error"):
                        row["rel_error"] = rr["error"]
                prompts_full = [str(sp.get("prompt") or "") for _k, sp in items]
                row["wants_text"] = any(wants_text(x) for x in prompts_full)
                if args.text_ablation and row["wants_text"]:
                    adir = rdir + "_notext"
                    os.makedirs(adir, exist_ok=True)
                    aimgs, aerrs = [], []
                    ta = time.time()
                    c = lease()
                    try:
                        for k, spec in items:
                            ap_ = strip_text_prompt(str(spec.get("prompt") or ""))
                            op = os.path.join(adir, f"{k}.png")
                            refs = [cand_paths[r] for r in (spec.get("ref") or [])
                                    if r in cand_paths]
                            try:
                                c.generate(ap_, refs, op, stable_seed(cid, g, k))
                            except Exception as e:  # noqa: BLE001
                                aerrs.append(f"{k}: {type(e).__name__}"[:200])
                            bad = check_image(op, ta)
                            if bad:
                                aerrs.append(f"{k}: {bad}")
                            else:
                                aimgs.append(op)
                    finally:
                        release(c)
                    row["abl_complete"] = len(aimgs) == len(items)
                    row["abl_errors"] = aerrs
                    if row["abl_complete"]:
                        asaved = []
                        for j, p in enumerate(aimgs, 1):
                            dst = os.path.join(img_root, cid, f"p{g}_img{j}_notext.png")
                            shutil.copy2(p, dst)
                            asaved.append(os.path.relpath(dst, args.out))
                        row["abl_images"] = asaved
                        ra = score_carousel.score_ctr(case, aimgs, device=args.policy_device)
                        row["abl_ctr"] = ra.get("score")
                        if not args.no_relevance:
                            rra = score_carousel.score_relevance(
                                case, aimgs, device=args.policy_device)
                            row["abl_rel_score"] = rra.get("score")
                            row["abl_rel_label"] = rra.get("label")
        with write_lock:
            with open(rows_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    pool = ThreadPoolExecutor(max_workers=max(1, len(clients)))
    futs = []
    t_all = time.time()
    for ci, case in enumerate(cases):
        cid = str(case.get("carousel_id"))
        if all((cid, g) in done for g in range(args.group_size)):
            continue
        s_seed = int(args.seed) + 50000 + ci
        t_s = time.time()
        try:
            bundle = policy.sample(case, group_size=args.group_size,
                                   temperature=args.temperature,
                                   top_p=args.top_p, seed=s_seed)
        except Exception as e:  # noqa: BLE001
            log(f"case {ci} {cid} SAMPLE_FAILED {type(e).__name__}: {e}")
            continue
        for g, s in enumerate(bundle["samples"]):
            if (cid, g) in done:
                continue
            plan, perrs = parse_plan(s["text"], bundle["candidates"])
            futs.append(pool.submit(render_and_score, case, ci, g, s, plan, perrs))
        log(f"case {ci + 1}/{len(cases)} {cid} sampled in {time.time() - t_s:.1f}s "
            f"(elapsed {time.time() - t_all:.0f}s)")
    for fu in futs:
        try:
            fu.result()
        except Exception as e:  # noqa: BLE001
            log(f"render/score job failed: {type(e).__name__}: {e}")
    pool.shutdown(wait=True)
    for c in clients:
        try:
            c.close()
        except Exception:  # noqa: BLE001
            pass
    with open(os.path.join(out_dir, "done.json"), "w") as f:
        json.dump({"tag": args.tag, "finished_at": time.time(),
                   "seconds": round(time.time() - t_all, 1)}, f)
    log(f"ALL_DONE tag={args.tag} seconds={time.time() - t_all:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
