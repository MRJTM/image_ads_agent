"""Periodic validation-set evaluation for GRPO training (plan-RM and image/CTR).

Env-gated so existing callers are unaffected when RL_VAL_CASES_FILE is unset:
  RL_VAL_CASES_FILE   path to validation cases JSON (e.g. 100-case holdout)
  RL_VAL_EVERY        evaluate every N steps (always runs at step 0). Default
                      depends on the reward path: 100 on the image path (an
                      8-GPU long run must not spend 1/3 of its wall clock on
                      validation) and 20 on the plan path (unchanged).
  RL_VAL_GROUP_SIZE   completions per val case (default 4)
  RL_VAL_MAX_CASES    cap val cases per eval (0 = no cap). Default is 20 on
                      both paths -- the plan path is the pre-round2 behaviour,
                      and the image path needs 20 cases to be a usable metric.
                      The image path renders ``imgs_per_plan`` images per plan,
                      so its renders run in a thread pool sized to the flux
                      replica count (``FLUX_REPLICAS``, default 6) with at most
                      one plan per replica at a time; the wall-clock cost of 20
                      cases is therefore ~= a sixth of the serial cost.
"""
from __future__ import annotations

import concurrent.futures as futures
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

# Round2 P0-2/R3: per-path defaults.  The cap/cadence are resolved AFTER the
# reward path is known so the plan path keeps exactly its pre-round2 numbers
# while the image path gets what the 8-GPU run needs.
VAL_MAX_CASES_DEFAULT_IMG = 20
VAL_MAX_CASES_DEFAULT_PLAN = 20
VAL_EVERY_DEFAULT_IMG = 100
VAL_EVERY_DEFAULT_PLAN = 20


def load_val_cases(path: Optional[str], rank: int = 0,
                   num_nodes: int = 1) -> List[Dict[str, Any]]:
    """Load validation cases JSON (list or url->case dict) and shard across ranks."""
    if not path or not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        rows = list(data.values())
    elif isinstance(data, list):
        rows = list(data)
    else:
        return []
    if num_nodes > 1:
        return [c for i, c in enumerate(rows) if i % num_nodes == rank]
    return rows


def should_eval(step: int, val_every: int) -> bool:
    if val_every <= 0:
        return False
    return step == 0 or (step % val_every == 0)


def paired_delta_stats(base: Dict[str, float],
                       cur: Dict[str, float]) -> Dict[str, Any]:
    """Paired per-case deltas (cur - base) over the cases both runs scored.

    Returns the mean/median delta, the win/tie/loss split, and the exact
    two-sided sign-test p-value over the non-tied cases.  Pairing on the case
    id is what makes this a *paired* comparison: the same val case, the same
    seed, differing only in the model checkpoint.
    """
    common = sorted(cid for cid in cur if cid in base)
    deltas = [float(cur[c]) - float(base[c]) for c in common
              if cur[c] is not None and base[c] is not None]
    n = len(deltas)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "pos": None, "p": None,
                "win": 0, "tie": 0, "loss": 0}
    srt = sorted(deltas)
    mid = n // 2
    median = srt[mid] if n % 2 else 0.5 * (srt[mid - 1] + srt[mid])
    win = sum(1 for d in deltas if d > 1e-9)
    loss = sum(1 for d in deltas if d < -1e-9)
    tie = n - win - loss
    try:
        from code.agent.inference.eval_adapter import binom_two_sided
        p = binom_two_sided(max(win, loss), win + loss)
    except Exception:  # noqa: BLE001 - stats must never kill a val pass
        p = None
    return {"n": n, "mean": sum(deltas) / n, "median": median,
            "pos": win, "p": p, "win": win, "tie": tie, "loss": loss}


def _eval_val_shard(policy, rollout, val_cases: List[Dict[str, Any]],
                    step: int, group_size: int = 4,
                    temperature: float = 1.0, top_p: float = 0.95,
                    seed: Optional[int] = None,
                    kl_coef: float = 0.0, ref_kl: bool = False,
                    imgs_per_plan: int = 2,
                    out_dir: Optional[str] = None,
                    rows_out: Optional[List[Dict[str, Any]]] = None
                    ) -> Dict[str, Any]:
    """Run no-grad rollout + RM scoring on val_cases; returns summary dict.

    ``rows_out`` (optional list) receives one dict per val sample
    (case_id, plan_idx, reward, status, raw_score, rel_pass, floor) so tests
    and audits can compare val rewards with training rewards row by row.

    Two reward paths, mirroring training:

      plan_rm set : score plan text with the plan RM (cheap, text only).
      plan_rm None: the image line -- render each parsed plan with FLUX and
                    score the images with CTR (``rollout.run_plan``), so a
                    val row is not stuck at the 0/None placeholder.  Capped by
                    ``RL_VAL_MAX_CASES`` because every case costs G renders.
    """
    import torch
    from code.agent.trainer.planner_policy_trainer import group_advantages, parse_plan
    from code.agent.trainer.scheduler import (ContentGuard, PlanGate, fail_reward_for,
                           plan_content_stats, img_gate_reason,
                           _img_gate_enabled, _img_rel_gate_enabled,
                           evaluate_img_group, IMG_FAIL_STATUSES,
                           IMG_STATUS_PARTIAL, IMG_STATUS_GATE_FAIL,
                           IMG_STATUS_OK, IMG_STATUS_PARSE_FAIL,
                           IMG_STATUS_REL_FAIL, IMG_STATUS_REL_UNJUDGED)

    t0 = time.time()
    plan_rm = getattr(rollout, "plan_rm", None)
    # R3: resolve the reward path BEFORE the cap.  An unset env keeps the plan
    # path at its pre-round2 default (20) and gives the image path the 20 cases
    # the run needs; an explicit RL_VAL_MAX_CASES=0 still means "no cap".
    raw_cap = os.environ.get("RL_VAL_MAX_CASES")
    if raw_cap is None or raw_cap == "":
        max_cases = (VAL_MAX_CASES_DEFAULT_IMG if plan_rm is None
                     else VAL_MAX_CASES_DEFAULT_PLAN)
    else:
        max_cases = int(raw_cap)
    if max_cases > 0:
        val_cases = list(val_cases)[:max_cases]
    fail_reward = fail_reward_for(rollout)
    guard = ContentGuard.from_env()
    guard_on = bool(guard.enabled and plan_rm is not None)
    # C5: val must use the SAME hard gate as training, otherwise val_reward
    # reports a wider metric than mean_reward (e.g. an English/token-salad
    # plan scores in val but never reaches the RM in training).
    gate = PlanGate.from_env()
    gate_on = bool(gate.enabled and plan_rm is not None)
    gate_fail_n = 0
    # 20261201: the image path gets the SAME pre-render IMG_GATE, relevance
    # gate and group-dynamic floor as training (scheduler.evaluate_img_group).
    img_path = bool(plan_rm is None and rollout is not None
                    and (hasattr(rollout, "render_plan")
                         or hasattr(rollout, "run_plan")))
    img_gate_on = bool(img_path and _img_gate_enabled())
    img_n_fail = 0
    img_n_infra = 0
    img_n_partial = 0
    img_n_gate = 0
    img_floors: List[float] = []
    rel_judged = 0
    rel_passed = 0
    rel_errors = 0
    rel_checked = 0
    rel_active = 1
    # 20261201 review P1-2: checkpoint-comparable val numbers.  The shaped
    # ``val_reward`` carries the group-dynamic floor (a checkpoint with MORE
    # failures and higher surviving scores can look better), so the image
    # path also reports an absolute reward (legit -> raw CTR, any failure ->
    # fixed IMG_FAIL_REWARD), the raw CTR of legit plans only, and the
    # failure rate split by reason.
    abs_rewards: List[float] = []
    legit_raw: List[float] = []
    fail_by_reason: Dict[str, int] = {"parse": 0, "gate": 0, "render": 0,
                                      "rel": 0}

    rewards: List[float] = []
    raw_scores: List[float] = []
    parse_oks: List[bool] = []
    cjk_ratios: List[float] = []
    tok_counts: List[int] = []
    adv_spreads: List[float] = []
    kl_vals: List[float] = []
    # B1 Fix #6: per-case record for the paired val comparison (case id -> the
    # case's mean reward / parse-ok share / relevance pass).  Written to
    # val_base_cases.json at the baseline step so every later val pass can
    # report a paired delta instead of comparing two unrelated means.
    per_case: Dict[str, Dict[str, Any]] = {}

    # Round2 P0-2: validation is three stages so the expensive image renders
    # can run in parallel without touching the (GPU-bound, stateful) policy:
    #   A  sample + parse + content-gate every case, serially
    #   B  score the plans  -- plan RM serially, image path in a FLUX-sized pool
    #   C  assemble per-case rewards / advantages / ref-KL, serially
    # A single case (sample, render or CTR) that blows up only costs its own
    # group: it lands on ``fail_reward`` instead of aborting the whole val pass.
    states: List[Dict[str, Any]] = []

    for ci, case in enumerate(val_cases):
        s_seed = None if seed is None else int(seed) + 50000 + ci
        try:
            bundle = policy.sample(case, group_size=group_size,
                                   temperature=temperature, top_p=top_p,
                                   seed=s_seed)
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "rl_fatal", False):
                raise  # vLLM integrity / relevance gate: stop, never mask
            rewards.extend([fail_reward] * group_size)
            parse_oks.extend([False] * group_size)
            if img_path:
                abs_rewards.extend([float(fail_reward)] * group_size)
                fail_by_reason["parse"] += group_size
            continue

        samples = bundle.get("samples") or []
        parsed = []
        for s in samples:
            plan, errs = parse_plan(s["text"], bundle["candidates"])
            parsed.append((plan is not None, plan, errs))

        # C5: run the hard content gate on the val completions. Gated plans
        # get the same fail floor training gives them and never reach the RM.
        gate_oks: Dict[int, bool] = {}
        for g, (ok, plan, _e) in enumerate(parsed):
            if ok and plan is not None and gate_on:
                tok_ids = (samples[g].get("token_ids") or [])
                gok, _gwhy = gate.check(plan, tok_ids)
            else:
                gok = True
            gate_oks[g] = gok
            if ok and plan is not None and not gok:
                gate_fail_n += 1

        img_rejects: Dict[int, str] = {}
        if img_gate_on:
            n_cand = len(bundle.get("candidates") or [])
            for g, (ok, plan, _e) in enumerate(parsed):
                if ok and plan is not None:
                    why = img_gate_reason(plan, case, n_cand)
                    if why is not None:
                        img_rejects[g] = why

        states.append({"case": case, "bundle": bundle, "samples": samples,
                       "parsed": parsed, "gate_oks": gate_oks,
                       "img_rejects": img_rejects})

    # -- stage B: score plans ------------------------------------------------
    scored: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if plan_rm is not None:
        for si, st in enumerate(states):
            valid = [(g, p) for g, (ok, p, _e) in enumerate(st["parsed"])
                     if ok and p is not None and st["gate_oks"].get(g, True)]
            if valid:
                try:
                    vals = plan_rm.score_case_plans(st["case"],
                                                    [p for _g, p in valid])
                    if isinstance(vals, (list, tuple)) and len(vals) == len(valid):
                        st["plan_scores"] = {g: v
                                             for (g, _p), v in zip(valid, vals)}
                except Exception:  # noqa: BLE001
                    pass
    elif img_path:
        # Image path: RENDER each parsed, gate-passing plan (CTR scoring,
        # relevance and the floor happen in stage C through the shared
        # scheduler.evaluate_img_group, exactly like training).  The 900000
        # step offset keeps val images out of the training step_* dirs.
        #
        # One plan holds one flux replica until all of its images are done
        # (rollout._lease), so a pool the size of the replica count keeps every
        # card busy without ever putting two plans on one of them; extra plans
        # queue inside the lease.  Serial (one worker) stays available for a
        # single-replica node.
        jobs = [(si, g) for si, st in enumerate(states)
                for g, (ok, p, _e) in enumerate(st["parsed"])
                if ok and p is not None and st["gate_oks"].get(g, True)
                and g not in st["img_rejects"]]
        _render = (rollout.render_plan if hasattr(rollout, "render_plan")
                   else rollout.run_plan)

        def _score(si: int, g: int) -> Tuple[int, int, Dict[str, Any]]:
            st = states[si]
            return (si, g, _render(
                st["case"], st["parsed"][g][1], step=900000 + int(step),
                plan_idx=g, imgs_per_plan=imgs_per_plan))

        n_workers = 0
        if jobs:
            try:
                n_workers = int(getattr(rollout, "n_replicas", 0) or 0)
            except (TypeError, ValueError):
                n_workers = 0
            if n_workers <= 0:
                n_workers = int(os.environ.get("FLUX_REPLICAS", "6") or 6)
            n_workers = max(1, min(len(jobs), n_workers))
        if n_workers <= 1:
            for si, g in jobs:
                try:
                    _si, _g, rec = _score(si, g)
                except Exception:  # noqa: BLE001 - a val case must not kill the step
                    continue
                scored[(_si, _g)] = rec
        elif n_workers > 1:
            with futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
                futs = [ex.submit(_score, si, g) for si, g in jobs]
                for fut in futures.as_completed(futs):
                    try:
                        si, g, rec = fut.result()
                    except Exception:  # noqa: BLE001 - per-plan isolation
                        continue
                    scored[(si, g)] = rec

    # -- stage C: assemble rewards -------------------------------------------
    for si, st in enumerate(states):
        case = st["case"]
        samples = st["samples"]
        parsed = st["parsed"]
        gate_oks = st["gate_oks"]
        plan_scores: Dict[int, Optional[float]] = dict(st.get("plan_scores") or {})
        img_outs: Optional[List[Dict[str, Any]]] = None
        case_rel: List[bool] = []
        if img_path:
            rendered = {g: rec for (si2, g), rec in scored.items() if si2 == si}
            fin = rollout if hasattr(rollout, "finish_plan") else _NoFinish()
            # PLAN_GATE (plan-RM content gate) is off on the image path, so
            # gate_oks is all-True here; fold it in anyway for safety.
            ok_list = [bool(ok and p is not None and gate_oks.get(g, True))
                       for g, (ok, p, _e) in enumerate(parsed)]
            img_outs, img_floor, _recs, rel_st = evaluate_img_group(
                fin, case, ok_list, st["img_rejects"], rendered, fail_reward)
            img_floors.append(img_floor)
            rel_checked += rel_st["rel_checked"]
            rel_errors += rel_st["rel_errors"]
            if rel_st["rel_checked"]:
                rel_active = min(rel_active, int(rel_st["rel_gate_active"]))
            for o in img_outs:
                stt = o["status"]
                if stt == IMG_STATUS_OK:
                    legit_raw.append(float(o["raw_score"]
                                           if o["raw_score"] is not None
                                           else o["reward"]))
                elif stt == IMG_STATUS_PARSE_FAIL:
                    fail_by_reason["parse"] += 1
                elif stt == IMG_STATUS_GATE_FAIL:
                    fail_by_reason["gate"] += 1
                elif stt in IMG_FAIL_STATUSES:
                    fail_by_reason["render"] += 1
                elif stt in (IMG_STATUS_REL_FAIL, IMG_STATUS_REL_UNJUDGED):
                    fail_by_reason["rel"] += 1
                if o["status"] in IMG_FAIL_STATUSES:
                    img_n_fail += 1
                if o.get("infra"):
                    img_n_infra += 1
                if o["status"] == IMG_STATUS_PARTIAL:
                    img_n_partial += 1
                if o["status"] == IMG_STATUS_GATE_FAIL:
                    img_n_gate += 1
                if o["raw_score"] is not None and o["rel_pass"] is not None:
                    rel_judged += 1
                    rel_passed += int(bool(o["rel_pass"]))
                    case_rel.append(bool(o["rel_pass"]))
        case_rews: List[float] = []
        case_abs: List[float] = []
        for g, s in enumerate(samples):
            ok, plan, _errs = parsed[g]
            parse_oks.append(ok)
            tok_counts.append(len(s.get("token_ids") or []))
            if ok and plan is not None:
                pt = plan.get("plan") or ""
                cjk_ratios.append(float(plan_content_stats(pt)["cjk_ratio"]))
            if img_outs is not None:
                # Image path: reward comes verbatim from the shared outcome;
                # val_score keeps the RAW (unshaped, unfloored) CTR.
                o = img_outs[g] if g < len(img_outs) else None
                if o is None:
                    rew = fail_reward
                    rew_abs = fail_reward
                else:
                    rew = float(o["reward"])
                    rew_abs = (float(o["raw_score"]
                                     if o["raw_score"] is not None
                                     else o["reward"])
                               if o["status"] == IMG_STATUS_OK
                               else float(fail_reward))
                    if o["raw_score"] is not None:
                        raw_scores.append(float(o["raw_score"]))
                    if rows_out is not None:
                        rows_out.append({
                            "case_id": str(case.get("carousel_id")),
                            "plan_idx": g, "reward": rew,
                            "status": o["status"],
                            "raw_score": o["raw_score"],
                            "rel_pass": o["rel_pass"], "floor": o["floor"],
                            "reward_abs": rew_abs,
                            "infra": bool(o.get("infra"))})
                case_rews.append(rew)
                case_abs.append(rew_abs)
                rewards.append(rew)
                abs_rewards.append(rew_abs)
                continue
            if ok and plan is not None:
                if not gate_oks.get(g, True):
                    # Gated out: training assigns the fail floor to these and
                    # never scores them, so val must do the same.
                    rew = fail_reward
                else:
                    v = plan_scores.get(g)
                    if v is not None:
                        raw_scores.append(float(v))
                    base = float(v) if v is not None else fail_reward
                    pen = float(guard.penalty(pt)) if guard_on else 0.0
                    rew = base - pen
            else:
                rew = fail_reward
            case_rews.append(rew)
            rewards.append(rew)

        if case_rews:
            advs = group_advantages(case_rews)
            adv_spreads.append(max(advs) - min(advs))

        # B1 Fix #6: one paired-comparison record per case.
        _cid = str(case.get("carousel_id") or case.get("item_id") or si)
        _n_ok = sum(1 for ok in (parsed[g][0] for g in range(len(parsed))) if ok)
        _shaped = (sum(case_rews) / len(case_rews)) if case_rews else None
        per_case[_cid] = {
            # Image path: the PAIRED score is the absolute reward (fixed
            # failure value, no group-dynamic floor) so two checkpoints are
            # compared on one scale; the shaped mean is kept alongside.
            "score": ((sum(case_abs) / len(case_abs)) if case_abs
                      else _shaped),
            "score_shaped": _shaped,
            "parse_ok": (_n_ok / len(parsed)) if parsed else None,
            # 20261201: real relevance pass share among the judged renders
            # (None when nothing was judged: plan path / gate off / no CTR).
            "rel_pass": ((sum(case_rel) / len(case_rel)) if case_rel
                         else None),
        }

        # Optional ref-KL check on val completions (no grad)
        bundle = st["bundle"]
        if kl_coef and ref_kl and hasattr(policy, "ref_completion_logprobs_batch"):
            ids_list = [s["token_ids"] for s in samples if s.get("token_ids")]
            if ids_list:
                try:
                    with torch.no_grad():
                        new_lps = policy.completion_logprobs_batch(
                            bundle["inputs"], ids_list)
                        ref_lps = policy.ref_completion_logprobs_batch(
                            bundle["inputs"], ids_list)
                        for nlp, rlp in zip(new_lps, ref_lps):
                            n = min(int(nlp.shape[0]), int(rlp.shape[0]))
                            if n > 0:
                                logr = (rlp[:n].float() - nlp[:n].float()).clamp(-20.0, 20.0)
                                kl_vals.append(float((torch.exp(logr) - logr - 1.0).mean().item()))
                except Exception:  # noqa: BLE001
                    pass

    # Val renders live in their own step_9xxxxx directory; drop it once scored
    # so a 24h run does not accumulate ~160 PNGs per evaluation.
    if plan_rm is None and getattr(rollout, "rollout_root", None):
        val_dir = os.path.join(rollout.rollout_root, f"step_{900000 + int(step):03d}")
        if os.path.isdir(val_dir):
            import shutil
            shutil.rmtree(val_dir, ignore_errors=True)

    # B1 Fix #6: paired comparison against the baseline val pass.  The first
    # pass (step 0, or the first pass of a resumed run) writes the per-case
    # baseline; every later pass reports mean/median delta, win/tie/loss and
    # the sign-test p-value over the SAME cases.
    delta_out: Dict[str, Any] = {
        "val_delta_mean": None, "val_delta_pos": None, "val_delta_p": None}
    if out_dir:
        base_path = os.path.join(out_dir, "val_base_cases.json")
        cur_scores = {cid: (rec.get("score") if isinstance(rec, dict) else None)
                      for cid, rec in per_case.items()}
        if int(step) == 0 or not os.path.isfile(base_path):
            try:
                with open(base_path, "w", encoding="utf-8") as f:
                    json.dump(per_case, f, ensure_ascii=False, indent=1)
            except Exception as exc:  # noqa: BLE001 - never kill a step
                print(f"[rl.val] cannot write {base_path}: {exc!r}",
                      flush=True)
        else:
            try:
                with open(base_path, encoding="utf-8") as f:
                    base = json.load(f) or {}
                base_scores = {cid: (rec.get("score")
                                     if isinstance(rec, dict) else rec)
                               for cid, rec in base.items()}
                st = paired_delta_stats(base_scores, cur_scores)
                if st.get("mean") is not None:
                    delta_out = {
                        "val_delta_mean": round(float(st["mean"]), 4),
                        "val_delta_pos": (int(st["pos"]) if st["n"] else None),
                        "val_delta_p": (round(float(st["p"]), 4)
                                        if st.get("p") is not None else None),
                        "val_delta_n": int(st["n"]),
                        "val_delta_win": int(st["win"]),
                        "val_delta_tie": int(st["tie"]),
                        "val_delta_loss": int(st["loss"]),
                    }
            except Exception as exc:  # noqa: BLE001 - never kill a step
                print(f"[rl.val] paired delta failed: {exc!r}", flush=True)

    n_tot = len(parse_oks)
    result = {
        "val_cases": len(val_cases),
        "val_reward": round(sum(rewards) / len(rewards), 4) if rewards else None,
        "val_score": round(sum(raw_scores) / len(raw_scores), 4) if raw_scores else None,
        "val_parse_fail": round(sum(1 for x in parse_oks if not x) / n_tot, 4) if n_tot else None,
        "val_cjk": round(sum(cjk_ratios) / len(cjk_ratios), 4) if cjk_ratios else None,
        "val_tokens": round(sum(tok_counts) / len(tok_counts), 1) if tok_counts else None,
        "val_adv_spread": round(sum(adv_spreads) / len(adv_spreads), 4) if adv_spreads else None,
        "val_kl": round(sum(kl_vals) / len(kl_vals), 5) if kl_vals else None,
        # Only when the gate is armed (same conditioning as the training
        # metric), so an unset env / image mode adds no new field.
        "val_gate_fail_rate": (round(gate_fail_n / n_tot, 4)
                              if gate_on and n_tot else None),
        "val_gate_fail_n": int(gate_fail_n) if gate_on else None,
        "val_seconds": round(time.time() - t0, 2),
    }
    if img_path:
        # 20261201: image-path val diagnostics, same definitions as the
        # training step row (img_fail_rate / gate_fail_rate / rel_*).
        result.update({
            "val_img_fail_rate": (round(img_n_fail / n_tot, 4)
                                  if n_tot else None),
            "val_img_partial_n": int(img_n_partial),
            # round3 P1-A: infra failures (FLUX / relevance down) inside the
            # failure counts; they still count as -20 in val_reward_abs.
            "val_img_infra_fail_n": int(img_n_infra),
            "val_img_gate_fail_rate": (round(img_n_gate / n_tot, 4)
                                       if (n_tot and img_gate_on) else None),
            "val_rel_pass_rate": (round(rel_passed / rel_judged, 4)
                                  if rel_judged else None),
            "val_rel_gate_active": (int(rel_active)
                                    if _img_rel_gate_enabled() else 0),
            "val_rel_error_rate": (round(rel_errors / rel_checked, 4)
                                   if rel_checked else None),
            "val_floor_mean": (round(sum(img_floors) / len(img_floors), 4)
                               if img_floors else None),
            # 20261201 review P1-2: checkpoint-comparable numbers.
            "val_reward_abs": (round(sum(abs_rewards) / len(abs_rewards), 4)
                               if abs_rewards else None),
            "val_raw_ctr_legit_mean": (round(sum(legit_raw) / len(legit_raw), 4)
                                       if legit_raw else None),
            "val_fail_rate": (round(sum(fail_by_reason.values()) / n_tot, 4)
                              if n_tot else None),
        })
        for _k, _v in fail_by_reason.items():
            result[f"val_fail_rate_{_k}"] = (round(_v / n_tot, 4)
                                             if n_tot else None)
    # B1 Fix #6: paired delta keys (None until a baseline exists).  Merged last
    # so a future key cannot shadow a base val metric.
    result.update(delta_out)
    return result


class _NoFinish:
    """finish_plan shim for rollouts that only expose ``run_plan`` (already
    CTR-scored) -- e.g. lightweight test doubles."""

    @staticmethod
    def finish_plan(case: Dict[str, Any], rec: Dict[str, Any]) -> Dict[str, Any]:
        return rec


def _enter_eval_mode(policy: Any) -> Optional[bool]:
    """Put the policy in ``eval()`` for validation; return its prior mode.

    ``VllmPolicy`` delegates ``eval``/``training`` to the HF ``Policy`` that
    computes ``val_kl``, so this reaches the model that actually matters.
    Returns ``None`` when the policy has no usable ``eval`` (test stubs), in
    which case the caller must not try to restore anything.
    """
    try:
        was_training = bool(getattr(policy, "training", True))
    except Exception:  # noqa: BLE001
        return None
    ev = getattr(policy, "eval", None)
    if not callable(ev):
        return None
    try:
        ev()
    except Exception:  # noqa: BLE001
        return None
    return was_training


def _restore_mode(policy: Any, was_training: Optional[bool]) -> None:
    if was_training is None:
        return
    try:
        fn = getattr(policy, "train", None)
        if callable(fn):
            fn(was_training)
        elif not was_training:
            policy.eval()
    except Exception:  # noqa: BLE001
        pass


def eval_val_shard(policy, rollout, val_cases: List[Dict[str, Any]],
                   step: int, group_size: int = 4,
                   temperature: float = 1.0, top_p: float = 0.95,
                   seed: Optional[int] = None,
                   kl_coef: float = 0.0, ref_kl: bool = False,
                   imgs_per_plan: int = 2,
                   out_dir: Optional[str] = None
                   ) -> Dict[str, Any]:
    """Validation shard pinned to ``eval()`` (C5).

    The old code computed ``val_kl`` while the HF model was still in
    ``train()``, so LoRA dropout (0.05) injected noise into every val number.
    The previous mode is restored on the way out -- including on an exception
    -- so training keeps its dropout exactly as before.
    """
    was_training = _enter_eval_mode(policy)
    try:
        return _eval_val_shard(
            policy, rollout, val_cases, step, group_size=group_size,
            temperature=temperature, top_p=top_p, seed=seed,
            kl_coef=kl_coef, ref_kl=ref_kl, imgs_per_plan=imgs_per_plan,
            out_dir=out_dir)
    finally:
        _restore_mode(policy, was_training)
