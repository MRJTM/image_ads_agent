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


def _eval_val_shard(policy, rollout, val_cases: List[Dict[str, Any]],
                    step: int, group_size: int = 4,
                    temperature: float = 1.0, top_p: float = 0.95,
                    seed: Optional[int] = None,
                    kl_coef: float = 0.0, ref_kl: bool = False,
                    imgs_per_plan: int = 2
                    ) -> Dict[str, Any]:
    """Run no-grad rollout + RM scoring on val_cases; returns summary dict.

    Two reward paths, mirroring training:

      plan_rm set : score plan text with the plan RM (cheap, text only).
      plan_rm None: the image line -- render each parsed plan with FLUX and
                    score the images with CTR (``rollout.run_plan``), so a
                    val row is not stuck at the 0/None placeholder.  Capped by
                    ``RL_VAL_MAX_CASES`` because every case costs G renders.
    """
    import torch
    from grpo import group_advantages, parse_plan
    from scheduler import (ContentGuard, PlanGate, fail_reward_for,
                           plan_content_stats)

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

    rewards: List[float] = []
    raw_scores: List[float] = []
    parse_oks: List[bool] = []
    cjk_ratios: List[float] = []
    tok_counts: List[int] = []
    adv_spreads: List[float] = []
    kl_vals: List[float] = []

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
        except Exception:  # noqa: BLE001
            rewards.extend([fail_reward] * group_size)
            parse_oks.extend([False] * group_size)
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

        states.append({"case": case, "bundle": bundle, "samples": samples,
                       "parsed": parsed, "gate_oks": gate_oks})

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
    elif rollout is not None and hasattr(rollout, "run_plan"):
        # Image path: render + CTR-score each parsed plan.  The 900000 step
        # offset keeps val images out of the training step_* dirs so neither
        # run deletes the other's renderings.
        #
        # One plan holds one flux replica until all of its images are done
        # (rollout._lease), so a pool the size of the replica count keeps every
        # card busy without ever putting two plans on one of them; extra plans
        # queue inside the lease.  Serial (one worker) stays available for a
        # single-replica node.
        jobs = [(si, g) for si, st in enumerate(states)
                for g, (ok, p, _e) in enumerate(st["parsed"])
                if ok and p is not None and st["gate_oks"].get(g, True)]

        def _score(si: int, g: int) -> Tuple[int, int, Dict[str, Any]]:
            st = states[si]
            return (si, g, rollout.run_plan(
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
        plan_rewards: Dict[int, float] = {}
        if plan_rm is None and rollout is not None and hasattr(rollout, "run_plan"):
            for g, (ok, plan, _e) in enumerate(parsed):
                if not (ok and plan is not None and gate_oks.get(g, True)):
                    continue
                rec = scored.get((si, g))
                if rec is None:
                    continue
                if rec.get("score") is not None:
                    plan_scores[g] = float(rec["score"])
                    # Training rewards on ``rec["reward"]`` (score + the image
                    # path's own shaping), so validation must too or the val
                    # number will not track the training curve.  P1-3: a plan
                    # whose render/CTR failed has score=None -> reward 0.0,
                    # which reads as "healthy" (real CTR sits at +-8, median
                    # slightly negative); use the same fail floor training
                    # applies so val and mean_reward share one scale.
                    plan_rewards[g] = float(rec.get("reward") or 0.0)
                else:
                    plan_rewards[g] = fail_reward

        case_rews: List[float] = []
        for g, s in enumerate(samples):
            ok, plan, _errs = parsed[g]
            parse_oks.append(ok)
            tok_counts.append(len(s.get("token_ids") or []))
            if ok and plan is not None:
                pt = plan.get("plan") or ""
                cjk_ratios.append(float(plan_content_stats(pt)["cjk_ratio"]))
                if not gate_oks.get(g, True):
                    # Gated out: training assigns the fail floor to these and
                    # never scores them, so val must do the same.
                    rew = fail_reward
                else:
                    v = plan_scores.get(g)
                    if v is not None:
                        raw_scores.append(float(v))
                    base = float(v) if v is not None else fail_reward
                    if g in plan_rewards:
                        base = float(plan_rewards[g])
                    pen = float(guard.penalty(pt)) if guard_on else 0.0
                    rew = base - pen
            else:
                rew = fail_reward
            case_rews.append(rew)
            rewards.append(rew)

        if case_rews:
            advs = group_advantages(case_rews)
            adv_spreads.append(max(advs) - min(advs))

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

    n_tot = len(parse_oks)
    return {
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
                   imgs_per_plan: int = 2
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
            kl_coef=kl_coef, ref_kl=ref_kl, imgs_per_plan=imgs_per_plan)
    finally:
        _restore_mode(policy, was_training)
