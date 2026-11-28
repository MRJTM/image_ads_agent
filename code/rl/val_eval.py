"""Periodic validation-set evaluation for GRPO training (plan-RM and image/CTR).

Env-gated so existing callers are unaffected when RL_VAL_CASES_FILE is unset:
  RL_VAL_CASES_FILE   path to validation cases JSON (e.g. 100-case holdout)
  RL_VAL_EVERY        evaluate every N steps (always runs at step 0; default 20)
  RL_VAL_GROUP_SIZE   completions per val case (default 4)
  RL_VAL_MAX_CASES    cap val cases per eval (default 20; 0 = no cap). The
                      image path renders and CTR-scores every plan, so this is
                      the only thing keeping validation from doubling step cost.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional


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


def eval_val_shard(policy, rollout, val_cases: List[Dict[str, Any]],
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
    from scheduler import ContentGuard, fail_reward_for, plan_content_stats

    max_cases = int(os.environ.get("RL_VAL_MAX_CASES", "20") or 0)
    if max_cases > 0:
        val_cases = list(val_cases)[:max_cases]

    t0 = time.time()
    plan_rm = getattr(rollout, "plan_rm", None)
    fail_reward = fail_reward_for(rollout)
    guard = ContentGuard.from_env()
    guard_on = bool(guard.enabled and plan_rm is not None)

    rewards: List[float] = []
    raw_scores: List[float] = []
    parse_oks: List[bool] = []
    cjk_ratios: List[float] = []
    tok_counts: List[int] = []
    adv_spreads: List[float] = []
    kl_vals: List[float] = []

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

        plan_scores: Dict[int, Optional[float]] = {}
        plan_rewards: Dict[int, float] = {}
        if plan_rm is not None:
            valid = [(g, p) for g, (ok, p, _e) in enumerate(parsed)
                     if ok and p is not None]
            if valid:
                try:
                    vals = plan_rm.score_case_plans(case, [p for _g, p in valid])
                    if isinstance(vals, (list, tuple)) and len(vals) == len(valid):
                        plan_scores = {g: v for (g, _p), v in zip(valid, vals)}
                except Exception:  # noqa: BLE001
                    pass
        elif rollout is not None and hasattr(rollout, "run_plan"):
            # Image path: render + CTR-score each parsed plan.  The 900000
            # step offset keeps val images out of the training step_* dirs so
            # neither run deletes the other's renderings.
            for g, (ok, plan, _e) in enumerate(parsed):
                if not (ok and plan is not None):
                    continue
                try:
                    rec = rollout.run_plan(
                        case, plan, step=900000 + int(step), plan_idx=g,
                        imgs_per_plan=imgs_per_plan)
                    if rec.get("score") is not None:
                        plan_scores[g] = float(rec["score"])
                    # Training rewards on ``rec["reward"]`` (score + the image
                    # path's own shaping), so validation must too or the val
                    # number will not track the training curve.
                    plan_rewards[g] = float(rec.get("reward") or 0.0)
                except Exception:  # noqa: BLE001 - a val case must not kill the step
                    pass

        case_rews: List[float] = []
        for g, s in enumerate(samples):
            ok, plan, _errs = parsed[g]
            parse_oks.append(ok)
            tok_counts.append(len(s.get("token_ids") or []))
            if ok and plan is not None:
                pt = plan.get("plan") or ""
                cjk_ratios.append(float(plan_content_stats(pt)["cjk_ratio"]))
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
        "val_seconds": round(time.time() - t0, 2),
    }
