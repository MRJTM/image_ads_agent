#!/usr/bin/env python3
"""Replay a run's step_metrics.jsonl through the stop guards (CPU, no model).

Compares the guard set the run actually had (reward-degenerate streak +
RunGuard) with the 20261201 set (+ PolicyGuard: degen_window / kl_high /
plan_cjk / val_regress / val_cjk) and reports the first stopping step of each,
plus the first firing step of every PolicyGuard criterion on its own.

    .venv/bin/python code/agent/script/replay_guards.py \
        tmp/output/rl/imgctr_8gpu_v2_20261130/overlap1_steps3000/step_metrics.jsonl \
        --out tmp/output/<ts>_imgctr_guard_replay
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from code.agent.train import train_planner_policy_step  # noqa: E402


def load_rows(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    # keep the LAST segment if the file holds several run_ids
    if rows and "run_id" in rows[-1]:
        rid = rows[-1]["run_id"]
        rows = [r for r in rows if r.get("run_id") == rid]
    return sorted(rows, key=lambda r: int(r.get("step", 0)))


def replay(rows: List[Dict[str, Any]], use_policy: bool,
           policy_env: Optional[Dict[str, str]] = None,
           use_old: bool = True) -> Optional[Dict[str, Any]]:
    guard = train_planner_policy_step.RunGuard.from_env()
    pguard = train_planner_policy_step.PolicyGuard(env=policy_env) if use_policy else None
    patience = int(os.environ.get("RL_DEGENERATE_PATIENCE", "5"))
    degenerate = 0
    for r in rows:
        m = dict(r)
        for k in [k for k in m if k.startswith("guard_")]:
            m.pop(k)
        reason = None
        if use_old:
            fr = m.get("fail_reward_used")
            floor = float(fr) if fr is not None else -10.0
            degenerate = degenerate + 1 if train_planner_policy_step.is_degenerate_step(m, floor) else 0
            if patience > 0 and degenerate >= patience:
                reason = f"reward degenerate x{degenerate}"
            reason = reason or guard.update(m)
        if pguard is not None:
            reason = reason or pguard.update(m)
        if reason:
            return {"step": int(m.get("step", -1)), "reason": reason,
                    "kind": train_planner_policy_step.stop_kind(reason)}
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = load_rows(a.metrics)
    res: Dict[str, Any] = {"metrics": os.path.abspath(a.metrics),
                           "rows": len(rows),
                           "first_step": rows[0].get("step") if rows else None,
                           "last_step": rows[-1].get("step") if rows else None}
    res["old_guards"] = replay(rows, use_policy=False)
    res["new_guards"] = replay(rows, use_policy=True)
    off = {k: "0" for k in train_planner_policy_step.PolicyGuard.DEFAULTS
           if k not in ("RL_DEGEN_WINDOW_MIN", "RL_DEGEN_BAD_RATE",
                        "RL_STOP_KL_PATIENCE", "RL_STOP_CJK_PATIENCE",
                        "RL_STOP_VAL_PATIENCE")}
    only = {
        "degen_window": ["RL_DEGEN_WINDOW"],
        "kl_high": ["RL_STOP_KL_MAX"],
        "plan_cjk": ["RL_STOP_PLAN_CJK_MIN"],
        "val_regress": ["RL_STOP_VAL_DROP"],
        "val_cjk": ["RL_STOP_VAL_CJK_MIN"],
    }
    per: Dict[str, Any] = {}
    for name, keys in only.items():
        env = dict(off)
        for k in keys:
            env.pop(k, None)
        per[name] = replay(rows, use_policy=True, policy_env=env,
                           use_old=False)
    res["policy_guard_each"] = per
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "replay.json"), "w",
                  encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    ok = (res["new_guards"] is not None and res["new_guards"]["step"] <= 620)
    print("REPLAY_STOP_LE_620", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
