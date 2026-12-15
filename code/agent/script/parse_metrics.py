#!/usr/bin/env python3
"""Median steady-state step metrics -> METRIC_* lines (Task B evaluator).

Drops the first step (JIT/first-step effect) and reports the median of the
remaining steps.  The shell wrapper compares METRIC_STEP_SECONDS to the current
best; the other lines are for the ledger.
"""
import json
import statistics
import sys


def main(path: str) -> int:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if len(rows) < 2:
        print(f"METRIC_PARSE_ERROR rows={len(rows)}")
        return 3
    steady = rows[1:]

    def med(key: str) -> float:
        xs = [float(r.get(key) or 0.0) for r in steady]
        return statistics.median(xs)

    def mx(key: str) -> float:
        xs = [float(r.get(key) or 0.0) for r in steady]
        return max(xs)

    print(f"METRIC_STEP_SECONDS={med('step_seconds'):.3f}")
    print(f"GEN={med('gen_seconds'):.3f}")
    print(f"FLUX_WALL={med('flux_wall_seconds'):.3f}")
    print(f"CTR={med('ctr_seconds'):.3f}")
    print(f"DRAIN={med('drain_seconds'):.3f}")
    print(f"POLICY_LOGPROB={med('policy_logprob_seconds'):.3f}")
    print(f"MEAN_REWARD={med('mean_reward'):.4f}")
    print(f"PARSE_FAIL_MAX={mx('parse_fail_rate'):.4f}")
    print(f"N_STEADY={len(steady)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))