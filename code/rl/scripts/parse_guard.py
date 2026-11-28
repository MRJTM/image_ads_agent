#!/usr/bin/env python3
"""Guard metrics for the 12-case quality check (Task B).

CTR      = mean reward over all G*12 plans of the single step.
parse_rate = 1 - parse_fail_rate.
dup_rate = mean over cases of (1 - unique_completions / completions).
PASS = CTR >= baseline-0.10 AND parse_rate==1.0 AND dup_rate<0.05.
"""
import json
import sys
from collections import defaultdict


def main(metrics_path: str, samples_path: str, baseline: str) -> int:
    base = float(baseline)
    steps = [json.loads(l) for l in open(metrics_path, encoding="utf-8") if l.strip()]
    if not steps:
        print("GUARD_ERROR no step metrics")
        return 3
    s = steps[-1]
    rewards = [float(x) for x in (s.get("rewards") or [])]
    ctr = sum(rewards) / len(rewards) if rewards else 0.0
    parse_rate = 1.0 - float(s.get("parse_fail_rate") or 0.0)

    per_case = defaultdict(list)
    if samples_path:
        try:
            for line in open(samples_path, encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                per_case[str(r.get("case_id"))].append(str(r.get("completion") or ""))
        except FileNotFoundError:
            pass
    dup_rates = []
    for comps in per_case.values():
        n = len(comps)
        if n:
            dup_rates.append(1.0 - len(set(comps)) / n)
    dup_rate = sum(dup_rates) / len(dup_rates) if dup_rates else 0.0

    ctr_ok = ctr >= base - 0.10
    parse_ok = abs(parse_rate - 1.0) < 1e-9
    dup_ok = dup_rate < 0.05
    print(f"GUARD_CTR={ctr:.4f}")
    print(f"GUARD_BASELINE_CTR={base:.4f}")
    print(f"GUARD_CTR_OK={int(ctr_ok)}")
    print(f"GUARD_PARSE_RATE={parse_rate:.4f}")
    print(f"GUARD_DUP_RATE={dup_rate:.4f}")
    print(f"GUARD_CASES={len(per_case)}")
    print(f"GUARD_PASS={int(ctr_ok and parse_ok and dup_ok)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))