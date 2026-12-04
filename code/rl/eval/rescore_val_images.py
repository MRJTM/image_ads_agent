#!/usr/bin/env python
"""Re-score the in-training val images persisted by an img-ctr RL run (CPU ok).

The training val pass (val_eval.py) persists each rendered plan to
<run>/cases/<cid>/step{900000+S}_plan{g}_img{k}.png.  Plan texts are NOT saved,
but images are, so this recomputes for every val step S and (cid, g):
  raw CTR (score_carousel.score_ctr), relevance score/label, #images found.
Rows -> <out>/val_rescore.jsonl.  Then a paired summary vs S=0 is printed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
for _p in (os.path.join(REPO_ROOT, "code", "agent"), os.path.join(REPO_ROOT, "code", "reward"),
           os.path.join(REPO_ROOT, "code", "rl")):
    sys.path.insert(0, _p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cases", default=os.path.join(
        REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed/image_gen_baseline/cases.json"))
    args = ap.parse_args()
    import score_carousel
    from val_eval import load_val_cases
    cases = {str(c.get("carousel_id")): c for c in load_val_cases(args.cases)}
    os.makedirs(args.out, exist_ok=True)
    outp = os.path.join(args.out, "val_rescore.jsonl")
    done = set()
    if os.path.isfile(outp):
        for l in open(outp):
            r = json.loads(l); done.add((r["val_step"], r["case_id"], r["g"]))
    groups = defaultdict(list)
    pat = re.compile(r"step(9\d{5})_plan(\d+)_img(\d+)\.png$")
    for p in glob.glob(os.path.join(args.run, "cases", "*", "step9?????_plan*_img*.png")):
        m = pat.search(p)
        if not m:
            continue
        cid = os.path.basename(os.path.dirname(p))
        groups[(int(m.group(1)) - 900000, cid, int(m.group(2)))].append((int(m.group(3)), p))
    print(f"{len(groups)} val plans found", flush=True)
    with open(outp, "a") as f:
        for key in sorted(groups):
            if key in done:
                continue
            s, cid, g = key
            case = cases.get(cid)
            if case is None:
                continue
            imgs = [p for _k, p in sorted(groups[key])]
            r = score_carousel.score_ctr(case, imgs, device=args.device)
            rr = score_carousel.score_relevance(case, imgs, device=args.device)
            row = {"val_step": s, "case_id": cid, "g": g, "n_imgs": len(imgs),
                   "ctr": r.get("score"), "ctr_err": r.get("error"),
                   "rel_score": rr.get("score"), "rel_label": rr.get("label")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
