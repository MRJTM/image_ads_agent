#!/usr/bin/env python3
"""Score an extra generated set with every trained v3 run (no retraining) and merge into each run's gen_scores.json.

Used to test grid-A models (trained with gen_textabl ties only) on gen_render_v1, which they never saw.
Keys follow ctr_rm_v3: "<item key>@<gen dir name>".

  python rescore_gen.py --exp tmp/output/<..._ctr_rm_v3_train> --gen-dir tmp/benchmark/.../ctr_v3/gen_render_v1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.model import ctr_rm_v3 as V3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    runs = sorted(glob.glob(os.path.join(a.exp, "runs", "*", "*", "best.pt")))
    modes = {}
    for f in runs:
        modes.setdefault(torch.load(f, map_location="cpu", weights_only=False)["text_mode"], []).append(f)
    for mode, files in modes.items():
        D = V3.CTRDataV3(torch.device("cpu"), [a.gen_dir], mode)
        its = D.gen["items"]
        print(f"[data] mode={mode} items={len(its)} runs={len(files)} {time.time()-t0:.0f}s", flush=True)
        batches = [D.gen_tensors(its[i:i + 512]) for i in range(0, len(its), 512)]
        for f in files:
            ck = torch.load(f, map_location="cpu", weights_only=False)
            net = V3.CTRRewardModelV3(ck["struct_dim"], text_mode=ck["text_mode"], t_clip=ck.get("t_clip", False))
            net.U = torch.zeros(ck["proj_dim"], ck["dim"])
            net.load_state_dict(ck["model"]); net.eval()
            with torch.no_grad():
                sc = torch.cat([net.score(*b) for b in batches]).numpy()
            gp = os.path.join(os.path.dirname(f), "gen_scores.json")
            g = json.load(open(gp)) if os.path.exists(gp) else {}
            g.update({it["key"] + "@" + it["src"]: float(s) for it, s in zip(its, sc)})
            json.dump(g, open(gp, "w"))
        print(f"[done] mode={mode} {time.time()-t0:.0f}s", flush=True)
    print("RESCORE_DONE", flush=True)


if __name__ == "__main__":
    main()
