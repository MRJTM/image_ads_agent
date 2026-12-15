#!/usr/bin/env python3
"""Export a trained v3 config as a deploy bundle for score_v3.py, then verify the entry end to end.

<exp>/deploy/<cfg>/bundle.json: name, text_mode, ckpts (ALL-split seed models copied to <exp>/deploy/), vocab (v2 struct vocab rebuilt
exactly as ctr_rm_v2.CTRDataV2 does), b_log (eval.json calibration), scale (big2 / v3 median within-campaign SD on real
units, so RL reward magnitudes stay comparable), units_csv.
Verification (--verify N): score N generated carousels from the gen dir with score_v3.score_ctr (images -> CLIP -> OCR
-> nets) and compare with the training-time ALL-model scores of the same carousels (gen_scores.json).

  python export_v3.py --exp tmp/output/<..._ctr_rm_v3_train_b> --cfg B5 --verify 40 --device cuda
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.eval import v3common as C


def build_vocab(units):
    vocab = {}
    for name, _ in C.v2.CAT_FIELDS:
        c = collections.Counter((u.get(name) or "__MISSING__").strip() for u in units)
        vocab[name] = {k: i + 1 for i, (k, n) in enumerate(c.most_common()) if n >= 5}
    return vocab


def within_sd(score, camp):
    by = collections.defaultdict(list)
    for s, c in zip(score, camp):
        by[c].append(s)
    return float(np.median([np.std(v) for v in by.values() if len(v) >= 3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--diag", default=str(C.REPO / "tmp/output/20261201_205004_ctr_rm_v3_diag"))
    ap.add_argument("--verify", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gen-dir", default=str(C.GEN_DIR))
    a = ap.parse_args()
    exp = Path(a.exp); dep = exp / "deploy" / a.cfg; dep.mkdir(parents=True, exist_ok=True)
    units = C.load_units()
    seeds = sorted(int(p.name.split("_s")[1]) for p in (exp / "runs" / a.cfg).glob("ALL_s*") if (p / "done.json").exists())
    ck = []
    for sd in seeds:
        dst = dep / f"{a.cfg}_ALL_s{sd}.pt"
        shutil.copy2(exp / "runs" / a.cfg / f"ALL_s{sd}" / "best.pt", dst)
        ck.append(dst.name)
    ev = json.load(open(exp / "eval.json"))
    camp = np.array([u["campaign_id"] for u in units])
    v3s = np.mean([np.load(exp / "runs" / a.cfg / f"ALL_s{sd}" / "all_unit_scores.npy") for sd in seeds], 0)
    big2 = np.load(Path(a.diag) / "unit_scores.npz")["big2"]
    late = np.array([int(u["date"]) >= C.SPLIT for u in units])
    scale = within_sd(big2[late], camp[late]) / within_sd(v3s[late], camp[late])
    st = json.load(open(exp / "runs" / a.cfg / f"ALL_s{seeds[0]}" / "settings.json"))
    bundle = {"name": f"ctr_rm_v3:{a.cfg}", "exp": str(exp.relative_to(C.REPO)) if exp.is_absolute() else str(exp),
              "text_mode": st["text"], "settings": st, "ckpts": ck, "vocab": build_vocab(units),
              "b_log": ev["calib"][a.cfg]["b_log"], "a_win": ev["calib"][a.cfg]["a_win"], "scale": scale,
              "units_csv": str((C.FEED / "labels_v2_units.csv").relative_to(C.REPO)),
              "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(bundle, open(dep / "bundle.json", "w"), indent=1, ensure_ascii=False)
    print("bundle", dep / "bundle.json", "scale", round(scale, 3), "b_log", round(bundle["b_log"], 4), flush=True)
    if a.verify <= 0:
        return
    os.environ["SCORE_CTR_V3_BUNDLE"] = str(dep / "bundle.json")
    from code.reward.ctr.inference import score_v3
    cases = {str(v["carousel_id"]): v for v in json.load(open(C.REPO / "tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json")).values()}
    man = json.load(open(Path(a.gen_dir) / "manifest.json"))
    ref = [json.load(open(exp / "runs" / a.cfg / f"ALL_s{sd}" / "gen_scores.json")) for sd in seeds]
    rng = np.random.default_rng(0)
    pick = [man[i] for i in rng.choice(len(man), min(a.verify, len(man)), replace=False)]
    rows, t0 = [], time.time()
    for it in pick:
        k = it["key"] + "@" + Path(a.gen_dir).name
        r = score_v3.score_ctr(cases[str(it["carousel_id"])], it["images"], device=a.device)
        if r.get("score") is None:
            rows.append({"key": k, "error": r.get("error")}); continue
        rows.append({"key": k, "raw": r["raw"], "train_time_raw": float(np.mean([x[k] for x in ref])), "score": r["score"]})
    ok = [x for x in rows if "raw" in x]
    a_ = np.array([x["raw"] for x in ok]); b_ = np.array([x["train_time_raw"] for x in ok])
    ver = {"n": len(rows), "n_ok": len(ok), "secs_per_call": round((time.time() - t0) / max(1, len(rows)), 3),
           "pearson": float(np.corrcoef(a_, b_)[0, 1]) if len(ok) > 2 else None,
           "max_abs_diff": float(np.abs(a_ - b_).max()) if ok else None, "device": a.device,
           "note": "train-time gen features were CLIP fp32 on CPU; the entry uses fp16 on GPU (as RL), so small diffs are expected",
           "rows": rows}
    json.dump(ver, open(dep / "verify.json", "w"), indent=1)
    print("verify", json.dumps({k: v for k, v in ver.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
