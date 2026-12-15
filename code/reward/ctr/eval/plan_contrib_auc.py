#!/usr/bin/env python3
"""plan 贡献分量 AUC（回应 review R2-P1-1）：直接检验「RM 从 plan 读到的东西」能否预测标签。

输入：eval_encoder_cmp_v2.py --save-scores 落盘的 npz（逐 pair：sc|g::e::sN 与 abl_<v>|g::e::sN）。
对每个 (group, enc, ablation)：c = (s_a − s_b) − (s̃_a − s̃_b) = sc − abl_sc，算 AUC(y, c)。
  - 若 plan 内容与 CTR 无关，c 的 AUC ≈ 0.5；
  - 口径：full（pair AUC）与 camp_eq（≥5 pair 且两类都有的 campaign 等权），seed 平均；
  - 两层 bootstrap（campaign 有放回 × seed 有放回），双侧 p 检验 H0: AUC=0.5，组内 Holm。

  python code/reward/ctr/eval/plan_contrib_auc.py --scores <exp>/scores.npz --out <exp>/plan_contrib.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.eval.eval_encoder_cmp import fast_auc  # noqa: E402
from code.reward.ctr.eval.eval_encoder_cmp_v2 import holm  # noqa: E402

MIN_CAMP_PAIRS = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.scores, allow_pickle=False)
    y = z["labels"].astype(np.float64)
    uc, ci = np.unique(z["camp"], return_inverse=True)
    by_c = [np.where(ci == c)[0] for c in range(len(uc))]
    elig = np.array([len(ix) >= MIN_CAMP_PAIRS and 0 < y[ix].sum() < len(ix) for ix in by_c])

    contrib = collections.defaultdict(dict)   # (g,e,v) -> {seed: c}
    for k in z.files:
        if not k.startswith("abl_"):
            continue
        v, key = k[4:].split("|", 1)
        g, e, s = key.split("::")
        contrib[(g, e, v)][s] = z[f"sc|{key}"] - z[k]

    def metr(c, cw=None):
        ca = np.array([fast_auc(y[ix], c[ix]) if ok else np.nan for ix, ok in zip(by_c, elig)])
        if cw is None:
            return fast_auc(y, c), float(np.nanmean(ca[elig]))
        idx = np.repeat(np.arange(len(c)), cw[ci])
        w = cw * elig
        return fast_auc(y[idx], c[idx]), float(np.nansum(np.nan_to_num(ca) * w) / max(w.sum(), 1))

    rng = np.random.default_rng(0)
    nC = len(uc)
    res = {}
    for (g, e, v), per in sorted(contrib.items()):
        seeds = sorted(per)
        pts = np.array([metr(per[s]) for s in seeds])            # (n_seed, 2)
        bt = np.zeros((a.bootstrap, 2))
        for b in range(a.bootstrap):
            cw = np.bincount(rng.integers(nC, size=nC), minlength=nC)
            pick = rng.integers(len(seeds), size=len(seeds))
            bt[b] = np.mean([metr(per[seeds[i]], cw) for i in pick], axis=0)
        r = {"n_seeds": len(seeds)}
        for j, m in enumerate(("full", "camp_eq")):
            d = bt[:, j] - 0.5
            r[m] = [float(pts[:, j].mean()), float(pts[:, j].std())]
            r[m + "_ci"] = [float(np.percentile(bt[:, j], 2.5)), float(np.percentile(bt[:, j], 97.5))]
            r[m + "_p"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        res[f"{g}::{e}::{v}"] = r
        print("CONTRIB", g, e, v, json.dumps(r), flush=True)
    for m in ("full", "camp_eq"):
        for g in {k.split("::")[0] for k in res}:
            ps = {k: res[k][m + "_p"] for k in res if k.startswith(g + "::")}
            for k, pa in holm(ps).items():
                res[k][m + "_p_holm"] = pa
    json.dump({"scores": os.path.basename(a.scores), "bootstrap": a.bootstrap,
               "min_camp_pairs": MIN_CAMP_PAIRS, "results": res}, open(a.out, "w"), indent=2)
    print("CONTRIB_DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
