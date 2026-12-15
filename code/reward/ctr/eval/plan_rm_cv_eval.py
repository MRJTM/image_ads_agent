#!/usr/bin/env python3
"""汇总 train_plan_rm_cv.py 的 OOF 分数：口径 × 两层 bootstrap × Holm，外加 plan 贡献。

口径（每个 seed 把 5 折 test 拼成完整 OOF 向量后计算）：
  camp_eq（主）: campaign 等权 AUC（≥5 pair 且两类都有的 campaign）
  full         : 全部 pair 的 pair AUC
  excl10       : 去掉 pair 数最多的 10 个 campaign 后的 pair AUC
  v512         : 两侧 carousel 都在 tmp/cache/data/vision_emb.npz 里的子集 pair AUC
评估集：all（全部 strict pair，L0 标签）与 l1（keep_l1 子集；L1 标签与 L0 在保留 pair 上一致）。
两层 bootstrap：campaign 有放回（所有配置共享同一组 campaign 权重 → 配对）× seed 有放回；
  Δ = cfg − S0_clip（同 label）；双侧 p = 2·min(P(Δ≤0), P(Δ≥0))；Holm 族 = (label, evalset, 口径) 下所有 vs S0 的比较。
plan 贡献：ΔAUC_shuf = AUC(orig) − AUC(plan 在 campaign 内打乱)，以及 contrib AUC = AUC(y, d − d_shuf)，H0=0.5。

  CUDA_VISIBLE_DEVICES=0 python plan_rm_cv_eval.py --exp <tmp/output/..._plan_rm_arch_cv>
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[4]) not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[4]))
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)
FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
LABELS = os.path.join(FEED, "base_data/labels_l1.csv")
V512 = os.path.join(REPO, "tmp/cache/data/vision_emb.npz")
MIN_CAMP_PAIRS = 5


def _rankdata(x):
    """平均秩（并列取平均），等价 scipy.stats.rankdata；worker venv 没有 scipy。"""
    x = np.asarray(x, dtype=np.float64)
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(cnt)
    return ((end - cnt + 1 + end) / 2.0)[inv]
METRICS = ("camp_eq", "full", "excl10", "v512")
BASE = "S0_clip"


def holm(ps):
    ks = sorted(ps, key=lambda k: ps[k])
    m, out, run = len(ks), {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


class Evalset:
    def __init__(self, y, camp, v512, dev):
        self.dev = dev
        self.y = torch.tensor(y, device=dev, dtype=torch.bool)
        uc, ci = np.unique(camp, return_inverse=True)
        self.nC = len(uc)
        self.ci = torch.tensor(ci, device=dev)
        cnt = np.bincount(ci, minlength=self.nC)
        top10 = np.argsort(-cnt)[:10]
        self.masks = {"full": np.ones(len(y), bool), "excl10": ~np.isin(ci, top10), "v512": v512}
        self.by_c = [np.where(ci == c)[0] for c in range(self.nC)]
        self.elig = np.array([len(ix) >= MIN_CAMP_PAIRS and 0 < y[ix].sum() < len(ix) for ix in self.by_c])
        self.n_elig = int(self.elig.sum())
        self.ynp = y

    def wauc(self, s, mask, W):
        """加权 AUC：s (n,)，W (B, nC) campaign 权重 → (B,)。忽略并列（连续分数）。"""
        m = torch.tensor(mask, device=self.dev)
        s, y, ci = s[m], self.y[m], self.ci[m]
        o = torch.argsort(s)
        y, ci = y[o], ci[o]
        w = W[:, ci].float()                                # (B, n)
        wn = w * (~y).float()
        wp = w * y.float()
        cum_neg = torch.cumsum(wn, 1) - wn                  # 分数更低的负样本权重
        num = (wp * cum_neg).sum(1)
        return (num / (wp.sum(1) * wn.sum(1)).clamp_min(1e-12)).double()

    def camp_aucs(self, s_np):
        out = np.full(self.nC, np.nan)
        for c in np.where(self.elig)[0]:
            ix = self.by_c[c]
            yy = self.ynp[ix] > 0.5
            r = _rankdata(s_np[ix])
            n1, n0 = yy.sum(), (~yy).sum()
            out[c] = (r[yy].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        return out

    def all_metrics(self, s_np, W):
        """返回 {metric: (B,) tensor}；W 第 0 行全 1 = 点估计。"""
        s = torch.tensor(s_np, device=self.dev, dtype=torch.float64)
        res = {k: self.wauc(s, self.masks[k], W) for k in ("full", "excl10", "v512")}
        ca = torch.tensor(np.nan_to_num(self.camp_aucs(s_np)), device=self.dev, dtype=torch.float64)
        we = W.double() * torch.tensor(self.elig, device=self.dev, dtype=torch.float64)
        res["camp_eq"] = (we * ca).sum(1) / we.sum(1).clamp_min(1e-12)
        return res


def summarize(bt_pt, bt):
    """bt_pt: 各 seed 点估计列表；bt: (B,) 两层 bootstrap 均值。"""
    return {"mean": float(np.mean(bt_pt)), "std": float(np.std(bt_pt)),
            "ci": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lab = list(csv.DictReader(open(LABELS)))
    strict = np.array([l["strict_ok"] == "1" for l in lab])
    rows = np.where(strict)[0]
    pos = {r: i for i, r in enumerate(rows)}
    y = np.array([float(lab[r]["y_l0"]) for r in rows])
    camp = np.array([lab[r]["campaign_id"] for r in rows])
    keep_l1 = np.array([lab[r]["keep_l1"] == "1" for r in rows])
    with np.load(V512) as z:
        vk = set(z.files)
    v512 = np.array([lab[r]["aweme_a"] in vk and lab[r]["aweme_b"] in vk for r in rows])

    # ---- 收集 OOF
    oof = collections.defaultdict(dict)       # (cfg,label) -> seed -> (d, d_shuf)
    for p in sorted(glob.glob(os.path.join(a.exp, "runs/*/*/f*_s*/scores.npz"))):
        cfg, label, fs = p.split(os.sep)[-4:-1]
        seed = fs.split("_s")[1]
        z = np.load(p)
        e = oof[(cfg, label)].setdefault(seed, [np.full(len(rows), np.nan), np.full(len(rows), np.nan)])
        ix = np.array([pos[r] for r in z["row"]])
        e[0][ix] = z["sa"] - z["sb"]
        e[1][ix] = z["sa_shuf"] - z["sb_shuf"]
    complete = {}
    for k, per in oof.items():
        ok = {s: v for s, v in per.items() if not np.isnan(v[0]).any()}
        if ok:
            complete[k] = ok
        if len(ok) < len(per):
            print("[warn] 不完整的 seed", k, sorted(set(per) - set(ok)), flush=True)
    print("configs:", {f"{c}/{l}": len(v) for (c, l), v in sorted(complete.items())}, flush=True)

    sets = {"all": np.ones(len(rows), bool), "l1": keep_l1}
    rng = np.random.default_rng(0)
    out = {"n_pairs": {k: int(m.sum()) for k, m in sets.items()}, "bootstrap": a.bootstrap,
           "results": {}, "delta_vs_S0": {}, "plan_contrib": {}}
    for sname, smask in sets.items():
        es = Evalset(y[smask], camp[smask], v512[smask], dev)
        out.setdefault("n_campaigns_eligible", {})[sname] = es.n_elig
        out.setdefault("n_campaigns", {})[sname] = es.nC
        W = torch.tensor(rng.multinomial(es.nC, np.ones(es.nC) / es.nC, size=a.bootstrap), device=dev)
        W = torch.cat([torch.ones(1, es.nC, device=dev, dtype=W.dtype), W])
        cache = {}
        for (cfg, label), per in sorted(complete.items()):
            seeds = sorted(per)
            M, Ms, Mc = [], [], []
            for s in seeds:
                d, ds = per[s][0][smask], per[s][1][smask]
                M.append(es.all_metrics(d, W))
                Ms.append(es.all_metrics(ds, W))
                Mc.append(es.all_metrics(d - ds, W))
            pick = torch.tensor(rng.integers(len(seeds), size=(a.bootstrap, len(seeds))), device=dev)

            def agg(Ml, k):
                A = torch.stack([m[k] for m in Ml], 1)       # (B+1, n_seed)
                pt = A[0].cpu().numpy()
                bt = torch.gather(A[1:], 1, pick).mean(1)
                return pt, bt
            cache[(cfg, label)] = {k: agg(M, k) for k in METRICS}
            res = {k: summarize(*[v if i == 0 else v.cpu().numpy() for i, v in enumerate(cache[(cfg, label)][k])])
                   for k in METRICS}
            res["n_seeds"] = len(seeds)
            out["results"][f"{cfg}|{label}|{sname}"] = res
            pc = {}
            for k in ("camp_eq", "full"):
                pt_o, bt_o = cache[(cfg, label)][k]
                pt_s, bt_s = agg(Ms, k)
                pt_c, bt_c = agg(Mc, k)
                dd = (bt_o - bt_s).cpu().numpy()
                cc = bt_c.cpu().numpy() - 0.5
                pc[k] = {"auc_shuf": float(pt_s.mean()), "delta": float((pt_o - pt_s).mean()),
                         "delta_ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
                         "delta_p": float(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))),
                         "contrib_auc": float(pt_c.mean()),
                         "contrib_ci": [float(np.percentile(cc, 2.5) + .5), float(np.percentile(cc, 97.5) + .5)],
                         "contrib_p": float(min(1, 2 * min((cc <= 0).mean(), (cc >= 0).mean())))}
            out["plan_contrib"][f"{cfg}|{label}|{sname}"] = pc
            print(f"[{sname}] {cfg:12s} {label} " + " ".join(
                f"{k}={res[k]['mean']:.4f}±{res[k]['std']:.4f}[{res[k]['ci'][0]:.3f},{res[k]['ci'][1]:.3f}]"
                for k in METRICS) + f" | shufΔce={pc['camp_eq']['delta']:+.4f} contrib_ce={pc['camp_eq']['contrib_auc']:.4f}",
                flush=True)
        # Δ vs S0
        for label in ("L0", "L1"):
            if (BASE, label) not in cache:
                continue
            for k in METRICS:
                ps = {}
                for (cfg, lb), c in cache.items():
                    if lb != label or cfg == BASE:
                        continue
                    dd = (c[k][1] - cache[(BASE, label)][k][1]).cpu().numpy()
                    key = f"{cfg}|{label}|{sname}|{k}"
                    out["delta_vs_S0"][key] = {
                        "delta": float(c[k][0].mean() - cache[(BASE, label)][k][0].mean()),
                        "ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
                        "p": float(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean())))}
                    ps[key] = out["delta_vs_S0"][key]["p"]
                for kk, ph in holm(ps).items():
                    out["delta_vs_S0"][kk]["p_holm"] = ph
        # L1 vs L0（同结构）
        for (cfg, lb), c in cache.items():
            if lb != "L1" or (cfg, "L0") not in cache:
                continue
            for k in METRICS:
                dd = (c[k][1] - cache[(cfg, "L0")][k][1]).cpu().numpy()
                out.setdefault("delta_L1_vs_L0", {})[f"{cfg}|{sname}|{k}"] = {
                    "delta": float(c[k][0].mean() - cache[(cfg, "L0")][k][0].mean()),
                    "ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
                    "p": float(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean())))}
    op = a.out or os.path.join(a.exp, "eval_oof.json")
    json.dump(out, open(op, "w"), indent=1)
    print("EVAL_DONE", op, flush=True)


if __name__ == "__main__":
    main()
