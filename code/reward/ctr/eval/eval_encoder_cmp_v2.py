#!/usr/bin/env python3
"""plan RM encoder 对比 v2 评估（回应 tmp/output/20261205_111308_analysis_归档/plan_rm_encoder_cmp_review_20261201.md）。

严格 holdout 与 v1 相同（feed_pairs_all_v2_with_img_url.csv，strict_dates，split 20261024，ckpt.pt）。
四种口径：
  full      全量严格集 pair AUC
  camp_eq   campaign 等权：每个 campaign 内算 pair AUC（≥MIN_CAMP_PAIRS 对且两类都有），再取等权平均
  excl10    去掉 pair 数最多的前 10 个 campaign 后的 pair AUC
  v512      两侧都在 tmp/cache/data/vision_emb.npz（B/32 图像缓存）里的子集（hermes4 0.5417 的口径）
显著性：两层 bootstrap（campaign 有放回 × 每个 encoder 的 seed 有放回），Δ = 该 encoder seed 均值 − E0 seed 均值，
  campaign 重采样在所有 encoder 间共享（配对）；双侧 p = 2·min(P(Δ≤0), P(Δ≥0))；同一组 run 内对所有 vs-E0 比较做 Holm。
plan 消融（--ablations）：同一 ckpt 在 feature/20261201_plan_emb_ablation_e0-e4/plan_emb_<id>_abl_<v>.npz 上打分（chunk 数/n_img 不变），
  报 ΔAUC（full / camp_eq，两层 bootstrap CI）与 campaign 内（≥3 个 carousel）原分数 vs 消融分数的 Spearman 均值/中位数。

  python3 code/reward/ctr/eval/eval_encoder_cmp_v2.py --group strict=<exp_dir> --group orig=<exp_dir> \
      --ablations strict --out <exp_dir>/eval_v2.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
from code.reward.ctr.data.dataset import PairDataset, collate  # noqa: E402
from code.reward.ctr.eval.eval_encoder_cmp import build_model, fast_auc, load_npz, spearman  # noqa: E402

REPO = str(REPO_ROOT)
FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
CACHE = os.path.join(REPO, "tmp/cache/data")
MIN_CAMP_PAIRS = 5
ABL = ("shufcamp", "shufglob", "ph")


@torch.no_grad()
def score(model, ds):
    out, side = [], []
    for b in DataLoader(ds, batch_size=1024, collate_fn=collate):
        va, ma, ta, qa, sa, _o, _om, vb, mb, tb, qb, sb, _ob, _omb, y, camp = b
        s_a = model.score(va, ma, ta, qa, sa).view(-1).numpy()
        s_b = model.score(vb, mb, tb, qb, sb).view(-1).numpy()
        out.append(s_a - s_b); side.append(np.stack([s_a, s_b], 1))
    return np.concatenate(out), np.concatenate(side)


class Strict:
    """严格集的 pair 元数据 + 各口径的索引。"""

    def __init__(self, samples, v512):
        self.labels = np.array([y for _, y in samples], dtype=np.float64)
        self.camp = np.array([str(r["campaign_id"]) for r, _ in samples])
        self.aw = [(r["aweme_a"].strip(), r["aweme_b"].strip()) for r, _ in samples]
        self.uc, self.ci = np.unique(self.camp, return_inverse=True)
        cnt = np.bincount(self.ci)
        top10 = set(np.argsort(-cnt)[:10])
        self.mask = {"full": np.ones(len(self.labels), bool),
                     "excl10": ~np.isin(self.ci, list(top10)),
                     "v512": np.array([a in v512 and b in v512 for a, b in self.aw])}
        self.by_c = [np.where(self.ci == c)[0] for c in range(len(self.uc))]
        self.eligible = np.array([len(ix) >= MIN_CAMP_PAIRS and 0 < self.labels[ix].sum() < len(ix)
                                  for ix in self.by_c])
        self.top10_share = float(cnt[list(top10)].sum() / cnt.sum())

    def camp_aucs(self, s):
        return np.array([fast_auc(self.labels[ix], s[ix]) if ok else np.nan
                         for ix, ok in zip(self.by_c, self.eligible)])

    def metrics(self, s, caucs=None, cw=None):
        """cw: 每个 campaign 的重采样次数（bootstrap）；None = 原样本。"""
        if caucs is None:
            caucs = self.camp_aucs(s)
        out = {}
        if cw is None:
            for k, m in self.mask.items():
                out[k] = fast_auc(self.labels[m], s[m])
            out["camp_eq"] = float(np.nanmean(caucs[self.eligible]))
            return out
        idx = np.repeat(np.arange(len(s)), cw[self.ci])
        for k, m in self.mask.items():
            ii = idx[m[idx]]
            out[k] = fast_auc(self.labels[ii], s[ii])
        w = cw * self.eligible
        out["camp_eq"] = float(np.nansum(np.nan_to_num(caucs) * w) / max(w.sum(), 1))
        return out


def holm(ps):
    ks = list(ps)
    order = sorted(ks, key=lambda k: ps[k])
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ks) - i) * ps[k]))
        adj[k] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help="name=exp_dir")
    ap.add_argument("--ablations", default="", help="对哪些 group 做 plan 消融（逗号分隔）")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--split-date", type=int, default=20261024)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--ckpt-name", default="ckpt.pt", help="用哪个权重评估（新协议用 best.pt）")
    ap.add_argument("--base", default="", help="跨组基线 group:enc，如 cn:E0；所有 (group,enc) 都跟它配对比较")
    ap.add_argument("--save-scores", default="", help="把逐 pair 分数（含消融）存成 npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    groups = dict(g.split("=", 1) for g in a.group)
    abl_groups = {x for x in a.ablations.split(",") if x}

    runs = []   # (group, enc, seed, run_dir)
    for g, d in groups.items():
        for r in sorted(os.listdir(d)):
            if os.path.exists(os.path.join(d, r, "done.json")):
                runs.append((g, r.split("_s")[0], int(r.split("_s")[1]), os.path.join(d, r)))
    feats_path = {}
    for g, e, s, rd in runs:
        feats_path[(g, e)] = json.load(open(os.path.join(rd, "settings.json")))["vision_emb_file"]
    feats = {p: load_npz(p) for p in set(feats_path.values())}
    common = set.intersection(*[set(v) for v in feats.values()])
    text = load_npz(os.path.join(CACHE, "text_emb.npz"))
    with np.load(os.path.join(CACHE, "vision_emb.npz")) as z:
        v512 = set(z.files)
    allrows = [r for r in csv.DictReader(open(os.path.join(FEED, "feed_pairs_all_v2_with_img_url.csv")))
               if r["aweme_a"].strip() in common and r["aweme_b"].strip() in common]
    print(f"runs={len(runs)} feats={len(feats)} common={len(common)} rows={len(allrows)}", flush=True)

    ST = None
    scores, sides, point, caucs = {}, {}, {}, {}
    abl_scores = collections.defaultdict(dict)
    for g, e, s, rd in runs:
        model, ck, _ = build_model(rd, a.ckpt_name)
        F = feats[feats_path[(g, e)]]
        Fc = {k: F[k] for k in common}
        ds = PairDataset(allrows, Fc, text, ck["vocab"], a.split_date, "val", strict_dates=True)
        if ST is None:
            ST = Strict(ds.samples, v512)
            print(f"strict pairs={len(ST.labels)} campaigns={len(ST.uc)} eligible(camp_eq)={int(ST.eligible.sum())} "
                  f"top10 share={ST.top10_share:.3f} excl10 pairs={int(ST.mask['excl10'].sum())} "
                  f"v512 pairs={int(ST.mask['v512'].sum())}", flush=True)
        assert np.array_equal(np.array([y for _, y in ds.samples]), ST.labels)
        key = (g, e, s)
        scores[key], sides[key] = score(model, ds)
        caucs[key] = ST.camp_aucs(scores[key])
        point[key] = ST.metrics(scores[key], caucs[key])
        msg = {"group": g, "enc": e, "seed": s, **{k: round(v, 4) for k, v in point[key].items()}}
        if g in abl_groups:
            fe = os.path.basename(feats_path[(g, e)])[len("plan_emb_"):-4]
            for v in ABL:
                p = os.path.join(FEED, "feature/20261201_plan_emb_ablation_e0-e4", f"plan_emb_{fe}_abl_{v}.npz")
                if not os.path.exists(p):
                    continue
                A = load_npz(p)
                dsa = PairDataset(allrows, {k: A[k] for k in common}, text, ck["vocab"], a.split_date, "val",
                                  strict_dates=True)
                sc, sd = score(model, dsa)
                abl_scores[key][v] = (sc, sd, ST.camp_aucs(sc))
                msg[f"abl_{v}_full"] = round(fast_auc(ST.labels, sc), 4)
        print(json.dumps(msg), flush=True)

    # ---- 两层 bootstrap ----
    rng = np.random.default_rng(0)
    B = a.bootstrap
    seeds_of = collections.defaultdict(list)
    for (g, e, s) in scores:
        seeds_of[(g, e)].append(s)
    metrics = ["full", "camp_eq", "excl10", "v512"]
    boot = {ge: {m: np.zeros(B) for m in metrics} for ge in seeds_of}
    boot_abl = {ge: {f"{v}_{m}": np.zeros(B) for v in ABL for m in ("full", "camp_eq")}
                for ge in seeds_of if ge[0] in abl_groups}
    nC = len(ST.uc)
    # 配对 bootstrap：所有组共享同一份 seed 重采样下标（各 config 的 seed 集合一致 → 逐 seed 配对）
    n_seed = min(len(v) for v in seeds_of.values())
    seeds_sorted = {ge: sorted(ss)[:n_seed] for ge, ss in seeds_of.items()}
    for b in range(B):
        cw = np.bincount(rng.integers(nC, size=nC), minlength=nC)
        pi = rng.integers(n_seed, size=n_seed)
        for ge, ss in seeds_sorted.items():
            pick = [ss[i] for i in pi]
            vals = [ST.metrics(scores[(*ge, s)], caucs[(*ge, s)], cw) for s in pick]
            for m in metrics:
                boot[ge][m][b] = np.mean([v[m] for v in vals])
            if ge in boot_abl:
                for v in ABL:
                    if v not in abl_scores[(*ge, pick[0])]:
                        continue
                    dv = []
                    for s, base_m in zip(pick, vals):      # vals[i] 是 pick[i] 这个 seed 的原分数口径
                        sc, _, ca = abl_scores[(*ge, s)][v]
                        mm = ST.metrics(sc, ca, cw)
                        dv.append({m: mm[m] - base_m[m] for m in ("full", "camp_eq")})
                    for m in ("full", "camp_eq"):
                        boot_abl[ge][f"{v}_{m}"][b] = np.mean([d[m] for d in dv])
        if b % 200 == 0:
            print(f"  boot {b}/{B} {time.time() - t0:.0f}s", flush=True)

    def p2(x):
        return float(min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean())))

    # ---- 跨组基线比较（如 EN 各 encoder vs CN E0）：逐 b 配对相减 ----
    base_ge = tuple(a.base.split(":", 1)) if a.base else None
    if base_ge and base_ge not in boot:
        print(f"[warn] base {base_ge} 不在本次评估的 run 里，跳过跨组比较", flush=True)
        base_ge = None

    summary = {}
    for g in groups:
        encs = sorted(e for gg, e in seeds_of if gg == g)
        rows = {}
        for e in encs:
            ss = seeds_of[(g, e)]
            r = {"n_seeds": len(ss)}
            for m in metrics:
                v = [point[(g, e, s)][m] for s in ss]
                r[m] = [float(np.mean(v)), float(np.std(v))]
                r[m + "_ci"] = [float(np.percentile(boot[(g, e)][m], 2.5)), float(np.percentile(boot[(g, e)][m], 97.5))]
                if e != "E0" and (g, "E0") in boot:
                    d = boot[(g, e)][m] - boot[(g, "E0")][m]
                    r[m + "_delta"] = r[m][0] - float(np.mean([point[(g, "E0", s)][m] for s in seeds_of[(g, "E0")]]))
                    r[m + "_delta_ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
                    r[m + "_p"] = p2(d)
            if (g, e) in boot_abl:
                for v in ABL:
                    if not any(v in abl_scores[(g, e, s)] for s in ss):
                        continue
                    for m in ("full", "camp_eq"):
                        pts = []
                        for s in ss:
                            sc, _, ca = abl_scores[(g, e, s)][v]
                            pts.append(ST.metrics(sc, ca)[m] - point[(g, e, s)][m])
                        bb = boot_abl[(g, e)][f"{v}_{m}"]
                        r[f"abl_{v}_d{m}"] = [float(np.mean(pts)), float(np.percentile(bb, 2.5)),
                                              float(np.percentile(bb, 97.5)), p2(bb)]
                    # campaign 内 carousel 排序 Spearman（原 vs 消融）
                    rh = []
                    for s in ss:
                        _, sd, _ = abl_scores[(g, e, s)][v]
                        per = collections.defaultdict(dict)
                        for (aw_a, aw_b), c, s0, s1 in zip(ST.aw, ST.camp, sides[(g, e, s)], sd):
                            per[c][aw_a] = (s0[0], s1[0]); per[c][aw_b] = (s0[1], s1[1])
                        x = [spearman(np.array([t[0] for t in gg.values()]), np.array([t[1] for t in gg.values()]))
                             for gg in per.values() if len(gg) >= 3]
                        x = [y for y in x if not np.isnan(y)]
                        rh.append((np.mean(x), np.median(x), len(x)))
                    r[f"abl_{v}_rho"] = {"mean": float(np.mean([t[0] for t in rh])),
                                         "median": float(np.mean([t[1] for t in rh])), "n_groups": int(rh[0][2])}
            if base_ge is not None and (g, e) in boot:
                bg, be = base_ge
                for m in metrics:
                    if (bg, be) not in boot:
                        continue
                    d = boot[(g, e)][m] - boot[(bg, be)][m]
                    bpts = [point[(g, e, s)][m] for s in seeds_of[(g, e)]]
                    r[f"{m}_vs_base"] = float(np.mean(bpts)) - float(np.mean(
                        [point[(bg, be, s)][m] for s in seeds_of[(bg, be)]]))
                    r[f"{m}_vs_base_ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
                    r[f"{m}_vs_base_p"] = p2(d)
            rows[e] = r
        for m in metrics:
            ps = {e: rows[e][m + "_p"] for e in encs if m + "_p" in rows[e]}
            for e, pa in holm(ps).items():
                rows[e][m + "_p_holm"] = pa
        summary[g] = rows
        for e in encs:
            print("SUMMARY", g, e, json.dumps(rows[e], ensure_ascii=False), flush=True)

    if base_ge is not None:
        for m in metrics:
            ps = {(g, e): rows[m + "_vs_base_p"] for g in summary for e, rows in summary[g].items()
                  if m + "_vs_base_p" in rows}
            for (g, e), pa in holm(ps).items():
                summary[g][e][m + "_vs_base_p_holm"] = pa
        print(f"[base] {base_ge} 跨组比较 + Holm 已写入 summary", flush=True)

    if a.save_scores:
        d = {"labels": ST.labels, "camp": ST.camp,
             "aweme_a": np.array([x[0] for x in ST.aw]), "aweme_b": np.array([x[1] for x in ST.aw])}
        for (g, e, s_) in point:
            k = f"{g}::{e}::s{s_}"
            d[f"sc|{k}"] = scores[(g, e, s_)]
            d[f"side|{k}"] = sides[(g, e, s_)]
            for v in ABL:
                if v in abl_scores.get((g, e, s_), {}):
                    d[f"abl_{v}|{k}"] = abl_scores[(g, e, s_)][v][0]
        np.savez_compressed(a.save_scores, **d)
        print(f"SAVED_SCORES {a.save_scores} keys={len(d)}", flush=True)

    out = {"groups": groups, "summary": summary, "bootstrap": B, "min_camp_pairs": MIN_CAMP_PAIRS,
           "ckpt_name": a.ckpt_name, "base": a.base or None,
           "strict": {"pairs": int(len(ST.labels)), "campaigns": int(len(ST.uc)),
                      "eligible_campaigns": int(ST.eligible.sum()), "top10_share": ST.top10_share,
                      "excl10_pairs": int(ST.mask["excl10"].sum()), "v512_pairs": int(ST.mask["v512"].sum())},
           "per_run": [{"group": g, "enc": e, "seed": s, **point[(g, e, s)]} for (g, e, s) in point],
           "elapsed_s": round(time.time() - t0, 1)}
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=2)
    print(f"EVAL_V2_DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
