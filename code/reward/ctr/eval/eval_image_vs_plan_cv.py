#!/usr/bin/env python3
"""W2 评估：读 cv_image_vs_plan.py 的 OOF 分数，出 I0/I1/P0 × L0/L1 的四口径 AUC、两层 bootstrap + Holm、
I0 与 P0 的 campaign 内排序一致率（Spearman）。

口径（与 eval_encoder_cmp_v2.py 同定义，只是评估集换成 5 折 OOF 的全部 strict pair）：
  camp_eq（主）campaign 内 pair AUC（≥5 对且两类都有）等权平均
  full         全部 pair 的 pair AUC
  excl10       去掉 pair 数最多的 10 个 campaign
  v512         两侧都在 tmp/cache/data/vision_emb.npz 的子集
评估标签：L0 run 在 L0 集（y_l0，全部 strict pair）上评；L1 run 在 L1 集（keep_l1 子集，y_l1）上评；
  另报 L1 训练 → L0 集（看降噪训练能否迁移到全量标签）。
显著性：两层 bootstrap（campaign 有放回，所有模型共享同一份下标=配对；seed 有放回），
  双侧 p = 2·min(P(Δ≤0),P(Δ≥0))；每个 (评估集, 口径) 内对 {I0−P0, I1−P0, I1−I0} 做 Holm。

  python eval_image_vs_plan_cv.py --runs <exp>/runs --out <exp>/eval.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.eval.cv_image_vs_plan import CACHE, fast_auc, rankdata  # noqa: E402

MIN_CAMP_PAIRS = 5
MODELS = ("I0", "I1", "P0")
CMPS = (("I0", "P0"), ("I1", "P0"), ("I1", "I0"))
METRICS = ("camp_eq", "full", "excl10", "v512")


class EvalSet:
    def __init__(self, y, camp, aw_a, aw_b, v512):
        self.y = y.astype(np.float64)
        self.uc, self.ci = np.unique(camp, return_inverse=True)
        cnt = np.bincount(self.ci)
        top10 = np.argsort(-cnt)[:10]
        self.mask = {"full": np.ones(len(y), bool), "excl10": ~np.isin(self.ci, top10),
                     "v512": np.array([a in v512 and b in v512 for a, b in zip(aw_a, aw_b)])}
        order = np.argsort(self.ci, kind="stable")
        cuts = np.r_[0, np.cumsum(cnt)]
        self.by_c = [order[cuts[i]:cuts[i + 1]] for i in range(len(self.uc))]
        self.eligible = np.array([len(ix) >= MIN_CAMP_PAIRS and 0 < self.y[ix].sum() < len(ix) for ix in self.by_c])
        self.info = {"pairs": int(len(y)), "campaigns": int(len(self.uc)), "camp_eq_eligible": int(self.eligible.sum()),
                     "top10_share": round(float(cnt[top10].sum() / cnt.sum()), 4),
                     "excl10_pairs": int(self.mask["excl10"].sum()), "v512_pairs": int(self.mask["v512"].sum())}

    def camp_aucs(self, s):
        return np.array([fast_auc(self.y[ix], s[ix]) if ok else np.nan for ix, ok in zip(self.by_c, self.eligible)])

    def metrics(self, s, ca, cw=None):
        out = {}
        if cw is None:
            for k, m in self.mask.items():
                out[k] = fast_auc(self.y[m], s[m])
            out["camp_eq"] = float(np.nanmean(ca[self.eligible]))
            return out
        idx = np.repeat(np.arange(len(s)), cw[self.ci])
        for k, m in self.mask.items():
            ii = idx[m[idx]]
            out[k] = fast_auc(self.y[ii], s[ii])
        w = cw * self.eligible
        out["camp_eq"] = float(np.nansum(np.nan_to_num(ca) * w) / max(w.sum(), 1))
        return out


def holm(ps):
    order = sorted(ps, key=ps.get)
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = run
    return adj


def p2(x):
    return float(min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean())))


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def carousel_scores(z):
    """(campaign, aweme) → 该 carousel 各次出现的 side 分数均值。"""
    acc = collections.defaultdict(list)
    for c, a, b, sa, sb in zip(z["campaign"], z["aweme_a"], z["aweme_b"], z["s_a"], z["s_b"]):
        acc[(c, a)].append(sa); acc[(c, b)].append(sb)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def within_camp_rho(c1, c2, min_car=3):
    by = collections.defaultdict(list)
    for k in c1:
        if k in c2:
            by[k[0]].append((c1[k], c2[k]))
    rh = [spearman(*map(np.array, zip(*v))) for v in by.values() if len(v) >= min_car]
    rh = np.array([r for r in rh if np.isfinite(r)])
    return {"campaigns": int(len(rh)), "mean": float(rh.mean()) if len(rh) else None,
            "median": float(np.median(rh)) if len(rh) else None,
            "frac_pos": float((rh > 0).mean()) if len(rh) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    t0 = time.time()
    Z = {}
    for d in sorted(os.listdir(a.runs)):
        p = os.path.join(a.runs, d, "oof.npz")
        if os.path.exists(p) and os.path.exists(os.path.join(a.runs, d, "done.json")):
            m, lab, s = d.split("_")
            with np.load(p, allow_pickle=False) as z:
                Z[(m, lab, int(s[1:]))] = {k: z[k] for k in z.files}
    print(f"runs: {sorted(Z)}", flush=True)
    ref = next(iter(Z.values()))
    for z in Z.values():
        assert np.array_equal(z["row"], ref["row"]), "各 run 的 pair 顺序不一致"
        assert not np.isnan(z["s_a"]).any(), "存在未打分的 pair（有折没跑完？）"
    with np.load(os.path.join(CACHE, "vision_emb.npz"), allow_pickle=False) as zz:
        v512 = set(zz.files)
    keep1 = ref["keep1"].astype(bool)
    sets = {"L0": (np.ones(len(keep1), bool), ref["y0"]), "L1": (keep1, ref["y1"])}
    ES = {}
    for nm, (msk, y) in sets.items():
        ES[nm] = (msk, EvalSet(y[msk], ref["campaign"][msk], ref["aweme_a"][msk], ref["aweme_b"][msk], v512))
        print(nm, ES[nm][1].info, flush=True)

    # (训练标签, 评估集)
    views = [("L0", "L0"), ("L1", "L1"), ("L1", "L0")]
    result = {"eval_sets": {k: v[1].info for k, v in ES.items()}, "bootstrap": a.bootstrap, "views": {}}
    rng = np.random.default_rng(0)
    for tl, el in views:
        msk, E = ES[el]
        seeds = {m: sorted(s for (mm, ll, s) in Z if mm == m and ll == tl) for m in MODELS}
        if not all(seeds.values()):
            print(f"[skip] view {tl}->{el}: {seeds}"); continue
        n_seed = min(len(v) for v in seeds.values())
        sc, ca, pt = {}, {}, {}
        for m in MODELS:
            for s in seeds[m][:n_seed]:
                z = Z[(m, tl, s)]
                d = (z["s_a"] - z["s_b"])[msk].astype(np.float64)
                sc[(m, s)] = d; ca[(m, s)] = E.camp_aucs(d); pt[(m, s)] = E.metrics(d, ca[(m, s)])
        nC = len(E.uc)
        boot = {m: {k: np.zeros(a.bootstrap) for k in METRICS} for m in MODELS}
        for b in range(a.bootstrap):
            cw = np.bincount(rng.integers(nC, size=nC), minlength=nC)
            pi = rng.integers(n_seed, size=n_seed)
            for m in MODELS:
                vals = [E.metrics(sc[(m, seeds[m][i])], ca[(m, seeds[m][i])], cw) for i in pi]
                for k in METRICS:
                    boot[m][k][b] = np.mean([v[k] for v in vals])
            if b % 250 == 0:
                print(f"  [{tl}->{el}] boot {b}/{a.bootstrap} {time.time() - t0:.0f}s", flush=True)
        view = {"n_seeds": n_seed, "models": {}, "cmp": {}}
        for m in MODELS:
            r = {}
            for k in METRICS:
                v = [pt[(m, s)][k] for s in seeds[m][:n_seed]]
                r[k] = {"mean": float(np.mean(v)), "std": float(np.std(v)), "per_seed": [round(x, 4) for x in v],
                        "ci": [float(np.percentile(boot[m][k], 2.5)), float(np.percentile(boot[m][k], 97.5))]}
            view["models"][m] = r
        for k in METRICS:
            ps = {}
            for x, y in CMPS:
                dd = boot[x][k] - boot[y][k]
                key = f"{x}-{y}"
                view["cmp"].setdefault(key, {})[k] = {
                    "delta": view["models"][x][k]["mean"] - view["models"][y][k]["mean"],
                    "ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))], "p": p2(dd)}
                ps[key] = p2(dd)
            for key, pa in holm(ps).items():
                view["cmp"][key][k]["p_holm"] = pa
        result["views"][f"{tl}->{el}"] = view
        print(json.dumps({m: {k: round(view["models"][m][k]["mean"], 4) for k in METRICS} for m in MODELS}), flush=True)

    # ---- I0 vs P0 campaign 内排序一致率 ----
    rho = {}
    for lab in ("L0", "L1"):
        seeds = sorted(set(s for (m, l, s) in Z if l == lab))
        cs = {(m, s): carousel_scores(Z[(m, lab, s)]) for m in MODELS for s in seeds if (m, lab, s) in Z}
        r = {}
        for x, y in (("I0", "P0"), ("I1", "P0"), ("I0", "I1")):
            per = [within_camp_rho(cs[(x, s)], cs[(y, s)]) for s in seeds if (x, s) in cs and (y, s) in cs]
            r[f"{x}~{y}"] = {"mean": float(np.mean([q["mean"] for q in per])),
                             "median": float(np.mean([q["median"] for q in per])),
                             "frac_pos": float(np.mean([q["frac_pos"] for q in per])),
                             "campaigns": per[0]["campaigns"], "per_seed_mean": [round(q["mean"], 4) for q in per]}
        for m in MODELS:  # 同模型不同 seed 的一致率 = 该 reward 自身的稳定性上限
            ss = [s for s in seeds if (m, s) in cs]
            per = [within_camp_rho(cs[(m, ss[i])], cs[(m, ss[j])]) for i in range(len(ss)) for j in range(i + 1, len(ss))]
            if per:
                r[f"{m}_seed~seed"] = {"mean": float(np.mean([q["mean"] for q in per])),
                                       "median": float(np.mean([q["median"] for q in per]))}
        rho[lab] = r
    result["spearman_within_campaign"] = rho
    result["spearman_note"] = "carousel 分 = 该 carousel 在 OOF pair 中各次出现的 side 分数均值；campaign 需 ≥3 个 carousel；逐 seed 配对后对 seed 取平均"
    json.dump(result, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(rho, indent=1), flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
