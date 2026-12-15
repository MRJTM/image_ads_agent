#!/usr/bin/env python3
"""任务 D 评估：读 train_ctr_rm_v2.py 的 scores.npz，按 v2 口径算 camp_eq，bootstrap + Holm + MDE。

评估标签统一用 ctr20 pair 的方向（与 v1 报数可比）；训练标签不同不影响评估集。
口径：
  main     OOF，小 campaign 5 折（fold 0–4），ctr20 pair，合格 = 该集合内 ≥5 pair 且两类都有
  big      fold B（超大分量），split=B 的模型（只用小 campaign 训练）；cluster 太少 → pair 层重采样
  oot      split=OOT（训练 date<split），测试 = 两侧 date≥split 的 ctr20 pair，只算小 campaign
  oot_new  oot 子集：两侧 aweme 在训练期都没出现过（新素材）
  oot_all  oot 含 fold B 的 campaign（次口径）
  oot_no_grp_leak  oot 且两侧 campaign 的 group 都未在训练期出现
  oot_no_grp_url_leak  oot_no_grp_leak 且两侧归一化 external_url 都未在训练期出现
集成 ENS = campaign 内 z-score 后 I0 + S1（1:1，同 label/samp/seed/split）。

bootstrap（P0-1）：
  --bootstrap group（默认）  单层连通分量（group）集群 bootstrap：按 group 有放回重采样整簇，
                            簇内 campaign 的分数与 pair 都不再重采样（消除两层 bootstrap 内层
                            pair 重采样导致的 SE 高估）。camp_eq 用 campaign 等权、campaign 权重 =
                            其所属 group 被抽中的次数。
  --bootstrap two_layer      旧行为：外层 campaign 重采样 + 内层 campaign 内 pair 重采样。
  big 集合因簇数太少（通常 1–4），两种模式下都退回 pair 层重采样。

统计（P0-1）：预先注册主比较族 m=2 —— (ENS − S0) 与 (ENS > 0.50)，都基于主配置
  （--primary，默认 ctr20_isq，缺失时回退 ctr20_cap100）。其余比较全部归入探索族，
  每个 family 各自 Holm。双侧 p = 2·min(P(Δ≤0), P(Δ≥0))；单侧 "ENS>0.5" 用 P(·≤0.5)。
  MDE80 = 2.80×SE（未校正）；另报 mde80_holm = Holm 多重比较校正后的 MDE80。

路径/切分（P2-1）：--data-dir / --split / --folds / --out 全部 CLI 可配，默认保持旧值。

  python ctr_rm_v2_eval.py --exp tmp/output/<..._ctr_rm_data_label_v2> [--B 2000]
  python ctr_rm_v2_eval.py --exp <new_exp> --data-dir tmp/benchmark/20260809_20261129_feed \
      --split 20261102 --folds <.../cv_folds_v3.json> --bootstrap group
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import time
from statistics import NormalDist

import numpy as np
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[4]) not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[4]))
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)
FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
SPLIT = 20261024
PRIMARY = "ctr20_isq"          # 预先指定的主配置（P0-3）；缺失时回退 ctr20_cap100
PRIMARY_FALLBACK = "ctr20_cap100"


def norm_url(u):
    """归一化 external_url（与 make_labels_folds_v3.py 一致）：host 小写 + path 去尾斜杠。"""
    u = (u or "").strip()
    if not u or u == "__NULL__":
        return ""
    s = urlsplit(u)
    return (s.netloc.lower() + s.path.rstrip("/")).strip()


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def holm_mult(m, one_sided=False):
    """80% power 的 Holm 最坏档乘子（rank-1 Bonferroni/Holm step）。"""
    z_beta = NormalDist().inv_cdf(0.80)
    alpha = 0.05 / max(1, m) * (1 if one_sided else 0.5)
    return NormalDist().inv_cdf(1 - alpha) + z_beta


def wauc(y, d, W):
    """W: (B, n) 权重（含一行全 1 作点估计）。返回 (B,) 加权 AUC，ties 记 0.5。"""
    o = np.argsort(d, kind="stable")
    ds, ys, Ws = d[o], y[o], W[:, o]
    neg = Ws * (~ys)
    cneg = np.concatenate([np.zeros((W.shape[0], 1)), np.cumsum(neg, 1)], 1)
    lo = np.searchsorted(ds, ds, "left")
    hi = np.searchsorted(ds, ds, "right")
    pos = ys
    less = cneg[:, lo[pos]]
    eq = cneg[:, hi[pos]] - cneg[:, lo[pos]]
    num = (Ws[:, pos] * (less + 0.5 * eq)).sum(1)
    wp, wn = Ws[:, pos].sum(1), neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((wp > 0) & (wn > 0), num / (wp * wn), np.nan)


class Evaluator:
    def __init__(self, B, seed=0):
        self.B = B
        self.rng = np.random.default_rng(seed)

    # ---------------- legacy two-layer ----------------
    def prepare(self, camp, y, outer=True):
        """返回 campaign 列表、每个 campaign 的 pair 索引与内层权重 (B+1, n)，外层权重 (B+1, C)。"""
        by = collections.defaultdict(list)
        for i, c in enumerate(camp):
            by[c].append(i)
        cl = [c for c, ix in by.items() if len(ix) >= 5 and 0 < y[ix].sum() < len(ix)]
        cl.sort()
        inner = []
        for c in cl:
            n = len(by[c])
            W = np.vstack([np.ones((1, n)), self.rng.multinomial(n, np.ones(n) / n, size=self.B)]).astype(np.float32)
            inner.append((np.array(by[c]), W))
        C = len(cl)
        if outer:
            Mo = np.vstack([np.ones((1, C)), self.rng.multinomial(C, np.ones(C) / C, size=self.B)]).astype(np.float32)
        else:
            Mo = np.ones((self.B + 1, C), np.float32)
        return {"camps": cl, "inner": inner, "outer": Mo}

    @staticmethod
    def camp_auc(prep, y, d):
        A = np.stack([wauc(y[ix], d[ix], W) for ix, W in prep["inner"]], 1)   # (B+1, C)
        return A

    @staticmethod
    def agg(prep, A):
        M = prep["outer"] * ~np.isnan(A)
        return np.nansum(np.nan_to_num(A) * M, 1) / M.sum(1)

    # ---------------- single-layer group cluster bootstrap ----------------
    def prepare_group(self, camp, y, group_of_campaign, outer=True):
        """按 group 重采样整簇；不再重采样簇内 pair。"""
        by = collections.defaultdict(list)
        for i, c in enumerate(camp):
            by[c].append(i)
        cl = [c for c, ix in by.items() if len(ix) >= 5 and 0 < y[ix].sum() < len(ix)]
        cl.sort()
        cix = {c: i for i, c in enumerate(cl)}
        ixs = [np.array(by[c]) for c in cl]
        g2c = collections.defaultdict(list)
        for ci, c in enumerate(cl):
            g = group_of_campaign.get(str(c), group_of_campaign.get(c))
            if g is None:
                g = "__solo__" + str(c)
            g2c[g].append(ci)
        gl = sorted(g2c, key=str)
        G = len(gl)
        if outer:
            Mg = np.vstack([np.ones((1, G)), self.rng.multinomial(G, np.ones(G) / G, size=self.B)]).astype(np.float32)
        else:
            Mg = np.ones((1, G), np.float32)
        Wc = np.zeros((Mg.shape[0], len(cl)), np.float32)
        for gi, g in enumerate(gl):
            for ci in g2c[g]:
                Wc[:, ci] = Mg[:, gi]
        return {"camps": cl, "ixs": ixs, "group_of_camp": [group_of_campaign.get(str(c)) for c in cl], "weights": Wc}

    @staticmethod
    def camp_auc_point(prep, y, d):
        return np.array([wauc(y[ix], d[ix], np.ones((1, len(ix))))[0] for ix in prep["ixs"]], dtype=np.float64)

    @staticmethod
    def agg_group(prep, A):
        W = prep["weights"]
        M = W * ~np.isnan(A)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.nansum(np.nan_to_num(A) * M, 1) / M.sum(1)
        out[M.sum(1) == 0] = np.nan
        return out


def zscore_by_camp(units, score, u_camp):
    out = np.zeros_like(score, dtype=np.float64)
    cs = u_camp[units]
    by = collections.defaultdict(list)
    for i, c in enumerate(cs):
        by[c].append(i)
    for ix in by.values():
        v = score[ix].astype(np.float64)
        sd = v.std()
        out[ix] = (v - v.mean()) / sd if sd > 1e-9 else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--bootstrap", choices=["two_layer", "group"], default="group",
                    help="单层 group 集群 bootstrap（默认）或旧的 two_layer")
    ap.add_argument("--data-dir", default=FEED, help="数据集根目录（labels 在 base_data/，折在 train_val_test/）")
    ap.add_argument("--split", type=int, default=SPLIT, help="OOT 切分日期 YYYYMMDD（默认 20261024）")
    ap.add_argument("--folds", default=None, help="折/分组 json（默认 <data-dir>/cv_folds_v2.json）")
    ap.add_argument("--out", default=None, help="eval.json 输出路径（默认 <exp>/eval.json）")
    ap.add_argument("--primary", default=PRIMARY, help=f"预注册主配置（默认 {PRIMARY}）")
    a = ap.parse_args()
    t0 = time.time()
    data_dir = a.data_dir
    folds_path = a.folds or os.path.join(data_dir, "train_val_test/20261201_image_ctr_reward/cv_folds_v2.json")
    out_path = a.out or os.path.join(a.exp, "eval.json")
    tables_path = os.path.join(os.path.dirname(out_path), "tables.md")
    folds = json.load(open(folds_path))
    group_of_campaign = folds.get("group_of_campaign", {})

    # 用 csv.reader 直接建数组（内存 <2GB；pod cgroup 只有 16GB 且与其它进程共享）
    with open(os.path.join(data_dir, "base_data/labels_v2_units.csv")) as f:
        rd = csv.reader(f)
        uh = next(rd)
        ui = {k: i for i, k in enumerate(uh)}
        urows = list(rd)
    u_camp = np.array([r[ui["campaign_id"]] for r in urows])
    u_aw = np.array([r[ui["aweme"]] for r in urows])
    u_date = np.array([int(r[ui["date"]]) for r in urows])
    u_url = np.array([norm_url(r[ui["external_url"]]) if "external_url" in ui else "" for r in urows])
    del urows
    with open(os.path.join(data_dir, "base_data/labels_v2_pairs.csv")) as f:
        rd = csv.reader(f)
        ph = next(rd)
        pi = {k: i for i, k in enumerate(ph)}
        prows = list(rd)
    p_camp = np.array([r[pi["campaign_id"]] for r in prows])
    p_fold = np.array([r[pi["fold"]] for r in prows])
    p_per = np.array([r[pi["period"]] for r in prows])
    ua = np.array([int(r[pi["ua"]]) for r in prows]); ub = np.array([int(r[pi["ub"]]) for r in prows])
    is20 = np.array([r[pi["is_ctr20"]] == "1" for r in prows])
    y = np.array([r[pi["y_ctr20"]] == "1" for r in prows])
    del prows
    early_aw = set(u_aw[u_date < a.split])
    newcar = np.array([(u_aw[i] not in early_aw) and (u_aw[j] not in early_aw) for i, j in zip(ua, ub)])
    small = p_fold != "B"
    # group / external_url 泄漏口径（用于 no-leak 次口径）
    p_grp = np.array([group_of_campaign.get(c) for c in p_camp], dtype=object)
    early_grp = {group_of_campaign.get(c) for c in set(p_camp[u_date[ua] < a.split]) if c in group_of_campaign}
    # P0-5：归一化 external_url 泄漏口径（与 make_labels_folds_v3.py 的 norm_url 一致）
    early_url = {x for x in u_url[u_date < a.split] if x}
    url_leak = np.array([(u_url[i] in early_url) or (u_url[j] in early_url) for i, j in zip(ua, ub)]) \
        if early_url else np.zeros(len(p_camp), bool)
    sets = {
        "main": (is20 & small, "fold", True),
        "big": (is20 & ~small, "B", False),
        "oot": (is20 & small & (p_per == "L"), "OOT", True),
        "oot_new": (is20 & small & (p_per == "L") & newcar, "OOT", True),
        "oot_all": (is20 & (p_per == "L"), "OOT", True),
        "oot_no_grp_leak": (is20 & small & (p_per == "L") & np.array([g not in early_grp for g in p_grp]), "OOT", True),
        "oot_no_grp_url_leak": (is20 & small & (p_per == "L") & np.array([g not in early_grp for g in p_grp]) & ~url_leak, "OOT", True),
    }
    # 读分数：cfg -> seed -> split -> unit 分数数组（全长，nan=未测）
    runs = collections.defaultdict(lambda: collections.defaultdict(dict))
    for f in glob.glob(os.path.join(a.exp, "runs", "*", "*", "scores.npz")):
        cfg = f.split(os.sep)[-3]
        split, seed = os.path.basename(os.path.dirname(f)).rsplit("_s", 1)
        z = np.load(f)
        s = np.full(len(u_camp), np.nan)
        s[z["unit"]] = z["score"]
        runs[cfg][int(seed)][split] = s
    # 集成：同 label/samp/seed/split，campaign 内 z-score
    for cfg in list(runs):
        if not cfg.startswith("I0_"):
            continue
        s1 = "S1_" + cfg[3:]
        if s1 not in runs:
            continue
        ens = "ENS_" + cfg[3:]
        for seed in runs[cfg]:
            for split, sv in runs[cfg][seed].items():
                tv = runs[s1].get(seed, {}).get(split)
                if tv is None:
                    continue
                u = np.flatnonzero(~np.isnan(sv) & ~np.isnan(tv))
                e = np.full(len(u_camp), np.nan)
                e[u] = zscore_by_camp(u, sv[u], u_camp) + zscore_by_camp(u, tv[u], u_camp)
                runs[ens][seed][split] = e

    def pair_diff(cfg, seed, split_rule, idx):
        d = np.full(len(idx), np.nan)
        if split_rule == "fold":
            for k in "01234":
                m = p_fold[idx] == k
                s = runs[cfg][seed].get(f"f{k}")
                if s is not None:
                    d[m] = s[ua[idx][m]] - s[ub[idx][m]]
        else:
            s = runs[cfg][seed].get(split_rule)
            if s is not None:
                d = s[ua[idx]] - s[ub[idx]]
        return d

    ev = Evaluator(a.B)
    res = {"meta": {"B": a.B, "bootstrap": a.bootstrap, "primary": a.primary,
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "eval_label": "ctr20 方向", "data_dir": os.path.relpath(data_dir, REPO),
                    "split": a.split, "folds_file": os.path.relpath(folds_path, REPO),
                    "sets": {k: v[1] for k, v in sets.items()}}, "sets": {}}
    boots = {}
    for sname, (mask, rule, outer) in sets.items():
        idx = np.flatnonzero(mask)
        # big：簇太少，退回 pair 层重采样（两种模式一致）
        use_group = (a.bootstrap == "group") and outer
        prep = (ev.prepare_group(p_camp[idx], y[idx], group_of_campaign, outer=outer) if use_group
                else ev.prepare(p_camp[idx], y[idx], outer=outer))
        info = {"n_pairs": int(len(idx)), "n_qual_campaigns": len(prep["camps"]),
                "bootstrap_used": "group" if use_group else ("pair_layer" if not outer else "two_layer"),
                "cfg": {}}
        if use_group:
            info["n_qual_groups"] = len({g for g in prep["group_of_camp"] if g is not None})
        boots[sname] = {}
        cfgs = sorted(runs)
        for cfg in cfgs:
            seeds = sorted(runs[cfg])
            per_seed, Bs, full = [], [], []
            for sd in seeds:
                dd = pair_diff(cfg, sd, rule, idx)
                if np.isnan(dd).any():
                    break
                if use_group:
                    A = ev.camp_auc_point(prep, y[idx], dd)
                    v = ev.agg_group(prep, A)
                else:
                    A = ev.camp_auc(prep, y[idx], dd)
                    v = ev.agg(prep, A)
                per_seed.append(float(v[0])); Bs.append(v[1:])
                full.append(float(wauc(y[idx], dd, np.ones((1, len(idx))))[0]))
                if sname == "main" and not use_group:
                    boots.setdefault("_campA", {})[(cfg, sd)] = A[0]
            if len(per_seed) < len(seeds) or not per_seed:
                continue
            bm = np.mean(Bs, 0)
            boots[sname][cfg] = bm
            info["cfg"][cfg] = {"camp_eq": float(np.mean(per_seed)), "seeds": per_seed, "n_seeds": len(per_seed),
                                "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                                "se": float(bm.std()), "full_auc": float(np.mean(full))}
        res["sets"][sname] = info
        print(f"[{sname}] pairs={len(idx)} camps={len(prep['camps'])} "
              f"boot={info['bootstrap_used']} cfgs={len(info['cfg'])} {time.time()-t0:.0f}s", flush=True)

    def cmp(sname, x, z, m_family=1, one_sided=False):
        bx, bz = boots[sname].get(x), boots[sname].get(z)
        if bx is None or bz is None:
            return None
        dlt = bx - bz
        pt = res["sets"][sname]["cfg"][x]["camp_eq"] - res["sets"][sname]["cfg"][z]["camp_eq"]
        se = float(dlt.std())
        if one_sided:
            p = float(min(1.0, (dlt <= 0).mean()))
        else:
            p = float(min(1.0, 2 * min((dlt <= 0).mean(), (dlt >= 0).mean())))
        return {"a": x, "b": z, "kind": "diff", "delta": pt,
                "ci95": [float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))],
                "se": se, "mde80": float(2.80 * se), "mde80_holm": float(holm_mult(m_family, one_sided) * se),
                "p": p}

    def cmp_one(sname, x, ref=0.50, m_family=1):
        bx = boots[sname].get(x)
        if bx is None:
            return None
        pt = res["sets"][sname]["cfg"][x]["camp_eq"]
        se = float(bx.std())
        p = float(min(1.0, (bx <= ref).mean()))   # 方向性：ENS > ref
        return {"a": x, "b": f">{ref:.2f}", "kind": "one_sample", "delta": pt - ref,
                "ci95": [float(np.percentile(bx, 2.5)), float(np.percentile(bx, 97.5))],
                "se": se, "mde80": float(2.80 * se), "mde80_holm": float(holm_mult(m_family, True) * se),
                "p": p}

    # 主配置解析（P0-3）
    all_cfgs = {c for s in res["sets"].values() for c in s["cfg"]}
    prim_t = a.primary
    if f"ENS_{prim_t}" not in all_cfgs and f"ENS_{PRIMARY_FALLBACK}" in all_cfgs:
        prim_t = PRIMARY_FALLBACK
    res["meta"]["primary_used"] = prim_t

    fams = collections.OrderedDict()
    fams["primary"] = [(f"ENS_{prim_t}", f"S0_{prim_t}")]
    for lab in ("ctr20", "bt", "pt"):
        for smp in ("cap", "isq"):
            t = f"{lab}_{smp}"
            lst = [(f"ENS_{t}", f"S0_{t}"), (f"I0_{t}", f"S0_{t}"), (f"S1_{t}", f"S0_{t}"),
                   (f"ENS_{t}", f"I0_{t}"), (f"ENS_{t}", f"S1_{t}")]
            fams[f"exploratory_models_{t}"] = [x for x in lst if not (x[0] == f"ENS_{prim_t}" and x[1] == f"S0_{prim_t}")]
    fams["exploratory_label_cap"] = [(f"{m}_{l}_cap", f"{m}_ctr20_cap") for m in ("I0", "S0", "S1", "ENS") for l in ("bt", "pt")]
    fams["exploratory_samp_cap_vs_isq"] = [(f"{m}_{l}_cap", f"{m}_{l}_isq") for m in ("I0", "S0", "S1", "ENS") for l in ("ctr20", "bt", "pt")]
    res["comparisons"] = {}
    for sname in sets:
        res["comparisons"][sname] = {}
        for fam, lst in fams.items():
            m_family = len(lst) + (1 if fam == "primary" else 0)   # primary 族 m=2（diff + one-sample）
            out = [c for c in (cmp(sname, x, z, m_family=m_family) for x, z in lst) if c is not None]
            if fam == "primary":
                c1 = cmp_one(sname, f"ENS_{prim_t}", 0.50, m_family=2)
                if c1 is not None:
                    out.append(c1)
            if out:
                ones = [c["kind"] == "one_sample" for c in out]
                # 同一 family 内 Holm：diff 用双侧、one-sample 用单侧（取更宽松者以外的最小校正）
                adj = holm([c["p"] for c in out])
                for c, ph in zip(out, adj):
                    c["p_holm"] = float(ph)
                    c["m_family"] = (2 if fam == "primary" else len(lst))
            res["comparisons"][sname][fam] = out
    # campaign 级 AUC 相关（main，I0 vs S1，seed 均值；仅 two_layer main 记录）
    cA = boots.get("_campA", {})
    corr = {}
    for lab in ("ctr20", "bt", "pt"):
        for smp in ("cap", "isq"):
            t = f"{lab}_{smp}"
            xi = [v for (c, s), v in cA.items() if c == f"I0_{t}"]
            xs = [v for (c, s), v in cA.items() if c == f"S1_{t}"]
            if xi and xs:
                corr[t] = float(np.corrcoef(np.mean(xi, 0), np.mean(xs, 0))[0, 1])
    res["campaign_auc_corr_I0_S1_main"] = corr
    json.dump(res, open(out_path, "w"), indent=1, ensure_ascii=False)
    # 表
    L = ["# ctr_rm_v2 eval tables", "",
         f"B={a.B}；bootstrap={a.bootstrap}；主配置（预先指定）= {prim_t}；评估标签 = ctr20 方向；"
         f"data_dir={res['meta']['data_dir']}；split={a.split}", ""]
    L.append("| cfg | " + " | ".join(f"{s} camp_eq [95%CI]" for s in sets) + " |")
    L.append("|---|" + "---|" * len(sets))
    for cfg in sorted({c for s in res["sets"].values() for c in s["cfg"]}):
        row = []
        for s in sets:
            r = res["sets"][s]["cfg"].get(cfg)
            row.append("—" if r is None else f"{r['camp_eq']:.4f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}]")
        L.append(f"| {cfg} | " + " | ".join(row) + " |")
    L += ["", "| set | n_pairs | qual campaigns | bootstrap |", "|---|---|---|---|"]
    L += [f"| {s} | {v['n_pairs']} | {v['n_qual_campaigns']} | {v['bootstrap_used']} |" for s, v in res["sets"].items()]
    for s in sets:
        L += ["", f"## comparisons: {s}", "", "| family | a − b | Δ | 95%CI | SE | MDE80 | MDE80(Holm) | p | p_holm |",
              "|---|---|---|---|---|---|---|---|---|"]
        for fam, lst in res["comparisons"][s].items():
            for c in lst:
                L.append(f"| {fam} | {c['a']} − {c['b']} | {c['delta']:+.4f} | "
                         f"[{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}] | {c['se']:.4f} | {c['mde80']:.3f} | "
                         f"{c['mde80_holm']:.3f} | {c['p']:.3f} | {c['p_holm']:.3f} |")
    L += ["", "campaign 级 AUC 相关（main，I0 vs S1）：" + json.dumps({k: round(v, 3) for k, v in corr.items()})]
    open(tables_path, "w").write("\n".join(L) + "\n")
    print("EVAL_DONE", f"{time.time()-t0:.0f}s", "->", out_path, flush=True)


if __name__ == "__main__":
    main()