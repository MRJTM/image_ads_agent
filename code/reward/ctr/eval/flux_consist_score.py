#!/usr/bin/env python3
"""任务 F 阶段 A：重训 I0（W2 配置，cv_folds_v1，L0）5 折并存 best.pt，OOF 给真实图 / 渲染图打分，算一致性指标。

训练：逐行复用 cv_image_vs_plan.py 的 I0 训练循环（同 common_rows / materialize / CFG["I0"] / 内部 val / 选 best），
  seeds 42/43/44（与 W2 相同），每折 best.pt 落 <run>/ckpt/。先核对 OOF camp_eq 与 W2 的 oof.npz 一致。
打分：把 vision_emb_l14 中被抽中 carousel 的条目替换成渲染图特征（s0 / s1），其余一切（title/query/struct、vocab）
  不变，对全部 common rows 重新 materialize（保证 vocab 与训练一致），只用 campaign 所在测试折的模型（OOF）。
  carousel 分数 = 它在本 campaign 全部 strict pair 中出现的各侧分数的均值（struct 里的日期/age 随 pair 变）；
  模型分数 = 3 个训练 seed 的均值。
  变体：real（全部真实图）、real_k（真实图截断到与渲染相同的前 k 张，k=min(n,2)）、render_s0、render_s1、render_avg。
指标：(a) campaign 内 Spearman ρ(real, render)；(b) ρ(render_s0, render_s1)；(c) 抽样 carousel 之间的 L0 pair 上
  camp_eq(render) vs camp_eq(real) 配对 bootstrap；(d) 全局均值/方差漂移；并排图 20 组。

  python flux_consist_score.py --run <run_dir> --render-npz <npz> --render-root <png_dir>
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)
from code.reward.ctr.eval import cv_image_vs_plan as W2  # noqa: E402
from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1, pairwise_loss  # noqa: E402  (W2 已把 code/reward/ctr 放进 sys.path)

SEEDS = tuple(int(x) for x in os.environ.get("FC_SEEDS", "42,43,44").split(","))  # 冒烟可改
W2_RUNS = os.path.join(REPO, "tmp/output/20261201_172851_image_vs_plan_rm_cv/runs")
REAL_IMG = os.path.join(REPO, "tmp/cache/data/images")


def new_model(X, cfg, dev):
    return CTRRewardModelV1(struct_dim=X["S"].shape[-1], vision_dim=cfg["vdim"], text_dim=cfg["tdim"],
                          vision_arch="pool", fusion="concat", adapter=cfg["adapter"],
                          use_ocr=cfg["plan"], ocr_in_dim=512, ocr_out=128, ocr_arch="pool").to(dev)


def train_i0(rows, X, cfg, dev, seed, ckpt_dir, log, batch=256, lr=1e-3, eval_every=50, ivf=0.15):
    """= cv_image_vs_plan.main 的 L0 训练循环（I0），另外保存每折 best.pt。返回 OOF s_a, s_b。"""
    gid = json.load(open(W2.FOLDS))["group_of_campaign"]
    n = len(rows)
    fold = np.array([r["_fold"] for r in rows])
    camp_s = np.array([r["campaign_id"] for r in rows])
    grp = np.array([gid[r["campaign_id"]] for r in rows])
    ytr = np.array([r["_y0"] for r in rows], np.float32)
    use = np.ones(n, bool)
    s_a = np.full(n, np.nan, np.float32); s_b = np.full(n, np.nan, np.float32)
    yt = torch.as_tensor(ytr, device=dev)
    for k in range(5):
        torch.manual_seed(seed * 100 + k); np.random.seed(seed * 100 + k); random.seed(seed * 100 + k)
        gcnt = collections.Counter(grp[(fold != k) & use])
        tr_g = sorted(gcnt)
        rng = random.Random(k); rng.shuffle(tr_g)
        tot, acc, iv_g = sum(gcnt.values()), 0, set()
        for g_ in tr_g:
            if acc >= ivf * tot:
                break
            if gcnt[g_] > ivf * tot:
                continue
            iv_g.add(g_); acc += gcnt[g_]
        is_iv = np.isin(grp, list(iv_g))
        tr = np.flatnonzero((fold != k) & use & ~is_iv)
        iv = np.flatnonzero((fold != k) & use & is_iv)
        te = np.flatnonzero(fold == k)
        model = new_model(X, cfg, dev)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        best, best_sd, best_step, step = -1.0, None, 0, 0
        tr_t = torch.as_tensor(tr, device=dev)
        for ep in range(cfg["epochs"]):
            perm = tr_t[torch.randperm(len(tr_t), device=dev)]
            for i in range(0, len(perm), batch):
                j = perm[i:i + batch]
                loss = pairwise_loss(W2.side_scores(model, X, j, 0), W2.side_scores(model, X, j, 1), yt[j], model=model)
                opt.zero_grad(); loss.backward(); opt.step(); step += 1
                if step % eval_every == 0:
                    pa, pb = W2.predict(model, X, iv)
                    ce = W2.camp_eq(ytr[iv], pa - pb, camp_s[iv])
                    if ce is not None and ce > best:
                        best, best_step = ce, step
                        best_sd = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
        model.load_state_dict(best_sd)
        torch.save({"state_dict": {k_: v.cpu() for k_, v in best_sd.items()}, "fold": k, "seed": seed,
                    "best_step": best_step, "best_iv_camp_eq": best, "cfg": cfg, "label": "L0",
                    "struct_dim": int(X["S"].shape[-1])},
                   os.path.join(ckpt_dir, f"I0_L0_s{seed}_f{k}.pt"))
        pa, pb = W2.predict(model, X, te)
        s_a[te], s_b[te] = pa, pb
        rec = {"seed": seed, "fold": k, "best_step": best_step, "best_iv_camp_eq": best,
               "test_L0_camp_eq": W2.camp_eq(ytr[te], pa - pb, camp_s[te])}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print("[fold]", rec, flush=True)
    return s_a, s_b


def load_model(path, X, cfg, dev):
    m = new_model(X, cfg, dev)
    m.load_state_dict(torch.load(path, map_location=dev)["state_dict"])
    m.eval()
    return m


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    rx, ry = W2.rankdata(x), W2.rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def dist(v):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if not len(v):
        return {}
    q = np.percentile(v, [10, 25, 50, 75, 90])
    return {"n": int(len(v)), "median": float(q[2]), "mean": float(v.mean()), "p10": float(q[0]), "p25": float(q[1]),
            "p75": float(q[3]), "p90": float(q[4]), "frac_gt0": float((v > 0).mean()), "frac_ge0.3": float((v >= 0.3).mean())}


def boot_median(v, B=2000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)])
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, len(v), (B, len(v)))], axis=1)
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--render-npz", required=True)
    ap.add_argument("--render-root", required=True)
    ap.add_argument("--n-side", type=int, default=20)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(8)
    man = json.load(open(os.path.join(a.run, "sample_manifest.json")))
    cfg = dict(W2.CFG["I0"])
    if os.environ.get("FC_EPOCHS"):  # 仅冒烟
        cfg["epochs"] = int(os.environ["FC_EPOCHS"])
    rows = W2.common_rows()
    X, vocab = W2.materialize(rows, cfg, dev)
    ckpt_dir = os.path.join(a.run, "ckpt"); os.makedirs(ckpt_dir, exist_ok=True)
    flog = open(os.path.join(a.run, "train_folds.jsonl"), "a")

    # ---- 1. 重训 I0 + 与 W2 OOF 对账
    repro = {}
    y0 = np.array([r["_y0"] for r in rows], np.float32)
    camp = np.array([r["campaign_id"] for r in rows])
    for s in SEEDS:
        if all(os.path.isfile(os.path.join(ckpt_dir, f"I0_L0_s{s}_f{k}.pt")) for k in range(5)):
            continue
        sa, sb = train_i0(rows, X, cfg, dev, s, ckpt_dir, flog)
        w2 = os.path.join(W2_RUNS, f"I0_L0_s{s}", "oof.npz")
        rec = {"ours_camp_eq": W2.camp_eq(y0, sa - sb, camp)}
        if os.path.isfile(w2):
            z = np.load(w2)
            assert (z["row"] == np.array([r["_row"] for r in rows])).all()
            rec["w2_camp_eq"] = W2.camp_eq(z["y0"], z["s_a"] - z["s_b"], z["campaign"])
            rec["corr_with_w2_oof"] = float(np.corrcoef(sa - sb, z["s_a"] - z["s_b"])[0, 1])
        repro[s] = rec
        print("[repro]", s, rec, flush=True)
    print(f"[train] done {time.time() - t0:.0f}s", flush=True)

    # ---- 2. 打分变体
    sampled = {c: x["campaign_id"] for x in man["campaigns"] for c in x["carousels"]}
    camp_fold = {x["campaign_id"]: x["fold"] for x in man["campaigns"]}
    rnpz = np.load(a.render_npz)
    real_vis = W2.load_npz(os.path.join(W2.FEED, cfg["vision"]))
    rend = {}
    for s_idx in (0, 1):
        rend[s_idx] = {c: rnpz[f"{c}__s{s_idx}"] for c in sampled if f"{c}__s{s_idx}" in rnpz.files}
    k_of = {c: len(v) for c, v in rend[0].items()}
    variants = {"real": {}, "real_k": {c: real_vis[c][:k_of[c]] for c in k_of},
                "render_s0": rend[0], "render_s1": rend[1]}
    rows_ix = np.array([i for i, r in enumerate(rows) if r["campaign_id"] in camp_fold])
    scores = {}  # variant -> {carousel: score (seed mean)}
    for vname, patch in variants.items():
        orig = {}
        for c, v in patch.items():
            orig[c] = real_vis[c]; real_vis[c] = v
        cfg_v = dict(cfg)
        npz_tmp = os.path.join(os.environ.get("FC_TMP", "/mnt/local/localcache00/flux_consist"), f"vis_{vname}.npz")
        np.savez(npz_tmp, **real_vis)
        cfg_v["vision"] = npz_tmp  # os.path.join(FEED, abs) == abs
        Xv, vocab_v = W2.materialize(rows, cfg_v, dev)
        assert vocab_v == vocab
        for c, v in orig.items():
            real_vis[c] = v
        acc = collections.defaultdict(list)
        pair_sc = np.zeros((len(SEEDS), len(rows_ix), 2), np.float32)
        for si, s in enumerate(SEEDS):
            for k in sorted(set(camp_fold.values())):
                m = load_model(os.path.join(ckpt_dir, f"I0_L0_s{s}_f{k}.pt"), Xv, cfg, dev)
                sel = np.array([j for j, i in enumerate(rows_ix) if rows[i]["_fold"] == k])
                pa, pb = W2.predict(m, Xv, rows_ix[sel])
                pair_sc[si, sel, 0], pair_sc[si, sel, 1] = pa, pb
        ps = pair_sc.mean(0)
        for j, i in enumerate(rows_ix):
            for side, sd in ((0, "a"), (1, "b")):
                c = rows[i][f"aweme_{sd}"].strip()
                if c in sampled:
                    acc[c].append((ps[j, side], pair_sc[:, j, side]))
        scores[vname] = {c: float(np.mean([x[0] for x in v])) for c, v in acc.items()}
        scores[vname + "@seed"] = {c: np.mean([x[1] for x in v], axis=0).tolist() for c, v in acc.items()}
        scores[vname + "@pairs"] = ps
        os.remove(npz_tmp)
        print(f"[score] {vname} n={len(scores[vname])} {time.time() - t0:.0f}s", flush=True)
    scores["render_avg"] = {c: (scores["render_s0"][c] + scores["render_s1"][c]) / 2
                            for c in scores["render_s0"] if c in scores["render_s1"]}

    # ---- 3. 指标
    def per_campaign(f):
        out = {}
        for x in man["campaigns"]:
            cs = [c for c in x["carousels"] if all(c in scores[v] for v in ("real", "render_s0", "render_s1"))]
            if len(cs) >= 3:
                out[x["campaign_id"]] = f(cs)
        return out

    def rho(u, v):
        return per_campaign(lambda cs: spearman([scores[u][c] for c in cs], [scores[v][c] for c in cs]))

    def rho_seed(u, s1, s2):
        return per_campaign(lambda cs: spearman([scores[u + "@seed"][c][s1] for c in cs],
                                                [scores[u + "@seed"][c][s2] for c in cs]))

    r_real_s0, r_real_s1 = rho("real", "render_s0"), rho("real", "render_s1")
    r_single = {c: np.nanmean([r_real_s0[c], r_real_s1[c]]) for c in r_real_s0}
    metrics = {
        "a_rho_real_render_single_seed": {**dist(list(r_single.values())), "ci95_median": boot_median(list(r_single.values()))},
        "a_rho_real_render_s0": dist(list(r_real_s0.values())),
        "a_rho_real_render_s1": dist(list(r_real_s1.values())),
        "a_rho_real_render_avg2": dist(list(rho("real", "render_avg").values())),
        "a_rho_realk_render_single_seed": dist([np.nanmean([a_, b_]) for a_, b_ in zip(
            rho("real_k", "render_s0").values(), rho("real_k", "render_s1").values())]),
        "ref_rho_real_realk": dist(list(rho("real", "real_k").values())),
        "b_rho_render_s0_s1": {**dist(list(rho("render_s0", "render_s1").values())),
                               "ci95_median": boot_median(list(rho("render_s0", "render_s1").values()))},
        "ref_rho_real_I0seed42_vs_43": dist(list(rho_seed("real", 0, 1).values())),
        "ref_rho_render_s0_I0seed42_vs_43": dist(list(rho_seed("render_s0", 0, 1).values())),
    }
    # 判据
    med = metrics["a_rho_real_render_single_seed"]["median"]
    verdict = "PASS" if med >= 0.3 else ("FAIL: I0 不能给 FLUX 图打分" if med < 0.15 else "UNCERTAIN")
    metrics["verdict"] = {"median_rho_real_render": med, "rule": ">=0.3 通过；<0.15 判 I0 不能给 FLUX 图打分；之间不确定",
                          "verdict": verdict}

    # (c) 抽样 carousel 之间的 L0 pair
    in_both = np.array([rows[i]["aweme_a"].strip() in sampled and rows[i]["aweme_b"].strip() in sampled
                        for i in rows_ix])
    pidx = rows_ix[in_both]
    yc = y0[pidx]; cc = camp[pidx]
    d = {v: scores[v + "@pairs"][in_both, 0] - scores[v + "@pairs"][in_both, 1]
         for v in ("real", "real_k", "render_s0", "render_s1")}
    d["render_avg"] = (d["render_s0"] + d["render_s1"]) / 2
    cres = {"n_pairs": int(len(pidx)), "n_campaigns_with_pairs": int(len(set(cc)))}
    for mp in (5, 2):
        cres[f"min{mp}"] = {v: W2.camp_eq(yc, d[v], cc, min_pairs=mp) for v in d}
    cres["pooled_auc"] = {v: W2.fast_auc(yc, d[v]) for v in d}
    # 配对 bootstrap（campaign 重采样）：camp_eq(render_s0/s1 均值) − camp_eq(real)，min_pairs=2
    uc = sorted(set(cc))
    per_c = {}
    for c in uc:
        ix = np.flatnonzero(cc == c)
        if len(ix) >= 2 and 0 < yc[ix].sum() < len(ix):
            per_c[c] = {v: W2.fast_auc(yc[ix], d[v][ix]) for v in d}
    keys = sorted(per_c)
    A = {v: np.array([per_c[c][v] for c in keys]) for v in d}
    rng = np.random.default_rng(0)
    bs = rng.integers(0, len(keys), (4000, len(keys)))
    for v in ("render_s0", "render_s1", "render_avg", "real_k"):
        diff = A[v][bs].mean(1) - A["real"][bs].mean(1)
        cres[f"delta_{v}_minus_real_min2"] = {"point": float(A[v].mean() - A["real"].mean()),
                                              "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                                              "p_two_sided": float(2 * min((diff <= 0).mean(), (diff >= 0).mean())),
                                              "n_campaigns": len(keys)}
    metrics["c_camp_eq_pairs"] = cres

    # (d) 漂移
    cs = [c for c in scores["real"] if c in scores["render_s0"] and c in scores["render_s1"]]
    R = np.array([scores["real"][c] for c in cs]); RK = np.array([scores["real_k"][c] for c in cs])
    F0 = np.array([scores["render_s0"][c] for c in cs]); F1 = np.array([scores["render_s1"][c] for c in cs])
    F = (F0 + F1) / 2
    drift = {"n_carousels": len(cs),
             "real": {"mean": float(R.mean()), "std": float(R.std())},
             "real_k": {"mean": float(RK.mean()), "std": float(RK.std())},
             "render_s0": {"mean": float(F0.mean()), "std": float(F0.std())},
             "render_s1": {"mean": float(F1.mean()), "std": float(F1.std())},
             "render_minus_real_mean_in_real_sd": float((F.mean() - R.mean()) / R.std()),
             "frac_render_gt_real": float((F > R).mean()),
             "within_campaign_sd_real": float(np.mean([np.std([scores["real"][c] for c in x["carousels"] if c in cs])
                                                       for x in man["campaigns"]])),
             "within_campaign_sd_render": float(np.mean([np.std([(scores["render_s0"][c] + scores["render_s1"][c]) / 2
                                                                 for c in x["carousels"] if c in cs])
                                                         for x in man["campaigns"]])),
             "global_pearson_real_render": float(np.corrcoef(R, F)[0, 1]),
             "global_spearman_real_render": spearman(R, F)}
    # campaign 去均值后的全局相关（只看 campaign 内）
    cm = {x["campaign_id"]: x["carousels"] for x in man["campaigns"]}
    rd, fd = [], []
    for camp_id, cl in cm.items():
        cl = [c for c in cl if c in cs]
        if len(cl) < 2:
            continue
        r_ = np.array([scores["real"][c] for c in cl]); f_ = np.array([scores["render_s0"][c] for c in cl])
        rd += list(r_ - r_.mean()); fd += list(f_ - f_.mean())
    drift["pooled_within_campaign_pearson_real_render_s0"] = float(np.corrcoef(rd, fd)[0, 1])
    metrics["d_drift"] = drift
    metrics["train_repro"] = repro
    metrics["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(metrics, open(os.path.join(a.run, "metrics.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(a.run, "carousel_scores.jsonl"), "w") as f:
        for c in sorted(sampled):
            f.write(json.dumps({"carousel_id": c, "campaign_id": sampled[c],
                                **{v: scores[v].get(c) for v in ("real", "real_k", "render_s0", "render_s1")},
                                "k": k_of.get(c)}) + "\n")
    with open(os.path.join(a.run, "campaign_rho.jsonl"), "w") as f:
        for c in r_single:
            f.write(json.dumps({"campaign_id": c, "rho_real_render_s0": r_real_s0[c], "rho_real_render_s1": r_real_s1[c],
                                "rho_single": r_single[c]}) + "\n")
    print(json.dumps({k: metrics[k] for k in ("verdict", "a_rho_real_render_single_seed", "b_rho_render_s0_s1")},
                     ensure_ascii=False, indent=1), flush=True)

    # ---- 4. 并排图
    side_by_side(a, man, scores, cs)
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


def side_by_side(a, man, scores, cs):
    from PIL import Image, ImageDraw
    out = os.path.join(a.run, "side_by_side"); os.makedirs(out, exist_ok=True)
    pick = [c for c in sorted(cs) if os.path.isfile(os.path.join(REAL_IMG, c, "0.jpg"))]
    random.Random(7).shuffle(pick)
    prompts = {}
    for j in man["jobs"]:
        prompts.setdefault((j["carousel_id"], j["seed_idx"]), j)
    H = 640
    for n, c in enumerate(pick[:a.n_side]):
        tiles = []
        real = Image.open(os.path.join(REAL_IMG, c, "0.jpg")).convert("RGB")
        tiles.append((real, f"REAL  I0={scores['real'][c]:+.3f}"))
        for s in (0, 1):
            j = prompts[(c, s)]
            p = os.path.join(a.render_root, c, f"{j['key']}_s{s}.png")
            if os.path.isfile(p):
                tiles.append((Image.open(p).convert("RGB"), f"FLUX s{s}  I0={scores[f'render_s{s}'][c]:+.3f}"))
        ims = [t.resize((max(1, int(t.width * H / t.height)), H)) for t, _ in tiles]
        W = sum(i.width for i in ims) + 10 * (len(ims) + 1)
        canvas = Image.new("RGB", (W, H + 150), "white")
        x = 10
        dr = ImageDraw.Draw(canvas)
        for im, (_, lab) in zip(ims, tiles):
            canvas.paste(im, (x, 40)); dr.text((x, 12), lab, fill="black"); x += im.width + 10
        pr = prompts[(c, 0)]["prompt"]
        lines = [pr[i:i + 150] for i in range(0, min(len(pr), 600), 150)]
        for li, ln in enumerate(lines):
            dr.text((10, H + 50 + 18 * li), ln, fill="black")
        j0 = prompts[(c, 0)]
        dr.text((10, H + 50 + 18 * len(lines)),
                f"carousel={c} campaign={j0['campaign_id']} key={j0['key']} refs={len(j0['refs'])} "
                f"(REAL = 真实图第 1 张；FLUX = 同一 prompt 的两个渲染 seed)", fill="gray")
        canvas.save(os.path.join(out, f"{n:02d}_{c}.jpg"), quality=88)


if __name__ == "__main__":
    main()
