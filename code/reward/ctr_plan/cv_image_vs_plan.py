#!/usr/bin/env python3
"""W2：image-CTR RM 与 plan RM 同口径 K 折交叉拟合（cv_folds_v1.json + labels_l1.csv）。

模型：
  I0  图像版（full_v1 结构：pool、无 adapter）：vision_emb_l14(768) + text_emb_l14 title/query + struct
  I1  I0 + 同 carousel 英文 plan 分支（plan_emb_E0_en，CLIP-B/32 chunk，512）——复用 CTRRewardModel 的
      use_ocr 序列分支（ocr_in_dim=512, ocr_arch=pool, ocr_out=128），即多一路 attention-pool 拼进融合向量
  P0  英文 plan RM（EN-E0 配置：plan_emb_E0_en 当视觉序列，B/32 text_emb 512，adapter）
pair 全集：labels_l1.csv（= plan_pairs/pairs_ctr20.csv 逐行），只用 strict_ok=1，且两侧同时有
  vision_emb_l14 与 plan_emb_E0_en（三模型完全同一批 pair）。
每折：训练 = 其他 4 折，内部按 group（连通分量）切 15% 做早停（seed=fold，与训练 seed 无关），
  每 eval_every 步按内部 val 的 camp_eq 选 best；测试折对全部 strict pair 打分（L0/L1 都评）。
标签：L0 = y_l0（ctr20）；L1 = keep_l1 子集上的 y_l1。

  python cv_image_vs_plan.py --model I0 --label L0 --seed 42 --out-dir <exp>/runs
产物：<out-dir>/<model>_<label>_s<seed>/{oof.npz, folds.jsonl, settings.json, done.json}
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ctr"))
import dataset as D  # noqa: E402
from model import CTRRewardModel, pairwise_loss  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
FEED = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
CACHE = os.path.join(REPO, "tmp/cache/data")
PAIRS = os.path.join(FEED, "plan_pairs/pairs_ctr20.csv")
LABELS = os.path.join(FEED, "labels_l1.csv")
FOLDS = os.path.join(FEED, "cv_folds_v1.json")

CFG = {
    "I0": dict(vision="embedding/vision_emb_l14.npz", vdim=768, text=("embedding/text_emb_l14.npz", FEED), tdim=768,
               adapter=False, plan=False, epochs=8),
    "I1": dict(vision="embedding/vision_emb_l14.npz", vdim=768, text=("embedding/text_emb_l14.npz", FEED), tdim=768,
               adapter=False, plan=True, epochs=8),
    "P0": dict(vision="plan_emb_E0_en.npz", vdim=512, text=("text_emb.npz", CACHE), tdim=512,
               adapter=True, plan=False, epochs=6),
}
PLAN_NPZ = "plan_emb_E0_en.npz"


def load_npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def rankdata(s):
    """平均秩（并列取均值），等价 scipy.stats.rankdata(method='average')；venv 里没有 scipy。"""
    s = np.asarray(s, np.float64)
    ss = np.sort(s)
    return (np.searchsorted(ss, s, "left") + np.searchsorted(ss, s, "right") + 1) / 2.0


def fast_auc(y, s):
    y = np.asarray(y) > 0.5
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def camp_eq(y, s, camp, min_pairs=5):
    vals = []
    order = np.argsort(camp, kind="stable")
    cs = camp[order]
    cuts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1], True])
    for i in range(len(cuts) - 1):
        ix = order[cuts[i]:cuts[i + 1]]
        if len(ix) >= min_pairs and 0 < y[ix].sum() < len(ix):
            vals.append(fast_auc(y[ix], s[ix]))
    return float(np.mean(vals)) if vals else None


def common_rows():
    """读 pairs_ctr20 + labels_l1（逐行对齐校验），返回 strict 且三种特征齐全的行。"""
    rows = list(csv.DictReader(open(PAIRS, encoding="utf-8-sig")))
    lab = list(csv.DictReader(open(LABELS, encoding="utf-8-sig")))
    assert len(rows) == len(lab), (len(rows), len(lab))
    vk = set(np.load(os.path.join(FEED, "embedding/vision_emb_l14.npz")).files)
    pk = set(np.load(os.path.join(FEED, PLAN_NPZ)).files)
    out = []
    for i, (r, l) in enumerate(zip(rows, lab)):
        a, b = r["aweme_a"].strip(), r["aweme_b"].strip()
        assert (l["campaign_id"], l["aweme_a"], l["aweme_b"]) == (r["campaign_id"], a, b), i
        if not int(l["strict_ok"]):
            continue
        if not (a in vk and b in vk and a in pk and b in pk):
            continue
        r = dict(r)
        r["_row"] = i
        r["_fold"] = int(l["fold"]); r["_y0"] = int(l["y_l0"])
        r["_keep1"] = int(l["keep_l1"]); r["_y1"] = int(l["y_l1"])
        out.append(r)
    return out


def materialize(rows, cfg, device):
    """把每条 pair 两侧的输入堆成张量（视觉/plan 按 aweme 去重成表）。"""
    vis = load_npz(os.path.join(FEED, cfg["vision"]))
    txt = load_npz(os.path.join(cfg["text"][1], cfg["text"][0]))
    vocab = D.build_vocab(rows)
    D.MIN_REL_DIFF = 0.0  # 行已是 ctr20；这里只取特征，不再按标签过滤
    ds = D.PairDataset([], vis, txt, vocab)  # 空壳，借用 _side
    ds.vision_emb, ds.text_emb, ds.vocab = vis, txt, vocab
    ds.image_stats = ds.ocr_stats = ds.text_layout = ds.ocr_seq_emb = ds.ocr_seq_stats = None
    ds.ocr_dim = 0
    aw_ix, V, Mk = {}, [], []
    plan = load_npz(os.path.join(FEED, PLAN_NPZ)) if cfg["plan"] else None
    P, PM = [], []
    side_ix, T, Q, S = [], [], [], []
    for r in rows:
        for s in ("a", "b"):
            aw = r[f"aweme_{s}"].strip()
            v, m, t, q, st, _o, _om = ds._side(r, s)
            if aw not in aw_ix:
                aw_ix[aw] = len(V); V.append(v); Mk.append(m)
                if plan is not None:
                    pv = np.asarray(plan[aw], np.float32)[:D.MAX_IMAGES]
                    pp = np.zeros((D.MAX_IMAGES, pv.shape[1]), np.float32); pp[:len(pv)] = pv
                    pm = np.zeros(D.MAX_IMAGES, bool); pm[:len(pv)] = True
                    P.append(pp); PM.append(pm)
            side_ix.append(aw_ix[aw]); T.append(t); Q.append(q); S.append(st)
    g = lambda x, dt=torch.float32: torch.as_tensor(np.stack(x), dtype=dt, device=device)  # noqa: E731
    X = {"V": g(V), "M": g(Mk, torch.bool), "ix": torch.as_tensor(side_ix, device=device).view(-1, 2),
         "T": g(T).view(len(rows), 2, -1), "Q": g(Q).view(len(rows), 2, -1), "S": g(S).view(len(rows), 2, -1)}
    if plan is not None:
        X["P"] = g(P); X["PM"] = g(PM, torch.bool)
    return X, vocab


def side_scores(model, X, idx, side):
    ix = X["ix"][idx, side]
    kw = {}
    if "P" in X:
        kw = dict(ocr=X["P"][ix], ocr_mask=X["PM"][ix])
    return model.score(X["V"][ix], X["M"][ix], X["T"][idx, side], X["Q"][idx, side], X["S"][idx, side], **kw)


@torch.no_grad()
def predict(model, X, idx, bs=4096):
    model.eval()
    sa, sb = [], []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        sa.append(side_scores(model, X, j, 0)); sb.append(side_scores(model, X, j, 1))
    model.train()
    return torch.cat(sa).cpu().numpy(), torch.cat(sb).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CFG), required=True)
    ap.add_argument("--label", choices=["L0", "L1"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--internal-val-frac", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=0, help="0 = 用 CFG 里的默认")
    a = ap.parse_args()
    cfg = dict(CFG[a.model])
    if a.epochs:
        cfg["epochs"] = a.epochs
    run = os.path.join(a.out_dir, f"{a.model}_{a.label}_s{a.seed}")
    if os.path.exists(os.path.join(run, "done.json")):
        print("skip", run); return
    os.makedirs(run, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(8)
    t0 = time.time()
    rows = common_rows()
    folds_meta = json.load(open(FOLDS))
    gid = folds_meta["group_of_campaign"]
    X, vocab = materialize(rows, cfg, dev)
    n = len(rows)
    fold = np.array([r["_fold"] for r in rows])
    camp_s = np.array([r["campaign_id"] for r in rows])
    grp = np.array([gid[r["campaign_id"]] for r in rows])
    y0 = np.array([r["_y0"] for r in rows], np.float32)
    keep1 = np.array([r["_keep1"] for r in rows], bool)
    y1 = np.array([r["_y1"] for r in rows], np.float32)
    ytr, use = (y0, np.ones(n, bool)) if a.label == "L0" else (y1, keep1)
    print(f"[data] {a.model} {a.label} s{a.seed} pairs={n} use={use.sum()} materialize {time.time()-t0:.0f}s", flush=True)
    settings = {"model": a.model, "label": a.label, "seed": a.seed, "cfg": cfg, "n_pairs_strict_common": n,
                "n_train_label_pairs": int(use.sum()), "batch": a.batch, "lr": a.lr, "eval_every": a.eval_every,
                "internal_val_frac": a.internal_val_frac, "internal_val": "按 group（连通分量）打乱累加到 ≥15% 训练 pair（跳过单个 >15% 的 group），seed=fold",
                "select": "internal val camp_eq (min 5 pairs)", "folds_file": os.path.relpath(FOLDS, REPO),
                "labels_file": os.path.relpath(LABELS, REPO), "folds_meta": folds_meta["meta"]}
    json.dump(settings, open(os.path.join(run, "settings.json"), "w"), ensure_ascii=False, indent=1)

    s_a = np.full(n, np.nan, np.float32); s_b = np.full(n, np.nan, np.float32)
    flog = open(os.path.join(run, "folds.jsonl"), "w")
    yt = torch.as_tensor(ytr, device=dev)
    for k in [int(x) for x in a.folds.split(",")]:
        torch.manual_seed(a.seed * 100 + k); np.random.seed(a.seed * 100 + k); random.seed(a.seed * 100 + k)
        # 内部 val：训练折的 group 打乱后累加到 ≥15% 训练 pair（跳过单个就超 15% 的巨型 group）
        gcnt = collections.Counter(grp[(fold != k) & use])
        tr_g = sorted(gcnt)
        rng = random.Random(k); rng.shuffle(tr_g)
        tot, acc, iv_g = sum(gcnt.values()), 0, set()
        for g_ in tr_g:
            if acc >= a.internal_val_frac * tot:
                break
            if gcnt[g_] > a.internal_val_frac * tot:
                continue
            iv_g.add(g_); acc += gcnt[g_]
        is_iv = np.isin(grp, list(iv_g))
        tr = np.flatnonzero((fold != k) & use & ~is_iv)
        iv = np.flatnonzero((fold != k) & use & is_iv)
        te = np.flatnonzero(fold == k)
        model = CTRRewardModel(struct_dim=X["S"].shape[-1], vision_dim=cfg["vdim"], text_dim=cfg["tdim"],
                               vision_arch="pool", fusion="concat", adapter=cfg["adapter"],
                               use_ocr=cfg["plan"], ocr_in_dim=512, ocr_out=128, ocr_arch="pool").to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        best, best_sd, best_step, step, hist = -1.0, None, 0, 0, []
        tr_t = torch.as_tensor(tr, device=dev)
        for ep in range(cfg["epochs"]):
            perm = tr_t[torch.randperm(len(tr_t), device=dev)]
            for i in range(0, len(perm), a.batch):
                j = perm[i:i + a.batch]
                loss = pairwise_loss(side_scores(model, X, j, 0), side_scores(model, X, j, 1), yt[j], model=model)
                opt.zero_grad(); loss.backward(); opt.step(); step += 1
                if step % a.eval_every == 0:
                    pa, pb = predict(model, X, iv)
                    ce = camp_eq(ytr[iv], pa - pb, camp_s[iv])
                    hist.append((step, ce))
                    if ce is not None and ce > best:
                        best, best_step = ce, step
                        best_sd = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
        if best_sd is not None:
            model.load_state_dict(best_sd)
        pa, pb = predict(model, X, te)
        s_a[te], s_b[te] = pa, pb
        d = pa - pb
        rec = {"fold": k, "n_train": len(tr), "n_iv": len(iv), "n_test": len(te), "iv_groups": len(iv_g),
               "steps": step, "best_step": best_step, "best_iv_camp_eq": best,
               "test_L0_auc": fast_auc(y0[te], d), "test_L0_camp_eq": camp_eq(y0[te], d, camp_s[te]),
               "test_L1_auc": fast_auc(y1[te][keep1[te]], d[keep1[te]]), "elapsed_s": round(time.time() - t0, 1)}
        flog.write(json.dumps(rec) + "\n"); flog.flush()
        print("[fold]", json.dumps(rec), flush=True)
    np.savez(os.path.join(run, "oof.npz"), row=np.array([r["_row"] for r in rows]), s_a=s_a, s_b=s_b,
             fold=fold, y0=y0, y1=y1, keep1=keep1, campaign=camp_s,
             aweme_a=np.array([r["aweme_a"].strip() for r in rows]),
             aweme_b=np.array([r["aweme_b"].strip() for r in rows]))
    json.dump({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - t0, 1)},
              open(os.path.join(run, "done.json"), "w"))


if __name__ == "__main__":
    main()
