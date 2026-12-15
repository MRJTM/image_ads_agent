#!/usr/bin/env python3
"""83 天窗口「无归因特征」基线：train/test 划分 + I0/I1/P0 训练 + camp_eq/两层 bootstrap 评估。

与 `train_ctr_rm_v4.py`（B0/B1/B2 pairwise 基线）同构（作为 83d 冻结对照组），各入口差异见 `code/reward/ctr/train/README.md`。

item 48。不使用任何归因特征（attr_tags）。

划分（无 val）：
  test  = period L 且两侧 date >= 20261116（与既有 OOT 口径一致）；
  train = 其余日期（E 期 date < 20261116），且 campaign 不在 test campaign 集合里
          （用 cv_folds_v2.json 的 campaign 口径；X 期跨时间 pair 全部落在 test 日期侧，自然剔除）。
  落盘 <data>/train_val_test/20261205_image_ctr_reward/{train_pairs.csv,test_pairs.csv,split.json,README.md}
  只放 pair/unit 的 id 与引用，不复制特征。

模型（均复用 ctr_rm_v2.CTRDataV2 的 unit/struct/词表 + ctr/model.py 的 CTRRewardModelV1）：
  I0  仅图像：vision_emb_l14(768) + L14 title/query + struct，pool、无 adapter
  I1  图像 + plan：I0 的输入 + plan_emb_E0_en(8x512) 走 use_ocr 序列分支（同 cv_image_vs_plan.py 的 I1）
  P0  仅 plan：plan_emb_E0_en 当视觉序列 + B/32 title/query + struct，adapter（同 cv_image_vs_plan.py 的 P0）
训练：ctr20 pair 上的 pairwise BCE，采样 isq（权重 ∝ 1/sqrt(n_campaign)），AdamW lr 1e-4 + cosine，
  batch 128，固定 total_steps，**无 val / 无早停**（取最后一步模型）；3 seeds。

评估：camp-eq AUC（campaign 内 pair AUC 再等权平均，≥5 pair 且两类齐全）+ 两层 bootstrap
  （外层 campaign 有放回，内层 campaign 内 pair 有放回，B=2000；实现复用 ctr_rm_v2_eval.Evaluator）。

  python3 code/reward/ctr/train/train_ctr_rm_v1_noattr.py split
  python3 code/reward/ctr/train/train_ctr_rm_v1_noattr.py train --model I0 --out <run> [--total-steps 4000]
  python3 code/reward/ctr/train/train_ctr_rm_v1_noattr.py eval --out <run> --B 2000
"""
from __future__ import annotations

import argparse
import collections
import csv
import gc
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)

from code.reward.ctr.model import ctr_rm_v2 as V2  # noqa: E402
from code.reward.ctr.eval.ctr_rm_v2_eval import Evaluator, wauc  # noqa: E402
from code.reward.ctr.data.dataset import STRUCT_DIM  # noqa: E402
from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1  # noqa: E402
from code.tools.train_config import apply_config, find_config_path, load_train_config, resolved_config_yaml  # noqa: E402

DATA = os.path.join(REPO, "tmp/benchmark/20260809_20261129_feed")
FOLDS = os.path.join(DATA, "train_val_test/20261203_image_ctr_reward/cv_folds_v2.json")
SPLIT_DIR = os.path.join(DATA, "train_val_test/20261205_image_ctr_reward")
SPLIT_DATE = 20261116
MODELS = ["I0", "I1", "P0"]
SEEDS = [42, 43, 44]


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- split
def cmd_split(a):
    pairs_path = os.path.join(DATA, "base_data/labels_v2_pairs.csv")
    units_path = os.path.join(DATA, "base_data/labels_v2_units.csv")
    with open(pairs_path, newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        fields = rd.fieldnames
    with open(units_path, newline="") as f:
        units = list(csv.DictReader(f))
    folds = json.load(open(FOLDS))
    goc = folds["group_of_campaign"]

    p_camp = np.array([r["campaign_id"] for r in rows])
    p_per = np.array([r["period"] for r in rows])
    da = np.array([int(r["date_a"]) for r in rows])
    db = np.array([int(r["date_b"]) for r in rows])
    test = (p_per == "L") & (da >= SPLIT_DATE) & (db >= SPLIT_DATE)
    test_camps = {c for c in set(p_camp[test])}
    train = (~test) & (p_per != "L") & (da < SPLIT_DATE) & (db < SPLIT_DATE) \
        & ~np.isin(p_camp, list(test_camps))
    # 泄漏诊断：整个连通分量隔离会额外剔掉多少
    test_groups = {goc[c] for c in test_camps}
    p_grp = np.array([goc.get(c, "__solo__" + c) for c in p_camp])
    train_grp_clean = train & ~np.isin(p_grp, list(test_groups))
    log(f"[split] test={int(test.sum())} train={int(train.sum())} "
        f"train(group-clean)={int(train_grp_clean.sum())}")

    os.makedirs(SPLIT_DIR, exist_ok=True)
    keep = ["campaign_id", "fold", "group", "ua", "ub", "aweme_a", "aweme_b",
            "date_a", "date_b", "is_ctr20", "y_ctr20", "bt_n", "period"]
    for name, mask in (("train_pairs.csv", train), ("test_pairs.csv", test)):
        ix = np.flatnonzero(mask)
        with open(os.path.join(SPLIT_DIR, name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pair_idx"] + keep)
            for i in ix:
                w.writerow([int(i)] + [rows[i][k] for k in keep])
    u_date = np.array([int(u["date"]) for u in units])
    u_camp = np.array([u["campaign_id"] for u in units])
    test_units = (u_date >= SPLIT_DATE) & np.isin(u_camp, list(test_camps))
    train_u = (u_date < SPLIT_DATE) & ~np.isin(u_camp, list(test_camps))
    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split_date": SPLIT_DATE,
        "rule": "test = period L & both dates >= split_date; train = other pairs with date < split_date "
                "and campaign not in test campaigns (no val)",
        "folds_file": os.path.relpath(FOLDS, REPO),
        "n_pairs_total": len(rows),
        "train_idx": np.flatnonzero(train).tolist(),
        "test_idx": np.flatnonzero(test).tolist(),
        "n_train_pairs": int(train.sum()),
        "n_train_ctr20_pairs": int(sum(1 for i in np.flatnonzero(train) if rows[i]["is_ctr20"] == "1")),
        "n_test_pairs": int(test.sum()),
        "n_test_ctr20_pairs": int(sum(1 for i in np.flatnonzero(test) if rows[i]["is_ctr20"] == "1")),
        "n_train_campaigns": len(set(p_camp[train])),
        "n_test_campaigns": len(test_camps),
        "n_train_units": int(train_u.sum()),
        "n_test_units": int(test_units.sum()),
        "leak_diag": {
            "note": "整连通分量隔离（cv_folds_v2 group_of_campaign）会把 train 缩到的 pair 数；"
                    "主划分按任务书用 campaign 口径",
            "n_train_pairs_group_clean": int(train_grp_clean.sum()),
            "n_train_pairs_in_test_groups": int(train.sum() - train_grp_clean.sum()),
            "n_test_groups": len(test_groups),
        },
    }
    json.dump(summary, open(os.path.join(SPLIT_DIR, "split.json"), "w"), ensure_ascii=False, indent=1)

    feats = sorted(d for d in os.listdir(os.path.join(DATA, "feature"))
                   if d.startswith("20261205") or d.startswith("20261204"))
    md = f"""# 20261205_image_ctr_reward — 83 天窗口无归因特征基线的 train/test 划分

本目录只放划分与引用（pair 的 id、标签、日期），**不复制任何特征**。

## 1. 划分口径（无验证集）

- **test**：`period == L` 且 pair 两侧日期都 ≥ `{SPLIT_DATE}`（20261116–20261129，最后 14 天 OOT）。
- **train**：其余 pair，要求两侧日期都 < `{SPLIT_DATE}`，且 `campaign_id` 不在 test 的 campaign 集合内
  （campaign 口径来自 `../20261203_image_ctr_reward/cv_folds_v2.json` 的 `campaign_fold` / `group_of_campaign`）。
- 跨期 `period == X` 的 pair 两侧至少有一侧在 test 日期段，全部剔除；`period == E` 中与 test campaign 重叠的 pair 也剔除。
- **没有验证集**：训练用固定步数、无早停，测试集只评一次。

## 2. 数量

| 集合 | pairs | ctr20 pairs | campaigns | units（按日期+campaign 推） |
|---|---:|---:|---:|---:|
| train | {summary['n_train_pairs']:,} | {summary['n_train_ctr20_pairs']:,} | {summary['n_train_campaigns']:,} | {summary['n_train_units']:,} |
| test  | {summary['n_test_pairs']:,} | {summary['n_test_ctr20_pairs']:,} | {summary['n_test_campaigns']:,} | {summary['n_test_units']:,} |

## 3. 泄漏说明

- 主划分按任务书用 **campaign 不重叠**。若改成「整个连通分量隔离」
  （`group_of_campaign`，连通方式 = campaign / aweme / advertiser_id / image_uri / title），
  train 会从 {summary['n_train_pairs']:,} 降到 **{summary['leak_diag']['n_train_pairs_group_clean']:,}** pairs，
  即有 {summary['leak_diag']['n_train_pairs_in_test_groups']:,} 个 train pair 与 test campaign 共享连通分量
  （同素材/同广告主/同落地页在不同 campaign 复用）。本基线主结果用 campaign 口径；如需最严格口径用 `train_pairs_group_clean`
  的索引（`split.json → leak_diag` 只记数量，索引需按同一规则重算）。
- `period == X` 的 pair 全部不进 train，避免「同一 pair 一侧在 test 日期」的未来信息。

## 4. 特征引用（不复制）

- 图像视觉：`../../feature/20261205_image_embedding_clip-L14/vision_emb_l14.npz`（768-d，按 aweme）
- 标题/query 文本：`../../feature/20261205_text_embedding_clip-L14/text_emb_l14.npz`（768-d，按 title 文本）
- plan 文本向量：`../../feature/20261205_plan_emb_e0-en_b32/plan_emb_E0_en.npz`（8×512，按 aweme）
- P0 的 B/32 标题向量：`../../feature/20261205_text_embedding_b32/text_emb_b32.npz`（512-d，按 title 文本）
- 结构化字段：`../../base_data/labels_v2_units.csv`（campaign/垂直类目/country/语言/日期等）
- 标签：`../../base_data/labels_v2_pairs.csv` 的 `is_ctr20` / `y_ctr20`
- **不使用** `20261205_attr_tags_*`（归因标签仍在跑）。

## 5. 文件

- `train_pairs.csv` / `test_pairs.csv`：`pair_idx`（指向 labels_v2_pairs.csv 行号）+ campaign/fold/group/ua/ub/aweme/date/标签/period。
- `split.json`：口径、数量、train_idx/test_idx 列表、group 泄漏诊断。
"""
    open(os.path.join(SPLIT_DIR, "README.md"), "w").write(md)
    log(f"[split] wrote {SPLIT_DIR}")
    for k in ("n_train_pairs", "n_train_ctr20_pairs", "n_test_pairs", "n_test_ctr20_pairs",
              "n_train_campaigns", "n_test_campaigns"):
        log(f"  {k} = {summary[k]:,}")
    log(f"  group-clean train pairs = {summary['leak_diag']['n_train_pairs_group_clean']:,}")


# ---------------------------------------------------------------- train
def load_split():
    s = json.load(open(os.path.join(SPLIT_DIR, "split.json")))
    return np.array(s["train_idx"], np.int64), np.array(s["test_idx"], np.int64), s


def load_plan(d, dev):
    """I1 的 plan 分支：按 aweme 建 (A, 8, 512) 张量 + mask（只读一次）。"""
    p = os.path.join(DATA, "feature/20261205_plan_emb_e0-en_b32/plan_emb_E0_en.npz")
    z = np.load(p)
    aws = sorted(d.aw_ix)
    P = np.zeros((len(aws), V2.MAXI, 512), np.float32)
    M = np.zeros((len(aws), V2.MAXI), bool)
    for a in aws:
        v = np.asarray(z[a], np.float32)[:V2.MAXI]
        P[d.aw_ix[a], :len(v)] = v
        M[d.aw_ix[a], :len(v)] = True
    z.close()
    l2 = np.linalg.norm(P, axis=-1)
    assert not (M & (l2 == 0)).any(), "plan valid_chunk 里出现零向量"
    assert not ((~M) & (l2 > 0)).any(), "plan padding 槽出现非零向量"
    return torch.tensor(P).to(dev), torch.tensor(M).to(dev)


def build_net(model, d, dropout):
    if model == "I1":
        net = CTRRewardModelV1(struct_dim=STRUCT_DIM, vision_dim=d.dim, text_dim=d.dim,
                             vision_arch="pool", fusion="concat", adapter=False,
                             use_ocr=True, ocr_in_dim=512, ocr_out=128, ocr_arch="pool")
    else:
        # P0 的架构 = ctr_rm_v2 的 S0（plan 序列 + B/32 文本 + adapter）
        net = V2.build_net("S0" if model == "P0" else model, d, dropout)
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = dropout
    return net


def unit_scores(net, d, model, uids, plan=None):
    """给一批 unit id 打分（I1 额外带 plan 序列）。"""
    aw = d.u_aw[uids]
    q = d.query.unsqueeze(0).expand(len(uids), -1)
    if model == "I1":
        return net.score(d.V[aw], d.M[aw], d.title[uids], q, d.struct[uids],
                         ocr=plan[0][aw], ocr_mask=plan[1][aw])
    return net.score(d.V[aw], d.M[aw], d.title[uids], q, d.struct[uids])


@torch.no_grad()
def score_units(net, d, model, uids_np, plan=None, bs=4096):
    net.eval()
    out = []
    t = torch.as_tensor(uids_np, device=next(net.parameters()).device)
    for i in range(0, len(t), bs):
        out.append(unit_scores(net, d, model, t[i:i + bs], plan))
    net.train()
    return torch.cat(out).cpu().numpy() if out else np.zeros(0, np.float32)


def cmd_train(a):
    dev = torch.device(a.device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA 不可用：--device cuda 需要 GPU；只跑单测请显式 --device cpu --allow-cpu")
        torch.cuda.set_device(0)
    elif dev.type == "cpu":
        if not getattr(a, "allow_cpu", False):
            raise SystemExit("--device cpu 需要同时给 --allow-cpu（训练入口禁止默认 CPU）")
        print("[WARN] 使用 CPU 训练（--allow-cpu）：仅限单测 / smoke，不能作为训练结果", flush=True)
        torch.set_num_threads(a.threads)
    else:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    train_idx, test_idx, split = load_split()
    kind = {"I0": "I0", "I1": "I0", "P0": "S0"}[a.model]   # I1 复用 I0 的图像/文本数据；P0 = S0 分支
    d = V2.CTRDataV2(kind, dev, data_dir=DATA, folds_path=FOLDS, split=SPLIT_DATE)
    plan = load_plan(d, dev) if a.model == "I1" else None
    log(f"[data] {a.model} units={d.n_units} pairs={len(d.p_camp)} plan={'yes' if plan else 'no'} "
        f"load={time.time() - t0:.0f}s")

    y20 = torch.as_tensor(d.p_y20, device=dev)
    ua = torch.as_tensor(d.p_ua, device=dev)
    ub = torch.as_tensor(d.p_ub, device=dev)
    is20 = d.p_is20

    tr_ix_all = train_idx[d.p_is20[train_idx]]
    cnt = collections.Counter(d.p_camp[tr_ix_all])
    w = np.array([1.0 / math.sqrt(cnt[c]) for c in d.p_camp[tr_ix_all]], np.float32)
    w /= w.mean()
    log(f"[train] model={a.model} train_pairs(all)={len(train_idx)} ctr20={len(tr_ix_all)} "
        f"campaigns={len(cnt)} test_pairs={len(test_idx)}")

    test_units = np.unique(np.concatenate([d.p_ua[test_idx], d.p_ub[test_idx]]))
    for seed in a.seeds:
        rd = os.path.join(a.out, "runs", f"{a.model}_ctr20_isq_s{seed}")
        if os.path.exists(os.path.join(rd, "done.json")):
            log("skip", rd)
            continue
        os.makedirs(rd, exist_ok=True)
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        rng = np.random.default_rng(seed)
        net = build_net(a.model, d, a.dropout).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
        total = a.total_steps
        warm = max(1, int(0.05 * total))
        lam = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))  # noqa: E731
        base_lrs = [g["lr"] for g in opt.param_groups]
        settings = dict(model=a.model, label="ctr20", samp="isq", total_steps=total, batch=a.batch,
                        lr=a.lr, wd=a.wd, dropout=a.dropout, seed=seed, select="final model（固定步数，无早停）",
                        n_train_pairs=int(len(train_idx)), n_train_ctr20_pairs=int(len(tr_ix_all)),
                        n_train_campaigns=len(cnt), n_test_pairs=int(len(test_idx)),
                        n_test_units=int(len(test_units)),
                        train_rule="period!=L & dates<20261116 & campaign not in test campaigns",
                        folds_file=os.path.relpath(FOLDS, REPO), data_dir=os.path.relpath(DATA, REPO),
                        vision_emb="feature/20261205_image_embedding_clip-L14/vision_emb_l14.npz" if a.model in ("I0", "I1") else None,
                        text_emb=("feature/20261205_text_embedding_clip-L14/text_emb_l14.npz" if a.model == "I0" else None),
                        plan_emb="feature/20261205_plan_emb_e0-en_b32/plan_emb_E0_en.npz" if a.model in ("I1", "P0") else None,
                        b32_text_emb="feature/20261205_text_embedding_b32/text_emb_b32.npz" if a.model == "P0" else None,
                        struct_dim=STRUCT_DIM, n_vocab={k: len(v) for k, v in d.vocab.items()},
                        vocab_source=d.vocab_source, title_emb_coverage=d.title_coverage,
                        started_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(settings, open(os.path.join(rd, "settings.json"), "w"), ensure_ascii=False, indent=1)
        mf = open(os.path.join(rd, "metrics.jsonl"), "w")
        wt = torch.as_tensor(w, device=dev)
        step, run_loss, t1 = 0, [], time.time()
        net.train()
        for ep in range(1000):
            order = rng.permutation(len(tr_ix_all))
            for s in range(0, len(order), a.batch):
                if step >= total:
                    break
                j = torch.as_tensor(tr_ix_all[order[s:s + a.batch]], device=dev)
                for g, b in zip(opt.param_groups, base_lrs):
                    g["lr"] = b * lam(step)
                logit = unit_scores(net, d, a.model, ua[j], plan) - unit_scores(net, d, a.model, ub[j], plan)
                lw = wt[order[s:s + a.batch]]
                loss = (lw * F.binary_cross_entropy_with_logits(logit, y20[j], reduction="none")).sum() / lw.sum().clamp_min(1e-6)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                step += 1
                run_loss.append(float(loss))
                if step % 100 == 0 or step == total:
                    mf.write(json.dumps({"step": step, "epoch": ep + 1, "loss": round(float(np.mean(run_loss)), 6),
                                         "lr": opt.param_groups[0]["lr"], "elapsed_s": round(time.time() - t1, 1)}) + "\n")
                    mf.flush()
                    run_loss = []
            if step >= total:
                break
        mf.close()
        sc = score_units(net, d, a.model, test_units, plan)
        np.savez(os.path.join(rd, "scores.npz"),
                 unit=test_units, score=sc.astype(np.float32),
                 ua=d.p_ua[test_idx], ub=d.p_ub[test_idx], test_pair_idx=test_idx)
        torch.save({"model": net.state_dict(), "model_kind": a.model, "struct_dim": STRUCT_DIM,
                    "dim": d.dim, "vocab": d.vocab, "cat_fields": d.cat_fields, "settings": settings},
                   os.path.join(rd, "best.pt"))
        secs = round(time.time() - t1, 1)
        json.dump({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": step, "secs": secs,
                   "secs_per_step": round(secs / max(1, step), 4)},
                  open(os.path.join(rd, "done.json"), "w"))
        log(f"[run] {a.model} s{seed} steps={step} secs={secs} ({secs / max(1, step):.3f}s/step)")
        del net, opt
        gc.collect()


# ---------------------------------------------------------------- eval
def cmd_eval(a):
    train_idx, test_idx, split = load_split()
    pairs = os.path.join(DATA, "base_data/labels_v2_pairs.csv")
    with open(pairs, newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
    is20 = np.array([rows[i]["is_ctr20"] == "1" for i in test_idx])
    y = np.array([rows[i]["y_ctr20"] == "1" for i in test_idx], bool)   # wauc 需要 bool（~ys）
    camp = np.array([rows[i]["campaign_id"] for i in test_idx])
    y, camp = y[is20], camp[is20]
    n_pairs = int(is20.sum())
    n_camp_all = len(set(camp))
    log(f"[eval] test pairs={len(test_idx)} ctr20={n_pairs} campaigns(all)={n_camp_all}")

    prep = Evaluator(a.B, seed=0).prepare(camp, y, outer=True)
    n_elig = len(prep["camps"])
    log(f"[eval] camp_eq eligible campaigns={n_elig} (>=5 pairs, both classes)")

    def run_scores(model, seed):
        p = os.path.join(a.out, "runs", f"{model}_ctr20_isq_s{seed}", "scores.npz")
        z = np.load(p)
        # 分数按 unit 存的：映射回 test pair 两侧
        sc = np.full(int(z["unit"].max()) + 1, np.nan, np.float32)
        sc[z["unit"]] = z["score"]
        assert np.array_equal(z["test_pair_idx"], test_idx)
        d = sc[z["ua"]] - sc[z["ub"]]
        del z
        return d[is20].astype(np.float64)

    res = collections.defaultdict(dict)
    diffs = collections.defaultdict(dict)
    arch_check = {}
    for model in a.models:
        bp = os.path.join(a.out, "runs", f"{model}_ctr20_isq_s{a.seeds[0]}", "best.pt")
        if not os.path.exists(bp):
            continue
        sd = torch.load(bp, map_location="cpu")["model"]
        keys = list(sd)
        arch_check[model] = {"has_adapter": any(k.startswith("adapter.") for k in keys),
                             "has_ocr_enc": any(k.startswith("ocr_enc.") for k in keys)}
    exp = {"I0": (False, False), "I1": (False, True), "P0": (True, False)}
    for m, (ea, eo) in exp.items():
        if m in arch_check:
            got = arch_check[m]
            ok = (got["has_adapter"] == ea) and (got["has_ocr_enc"] == eo)
            log(f"[arch] {m} adapter={got['has_adapter']} ocr_enc={got['has_ocr_enc']} expected=({ea},{eo}) {'OK' if ok else 'MISMATCH'}")
    for model in a.models:
        for seed in a.seeds:
            p = os.path.join(a.out, "runs", f"{model}_ctr20_isq_s{seed}", "scores.npz")
            if not os.path.exists(p):
                log(f"WARN missing {p}")
                continue
            d = run_scores(model, seed)
            A = Evaluator.camp_auc(prep, y, d)
            agg = Evaluator.agg(prep, A)
            ci = np.nanpercentile(agg[1:], [2.5, 97.5])
            diffs[model][seed] = d
            res[model][seed] = {"camp_eq": float(agg[0]), "ci95": [float(ci[0]), float(ci[1])],
                                "pair_auc": float(wauc(y, d, np.ones((1, len(d))))[0])}
            log(f"[{model} s{seed}] camp_eq={agg[0]:.4f} [{ci[0]:.4f},{ci[1]:.4f}] "
                f"pair_auc={res[model][seed]['pair_auc']:.4f}")
    # 3 seed 均值 + 两层 bootstrap CI（对 seed 平均后的 pair 分数做同一套重采样）
    summary = {}
    ens_agg = {}
    for model, per in diffs.items():
        seeds = sorted(per)
        if not seeds:
            continue
        dm = np.mean([per[s] for s in seeds], 0)
        A = Evaluator.camp_auc(prep, y, dm)
        agg = Evaluator.agg(prep, A)
        ci = np.nanpercentile(agg[1:], [2.5, 97.5])
        mean_pt = float(np.mean([res[model][s]["camp_eq"] for s in seeds]))
        lo_i = min(res[model][s]["ci95"][0] for s in seeds)
        hi_i = max(res[model][s]["ci95"][1] for s in seeds)
        summary[model] = {"camp_eq_seed_mean": mean_pt,
                          "camp_eq_seed_vals": [res[model][s]["camp_eq"] for s in seeds],
                          "ci95_ensemble_scores": [float(ci[0]), float(ci[1])],
                          "ci95_seed_range": [lo_i, hi_i],
                          "pair_auc_seed_mean": float(np.mean([res[model][s]["pair_auc"] for s in seeds])),
                          "per_seed": res[model]}
        ens_agg[model] = agg
        log(f"[{model}] seed-mean camp_eq={mean_pt:.4f} CI(ensemble)={ci[0]:.4f},{ci[1]:.4f}")

    # 配对 Δ（同一套双层重采样）：点 = 3-seed 均值差，CI = 逐 bootstrap 行差值分位
    deltas = {}
    for x, y_ in (("I1", "I0"), ("I1", "P0"), ("I0", "P0")):
        if x in ens_agg and y_ in ens_agg:
            dd = ens_agg[x] - ens_agg[y_]
            ci = np.nanpercentile(dd[1:], [2.5, 97.5])
            pt = summary[x]["camp_eq_seed_mean"] - summary[y_]["camp_eq_seed_mean"]
            p_two = 2 * min((dd[1:] <= 0).mean(), (dd[1:] >= 0).mean())
            deltas[f"{x}-{y_}"] = {"delta": float(pt), "ci95": [float(ci[0]), float(ci[1])],
                                   "p_two_sided": float(p_two)}
            log(f"[delta] {x}-{y_} = {pt:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] p={p_two:.3f}")

    out = {"B": a.B, "n_test_pairs": len(test_idx), "deltas": deltas, "n_test_ctr20_pairs": n_pairs,
           "n_test_campaigns": n_camp_all, "n_camp_eq_eligible": n_elig, "arch_check": arch_check,
           "metric": "camp-eq AUC: mean over campaigns of within-campaign pair AUC "
                     "(>=5 ctr20 pairs & both classes); two-layer bootstrap B=2000",
           "models": summary}
    json.dump(out, open(os.path.join(a.out, "eval.json"), "w"), ensure_ascii=False, indent=1)

    names = {"I0": "img-only", "I1": "both", "P0": "plan-only"}
    md = ["# 83d 无归因特征基线 — test 结果（camp-eq AUC，3 seeds）", "",
          f"- test：period L & 两侧 ≥{SPLIT_DATE}，**{len(test_idx):,} pairs**（ctr20 **{n_pairs:,}**），"
          f"{n_camp_all:,} campaigns；camp-eq 有效 campaign **{n_elig:,}**（≥5 pair 且两类齐全）。",
          f"- 两层 bootstrap：外层 campaign、内层 campaign 内 pair，均放回，B={a.B}；"
          "3-seed 点为各 seed camp_eq 的均值，CI 由 seed 平均分数在同一套重采样上计算。", "",
          "| 模式 | 模型 | camp_eq（3-seed 均值） | 95% CI | 单 seed 范围 | pair AUC |",
          "|---|---|---:|---|---|---:|"]
    for m in models_order(a.models):
        if m not in summary:
            continue
        s = summary[m]
        md.append(f"| {names[m]} | {m} | **{s['camp_eq_seed_mean']:.4f}** | "
                  f"[{s['ci95_ensemble_scores'][0]:.4f}, {s['ci95_ensemble_scores'][1]:.4f}] | "
                  f"{min(s['camp_eq_seed_vals']):.4f}–{max(s['camp_eq_seed_vals']):.4f} | "
                  f"{s['pair_auc_seed_mean']:.4f} |")
    md += ["", "## 每 seed", "", "| 模型 | seed | camp_eq | 95% CI | pair AUC |", "|---|---:|---:|---|---:|"]
    for m in models_order(a.models):
        for s, r in sorted(res.get(m, {}).items()):
            md.append(f"| {m} | {s} | {r['camp_eq']:.4f} | [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | {r['pair_auc']:.4f} |")
    if deltas:
        md += ["", "## 配对 Δ（同套两层 bootstrap）", "",
               "| 比较 | Δ camp_eq | 95% CI | 双侧 p（bootstrap） |", "|---|---:|---|---:|"]
        for k, v in deltas.items():
            md.append(f"| {k} | {v['delta']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p_two_sided']:.3f} |")
    md.append("")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(md))
    log(f"[eval] wrote {os.path.join(a.out, 'report.md')}")


def models_order(ms):
    return [m for m in MODELS if m in ms]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="", help="训练配置：code/reward/ctr/config/<模型名>_<配置名>.yaml；命令行上另给的参数覆盖它")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.set_defaults(func=cmd_split)
    t = sub.add_parser("train")
    t.add_argument("--model", choices=MODELS, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    t.add_argument("--total-steps", type=int, default=4000)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--wd", type=float, default=0.1)
    t.add_argument("--dropout", type=float, default=0.3)
    t.add_argument("--threads", type=int, default=32)
    t.add_argument("--device", default="cuda", help="cuda（默认）/ cpu（必须同时给 --allow-cpu）")
    t.add_argument("--allow-cpu", action="store_true",
                   help="显式允许 CPU（仅限单测 / smoke）；训练入口禁止默认 CPU")
    t.set_defaults(func=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--out", required=True)
    e.add_argument("--B", type=int, default=2000)
    e.add_argument("--models", nargs="+", default=MODELS)
    e.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    e.set_defaults(func=cmd_eval)
    cfg_path = find_config_path()
    cfg = load_train_config(cfg_path) if cfg_path else {}
    apply_config(cfg, ap, s, t, e, source=cfg_path or "")
    a = ap.parse_args()
    if cfg and a.cmd == "train":
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "config_resolved.yaml"), "w", encoding="utf-8") as f:
            f.write(resolved_config_yaml(cfg, a))
    a.func(a)


if __name__ == "__main__":
    main()