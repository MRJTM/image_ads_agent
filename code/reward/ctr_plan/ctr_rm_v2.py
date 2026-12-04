#!/usr/bin/env python3
"""任务 D：CTR RM v2 训练（新采样 × 新标签 × 新折），I0 / S0 / S1_clip 统一框架。

数据：tmp/benchmark/.../labels_v2_pairs.csv、labels_v2_units.csv、cv_folds_v2.json（make_labels_folds_v2.py 生成）。
每个 carousel 观测（unit = campaign×aweme×date）由 f(x) 打分；模型只看 carousel 特征 + struct：
  I0      vision_emb_l14（≤8×768）+ text_emb_l14 title/[FEED] + struct → CTRRewardModel(pool)
  S0      plan_emb_E0_en（≤8×512）+ B/32 title + struct → CTRRewardModel(adapter)
  S1      CLIP-B/32 pooled：[plan; mean prompts; title; query; struct] → S1Pooled
标签：
  ctr20   is_ctr20 pair，BCE(f_a − f_b, y_ctr20)                                     （对照）
  bt      全部 pair，权重 bt_n=c_a+c_b：BCE(f_a − f_b + log(s_a/s_b), c_a/(c_a+c_b))      （条件二项 / BT，FE 差分消掉）
  pt      units：click ~ Binomial(show, σ(α_campaign + f))，α 显式 campaign 固定效应（训练 campaign）
采样：cap = 每 epoch 每 campaign ≤200（pair 或 unit）；isq = 全部样本，权重 ∝ 1/√n_campaign（均值 1）。
split：f0..f4（小 campaign 5 折，训练 = 其他所有折含 B）、B（3 个巨型 campaign 所在分量，训练 = 全部小折）、
  OOT（训练 = period E 的 pair / date<1024 的 unit，全部折；测试 = date≥1024 的 unit）。
超参：AdamW lr 1e-4 + cosine（5% warmup），wd 0.1，dropout 0.3，3 epoch（或 --total-steps 固定步数），
  batch 128，固定训练预算取最终模型（无早停）。
产物：<exp>/runs/<model>_<label>_<samp>/<split>_s<seed>/{settings.json, metrics.jsonl, best.pt, scores.npz, done.json}
  scores.npz：unit（测试 unit id）、score。
  best.pt：state_dict + model_kind + dim + struct_dim + **vocab / cat_fields / vocab_source**（P0-4）。

修复项（review §5）：
  P0-3 主配置 = ctr20_isq；--total-steps 让 scheduler / 循环 /「早停预算」统一按步数；
       --bt-weight {raw,log1p,norm}（默认 log1p）写进 settings。
       raw   : w = bt_n = c_a + c_b（线性，大样本对主导）
       log1p : w = log1p(bt_n)（压缩长尾；默认）
       norm  : w = bt_n / Σ_campaign bt_n（每个 campaign 的 BT 权重总和归一，消除大 campaign 权重主导）
       ctr20 / pt 的损失完全不变。
  P0-4 词表与字段顺序随 best.pt 持久化，下次（或 --vocab-from 指定）自动复用；
       词表/字段顺序不一致 → 直接拒绝，除非 --allow-vocab-mismatch；
       B/32 title 路径改为 --title-emb；title 回退 [FEED] 比例 >5% 时大声 WARN 并给精确覆盖率。
  P2-1 --data-dir / --split / --folds 全部可配，默认值 = 旧窗口，保证无参数时行为不变。

  CUDA_VISIBLE_DEVICES=6 python ctr_rm_v2.py --model I0 --label bt --samp cap --exp <outputs/..._ctr_rm_data_label_v2>
  python ctr_rm_v2.py --model I0 --label ctr20 --samp isq --splits f0 --seeds 42 --total-steps 2 \
      --device cpu --exp <exp> --data-dir <data> --split 20261116 --folds <data>/cv_folds_v3.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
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
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ctr"))
sys.path.insert(0, HERE)
from dataset import CAT_FIELDS, STRUCT_DIM, _date_ord  # noqa: E402
from model import CTRRewardModel  # noqa: E402
from plan_rm_xattn import S1Pooled  # noqa: E402

FEED = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
PAIRS = os.path.join(FEED, "labels_v2_pairs.csv")
UNITS = os.path.join(FEED, "labels_v2_units.csv")
FOLDS = os.path.join(FEED, "cv_folds_v2.json")
FEATS = os.environ.get("S1_FEATS", os.path.join(REPO, "tmp/ctr_rm_v2/feats_clip"))
SPLIT = 20261024
CAP = 200
MAXI = 8
SPLITS = ["f0", "f1", "f2", "f3", "f4", "B", "OOT"]
TITLE_EMB_B32 = os.path.join(REPO, "tmp/cache/data/text_emb.npz")   # S0/B-32 旧默认路径


def load_npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def norm_bt_weights(btn, camps, mode):
    """BT pair 权重（P0-3）。损失按 w.sum() 归一，故只有相对权重有意义。"""
    btn = np.asarray(btn, np.float64)
    if mode == "raw":
        w = btn.copy()
    elif mode == "norm":
        by = collections.defaultdict(float)
        for c, v in zip(camps, btn):
            by[c] += float(v)
        w = np.array([v / max(1e-9, by[c]) for c, v in zip(camps, btn)], np.float64)
    else:  # log1p
        w = np.log1p(btn)
    return np.asarray(w, np.float32)


class Data:
    def __init__(self, model, dev, data_dir=FEED, folds_path=None, title_emb=None,
                 vocab=None, allow_vocab_mismatch=False, split=SPLIT):
        self.model, self.dev = model, dev
        self.data_dir = data_dir
        self.folds_path = folds_path or os.path.join(data_dir, "cv_folds_v2.json")
        self.split = int(split)
        units = list(csv.DictReader(open(os.path.join(data_dir, "labels_v2_units.csv"))))
        pairs = list(csv.DictReader(open(os.path.join(data_dir, "labels_v2_pairs.csv"))))
        self.n_units = len(units)
        assert all(int(u["unit"]) == i for i, u in enumerate(units))
        self.u_camp = np.array([u["campaign_id"] for u in units])
        self.u_fold = np.array([u["fold"] for u in units])
        self.u_date = np.array([int(u["date"]) for u in units])
        self.u_show = np.array([float(u["show"]) for u in units], np.float32)
        self.u_click = np.array([float(u["click"]) for u in units], np.float32)
        aws = sorted({u["aweme"] for u in units})
        self.aw_ix = {a: i for i, a in enumerate(aws)}
        self.u_aw = torch.tensor([self.aw_ix[u["aweme"]] for u in units], device=dev)
        P = {k: np.array([p[k] for p in pairs]) for k in ("campaign_id", "fold", "period")}
        self.p_camp, self.p_fold, self.p_period = P["campaign_id"], P["fold"], P["period"]
        self.p_ua = np.array([int(p["ua"]) for p in pairs])
        self.p_ub = np.array([int(p["ub"]) for p in pairs])
        self.p_is20 = np.array([p["is_ctr20"] == "1" for p in pairs])
        self.p_y20 = np.array([float(p["y_ctr20"]) for p in pairs], np.float32)
        self.p_btn = np.array([float(p["bt_n"]) for p in pairs], np.float32)
        self.p_btt = np.array([float(p["bt_t"]) for p in pairs], np.float32)
        self.p_lsr = np.array([float(p["log_show_ratio"]) for p in pairs], np.float32)
        # struct（unit 级）：词表与字段顺序随 best.pt 持久化/复用（P0-4）
        self.cat_fields = [name for name, _ in CAT_FIELDS]
        fresh = {}
        for name in self.cat_fields:
            c = collections.Counter((u.get(name) or "__MISSING__").strip() for u in units)
            fresh[name] = {k: i + 1 for i, (k, n) in enumerate(c.most_common()) if n >= 5}
        self.vocab, self.vocab_source = self._resolve_vocab(fresh, vocab, allow_vocab_mismatch)
        st = np.zeros((len(units), STRUCT_DIM), np.float32)
        for i, u in enumerate(units):
            o = 0
            for name, dim in CAT_FIELDS:
                st[i, o + self.vocab[name].get((u.get(name) or "__MISSING__").strip(), 0) % dim] = 1.0
                o += dim
            d0, d1 = _date_ord(u["date"]), _date_ord(u.get("creative_create_date"))
            age = max(0, d0 - d1) if d0 and d1 else 0
            st[i, o + 1] = min(1.0, np.log1p(age) / np.log1p(90))
        titles = [(u.get("title") or "").strip() or "[FEED]" for u in units]
        self.title_coverage = None
        if model in ("I0", "S0"):
            vis = load_npz(os.path.join(data_dir, "embedding/vision_emb_l14.npz" if model == "I0" else "plan_emb_E0_en.npz"))
            dim = 768 if model == "I0" else 512
            V = np.zeros((len(aws), MAXI, dim), np.float32)
            M = np.zeros((len(aws), MAXI), bool)
            for i, a in enumerate(aws):
                v = np.asarray(vis[a], np.float32)[:MAXI]
                V[i, :len(v)] = v
                M[i, :len(v)] = True
            te_path = title_emb or (os.path.join(data_dir, "embedding/text_emb_l14.npz") if model == "I0"
                                    else TITLE_EMB_B32)
            te = load_npz(te_path)
            feed = te["[FEED]"].astype(np.float32)
            miss = sum(1 for t in titles if t not in te)
            self.title_coverage = 1.0 - miss / max(1, len(titles))
            self.title_emb_path = te_path
            if miss / max(1, len(titles)) > 0.05:
                print(f"WARN [title-emb] {te_path} 覆盖率仅 {self.title_coverage:.2%}："
                      f"{miss}/{len(titles)} 个 unit 的 title 缺失 → 回退 [FEED]（阈值 5%）", flush=True)
            elif miss:
                print(f"[title-emb] {te_path} 覆盖率 {self.title_coverage:.4%}，"
                      f"{miss}/{len(titles)} 个 unit 回退 [FEED]", flush=True)
            self.title = torch.tensor(np.stack([te.get(t, feed) for t in titles]), device=dev).float()
            self.query = torch.tensor(feed, device=dev).float()
            self.V, self.M = torch.tensor(V, device=dev), torch.tensor(M, device=dev)
            nimg = M.sum(1) / MAXI
            self.dim = dim
        else:
            idx = json.load(open(os.path.join(FEATS, "index.json")))
            ent = [idx[a] for a in aws]
            self.pooled = torch.tensor(np.load(os.path.join(FEATS, "clip/pooled.npy")), device=dev).float()
            self.t_title = torch.tensor([e["title"] for e in ent], device=dev)
            self.t_query = torch.tensor([e["query"] for e in ent], device=dev)
            self.t_plan = torch.tensor([e["plan"] for e in ent], device=dev)
            Pr = np.full((len(aws), MAXI), -1, np.int64)
            for i, e in enumerate(ent):
                Pr[i, :len(e["prompts"][:MAXI])] = e["prompts"][:MAXI]
            self.t_pr = torch.tensor(Pr, device=dev)
            nimg = (Pr >= 0).sum(1) / MAXI
            self.dim = self.pooled.shape[1]
        st[:, STRUCT_DIM - 2] = nimg[self.u_aw.cpu().numpy()]
        self.struct = torch.tensor(st, device=dev)

    def _resolve_vocab(self, fresh, vocab, allow):
        """P0-4：best.pt 里有词表就复用；词表/字段顺序不一致直接拒绝（除非 allow）。"""
        if not vocab:
            return fresh, "built_from_units"
        old_fields = vocab.get("cat_fields")
        if old_fields is not None and list(old_fields) != self.cat_fields:
            msg = (f"[vocab] CAT_FIELDS 字段顺序不一致: saved={list(old_fields)} current={self.cat_fields}")
            if not allow:
                raise SystemExit(msg + "\n拒绝在字段顺序不一致下训练/评估；确认无误可加 --allow-vocab-mismatch")
            print("WARN " + msg + " → 退回本次重建词表", flush=True)
            return fresh, "built_from_units(allow_mismatch)"
        old = vocab.get("vocab", {})
        diffs = []
        for name in self.cat_fields:
            a, b = old.get(name, {}), fresh[name]
            if a != b:
                # 兼容两种历史形状：{取值: id}（当前写法）与 [取值, ...]（按位置即 id）
                only_old = len(set(a) - set(b))
                only_new = len(set(b) - set(a))
                if isinstance(a, dict) and isinstance(b, dict):
                    renum = sum(1 for k in (set(a) & set(b)) if a[k] != b[k])
                else:
                    pb = {k: i for i, k in enumerate(b)}
                    renum = sum(1 for i, k in enumerate(a) if k in pb and pb[k] != i)
                diffs.append(f"{name}: saved={len(a)} current={len(b)} "
                             f"only_saved={only_old} only_current={only_new} reindexed={renum}")
        if diffs:
            msg = "[vocab] 词表与 best.pt 不一致 → " + "; ".join(diffs)
            if not allow:
                raise SystemExit(msg + "\n拒绝在词表不一致下训练/评估；确认无误可加 --allow-vocab-mismatch")
            print("WARN " + msg + " → 退回本次重建词表", flush=True)
            return fresh, "built_from_units(allow_mismatch)"
        print(f"[vocab] 复用已有词表（{len(old)} 个字段，来源={vocab.get('source')}）", flush=True)
        return old, "reloaded_from_checkpoint"

    def score(self, net, uids):
        aw = self.u_aw[uids]
        if self.model in ("I0", "S0"):
            q = self.query.unsqueeze(0).expand(len(uids), -1)
            return net.score(self.V[aw], self.M[aw], self.title[uids], q, self.struct[uids])
        pr = self.t_pr[aw]
        return net(self.pooled[self.t_plan[aw]], self.pooled[pr.clamp(min=0)], pr >= 0,
                   self.pooled[self.t_title[aw]], self.pooled[self.t_query[aw]], self.struct[uids])


def build_net(model, data, dropout):
    if model == "S1":
        net = S1Pooled(data.dim, STRUCT_DIM)
    else:
        net = CTRRewardModel(struct_dim=STRUCT_DIM, vision_dim=data.dim, text_dim=data.dim,
                             vision_arch="pool", fusion="concat", adapter=(model == "S0"))
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = dropout
    return net


def split_sets(d, split, label):
    """返回 (train item 索引, 训练 campaign 数组, 测试 unit 索引)。item 是 pair（ctr20/bt）或 unit（pt）。"""
    small = d.u_fold != "B"
    if split == "OOT":
        tr_u = d.u_date < d.split
        te_u = d.u_date >= d.split
        tr_p = d.p_period == "E"
    elif split == "B":
        tr_u, te_u = small, ~small
        tr_p = d.p_fold != "B"
    else:
        k = split[1:]
        tr_u, te_u = d.u_fold != k, d.u_fold == k
        tr_p = d.p_fold != k
    if label == "pt":
        items = np.flatnonzero(tr_u & (d.u_show > 0))
        camps = d.u_camp[items]
    else:
        m = tr_p & (d.p_is20 if label == "ctr20" else d.p_btn > 0)
        items = np.flatnonzero(m)
        camps = d.p_camp[items]
    return items, camps, np.flatnonzero(te_u)


def epoch_items(items, camps, samp, rng):
    if samp == "isq":
        return rng.permutation(len(items))
    by = collections.defaultdict(list)
    for i, c in enumerate(camps):
        by[c].append(i)
    sel = []
    for ix in by.values():
        sel.extend(ix if len(ix) <= CAP else rng.choice(ix, CAP, replace=False).tolist())
    return rng.permutation(np.array(sel))


def run_one(a, d, split, seed, rd):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed * 1000 + SPLITS.index(split))
    items, camps, test_u = split_sets(d, split, a.label)
    cnt = collections.Counter(camps)
    w_isq = np.array([1.0 / math.sqrt(cnt[c]) for c in camps], np.float32)
    w_isq /= w_isq.mean()
    net = build_net(a.model, d, a.dropout).to(d.dev)
    params = [{"params": net.parameters(), "weight_decay": a.wd}]
    alpha = None
    if a.label == "pt":
        cl = sorted(cnt)
        cix = {c: i for i, c in enumerate(cl)}
        S = collections.Counter(); C = collections.Counter()
        for i in items:
            S[d.u_camp[i]] += d.u_show[i]; C[d.u_camp[i]] += d.u_click[i]
        init = torch.tensor([math.log((C[c] + 0.5) / (S[c] - C[c] + 0.5)) for c in cl], device=d.dev)
        alpha = torch.nn.Parameter(init.clone())
        params.append({"params": [alpha], "weight_decay": 0.0, "lr": a.alpha_lr})
        item_camp = torch.tensor([cix[c] for c in camps], device=d.dev)
    opt = torch.optim.AdamW(params, lr=a.lr)
    n_ep = len(epoch_items(items, camps, a.samp, np.random.default_rng(0)))
    total_epoch = a.epochs * math.ceil(n_ep / a.batch)
    total = int(a.total_steps) if a.total_steps and a.total_steps > 0 else total_epoch   # P0-3
    warm = max(1, int(0.05 * total))
    lam = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))  # noqa: E731
    base_lrs = [g["lr"] for g in opt.param_groups]
    settings = {k: getattr(a, k) for k in ("model", "label", "samp", "epochs", "batch", "lr", "wd", "dropout", "alpha_lr")}
    settings.update(split=split, seed=seed, n_train_items=int(len(items)), n_items_per_epoch=int(n_ep),
                    n_train_campaigns=len(cnt), n_test_units=int(len(test_u)),
                    total_steps=total, total_steps_requested=int(a.total_steps), total_steps_epoch_mode=total_epoch,
                    bt_weight=a.bt_weight, warmup=warm,
                    schedule="linear warmup 5% + cosine",
                    select=("final model（固定 total_steps，无早停）" if a.total_steps and a.total_steps > 0
                            else "final model（固定 epoch，无早停）"), cap=CAP,
                    folds_file=os.path.relpath(d.folds_path, REPO),
                    pairs_file=os.path.relpath(os.path.join(d.data_dir, "labels_v2_pairs.csv"), REPO),
                    units_file=os.path.relpath(os.path.join(d.data_dir, "labels_v2_units.csv"), REPO),
                    data_dir=os.path.relpath(d.data_dir, REPO), oot_split=d.split,
                    vocab_source=d.vocab_source, n_vocab={k: len(v) for k, v in d.vocab.items()},
                    title_emb=getattr(d, "title_emb_path", None),
                    title_emb_coverage=d.title_coverage,
                    s1_feats=FEATS if a.model == "S1" else None,
                    started_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(rd, exist_ok=True)
    json.dump(settings, open(os.path.join(rd, "settings.json"), "w"), indent=1, ensure_ascii=False)
    mf = open(os.path.join(rd, "metrics.jsonl"), "w")
    dv = d.dev
    if a.label == "pt":
        ui = torch.tensor(items, device=dv)
        show_t = torch.tensor(d.u_show, device=dv); click_t = torch.tensor(d.u_click, device=dv)
    else:
        ua = torch.tensor(d.p_ua[items], device=dv); ub = torch.tensor(d.p_ub[items], device=dv)
        if a.label == "ctr20":
            tgt = torch.tensor(d.p_y20[items], device=dv); wl = torch.ones(len(items), device=dv); off = torch.zeros(len(items), device=dv)
        else:
            tgt = torch.tensor(d.p_btt[items], device=dv)
            wl = torch.tensor(norm_bt_weights(d.p_btn[items], camps, a.bt_weight), device=dv)   # P0-3
            off = torch.tensor(d.p_lsr[items], device=dv)
    wisq = torch.tensor(w_isq if a.samp == "isq" else np.ones_like(w_isq), device=dv)
    step, t0, run_loss = 0, time.time(), []
    net.train()
    stop = False
    for ep in range(a.epochs):
        order = epoch_items(items, camps, a.samp, rng)
        for s in range(0, len(order), a.batch):
            if step >= total:          # P0-3：--total-steps 生效，scheduler 同步
                stop = True
                break
            j = torch.tensor(order[s:s + a.batch], device=dv)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lam(step)
            if a.label == "pt":
                u = ui[j]
                z = alpha[item_camp[j]] + d.score(net, u)
                sh, ck = show_t[u], click_t[u]
                nll = -(ck * F.logsigmoid(z) + (sh - ck) * F.logsigmoid(-z))
                w = wisq[j]
                loss = (w * nll).sum() / (w * sh).sum()
            else:
                logit = d.score(net, ua[j]) - d.score(net, ub[j]) + off[j]
                w = wl[j] * wisq[j]
                loss = (w * F.binary_cross_entropy_with_logits(logit, tgt[j], reduction="none")).sum() / w.sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            step += 1
            run_loss.append(float(loss))
            if step % 50 == 0 or step == total:
                mf.write(json.dumps({"step": step, "epoch": ep + 1, "loss": round(float(np.mean(run_loss)), 6),
                                     "lr": opt.param_groups[0]["lr"], "elapsed_s": round(time.time() - t0, 1)}) + "\n")
                mf.flush()
                run_loss = []
        if stop:
            break
    mf.close()
    net.eval()
    with torch.no_grad():
        sc = torch.cat([d.score(net, torch.tensor(test_u[i:i + 4096], device=dv)) for i in range(0, len(test_u), 4096)]).cpu().numpy()
    torch.save({"model": net.state_dict(), "model_kind": a.model, "struct_dim": STRUCT_DIM, "dim": d.dim,
                "vocab": d.vocab, "cat_fields": d.cat_fields, "vocab_source": d.vocab_source,   # P0-4
                "bt_weight": a.bt_weight, "settings": settings,
                "alpha": None if alpha is None else alpha.detach().cpu()}, os.path.join(rd, "best.pt"))
    np.savez(os.path.join(rd, "scores.npz"), unit=test_u, score=sc.astype(np.float32))
    done = {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": step, "secs": round(time.time() - t0, 1),
            "total_steps": total, "bt_weight": a.bt_weight, "vocab_source": d.vocab_source,
            "title_emb_coverage": d.title_coverage}
    json.dump(done, open(os.path.join(rd, "done.json"), "w"))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["I0", "S0", "S1"], required=True)
    ap.add_argument("--label", choices=["ctr20", "bt", "pt"], required=True)
    ap.add_argument("--samp", choices=["cap", "isq"], required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--total-steps", type=int, default=0,
                    help="P0-3：固定训练步数（0 = 按 --epochs 跑满）；scheduler/循环/预算都按此步数")
    ap.add_argument("--bt-weight", choices=["raw", "log1p", "norm"], default="log1p",
                    help="P0-3：bt 标签的 pair 权重；默认 log1p（仅 bt 生效）")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--alpha-lr", type=float, default=1e-2)
    ap.add_argument("--data-dir", default=FEED, help="labels_v2_*.csv / embedding 所在目录（默认旧窗口）")
    ap.add_argument("--split", type=int, default=SPLIT, help="OOT 切分日期 YYYYMMDD（默认 20261024）")
    ap.add_argument("--folds", default=None, help="折/分组 json（默认 <data-dir>/cv_folds_v2.json）")
    ap.add_argument("--title-emb", default=None,
                    help="P0-4：title embedding npz（默认 I0 用 <data-dir>/embedding/text_emb_l14.npz，"
                         "S0 用 tmp/cache/data/text_emb.npz）")
    ap.add_argument("--vocab-from", default=None,
                    help="P0-4：从已有 best.pt（或其 run 目录）复用词表；默认自动复用 <exp>/runs 下的第一个 best.pt")
    ap.add_argument("--allow-vocab-mismatch", action="store_true",
                    help="P0-4：词表/字段顺序与 checkpoint 不一致时仍然继续（默认直接拒绝）")
    ap.add_argument("--device", default="auto", help="auto（有 CUDA 用 cuda，否则 cpu）/ cuda / cpu / cuda:1")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    if a.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(a.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        print("WARN CUDA 不可用 → 回退 CPU", flush=True)
        dev = torch.device("cpu")
    vocab = None
    vocab_from = a.vocab_from
    if not vocab_from:
        cands = sorted(glob.glob(os.path.join(a.exp, "runs", "*", "*", "best.pt")))
        if cands:
            vocab_from = cands[0]
            print(f"[vocab] 自动复用已有 checkpoint 词表: {vocab_from}", flush=True)
    if vocab_from:
        if os.path.isdir(vocab_from):
            vocab_from = os.path.join(vocab_from, "best.pt")
        blob = torch.load(vocab_from, map_location="cpu")
        if isinstance(blob, dict) and "vocab" in blob and "cat_fields" in blob:
            vocab = {"vocab": blob["vocab"], "cat_fields": blob["cat_fields"],
                     "source": blob.get("vocab_source")}
        else:
            print(f"WARN {vocab_from} 缺少 vocab/cat_fields（旧 checkpoint），本次重建词表", flush=True)
    d = Data(a.model, dev, data_dir=a.data_dir, folds_path=a.folds, title_emb=a.title_emb,
             vocab=vocab, allow_vocab_mismatch=a.allow_vocab_mismatch, split=a.split)
    print(f"[data] {a.model} units={d.n_units} pairs={len(d.p_camp)} dev={dev} vocab={d.vocab_source} "
          f"load={time.time()-t0:.0f}s", flush=True)
    cfg = f"{a.model}_{a.label}_{a.samp}{a.tag}"
    for seed in [int(s) for s in a.seeds.split(",")]:
        for split in a.splits.split(","):
            rd = os.path.join(a.exp, "runs", cfg, f"{split}_s{seed}")
            if os.path.exists(os.path.join(rd, "done.json")):
                print("skip", rd, flush=True)
                continue
            r = run_one(a, d, split, seed, rd)
            print(f"[run] {cfg} {split} s{seed} {json.dumps(r)}", flush=True)
    print("CFG_DONE", cfg, flush=True)


if __name__ == "__main__":
    main()
