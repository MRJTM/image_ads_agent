#!/usr/bin/env python3
"""plan CTR RM 结构实验：K 折交叉拟合（cv_folds_v1.json）× 标签（L0/L1）× seed，产出 OOF 分数。

一个进程跑一个 (cfg, label)，循环 seeds × folds，特征只加载一次（token 缓存常驻 GPU）。
cfg：
  S0_clip            现有 EN-E0：plan_emb_E0_en.npz 的 ≤8 段 chunk + CTRRewardModel(adapter)（结构/超参同英文重训）
  S1_{clip,qwen}     pooled：[plan ; mean prompts ; title ; query ; struct] -> MLP
  S2_{clip,qwen}_L{1,2}  cross-attention（商品 token 作 Q，plan / 每个 prompt token 作 KV），mean 聚合 prompt
  S3_{clip,qwen}_L{1,2}  同 S2，prompt 用图序位置 attention pool
每个 run（fold×seed）目录：settings.json / metrics.jsonl / best.pt / scores.npz / done.json / run.log(汇总在进程日志)
scores.npz：row（labels_l1.csv 的行号）、sa/sb（原始）、sa_shuf/sb_shuf（plan 在 campaign 内打乱，chunk/段数不变）。

  CUDA_VISIBLE_DEVICES=0 python plan_rm_cv.py --cfg S2_qwen_L1 --label L0 --exp <outputs/..._plan_rm_arch_cv>
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ctr"))
sys.path.insert(0, HERE)
from dataset import CAT_FIELDS, COL, STRUCT_DIM, _date_ord, build_vocab  # noqa: E402
from model import CTRRewardModel  # noqa: E402
from plan_rm_xattn import S1Pooled, S2XAttn  # noqa: E402

FEED = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
PAIRS = os.path.join(FEED, "plan_pairs/pairs_ctr20.csv")
FOLDS = os.path.join(FEED, "cv_folds_v1.json")
LABELS = os.path.join(FEED, "labels_l1.csv")
FEATS = "/mnt/local/localcache00/plan_rm_arch_cv/feats"
S0_EMB = os.path.join(FEED, "plan_emb_E0_en.npz")
S0_SHUF = os.path.join(FEED, "plan_ablation/plan_emb_E0_en_abl_shufcamp.npz")
TEXT_EMB = os.path.join(REPO, "tmp/cache/data/text_emb.npz")
MIN_CAMP_PAIRS = 5


def _rankdata(x):
    """平均秩（并列取平均），等价 scipy.stats.rankdata；worker venv 没有 scipy。"""
    x = np.asarray(x, dtype=np.float64)
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(cnt)
    return ((end - cnt + 1 + end) / 2.0)[inv]
CAPS = {"clip": {"title": 32, "query": 16, "product": 77, "plan": 77, "prompt": 77},
        "qwen": {"title": 32, "query": 16, "product": 192, "plan": 256, "prompt": 160}}


# ---------------------------------------------------------------- 指标
def auc(y, s):
    y = np.asarray(y) > 0.5
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def camp_eq(y, s, camp):
    by = collections.defaultdict(list)
    for i, c in enumerate(camp):
        by[c].append(i)
    v = [auc(y[ix], s[ix]) for ix in by.values() if len(ix) >= MIN_CAMP_PAIRS and 0 < y[ix].sum() < len(ix)]
    return (float(np.mean(v)) if v else None), len(v)


# ---------------------------------------------------------------- 数据
def load_rows():
    rows = list(csv.DictReader(open(PAIRS, encoding="utf-8-sig")))
    lab = list(csv.DictReader(open(LABELS)))
    assert len(rows) == len(lab)
    for r, l in zip(rows, lab):
        assert r["aweme_a"].strip() == l["aweme_a"] and r["campaign_id"] == l["campaign_id"]
    return rows, lab


def struct_side(rows, vocab, side):
    out = np.zeros((len(rows), STRUCT_DIM), np.float32)
    for i, r in enumerate(rows):
        o = 0
        for name, dim in CAT_FIELDS:
            tpl = COL[name]
            col = tpl.format(side) if "{}" in tpl else tpl
            idx = vocab[name].get((r.get(col) or "__MISSING__").strip(), 0)
            out[i, o + idx % dim] = 1.0
            o += dim
        d0, d1 = _date_ord(r.get(f"date_{side}")), _date_ord(r.get(f"creative_create_date_{side}"))
        age = max(0, d0 - d1) if d0 and d1 else 0
        out[i, o + 1] = min(1.0, np.log1p(age) / np.log1p(90))   # o 位留给 n_img，按 cfg 填
    return out


def donor_map(cars, camp_of_car, rng, text_of=None):
    """carousel -> 同 campaign 内另一个 carousel（plan 文本不同优先）；没有就全局随机。返回 (donor_idx, 同camp占比)。"""
    by = collections.defaultdict(list)
    for i, c in enumerate(cars):
        by[camp_of_car.get(c)].append(i)
    donor = np.zeros(len(cars), np.int64)
    same = 0
    for i, c in enumerate(cars):
        pool = [j for j in by[camp_of_car.get(c)] if j != i]
        if text_of is not None:
            p2 = [j for j in pool if text_of[j] != text_of[i]]
            pool = p2 or pool
        if pool:
            donor[i] = pool[rng.integers(len(pool))]
            same += 1
        else:
            donor[i] = (i + 1 + rng.integers(len(cars) - 1)) % len(cars)
    return donor, same / len(cars)


class Data:
    def __init__(self, cfg, dev):
        self.cfg = cfg
        self.kind = cfg.split("_")[0]
        self.enc = None if self.kind == "S0" else cfg.split("_")[1]
        rows, lab = load_rows()
        keep = [i for i, l in enumerate(lab) if l["strict_ok"] == "1"]
        self.row_id = np.array(keep)
        rows_k = [rows[i] for i in keep]
        lab_k = [lab[i] for i in keep]
        folds = json.load(open(FOLDS))
        self.group_of = folds["group_of_campaign"]
        self.camp = np.array([r["campaign_id"] for r in rows_k])
        self.fold = np.array([int(l["fold"]) for l in lab_k])
        self.y = np.array([float(l["y_l0"]) for l in lab_k], np.float32)
        self.keep_l1 = np.array([l["keep_l1"] == "1" for l in lab_k])
        assert (np.array([float(l["y_l1"]) for l in lab_k])[self.keep_l1] == self.y[self.keep_l1]).all()
        vocab = build_vocab(rows)
        sa, sb = struct_side(rows_k, vocab, "a"), struct_side(rows_k, vocab, "b")
        aw_a = [r["aweme_a"].strip() for r in rows_k]
        aw_b = [r["aweme_b"].strip() for r in rows_k]
        camp_of_car = {}
        for r in rows_k:
            for s in ("a", "b"):
                camp_of_car.setdefault(r[f"aweme_{s}"].strip(), r["campaign_id"])
        rng = np.random.default_rng(0)
        n_slot = STRUCT_DIM - 2
        if self.kind == "S0":
            with np.load(S0_EMB) as z:
                base = {k: z[k] for k in z.files}
            with np.load(S0_SHUF) as z:
                shuf = {k: z[k] for k in z.files}
            cars = sorted(set(aw_a) | set(aw_b))
            self.ci = {c: i for i, c in enumerate(cars)}
            V = np.zeros((len(cars), 8, 512), np.float32)
            Vs = np.zeros_like(V)
            M = np.zeros((len(cars), 8), bool)
            for i, c in enumerate(cars):
                v = base[c][:8].astype(np.float32)
                V[i, :len(v)] = v
                Vs[i, :len(v)] = shuf[c][:8].astype(np.float32)
                M[i, :len(v)] = True
            nimg = M.sum(1) / 8.0
            with np.load(TEXT_EMB) as z:
                te = {k: z[k] for k in z.files}
            feed = te["[FEED]"].astype(np.float32)
            title = lambda rr, s: te.get((rr.get(f"title_{s}") or "").strip() or "[FEED]", feed)  # noqa: E731
            self.title_a = torch.tensor(np.stack([title(r, "a") for r in rows_k]), device=dev).float()
            self.title_b = torch.tensor(np.stack([title(r, "b") for r in rows_k]), device=dev).float()
            self.query = torch.tensor(feed, device=dev).float()
            self.V, self.Vs, self.M = (torch.tensor(V, device=dev), torch.tensor(Vs, device=dev),
                                       torch.tensor(M, device=dev))
            self.shuf_info = {"source": os.path.relpath(S0_SHUF, REPO), "note": "既有 shufcamp：plan 句段换成同 campaign donor 的段，chunk 数不变"}
        else:
            idx = json.load(open(os.path.join(FEATS, "index.json")))
            cars = sorted(set(aw_a) | set(aw_b))
            miss = [c for c in cars if c not in idx]
            assert not miss, f"{len(miss)} carousel 没有特征"
            self.ci = {c: i for i, c in enumerate(cars)}
            ent = [idx[c] for c in cars]
            self.t_title = torch.tensor([e["title"] for e in ent], device=dev)
            self.t_query = torch.tensor([e["query"] for e in ent], device=dev)
            self.t_prod = torch.tensor([e["product"] for e in ent], device=dev)
            plan_ids = np.array([e["plan"] for e in ent])
            self.t_plan = torch.tensor(plan_ids, device=dev)
            P = np.full((len(cars), 8), -1, np.int64)
            for i, e in enumerate(ent):
                P[i, :len(e["prompts"])] = e["prompts"][:8]
            self.t_pr = torch.tensor(P, device=dev)
            nimg = (P >= 0).sum(1) / 8.0
            donor, same = donor_map(cars, camp_of_car, rng, plan_ids)
            self.t_plan_shuf = self.t_plan[torch.tensor(donor, device=dev)]
            self.shuf_info = {"source": "donor_map(seed 0)", "same_campaign_frac": round(same, 4),
                              "changed_frac": float((plan_ids[donor] != plan_ids).mean()),
                              "note": "plan 整段换成同 campaign 内另一 carousel 的 plan；prompt/商品/段数不变"}
            d = os.path.join(FEATS, self.enc)
            self.meta = json.load(open(os.path.join(d, "meta.json")))
            if self.kind == "S1":
                self.pooled = torch.tensor(np.load(os.path.join(d, "pooled.npy")), device=dev).float()
            else:
                tok = np.load(os.path.join(d, "tokens.npy"), mmap_mode="r")
                self.tok = torch.empty(tok.shape, dtype=torch.float16, device=dev)
                step = 1 << 20
                for s in range(0, tok.shape[0], step):
                    self.tok[s:s + step] = torch.from_numpy(np.ascontiguousarray(tok[s:s + step]))
                off = np.load(os.path.join(d, "offsets.npy"))
                self.off = torch.tensor(off[:-1], device=dev)
                self.len = torch.tensor(np.diff(off), device=dev)
                self.caps = CAPS[self.enc]
            self.dim = int(self.meta["dim"])
        sa[:, n_slot] = nimg[[self.ci[c] for c in aw_a]]
        sb[:, n_slot] = nimg[[self.ci[c] for c in aw_b]]
        self.sa, self.sb = torch.tensor(sa, device=dev), torch.tensor(sb, device=dev)
        self.ca = torch.tensor([self.ci[c] for c in aw_a], device=dev)
        self.cb = torch.tensor([self.ci[c] for c in aw_b], device=dev)
        self.dev = dev

    # ---- token 切片
    def gather(self, tids, cap):
        ln = self.len[tids].clamp(max=cap)
        L = int(ln.max())
        ar = torch.arange(L, device=self.dev)
        m = ar.unsqueeze(0) < ln.unsqueeze(1)
        ix = self.off[tids].unsqueeze(1) + torch.where(m, ar.unsqueeze(0), torch.zeros_like(ar).unsqueeze(0))
        return self.tok[ix].float(), m

    def side_inputs(self, car, shuf=False):
        plan = self.t_plan_shuf[car] if shuf else self.t_plan[car]
        if self.kind == "S1":
            pr = self.t_pr[car]
            pm = pr >= 0
            return (self.pooled[plan], self.pooled[pr.clamp(min=0)], pm,
                    self.pooled[self.t_title[car]], self.pooled[self.t_query[car]])
        c = self.caps
        parts = [self.gather(self.t_title[car], c["title"]), self.gather(self.t_query[car], c["query"]),
                 self.gather(self.t_prod[car], c["product"])]
        qtok = torch.cat([p[0] for p in parts], 1)
        qm = torch.cat([p[1] for p in parts], 1)
        ptok, pm = self.gather(plan, c["plan"])
        pr = self.t_pr[car]
        pv = pr >= 0
        rtok, rm = self.gather(pr.reshape(-1)[pv.reshape(-1)], c["prompt"])
        return qtok, qm, ptok, pm, rtok, rm, pv


def build_model(cfg, data, struct_dim):
    kind = cfg.split("_")[0]
    if kind == "S0":
        return CTRRewardModel(struct_dim=struct_dim, vision_dim=512, text_dim=512, adapter=True)
    if kind == "S1":
        return S1Pooled(data.dim, struct_dim)
    layers = int(cfg.split("_L")[-1])
    return S2XAttn(data.dim, struct_dim, layers=layers, prompt_agg="pos_attn" if kind == "S3" else "mean")


def score_rows(model, data, ridx, side, shuf=False):
    car = (data.ca if side == "a" else data.cb)[ridx]
    st = (data.sa if side == "a" else data.sb)[ridx]
    if data.kind == "S0":
        V = data.Vs if shuf else data.V
        title = (data.title_a if side == "a" else data.title_b)[ridx]
        q = data.query.unsqueeze(0).expand(len(ridx), -1)
        return model.score(V[car], data.M[car], title, q, st)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=data.kind in ("S2", "S3")):
        return model(*data.side_inputs(car, shuf), st).float()


@torch.no_grad()
def predict(model, data, ridx, shuf=False, bs=None):
    bs = bs or (384 if data.kind in ("S2", "S3") else 2048)
    model.eval()
    out = []
    for s in range(0, len(ridx), bs):
        r = torch.tensor(ridx[s:s + bs], device=data.dev)
        out.append(torch.stack([score_rows(model, data, r, "a", shuf), score_rows(model, data, r, "b", shuf)], 1).cpu().numpy())
    model.train()
    return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


def internal_val(data, pool_idx, frac, seed):
    """训练池里按 group 切 ~frac 的 pair 作内部 val；跳过 >5% 池子的大 group，保证训练量。"""
    gp = collections.Counter(data.group_of[data.camp[i]] for i in pool_idx)
    tot = len(pool_idx)
    gs = sorted(gp)
    random.Random(seed).shuffle(gs)
    val, n = set(), 0
    for g in gs:
        if gp[g] > 0.05 * tot:
            continue
        if n >= frac * tot:
            break
        val.add(g)
        n += gp[g]
    isv = np.array([data.group_of[data.camp[i]] in val for i in pool_idx])
    return pool_idx[~isv], pool_idx[isv]


def run_one(a, data, fold, seed, run_dir):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    lab_ok = data.keep_l1 if a.label == "L1" else np.ones(len(data.y), bool)
    pool = np.where((data.fold != fold) & lab_ok)[0]
    tr, va = internal_val(data, pool, a.val_frac, 1000 + fold)
    test = np.where(data.fold == fold)[0]          # 所有 strict pair 都打分；L1 子集在汇总时取
    sd = STRUCT_DIM
    model = build_model(a.cfg, data, sd).to(data.dev)
    kind = data.kind
    lr = a.lr or (3e-4 if kind in ("S2", "S3") else 1e-3)
    if kind in ("S2", "S3"):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps_ep = max(1, len(tr) // a.batch)
    eval_every = max(10, steps_ep // 4)
    settings = {"cfg": a.cfg, "label": a.label, "fold": fold, "seed": seed, "train_pairs": int(len(tr)),
                "val_pairs": int(len(va)), "test_pairs": int(len(test)),
                "test_pairs_l1": int(data.keep_l1[test].sum()), "epochs": a.epochs, "batch": a.batch,
                "lr": lr, "optimizer": "AdamW(wd=0.01)" if kind in ("S2", "S3") else "Adam + L2(1e-4 on mlp)",
                "eval_every": eval_every, "select_metric": "camp_eq(internal val; fallback pair_auc)",
                "val_frac": a.val_frac, "internal_val_seed": 1000 + fold, "struct_dim": sd,
                "caps": getattr(data, "caps", None), "plan_shuffle": data.shuf_info,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs(run_dir, exist_ok=True)
    json.dump(settings, open(os.path.join(run_dir, "settings.json"), "w"), indent=1, ensure_ascii=False)
    yt = torch.tensor(data.y, device=data.dev)
    best, best_state, step, t0 = -1.0, None, 0, time.time()
    mf = open(os.path.join(run_dir, "metrics.jsonl"), "w")
    for ep in range(1, a.epochs + 1):
        perm = np.random.permutation(tr)
        for s in range(0, len(perm) - a.batch + 1, a.batch):
            r = torch.tensor(perm[s:s + a.batch], device=data.dev)
            d = score_rows(model, data, r, "a") - score_rows(model, data, r, "b")
            loss = torch.nn.functional.binary_cross_entropy_with_logits(d, yt[r])
            if kind in ("S0", "S1"):
                loss = loss + 1e-4 * sum(p.pow(2).sum() for p in model.mlp.parameters())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            if step % eval_every == 0:
                sv = predict(model, data, va)
                dv = sv[:, 0] - sv[:, 1]
                ce, nce = camp_eq(data.y[va], dv, data.camp[va])
                pa = auc(data.y[va], dv)
                cur = ce if ce is not None else pa
                rec = {"step": step, "epoch": ep, "loss": round(float(loss), 5), "val_auc": round(pa, 4),
                       "val_camp_eq": None if ce is None else round(ce, 4), "val_camp_eq_n": nce,
                       "elapsed_s": round(time.time() - t0, 1)}
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
                if ep >= 1 and cur > best:
                    best, best_state, best_step = cur, copy.deepcopy(model.state_dict()), step
    mf.close()
    if best_state is None:
        best_state, best_step = model.state_dict(), step
    model.load_state_dict(best_state)
    torch.save({"model": best_state, "cfg": a.cfg, "struct_dim": sd}, os.path.join(run_dir, "best.pt"))
    so = predict(model, data, test)
    ss = predict(model, data, test, shuf=True)
    np.savez(os.path.join(run_dir, "scores.npz"), row=data.row_id[test], sa=so[:, 0], sb=so[:, 1],
             sa_shuf=ss[:, 0], sb_shuf=ss[:, 1])
    d = so[:, 0] - so[:, 1]
    yt_ = data.y[test]
    ce, nce = camp_eq(yt_, d, data.camp[test])
    done = {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": step, "best_step": best_step,
            "best_val_auc": best, "best_select_metric": "camp_eq", "secs": round(time.time() - t0, 1),
            "fold_test_pair_auc": auc(yt_, d), "fold_test_camp_eq": ce, "fold_test_camp_eq_n": nce}
    json.dump(done, open(os.path.join(run_dir, "done.json"), "w"), indent=1)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--label", choices=["L0", "L1"], required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    a = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()
    data = Data(a.cfg, dev)
    print(f"[data] {a.cfg} rows={len(data.y)} l1={int(data.keep_l1.sum())} load={time.time() - t0:.0f}s "
          f"shuf={data.shuf_info}", flush=True)
    for seed in [int(s) for s in a.seeds.split(",")]:
        for fold in [int(f) for f in a.folds.split(",")]:
            rd = os.path.join(a.exp, "runs", a.cfg, a.label, f"f{fold}_s{seed}")
            if os.path.exists(os.path.join(rd, "done.json")):
                print("skip", rd, flush=True)
                continue
            d = run_one(a, data, fold, seed, rd)
            print(f"[run] {a.cfg} {a.label} f{fold} s{seed} {json.dumps(d)}", flush=True)
    print("CFG_DONE", a.cfg, a.label, flush=True)


if __name__ == "__main__":
    main()
