#!/usr/bin/env python3
"""CTR RM v3 training: I0 (v2, ctr20 label) + text-null CLIP projection + explicit text head + generated tie pairs.

Score of a carousel (V = CLIP-L/14 image features ≤8×768, M mask, title/query text features, struct):
    s = I0_net(P·V, M, title, query, struct)  +  g(t)
  P     projection removing a text subspace U from every image feature: x − U Uᵀ (x − μ)
        U = [real INLP-k directions (ridge CLIP→has_text from real OCR; no CTR labels)]
            ∪ [top-k PCs of (orig − notext) image-feature diffs of generated tie pairs of the TRAINING cases]
  g     small MLP on carousel text features t (6-d: mean/cover of [√area, has_text, heavy]), fit on real pairs
        → can learn the non-monotone real shape (light > none ≈ heavy). t comes from
        OCR (--text ocr; RL scoring then runs RapidOCR) or from a CLIP probe on the unprojected V (--text probe).
  tie   generated orig/notext pairs (same plan, seed, refs), BCE(s_orig − s_notext, 0.5)·λ (--tie-w),
        only pairs whose case campaign is in the training folds of the split.
Splits as v2 (f0–f4, B, OOT) plus ALL (deploy: all pairs + all tie pairs).
Outputs per run: settings.json, metrics.jsonl, best.pt (self-contained V3Net), scores.npz (test units),
gen_scores.json (every generated carousel, for the case-CV text-shift check), done.json.

  CUDA_VISIBLE_DEVICES=0 python ctr_rm_v3.py --exp outputs/<ts>_ctr_rm_v3_train --name A3 \
      --real-k 16 --gen-k 8 --text ocr --tie-w 0
Data dir: CTR_V3_FEED=<tmp/benchmark/carousel_reward/<window>_feed> (needs labels_v2_*.csv, cv_folds_v2.json,
embedding/, ocr/ocr_lines.jsonl); generated pairs: --gen-dirs (comma list of gen_feats.py outputs).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import v3common as C
import ctr_rm_v2 as v2

SPLITS = ["f0", "f1", "f2", "f3", "f4", "B", "OOT", "ALL"]
TDIM = 6
RICH_DIM = TDIM + 24 + 768   # + OCR stats12 (mean, cover) + mean CLIP text emb of OCR text


def tdim_of(mode):
    return RICH_DIM if mode == "ocr_rich" else TDIM


def rich_extra(stats12, emb):
    """stats12 (n,12), emb (n,768) -> 792-d carousel vector."""
    s = np.asarray(stats12, np.float32); e = np.asarray(emb, np.float32)
    if len(s) == 0:
        return np.zeros(24 + 768, np.float32)
    return np.concatenate([s.mean(0), s[0], e.mean(0)]).astype(np.float32)
LAM = 10.0


# ------------------------------------------------------------------ text features
def img_text_feats(area, chars):
    has = float(area >= C.tbc.NONE_AREA and chars >= C.tbc.NONE_CHARS)
    return [math.sqrt(max(0.0, area)), has, float(has and area >= C.tbc.HEAVY_AREA)]


def carousel_tfeat(per_img):
    """per_img: list of [√area, has, heavy] in carousel order -> 6-d (mean, cover)."""
    a = np.asarray(per_img, np.float32).reshape(-1, 3)
    if len(a) == 0:
        return np.zeros(TDIM, np.float32)
    return np.concatenate([a.mean(0), a[0]]).astype(np.float32)


def ocr_per_image(path):
    """key(aweme) -> {idx: [√area, has, heavy]}"""
    out = collections.defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        W, H = float(r.get("w") or 0), float(r.get("h") or 0)
        area, chars = 0.0, 0
        if W > 0 and H > 0:
            for ln in r.get("lines") or []:
                if float(ln.get("c") or 0) < C.tbc.MIN_CONF:
                    continue
                area += C.tbc.poly_area(ln["box"])
                chars += sum(ch.isalnum() for ch in str(ln.get("t") or ""))
            area = min(1.0, area / (W * H))
        out[str(r["aweme"])][int(r["idx"])] = img_text_feats(area, chars)
    return out


def ridge(X, y, lam=LAM):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def inlp(Xc, y, k, lam=LAM):
    U, Xp = [], Xc.copy()
    for _ in range(k):
        w = ridge(Xp, y - y.mean(), lam)
        for u in U:
            w = w - (w @ u) * u
        w = w / np.linalg.norm(w)
        U.append(w)
        Xp = Xp - np.outer(Xp @ w, w)
    return np.stack(U) if U else np.zeros((0, Xc.shape[1]), np.float32)


# ------------------------------------------------------------------ model
class V3Net(nn.Module):
    """Self-contained scorer. Buffers: mu, U (projection), probe (3×768 + 3 bias) for text='probe'."""

    def __init__(self, struct_dim, dim=768, text_mode="none", dropout=0.3, t_clip=False):
        tdim = tdim_of(text_mode)
        super().__init__()
        self.t_clip = t_clip
        if t_clip:   # v3.1: clamp text features to the training range (no extrapolation to e.g. 100% text area)
            self.register_buffer("t_max", torch.full((TDIM,), float("inf")))
        self.base = v2.CTRRewardModel(struct_dim=struct_dim, vision_dim=dim, text_dim=dim, vision_arch="pool",
                                      fusion="concat", adapter=False)
        for m in self.base.modules():
            if isinstance(m, nn.Dropout):
                m.p = dropout
        self.text_mode = text_mode
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("U", torch.zeros(0, dim))
        self.register_buffer("probe_w", torch.zeros(3, dim))
        self.register_buffer("probe_b", torch.zeros(3))
        if text_mode != "none":
            h = 32 if text_mode == "ocr_rich" else 16
            self.g = nn.Sequential(nn.Linear(tdim, h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, 1))

    def project(self, V):
        if self.U.shape[0] == 0:
            return V
        return V - ((V - self.mu) @ self.U.T) @ self.U

    def probe_tfeat(self, V, M):
        p = (V - self.mu) @ self.probe_w.T + self.probe_b             # (B, N, 3): √area, has, heavy
        p = torch.stack([p[..., 0].clamp(0, 1), p[..., 1].clamp(0, 1), p[..., 2].clamp(0, 1)], -1)
        Mf = M.float().unsqueeze(-1)
        mean = (p * Mf).sum(1) / Mf.sum(1).clamp_min(1)
        return torch.cat([mean, p[:, 0]], -1)

    def score(self, V, M, title, query, struct, tfeat=None):
        Vp = self.project(V) * M.unsqueeze(-1)
        s = self.base.score(Vp, M, title, query, struct).reshape(-1)
        if self.text_mode == "none":
            return s
        if self.text_mode == "probe" or tfeat is None:
            tfeat = self.probe_tfeat(V, M)
        if self.t_clip:
            tfeat = torch.cat([torch.minimum(tfeat[:, :TDIM], self.t_max), tfeat[:, TDIM:]], 1)
        return s + self.g(tfeat).reshape(-1)


# ------------------------------------------------------------------ data
class V3Data:
    def __init__(self, dev, gen_dirs, text_mode="none"):
        self.dev = dev
        self.text_mode = text_mode
        self.d = v2.Data("I0", dev)
        units = C.load_units()
        self.units = units
        self.u_fold = np.array([u["fold"] for u in units])
        aws = sorted(self.d.aw_ix, key=self.d.aw_ix.get)
        ocr = ocr_per_image(C.FEED / "ocr/ocr_lines.jsonl")
        n_img = self.d.M.sum(1).cpu().numpy()
        T = np.zeros((len(aws), tdim_of(text_mode)), np.float32)
        if text_mode == "ocr_rich":
            o_st = C.load_npz(C.FEED / "ocr/ocr_image_stats.npz")
            o_em = C.load_npz(C.FEED / "ocr/ocr_emb_l14.npz")
        self.aw_has_ocr = np.zeros(len(aws), bool)
        img_rows, img_lab = [], []
        for i, a in enumerate(aws):
            o = ocr.get(a, {})
            per = [o[j] for j in range(int(n_img[i])) if j in o]
            if len(per) == int(n_img[i]) and per:
                T[i, :TDIM] = carousel_tfeat(per)
                if text_mode == "ocr_rich" and a in o_st:
                    k = int(n_img[i])
                    T[i, TDIM:] = rich_extra(o_st[a][:k], o_em[a][:k])
                self.aw_has_ocr[i] = True
                for j, f in enumerate(per):
                    img_rows.append((i, j)); img_lab.append(f)
        self.T_aw = torch.tensor(T, device=dev)
        # real image matrix for INLP / probe (subsample for speed)
        V = self.d.V.cpu().numpy()
        rows = np.array(img_rows)
        X = V[rows[:, 0], rows[:, 1]]
        self.X_real = X.astype(np.float32)
        self.Y_real = np.asarray(img_lab, np.float32)
        self.img_aw = rows[:, 0]
        self.mu = self.X_real.mean(0)
        u_awi = self.d.u_aw.cpu().numpy()
        self.u_awi = u_awi
        self.aw_max_date = np.zeros(len(aws), np.int64)
        np.maximum.at(self.aw_max_date, u_awi, self.d.u_date)
        # generated tie pairs
        self.gen = self._load_gen(gen_dirs)

    def _load_gen(self, gen_dirs):
        last = {}
        for i, u in enumerate(self.units):
            if u["aweme"] not in last or int(u["date"]) >= int(self.units[last[u["aweme"]]]["date"]):
                last[u["aweme"]] = i
        items = []
        for gd in [g for g in gen_dirs if g]:
            gd = Path(gd)
            man = json.load(open(gd / "manifest.json"))
            vis = C.load_npz(gd / "vision_l14.npz")
            ocr = ocr_per_image(gd / "ocr_lines.jsonl") if (gd / "ocr_lines.jsonl").is_file() else {}
            rich = self.text_mode == "ocr_rich"
            if rich:
                g_st = C.load_npz(gd / "ocr_image_stats.npz"); g_em = C.load_npz(gd / "ocr_emb_l14.npz")
            for it in man:
                k = it["key"]
                if k not in vis or str(it["carousel_id"]) not in last:
                    continue
                v = vis[k][:v2.MAXI]
                o = ocr.get(k, {})
                per = [o.get(j, [0.0, 0.0, 0.0]) for j in range(len(v))]
                t = carousel_tfeat(per)
                if rich:
                    t = np.concatenate([t, rich_extra(g_st[k][:len(v)], g_em[k][:len(v)])])
                items.append({"src": gd.name, "key": k, "pair": k.rsplit("|", 1)[0] + "@" + gd.name,
                              "variant": it["variant"], "case": str(it["carousel_id"]),
                              "uid": last[str(it["carousel_id"])], "V": v.astype(np.float32), "t": t})
        by = collections.defaultdict(dict)
        for it in items:
            by[it["pair"]][it["variant"]] = it
        pairs = [(p["orig"], p["notext"]) for p in by.values() if "orig" in p and "notext" in p]
        # v3.1 synthetic overlay set (make_overlay_set.py): clean vs garbled text at the same area level
        garble = [(p[f"clean_{lv}"], p[f"garbled_{lv}"]) for p in by.values() for lv in ("light", "heavy", "full", "light_edge")
                  if f"clean_{lv}" in p and f"garbled_{lv}" in p]
        return {"items": items, "pairs": pairs, "garble": garble}

    def gen_tensors(self, its):
        n = len(its)
        V = torch.zeros(n, v2.MAXI, 768, device=self.dev); M = torch.zeros(n, v2.MAXI, dtype=torch.bool, device=self.dev)
        uid = torch.tensor([it["uid"] for it in its], device=self.dev)
        for i, it in enumerate(its):
            k = len(it["V"])
            V[i, :k] = torch.from_numpy(it["V"]).to(self.dev); M[i, :k] = True
        st = self.d.struct[uid].clone()
        st[:, v2.STRUCT_DIM - 2] = M.sum(1).float() / v2.MAXI
        T = torch.tensor(np.stack([it["t"] for it in its]), device=self.dev)
        return V, M, self.d.title[uid], self.d.query.unsqueeze(0).expand(n, -1), st, T

    def unit_inputs(self, uids):
        aw = self.d.u_aw[uids]
        q = self.d.query.unsqueeze(0).expand(len(uids), -1)
        return self.d.V[aw], self.d.M[aw], self.d.title[uids], q, self.d.struct[uids], self.T_aw[aw]


def split_sets(D, split):
    d = D.d
    if split == "ALL":
        tr_p = np.ones(len(d.p_camp), bool)
        te_u = np.zeros(d.n_units, bool)
    else:
        items, camps, te = v2.split_sets(d, split, "ctr20")
        tr_p = np.zeros(len(d.p_camp), bool); tr_p[items] = True
        te_u = np.zeros(d.n_units, bool); te_u[te] = True
        return items, camps, np.flatnonzero(te_u)
    m = tr_p & d.p_is20
    items = np.flatnonzero(m)
    return items, d.p_camp[items], np.flatnonzero(te_u)


def gen_train_mask(D, split, pairs, date_filter=False):
    """generated pairs usable for training in this split: case fold ≠ test fold (f-splits); fold ≠ B for split B;
    v3.1 (date_filter): for OOT only cases whose carousel has NO unit on/after the cutoff (strictly pre-cutoff)."""
    if split.startswith("f"):
        k = split[1:]
        return np.array([D.u_fold[o["uid"]] != k for o, _ in pairs])
    if split == "OOT" and date_filter:
        return np.array([D.aw_max_date[D.u_awi[o["uid"]]] < C.SPLIT for o, _ in pairs])
    if split == "B" and date_filter:
        return np.array([D.u_fold[o["uid"]] != "B" for o, _ in pairs])
    return np.ones(len(pairs), bool)


def train_unit_mask(D, split):
    """units the model of this split trains on (for split-scoped mu / INLP / probe / t_max fitting)."""
    if split == "ALL":
        return np.ones(D.d.n_units, bool)
    if split == "OOT":
        return D.d.u_date < C.SPLIT
    if split == "B":
        return D.u_fold != "B"
    return D.u_fold != split[1:]


def split_real(D, split, scope):
    """(X_real, Y_real, mu) restricted to images of awemes with a training unit (scope='train') or all (old v3)."""
    if scope != "train":
        return D.X_real, D.Y_real, D.mu
    aw_tr = np.zeros(len(D.aw_max_date), bool)
    aw_tr[D.u_awi[train_unit_mask(D, split)]] = True
    m = aw_tr[D.img_aw]
    X = D.X_real[m]
    return X, D.Y_real[m], X.mean(0)


def fit_projection(D, a, train_pairs, real=None):
    X, Y, mu = real if real is not None else (D.X_real, D.Y_real, D.mu)
    U = []
    if a.real_k > 0:
        Xc = X[::a.real_sub] - mu
        U.append(inlp(Xc, Y[::a.real_sub, 1], a.real_k))
    if a.gen_k > 0 and train_pairs:
        Dm = []
        for o, n in train_pairs:
            k = min(len(o["V"]), len(n["V"]))
            Dm.append(o["V"][:k] - n["V"][:k])
        Dm = np.concatenate(Dm)
        _, _, Vt = np.linalg.svd(Dm, full_matrices=False)
        U.append(Vt[:a.gen_k])
    if not U:
        return np.zeros((0, 768), np.float32)
    Q, _ = np.linalg.qr(np.concatenate(U).T)
    return Q.T.astype(np.float32)


def fit_probe(D, real=None):
    X, Y, mu = real if real is not None else (D.X_real, D.Y_real, D.mu)
    Xc = X[::2] - mu
    W, b = [], []
    for j in range(3):
        y = Y[::2, j]
        W.append(ridge(Xc, y - y.mean())); b.append(y.mean())
    return np.stack(W).astype(np.float32), np.array(b, np.float32)


# ------------------------------------------------------------------ training
def run_one(a, D, split, seed, rd):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed * 1000 + SPLITS.index(split))
    dev = D.dev
    d = D.d
    items, camps, test_u = split_sets(D, split)
    pairs = D.gen["pairs"]
    gmask = gen_train_mask(D, split, pairs, a.gen_date_filter)
    tr_all = [p for p, m in zip(pairs, gmask) if m]
    sel = lambda lst, names: [p for p in lst if not names or p[0]["src"] in names]  # noqa: E731
    pc_pairs = sel(tr_all, a.pc_dirs.split(",") if a.pc_dirs else [])
    tr_pairs = sel(tr_all, a.tie_dirs.split(",") if a.tie_dirs else [])
    gp = D.gen["garble"]
    gb_pairs = []
    if a.garble_w > 0 and gp:
        gmask2 = gen_train_mask(D, split, gp, a.gen_date_filter)
        gb_pairs = sel([p for p, m in zip(gp, gmask2) if m], a.garble_dirs.split(",") if a.garble_dirs else [])
    net = V3Net(v2.STRUCT_DIM, text_mode=a.text, dropout=a.dropout, t_clip=a.t_clip).to(dev)
    real = split_real(D, split, a.fit_scope)
    U = fit_projection(D, a, pc_pairs, real)
    net.mu.copy_(torch.tensor(real[2])); net.U = torch.tensor(U, device=dev)
    if a.text == "probe":
        W, b = fit_probe(D, real)
        net.probe_w.copy_(torch.tensor(W)); net.probe_b.copy_(torch.tensor(b))
    if a.t_clip:
        aw_tr = np.zeros(len(D.aw_max_date), bool)
        aw_tr[D.u_awi[train_unit_mask(D, split)]] = True
        aw_tr &= D.aw_has_ocr
        net.t_max.copy_(torch.tensor(np.quantile(D.T_aw[:, :TDIM].cpu().numpy()[aw_tr], 0.99, axis=0), dtype=torch.float32))
    g_params = list(net.g.parameters()) if hasattr(net, "g") else []
    gid = {id(p) for p in g_params}
    groups = [{"params": [p for p in net.parameters() if id(p) not in gid], "lr": a.lr, "weight_decay": a.wd}]
    if g_params:
        groups.append({"params": g_params, "lr": a.g_lr or a.lr, "weight_decay": a.g_wd if a.g_wd is not None else a.wd})
    opt = torch.optim.AdamW(groups)
    base_lrs = [g["lr"] for g in opt.param_groups]
    n_ep = len(v2.epoch_items(items, camps, "cap", np.random.default_rng(0)))
    total = a.epochs * math.ceil(n_ep / a.batch)
    warm = max(1, int(0.05 * total))
    lam = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))  # noqa: E731
    settings = {k: getattr(a, k) for k in ("name", "real_k", "gen_k", "text", "tie_w", "tie_batch", "tie_target", "pc_dirs", "tie_dirs", "g_lr", "g_wd", "fit_scope",
                                           "gen_date_filter", "t_clip", "garble_w", "garble_dirs", "epochs",
                                           "batch", "lr", "wd", "dropout")}
    settings.update(split=split, seed=seed, n_train_pairs=int(len(items)), n_train_campaigns=len(set(camps)),
                    n_test_units=int(len(test_u)), n_tie_pairs=len(tr_pairs), n_pc_pairs=len(pc_pairs), n_garble_pairs=len(gb_pairs),
                    n_real_imgs_fit=int(len(real[0])), oot_cut=C.SPLIT,
                    t_max=net.t_max.tolist() if a.t_clip else None, proj_dim=int(U.shape[0]),
                    total_steps=total, feed=str(C.FEED), gen_dirs=a.gen_dirs, label="ctr20", samp="cap",
                    started_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(rd, exist_ok=True)
    json.dump(settings, open(os.path.join(rd, "settings.json"), "w"), indent=1)
    mf = open(os.path.join(rd, "metrics.jsonl"), "w")
    ua = torch.tensor(d.p_ua[items], device=dev); ub = torch.tensor(d.p_ub[items], device=dev)
    tgt = torch.tensor(d.p_y20[items], device=dev)
    if a.tie_w > 0 and tr_pairs:
        TO = D.gen_tensors([o for o, _ in tr_pairs]); TN = D.gen_tensors([n for _, n in tr_pairs])
    if gb_pairs:
        GC = D.gen_tensors([c for c, _ in gb_pairs]); GG = D.gen_tensors([g for _, g in gb_pairs])
    step, t0, run_l, run_t = 0, time.time(), [], []
    net.train()
    for ep in range(a.epochs):
        order = v2.epoch_items(items, camps, "cap", rng)
        for s in range(0, len(order), a.batch):
            j = torch.tensor(order[s:s + a.batch], device=dev)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lam(step)
            logit = net.score(*D.unit_inputs(ua[j])) - net.score(*D.unit_inputs(ub[j]))
            loss = F.binary_cross_entropy_with_logits(logit, tgt[j])
            run_l.append(float(loss))
            if a.tie_w > 0 and tr_pairs:
                k = torch.tensor(rng.choice(len(tr_pairs), min(a.tie_batch, len(tr_pairs)), replace=False), device=dev)
                lt = net.score(*[x[k] for x in TO]) - net.score(*[x[k] for x in TN])
                tl = F.binary_cross_entropy_with_logits(lt, torch.full_like(lt, a.tie_target))
                loss = loss + a.tie_w * tl
                run_t.append(float(tl))
            if gb_pairs:   # v3.1: clean overlay text must score above the same text garbled (same area, same image)
                k = torch.tensor(rng.choice(len(gb_pairs), min(a.tie_batch, len(gb_pairs)), replace=False), device=dev)
                lg = net.score(*[x[k] for x in GC]) - net.score(*[x[k] for x in GG])
                loss = loss + a.garble_w * F.softplus(-lg / a.garble_temp).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step(); step += 1
            if step % 50 == 0 or step == total:
                mf.write(json.dumps({"step": step, "epoch": ep + 1, "loss": round(float(np.mean(run_l)), 6),
                                     "tie_loss": round(float(np.mean(run_t)), 6) if run_t else None,
                                     "elapsed_s": round(time.time() - t0, 1)}) + "\n"); mf.flush()
                run_l, run_t = [], []
    mf.close()
    net.eval()
    with torch.no_grad():
        allu = np.arange(d.n_units)
        sc_all = torch.cat([net.score(*D.unit_inputs(torch.tensor(allu[i:i + 4096], device=dev)))
                            for i in range(0, len(allu), 4096)]).cpu().numpy()
        gits = D.gen["items"]
        gsc = torch.cat([net.score(*D.gen_tensors(gits[i:i + 512])) for i in range(0, len(gits), 512)]).cpu().numpy() if gits else []
    ck = {"model": net.state_dict(), "model_kind": "ctr_rm_v3", "text_mode": a.text, "t_clip": bool(a.t_clip), "tdim": tdim_of(a.text), "struct_dim": v2.STRUCT_DIM, "dim": 768,
          "settings": settings, "proj_dim": int(U.shape[0])}
    torch.save(ck, os.path.join(rd, "best.pt"))
    np.savez(os.path.join(rd, "scores.npz"), unit=test_u, score=sc_all[test_u].astype(np.float32))
    np.save(os.path.join(rd, "all_unit_scores.npy"), sc_all.astype(np.float32))
    json.dump({it["key"] + "@" + it["src"]: float(s) for it, s in zip(gits, gsc)}, open(os.path.join(rd, "gen_scores.json"), "w"))
    done = {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": step, "secs": round(time.time() - t0, 1)}
    json.dump(done, open(os.path.join(rd, "done.json"), "w"))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--real-k", type=int, default=0)
    ap.add_argument("--real-sub", type=int, default=3)
    ap.add_argument("--gen-k", type=int, default=0)
    ap.add_argument("--text", choices=["none", "ocr", "ocr_rich", "probe"], default="none")
    ap.add_argument("--tie-w", type=float, default=0.0)
    ap.add_argument("--tie-batch", type=int, default=32)
    ap.add_argument("--tie-target", type=float, default=0.5)
    ap.add_argument("--gen-dirs", default=str(C.GEN_DIR))
    ap.add_argument("--g-lr", type=float, default=0.0, help="lr of the text head g (default = --lr)")
    ap.add_argument("--g-wd", type=float, default=None)
    ap.add_argument("--pc-dirs", default="", help="gen dir names whose pairs feed the projection PCs (default all)")
    ap.add_argument("--tie-dirs", default="", help="gen dir names whose pairs feed the tie loss (default all)")
    # v3.1 (all default off = v3 behaviour)
    ap.add_argument("--fit-scope", choices=["all", "train"], default="all",
                    help="train: mu / INLP / probe / t_max fit only on images of the split's training units")
    ap.add_argument("--gen-date-filter", action="store_true",
                    help="OOT trains only on generated pairs of strictly pre-cutoff carousels; B excludes fold B")
    ap.add_argument("--t-clip", action="store_true", help="clamp OCR text features at the training 99th pct")
    ap.add_argument("--garble-w", type=float, default=0.0, help="weight of clean > garbled overlay ranking loss")
    ap.add_argument("--garble-temp", type=float, default=0.1)
    ap.add_argument("--garble-dirs", default="", help="gen dir names whose clean/garbled pairs feed that loss")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    D = V3Data(dev, a.gen_dirs.split(","), a.text)
    print(f"[data] units={D.d.n_units} real_imgs={len(D.X_real)} gen_items={len(D.gen['items'])} "
          f"tie_pairs={len(D.gen['pairs'])} load={time.time()-t0:.0f}s dev={dev}", flush=True)
    for seed in [int(s) for s in a.seeds.split(",")]:
        for split in a.splits.split(","):
            rd = os.path.join(a.exp, "runs", a.name, f"{split}_s{seed}")
            if os.path.exists(os.path.join(rd, "done.json")):
                print("skip", rd, flush=True)
                continue
            r = run_one(a, D, split, seed, rd)
            print(f"[run] {a.name} {split} s{seed} {json.dumps(r)}", flush=True)
    print("CFG_DONE", a.name, flush=True)


if __name__ == "__main__":
    main()
