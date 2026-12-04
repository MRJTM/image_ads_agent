#!/usr/bin/env python3
"""CTR RM v3.2 E1 training: V4-Bounded (bounded clean>garbled margin + real-pair differential anchor + area belt).

Same data, splits, architecture and recipe as V2 of the v3.1 rehearsal (`--gen-k 8 --text ocr --tie-w 1
--fit-scope train --gen-date-filter --t-clip`); the only differences are the v3.2 terms
(shared_context/code_dev/20261203_ctr_rm_v32_design.md §2 row 1, pre-registered in PREREGISTRATION.md):

  real pairs   BCE(s_a - s_b, y) is the main loss and is unchanged
               + w_distill * mean((Δs - Δs_anchor)²)       differential anchor: the frozen V2 model of the same
                 (fold, seed) is scored once on all units before training, so Δs_anchor is a constant; only real
                 pairs are distilled, so the synthetic terms must not rewrite the whole-image representation
  garbled      G = s(garbled) - s(clean);  w_garble * mean(relu(G/σ0 + m)²) — zero gradient once
               G <= -m·σ0, i.e. the margin is bounded (no softplus, no "bigger gap is better")
  area belt    D_lv = s(clean_lv) - s(none);  w_area * [ relu(D_heavy/σ0)² + relu(D_full/σ0)²
               + relu((max(D_heavy,D_full) - D_light)/σ0 - belt)² ] — heavy/full get no positive net reward
               and light may not fall more than `belt` sigma0 below the heavier layers
  sampling     every epoch the garbled pairs are rescored and the pairs that still violate the margin
               (G > -m·σ0) are boosted; both the garbled and the area batches are drawn **balanced** across
               strata (area layer x source generator) so no stratum can be drowned out

σ0 is the frozen I0 within-case SD (`--sigma0-json`, written by `--sigma0-only`), never the candidate's own SD.

  # 1) freeze the denominator once (uses the rehearsal V0 = I0 fold models)
  python ctr_rm_v32.py --sigma0-only --exp outputs/<ts>_ctr_rm_v32_e1 --sigma0-json <exp>/sigma0.json \
      --ctrl-exp outputs/20261201_235007_ctr_rm_v31_rehearsal
  # 2) train one m
  python ctr_rm_v32.py --exp <exp> --name M02 --m 0.2 --sigma0-json <exp>/sigma0.json \
      --anchor-exp outputs/20261201_235007_ctr_rm_v31_rehearsal --anchor-name V2 \
      --gen-k 8 --text ocr --tie-w 1 --fit-scope train --gen-date-filter --t-clip \
      --pc-dirs gen_textabl --tie-dirs gen_textabl --g-lr 3e-3 --g-wd 0.01 --splits f0,f1,f2,f3,f4
Outputs per run (same layout as ctr_rm_v3.py so eval_v3/eval_v32 can read it):
  settings.json, metrics.jsonl, best.pt, all_unit_scores.npy, gen_scores.json, scores.npz, done.json
plus `margins.json`: the end-of-training G per layer and D per layer (diagnostics; the guards re-measure them
independently in eval_v32.py with the frozen sigma0 and the case-CV protocol).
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
import torch.nn.functional as F

import v3common as C
import v32common as W
import ctr_rm_v3 as V3

LEVELS = W.LEVELS
DEFAULT_CTRL = str(C.REPO / "outputs/20261201_235007_ctr_rm_v31_rehearsal")


# ------------------------------------------------------------------ data
def index_gen(D):
    """(src, pair-key) -> variant -> item, reusing the items V3Data already loaded (no second npz read)."""
    by = collections.defaultdict(dict)
    for it in D.gen["items"]:
        by[(it["src"], it["key"].rsplit("|", 1)[0])][it["variant"]] = it
    return by


def build_pools(D):
    """Flat (clean, other) pair lists for the garbled / area terms + the stratum name of every pair.

    Stratum = area layer x source generator. Pools are NOT split-filtered here; the per-split mask is applied in
    `run_one`, because the tensor packs are built once for the whole run.
    """
    by = index_gen(D)
    out = {}
    for kind in ("garble", "area"):
        flat, strat = [], []
        for (src, pk), v in by.items():
            for lv in LEVELS:
                c = v.get(f"clean_{lv}")
                if c is None:
                    continue
                other = v.get(f"garbled_{lv}") if kind == "garble" else v.get("none")
                if other is None:
                    continue
                flat.append((c, other))
                strat.append((lv, W.gen_tag(c)))
        out[kind] = {"pairs": flat, "strat": strat}
    return out


def strata_names(pools):
    return sorted({s for kind in pools.values() for s in kind["strat"]})


def split_strata(D, pools, kind, strata, split, date_filter):
    """(allowed global pair indices, stratum ids of those pairs, per-stratum index arrays into `allowed`)."""
    ids = np.array([strata.index(s) for s in pools[kind]["strat"]], np.int64)
    keep = np.array(V3.gen_train_mask(D, split, pools[kind]["pairs"], date_filter), bool)
    allowed = np.flatnonzero(keep)
    sub = ids[allowed]
    pool = [np.flatnonzero(sub == s) for s in range(len(strata))]
    return allowed, sub, pool


def sample_pool(pool, weights, k, rng):
    """Draw k pairs balanced across strata (k // S each, remainder to random strata); within a stratum by weight."""
    ns = len(pool)
    if ns == 0 or k <= 0:
        return np.zeros(0, np.int64)
    alloc = np.full(ns, k // ns, np.int64)
    rem = k - int(alloc.sum())
    if rem > 0:
        alloc[rng.choice(ns, rem, replace=False)] += 1
    out = []
    for s, pool_s in enumerate(pool):
        n = int(alloc[s])
        if n <= 0 or len(pool_s) == 0:
            continue
        p = None
        if weights is not None:
            w = np.asarray(weights[pool_s], np.float64)
            p = w / w.sum() if w.sum() > 0 else None
        out.append(rng.choice(pool_s, n, replace=(n > len(pool_s)), p=p))
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def hard_weights(net, GC, GG, allowed, s0, m, boost, dev, bs=512):
    """1 + boost for the pairs that still violate the margin (G > -m·σ0); rescored once per epoch."""
    net.eval()
    out = np.zeros(len(allowed), np.float64)
    with torch.no_grad():
        for i in range(0, len(allowed), bs):
            idx = torch.from_numpy(allowed[i:i + bs]).to(dev)
            lg = net.score(*[x[idx] for x in GC]) - net.score(*[x[idx] for x in GG])
            out[i:i + len(idx)] = (lg / s0).cpu().numpy()
    net.train()
    return 1.0 + boost * (out > -m), out


# ------------------------------------------------------------------ checkpoints
def load_net(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = V3.V3Net(ck["struct_dim"], text_mode=ck["text_mode"], t_clip=ck.get("t_clip", False))
    net.load_state_dict(ck["model"])
    return net.eval().to(dev), ck


def anchor_ckpt(exp, name, split, seed):
    for sd in (seed, 42):
        p = Path(exp) / "runs" / name / f"{split}_s{sd}" / "best.pt"
        if p.is_file():
            return p
    raise SystemExit(f"[anchor] no checkpoint under {exp}/runs/{name}/{split}_s<seed>/best.pt")


# ------------------------------------------------------------------ sigma0
def base_plan_groups(D):
    """case -> indices in D.gen['items'] of the 4 RL plans of gen_textabl/base (variant 'orig')."""
    g = collections.defaultdict(list)
    for i, it in enumerate(D.gen["items"]):
        if it["src"] != "gen_textabl" or it["variant"] != "orig":
            continue
        if str(it["key"]).split("|")[0] != "base":
            continue
        g[it["case"]].append(i)
    return g


def compute_sigma0(D, ctrl_exp, split, seeds, dev):
    """sigma0 of one split = mean over that split's *training* cases of the within-case SD of the 4 plans under
    the seed-mean V0 (=I0) model of that split. No generated guard item and no candidate score enters."""
    groups = base_plan_groups(D)
    cases = [(c, ix) for c, ix in groups.items()
             if len(ix) >= 2 and D.u_fold[D.gen["items"][ix[0]]["uid"]] != split[1:]]
    nets = [load_net(anchor_ckpt(ctrl_exp, "V0", split, sd), dev)[0] for sd in seeds]
    sds = []
    for c, ix in cases:
        tens = D.gen_tensors([D.gen["items"][i] for i in ix])
        s = np.mean([W.net_scores(net, tens) for net in nets], 0)
        sds.append(float(np.std(s, ddof=1)))
    return (float(np.mean(sds)) if sds else float("nan")), len(sds)


# ------------------------------------------------------------------ training
def run_one(a, D, pools, strata, split, seed, rd, s0):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed * 1000 + V3.SPLITS.index(split))
    dev = D.dev
    d = D.d
    items, camps, test_u = V3.split_sets(D, split)
    pairs = D.gen["pairs"]
    gmask = V3.gen_train_mask(D, split, pairs, a.gen_date_filter)
    tr_all = [p for p, m in zip(pairs, gmask) if m]
    sel = lambda lst, names: [p for p in lst if not names or p[0]["src"] in names]  # noqa: E731
    pc_pairs = sel(tr_all, a.pc_dirs.split(",") if a.pc_dirs else [])
    tr_pairs = sel(tr_all, a.tie_dirs.split(",") if a.tie_dirs else [])
    # ---- v3.2 pools: pairs legal for this split (case fold != test fold), flat index space shared by all splits
    allowed, sub, pool = {}, {}, {}
    for kind in ("garble", "area"):
        allowed[kind], sub[kind], pool[kind] = split_strata(D, pools, kind, strata, split, a.gen_date_filter)
    n_g, n_a = len(allowed["garble"]), len(allowed["area"])
    net = V3.V3Net(V3.v2.STRUCT_DIM, text_mode=a.text, dropout=a.dropout, t_clip=a.t_clip).to(dev)
    real = V3.split_real(D, split, a.fit_scope)
    U = V3.fit_projection(D, a, pc_pairs, real)
    net.mu.copy_(torch.tensor(real[2])); net.U = torch.tensor(U, device=dev)
    if a.text == "probe":
        Wt, b = V3.fit_probe(D, real)
        net.probe_w.copy_(torch.tensor(Wt)); net.probe_b.copy_(torch.tensor(b))
    if a.t_clip:
        aw_tr = np.zeros(len(D.aw_max_date), bool)
        aw_tr[D.u_awi[V3.train_unit_mask(D, split)]] = True
        aw_tr &= D.aw_has_ocr
        net.t_max.copy_(torch.tensor(np.quantile(D.T_aw[:, :V3.TDIM].cpu().numpy()[aw_tr], 0.99, axis=0),
                                     dtype=torch.float32))
    g_params = list(net.g.parameters()) if hasattr(net, "g") else []
    gid = {id(p) for p in g_params}
    groups = [{"params": [p for p in net.parameters() if id(p) not in gid], "lr": a.lr, "weight_decay": a.wd}]
    if g_params:
        groups.append({"params": g_params, "lr": a.g_lr or a.lr, "weight_decay": a.g_wd if a.g_wd is not None else a.wd})
    opt = torch.optim.AdamW(groups)
    base_lrs = [g["lr"] for g in opt.param_groups]
    n_ep = len(V3.v2.epoch_items(items, camps, "cap", np.random.default_rng(0)))
    total = a.epochs * math.ceil(n_ep / a.batch)
    warm = max(1, int(0.05 * total))
    lam = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))  # noqa: E731
    # ---- frozen real-pair anchor: score every unit once with the V2 model of the same (split, seed)
    acp = anchor_ckpt(a.anchor_exp, a.anchor_name, split, seed)
    anet, _ = load_net(acp, dev)
    with torch.no_grad():
        allu = torch.arange(d.n_units, device=dev)
        s_anchor = torch.cat([anet.score(*D.unit_inputs(allu[i:i + 4096]))
                              for i in range(0, len(allu), 4096)]).cpu().numpy()
    adelta = torch.tensor(s_anchor[d.p_ua[items]] - s_anchor[d.p_ub[items]], device=dev, dtype=torch.float32)
    del anet, s_anchor
    settings = {k: getattr(a, k) for k in ("name", "real_k", "gen_k", "text", "tie_w", "tie_batch", "tie_target",
                                           "pc_dirs", "tie_dirs", "g_lr", "g_wd", "fit_scope", "gen_date_filter",
                                           "t_clip", "epochs", "batch", "lr", "wd", "dropout", "m", "distill_w",
                                           "area_w", "area_belt", "garble_w", "garble_batch", "area_batch",
                                           "hard_boost")}
    settings.update(split=split, seed=seed, n_train_pairs=int(len(items)), n_train_campaigns=len(set(camps)),
                    n_test_units=int(len(test_u)), n_tie_pairs=len(tr_pairs), n_pc_pairs=len(pc_pairs),
                    n_garble_pairs=n_g, n_area_pairs=n_a, n_real_imgs_fit=int(len(real[0])), oot_cut=C.SPLIT,
                    sigma0=float(s0), t_max=net.t_max.tolist() if a.t_clip else None, proj_dim=int(U.shape[0]),
                    total_steps=total, feed=str(C.FEED), gen_dirs=a.gen_dirs, label="ctr20", samp="cap",
                    model="v4bounded", anchor=str(acp), anchor_name=a.anchor_name,
                    started_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(rd, exist_ok=True)
    json.dump(settings, open(os.path.join(rd, "settings.json"), "w"), indent=1)
    mf = open(os.path.join(rd, "metrics.jsonl"), "w")
    ua = torch.tensor(d.p_ua[items], device=dev); ub = torch.tensor(d.p_ub[items], device=dev)
    tgt = torch.tensor(d.p_y20[items], device=dev)
    if a.tie_w > 0 and tr_pairs:
        TO = D.gen_tensors([o for o, _ in tr_pairs]); TN = D.gen_tensors([n for _, n in tr_pairs])
    if n_g:
        GC = D.gen_tensors([p[0] for p in pools["garble"]["pairs"]])
        GG = D.gen_tensors([p[1] for p in pools["garble"]["pairs"]])
    if n_a:
        AC = D.gen_tensors([p[0] for p in pools["area"]["pairs"]])
        AN = D.gen_tensors([p[1] for p in pools["area"]["pairs"]])
        lv_id_all = torch.tensor([LEVELS.index(p[0]["variant"].split("_", 1)[1])
                                  for p in pools["area"]["pairs"]], device=dev)
    step, t0, run_l, run_t = 0, time.time(), [], []
    net.train()
    hard_log = []
    for ep in range(a.epochs):
        order = V3.v2.epoch_items(items, camps, "cap", rng)
        gw, gvals = (hard_weights(net, GC, GG, allowed["garble"], s0, a.m, a.hard_boost, dev)
                     if n_g else (None, np.zeros(0)))
        if n_g:
            row = {"event": "hard_pass", "epoch": ep + 1, "n_pairs": int(n_g),
                   "g_mean_sd": round(float(gvals.mean()), 4),
                   "frac_violating": round(float((gvals > -a.m).mean()), 4),
                   "g_p10_sd": round(float(np.percentile(gvals, 10)), 4),
                   "g_p90_sd": round(float(np.percentile(gvals, 90)), 4),
                   "per_stratum": {f"{strata[s][0]}|{strata[s][1]}":
                                   [int((sub["garble"] == s).sum()),
                                    round(float((gvals[sub["garble"] == s] > -a.m).mean()), 3)]
                                   for s in range(len(strata)) if int((sub["garble"] == s).sum())}}
            hard_log.append(row)
            mf.write(json.dumps(row) + "\n"); mf.flush()
        for st in range(0, len(order), a.batch):
            j = torch.tensor(order[st:st + a.batch], device=dev)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lam(step)
            logit = net.score(*D.unit_inputs(ua[j])) - net.score(*D.unit_inputs(ub[j]))
            loss = F.binary_cross_entropy_with_logits(logit, tgt[j])
            run_l.append(float(loss))
            if a.distill_w > 0:                      # real pairs only: keep the frozen V2 function on real ranking
                loss = loss + a.distill_w * ((logit - adelta[j]) ** 2).mean()
            if a.tie_w > 0 and tr_pairs:
                k = torch.tensor(rng.choice(len(tr_pairs), min(a.tie_batch, len(tr_pairs)), replace=False), device=dev)
                lt = net.score(*[x[k] for x in TO]) - net.score(*[x[k] for x in TN])
                tl = F.binary_cross_entropy_with_logits(lt, torch.full_like(lt, a.tie_target))
                loss = loss + a.tie_w * tl
                run_t.append(float(tl))
            if n_g:                                  # bounded: relu(G/s0 + m)^2 is exactly 0 once G <= -m*s0
                kl = sample_pool(pool["garble"], gw, a.garble_batch, rng)
                if len(kl):
                    k = torch.from_numpy(allowed["garble"][kl]).to(dev)
                    lg = net.score(*[x[k] for x in GC]) - net.score(*[x[k] for x in GG])
                    loss = loss + a.garble_w * (F.relu(lg / s0 + a.m) ** 2).mean()
            if n_a:                                  # light >= heavy >= full belt; heavy/full get no net reward
                kl = sample_pool(pool["area"], None, a.area_batch, rng)
                if len(kl):
                    k = torch.from_numpy(allowed["area"][kl]).to(dev)
                    dd = net.score(*[x[k] for x in AC]) - net.score(*[x[k] for x in AN])
                    did = lv_id_all[k]
                    dsum = torch.zeros(len(LEVELS), device=dev).index_add_(0, did, dd)
                    dcnt = torch.zeros(len(LEVELS), device=dev).index_add_(0, did, torch.ones_like(dd))
                    dm = dsum / dcnt.clamp_min(1.0)
                    belt = (F.relu(dm[1] / s0) ** 2 + F.relu(dm[2] / s0) ** 2
                            + F.relu((torch.maximum(dm[1], dm[2]) - dm[0]) / s0 - a.area_belt) ** 2)
                    loss = loss + a.area_w * belt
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
        gsc = (torch.cat([net.score(*D.gen_tensors(gits[i:i + 512])) for i in range(0, len(gits), 512)]).cpu().numpy()
               if gits else np.zeros(0))
        # end-of-training margins (diagnostics; eval_v32 re-measures them with the frozen sigma0 and case-CV)
        marg = {}
        for kind, A, B in (("garble", GC if n_g else None, GG if n_g else None),
                           ("area", AC if n_a else None, AN if n_a else None)):
            if A is None:
                continue
            lg = (net.score(*A) - net.score(*B)) / s0
            lv = torch.tensor([LEVELS.index(pools[kind]["pairs"][int(i)][0]["variant"].split("_", 1)[1])
                               for i in allowed[kind]], device=dev)
            for li, lname in enumerate(LEVELS):
                selm = lv == li
                if int(selm.sum()):
                    marg[f"{kind}_{lname}_sd"] = round(float(lg[selm].mean()), 4)
            if kind == "garble":
                marg["garble_frac_violating"] = round(float((lg > -a.m).mean()), 4)
    ck = {"model": net.state_dict(), "model_kind": "ctr_rm_v32", "text_mode": a.text, "t_clip": bool(a.t_clip),
          "tdim": V3.tdim_of(a.text), "struct_dim": V3.v2.STRUCT_DIM, "dim": 768, "settings": settings,
          "proj_dim": int(U.shape[0]), "m": float(a.m), "sigma0": float(s0)}
    torch.save(ck, os.path.join(rd, "best.pt"))
    np.savez(os.path.join(rd, "scores.npz"), unit=test_u, score=sc_all[test_u].astype(np.float32))
    np.save(os.path.join(rd, "all_unit_scores.npy"), sc_all.astype(np.float32))
    json.dump({it["key"] + "@" + it["src"]: float(s) for it, s in zip(gits, gsc)},
              open(os.path.join(rd, "gen_scores.json"), "w"))
    json.dump({"margins": marg, "hard_pass": hard_log}, open(os.path.join(rd, "margins.json"), "w"), indent=1)
    done = {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": step, "secs": round(time.time() - t0, 1)}
    json.dump(done, open(os.path.join(rd, "done.json"), "w"))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--name", default="M02")
    ap.add_argument("--m", type=float, default=0.2, help="bounded clean-garbled margin in sigma0 units")
    ap.add_argument("--sigma0-json", default="", help="frozen denominator (required unless --sigma0-only)")
    ap.add_argument("--sigma0-only", action="store_true", help="only write --sigma0-json from the V0 (=I0) models")
    ap.add_argument("--ctrl-exp", default=DEFAULT_CTRL, help="exp holding the V0/V2 control runs (rehearsal)")
    ap.add_argument("--anchor-exp", default=DEFAULT_CTRL, help="exp holding the real-pair anchor (V2)")
    ap.add_argument("--anchor-name", default="V2")
    ap.add_argument("--distill-w", type=float, default=2.0, help="weight of the real-pair differential anchor")
    ap.add_argument("--area-w", type=float, default=0.05, help="weight of the light>=heavy>=full belt")
    ap.add_argument("--area-belt", type=float, default=0.3, help="allowed D_light shortfall vs heavy/full (sigma0)")
    ap.add_argument("--garble-w", type=float, default=0.05, help="weight of the bounded garbled margin (V4 used 0.05)")
    ap.add_argument("--garble-batch", type=int, default=32)
    ap.add_argument("--area-batch", type=int, default=32)
    ap.add_argument("--hard-boost", type=float, default=4.0, help="sampling weight multiplier for margin violators")
    # recipe flags: same meaning and defaults as ctr_rm_v3.py
    ap.add_argument("--real-k", type=int, default=0)
    ap.add_argument("--real-sub", type=int, default=3)
    ap.add_argument("--gen-k", type=int, default=0)
    ap.add_argument("--text", choices=["none", "ocr", "ocr_rich", "probe"], default="none")
    ap.add_argument("--tie-w", type=float, default=0.0)
    ap.add_argument("--tie-batch", type=int, default=32)
    ap.add_argument("--tie-target", type=float, default=0.5)
    ap.add_argument("--gen-dirs", default=str(C.GEN_DIR))
    ap.add_argument("--g-lr", type=float, default=0.0)
    ap.add_argument("--g-wd", type=float, default=None)
    ap.add_argument("--pc-dirs", default="")
    ap.add_argument("--tie-dirs", default="")
    ap.add_argument("--fit-scope", choices=["all", "train"], default="all")
    ap.add_argument("--gen-date-filter", action="store_true")
    ap.add_argument("--t-clip", action="store_true")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--splits", default="f0,f1,f2,f3,f4")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cpu", help="cpu by default: E1 reuses the caches and must not touch the GPUs")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    seeds = [int(s) for s in a.seeds.split(",")]
    splits = a.splits.split(",")
    t0 = time.time()
    D = V3.V3Data(dev, a.gen_dirs.split(","), a.text)
    pools = build_pools(D)
    strata = strata_names(pools)
    print(f"[data] units={D.d.n_units} real_imgs={len(D.X_real)} gen_items={len(D.gen['items'])} "
          f"tie_pairs={len(D.gen['pairs'])} garble_pairs={len(pools['garble']['pairs'])} "
          f"area_pairs={len(pools['area']['pairs'])} strata={strata} load={time.time() - t0:.0f}s dev={dev}",
          flush=True)
    if a.sigma0_only:
        if not a.sigma0_json:
            raise SystemExit("--sigma0-only needs --sigma0-json <path>")
        sig = {"definition": "mean over the split's training cases (unit fold != test fold) of the within-case SD of "
                             "the 4 original plans of gen_textabl/base, under the seed-mean V0 (=I0) model of that "
                             "split; no guard item, no candidate score enters",
               "source": {"ctrl_exp": a.ctrl_exp, "name": "V0", "seeds": seeds, "gen": "gen_textabl/base|orig",
                          "n_plans_per_case": 4},
               "sigma0": {}, "n_cases": {}, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "feed": str(C.FEED)}
        for split in splits:
            s0, n = compute_sigma0(D, a.ctrl_exp, split, seeds, dev)
            sig["sigma0"][split] = s0; sig["n_cases"][split] = n
            print(f"[sigma0] {split} {s0:.5f} (n_cases={n})", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.sigma0_json)) or ".", exist_ok=True)
        json.dump(sig, open(a.sigma0_json, "w"), indent=1)
        print("SIGMA0_DONE", a.sigma0_json, flush=True)
        return
    if not a.sigma0_json:
        raise SystemExit("--sigma0-json is required (the frozen I0 denominator); run --sigma0-only first")
    sig, _ = W.load_sigma0(a.sigma0_json, splits)
    if a.distill_w <= 0 and a.garble_w <= 0 and a.area_w <= 0:
        raise SystemExit("all v3.2 terms are off: this would just re-train V2")
    for seed in seeds:
        for split in splits:
            rd = os.path.join(a.exp, "runs", a.name, f"{split}_s{seed}")
            if os.path.exists(os.path.join(rd, "done.json")):
                print("skip", rd, flush=True)
                continue
            r = run_one(a, D, pools, strata, split, seed, rd, sig[split])
            print(f"[run] {a.name} {split} s{seed} {json.dumps(r)}", flush=True)
    print("CFG_DONE", a.name, flush=True)


if __name__ == "__main__":
    main()
