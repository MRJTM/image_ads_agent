"""CTR RM v3.2 E1 训练入口（从 ``model/ctr_rm_v3_2.py`` 的 ``__main__`` 循环原样搬出）。

支持 ``--sigma0-only`` 冻结对照组分母，或按 ``--seeds × --splits`` 训练；``run_one`` 与 ``main``
逐行未改，分层池/σ0/锚定模型等构件仍在 ``model/ctr_rm_v3_2.py``。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.eval import v3common as C  # noqa: E402
from code.reward.ctr.eval import v32common as W  # noqa: E402
from code.reward.ctr.model import ctr_rm_v3 as V3  # noqa: E402
from code.reward.ctr.model.ctr_rm_v3_2 import (  # noqa: E402
    DEFAULT_CTRL,
    LEVELS,
    anchor_ckpt,
    build_pools,
    compute_sigma0,
    hard_weights,
    load_net,
    sample_pool,
    split_strata,
    strata_names,
)


def run_one(a, data, pools, strata, split, seed, rd, s0):
    """执行单个 `(split, seed)` 的 v3.2 训练：真实 pairwise BCE + V2 差分锚定蒸馏 + tie + 分层 garble/area 项，并落盘 `best.pt`/`margins.json`。"""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed * 1000 + V3.SPLITS.index(split))
    dev = data.dev
    d = data.d
    items, camps, test_u = V3.split_sets(data, split)
    pairs = data.gen["pairs"]
    gmask = V3.gen_train_mask(data, split, pairs, a.gen_date_filter)
    tr_all = [p for p, m in zip(pairs, gmask) if m]
    sel = lambda lst, names: [p for p in lst if not names or p[0]["src"] in names]  # noqa: E731
    pc_pairs = sel(tr_all, a.pc_dirs.split(",") if a.pc_dirs else [])
    tr_pairs = sel(tr_all, a.tie_dirs.split(",") if a.tie_dirs else [])
    # ---- v3.2 pools: pairs legal for this split (case fold != test fold), flat index space shared by all splits
    allowed, sub, pool = {}, {}, {}
    for kind in ("garble", "area"):
        allowed[kind], sub[kind], pool[kind] = split_strata(data, pools, kind, strata, split, a.gen_date_filter)
    n_g, n_a = len(allowed["garble"]), len(allowed["area"])
    model = V3.CTRRewardModelV3(V3.v2.STRUCT_DIM, text_mode=a.text, dropout=a.dropout, t_clip=a.t_clip).to(dev)
    real = V3.split_real(data, split, a.fit_scope)
    U = V3.fit_projection(data, a, pc_pairs, real)
    model.mu.copy_(torch.tensor(real[2])); model.U = torch.tensor(U, device=dev)
    if a.text == "probe":
        Wt, b = V3.fit_probe(data, real)
        model.probe_w.copy_(torch.tensor(Wt)); model.probe_b.copy_(torch.tensor(b))
    if a.t_clip:
        aw_tr = np.zeros(len(data.aw_max_date), bool)
        aw_tr[data.u_awi[V3.train_unit_mask(data, split)]] = True
        aw_tr &= data.aw_has_ocr
        model.t_max.copy_(torch.tensor(np.quantile(data.T_aw[:, :V3.TDIM].cpu().numpy()[aw_tr], 0.99, axis=0),
                                       dtype=torch.float32))
    g_params = list(model.g.parameters()) if hasattr(model, "g") else []
    gid = {id(p) for p in g_params}
    groups = [{"params": [p for p in model.parameters() if id(p) not in gid], "lr": a.lr, "weight_decay": a.wd}]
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
        s_anchor = torch.cat([anet.score(*data.unit_inputs(allu[i:i + 4096]))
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
                    sigma0=float(s0), t_max=model.t_max.tolist() if a.t_clip else None, proj_dim=int(U.shape[0]),
                    total_steps=total, feed=str(C.FEED), gen_dirs=a.gen_dirs, label="ctr20", samp="cap",
                    model="v4bounded", anchor=str(acp), anchor_name=a.anchor_name,
                    started_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(rd, exist_ok=True)
    json.dump(settings, open(os.path.join(rd, "settings.json"), "w"), indent=1)
    mf = open(os.path.join(rd, "metrics.jsonl"), "w")
    ua = torch.tensor(d.p_ua[items], device=dev); ub = torch.tensor(d.p_ub[items], device=dev)
    tgt = torch.tensor(d.p_y20[items], device=dev)
    if a.tie_w > 0 and tr_pairs:
        TO = data.gen_tensors([o for o, _ in tr_pairs]); TN = data.gen_tensors([n for _, n in tr_pairs])
    if n_g:
        GC = data.gen_tensors([p[0] for p in pools["garble"]["pairs"]])
        GG = data.gen_tensors([p[1] for p in pools["garble"]["pairs"]])
    if n_a:
        AC = data.gen_tensors([p[0] for p in pools["area"]["pairs"]])
        AN = data.gen_tensors([p[1] for p in pools["area"]["pairs"]])
        lv_id_all = torch.tensor([LEVELS.index(p[0]["variant"].split("_", 1)[1])
                                  for p in pools["area"]["pairs"]], device=dev)
    step, t0, run_l, run_t = 0, time.time(), [], []
    model.train()
    hard_log = []
    for ep in range(a.epochs):
        order = V3.v2.epoch_items(items, camps, "cap", rng)
        gw, gvals = (hard_weights(model, GC, GG, allowed["garble"], s0, a.m, a.hard_boost, dev)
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
            logit = model.score(*data.unit_inputs(ua[j])) - model.score(*data.unit_inputs(ub[j]))
            loss = F.binary_cross_entropy_with_logits(logit, tgt[j])
            run_l.append(float(loss))
            if a.distill_w > 0:                      # real pairs only: keep the frozen V2 function on real ranking
                loss = loss + a.distill_w * ((logit - adelta[j]) ** 2).mean()
            if a.tie_w > 0 and tr_pairs:
                k = torch.tensor(rng.choice(len(tr_pairs), min(a.tie_batch, len(tr_pairs)), replace=False), device=dev)
                lt = model.score(*[x[k] for x in TO]) - model.score(*[x[k] for x in TN])
                tl = F.binary_cross_entropy_with_logits(lt, torch.full_like(lt, a.tie_target))
                loss = loss + a.tie_w * tl
                run_t.append(float(tl))
            if n_g:                                  # bounded: relu(G/s0 + m)^2 is exactly 0 once G <= -m*s0
                kl = sample_pool(pool["garble"], gw, a.garble_batch, rng)
                if len(kl):
                    k = torch.from_numpy(allowed["garble"][kl]).to(dev)
                    lg = model.score(*[x[k] for x in GG]) - model.score(*[x[k] for x in GC])
                    loss = loss + a.garble_w * (F.relu(lg / s0 + a.m) ** 2).mean()
            if n_a:                                  # light >= heavy >= full belt; heavy/full get no net reward
                kl = sample_pool(pool["area"], None, a.area_batch, rng)
                if len(kl):
                    k = torch.from_numpy(allowed["area"][kl]).to(dev)
                    dd = model.score(*[x[k] for x in AC]) - model.score(*[x[k] for x in AN])
                    did = lv_id_all[k]
                    # 用 index_add_ 按 LEVELS 顺序（0=light, 1=heavy, 2=full）聚合当前 batch 内各层均值 D_lv
                    dsum = torch.zeros(len(LEVELS), device=dev).index_add_(0, did, dd)
                    dcnt = torch.zeros(len(LEVELS), device=dev).index_add_(0, did, torch.ones_like(dd))
                    dm = dsum / dcnt.clamp_min(1.0)
                    belt = (F.relu(dm[1] / s0) ** 2 + F.relu(dm[2] / s0) ** 2
                            + F.relu((torch.maximum(dm[1], dm[2]) - dm[0]) / s0 - a.area_belt) ** 2)
                    loss = loss + a.area_w * belt
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); step += 1
            if step % 50 == 0 or step == total:
                mf.write(json.dumps({"step": step, "epoch": ep + 1, "loss": round(float(np.mean(run_l)), 6),
                                     "tie_loss": round(float(np.mean(run_t)), 6) if run_t else None,
                                     "elapsed_s": round(time.time() - t0, 1)}) + "\n"); mf.flush()
                run_l, run_t = [], []
    mf.close()
    model.eval()
    with torch.no_grad():
        allu = np.arange(d.n_units)
        sc_all = torch.cat([model.score(*data.unit_inputs(torch.tensor(allu[i:i + 4096], device=dev)))
                            for i in range(0, len(allu), 4096)]).cpu().numpy()
        gits = data.gen["items"]
        gsc = (torch.cat([model.score(*data.gen_tensors(gits[i:i + 512])) for i in range(0, len(gits), 512)]).cpu().numpy()
               if gits else np.zeros(0))
        # end-of-training margins (diagnostics; eval_v32 re-measures them with the frozen sigma0 and case-CV)
        marg = {}
        for kind, A, B in (("garble", GG if n_g else None, GC if n_g else None),
                           ("area", AC if n_a else None, AN if n_a else None)):
            if A is None:
                continue
            # A/B score every pair of this kind (length N_all); restrict to the pairs this split allows so lg and
            # lv share the same length (any fold with allowed subset proper would otherwise IndexError below).
            lg = ((model.score(*A) - model.score(*B)) / s0)[torch.as_tensor(allowed[kind], device=dev)]
            lv = torch.tensor([LEVELS.index(pools[kind]["pairs"][int(i)][0]["variant"].split("_", 1)[1])
                               for i in allowed[kind]], device=dev)
            for li, lname in enumerate(LEVELS):
                selm = lv == li
                if int(selm.sum()):
                    marg[f"{kind}_{lname}_sd"] = round(float(lg[selm].mean()), 4)
            if kind == "garble":
                marg["garble_frac_violating"] = round(float((lg > -a.m).float().mean()), 4)
    ck = {"model": model.state_dict(), "model_kind": "ctr_rm_v32", "text_mode": a.text, "t_clip": bool(a.t_clip),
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
    """CLI 入口：支持 `--sigma0-only` 冻结对照组分母，或按 `--seeds × --splits` 运行 v3.2 训练。"""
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
    ap.add_argument("--device", default="cuda", help="cuda（默认）/ cpu（必须同时给 --allow-cpu；E1 CPU 实验显式给）")
    ap.add_argument("--allow-cpu", action="store_true",
                   help="显式允许 CPU（仅限单测 / smoke；训练入口禁止默认 CPU）")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用：--device cuda 需要 GPU；只跑单测请显式 --device cpu --allow-cpu")
    if dev.type == "cpu":
        if not getattr(a, "allow_cpu", False):
            raise SystemExit("--device cpu 需要同时给 --allow-cpu（训练入口禁止默认 CPU）")
        print("[WARN] 使用 CPU 训练（--allow-cpu）：仅限单测 / smoke，不能作为训练结果", flush=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    splits = a.splits.split(",")
    t0 = time.time()
    data = V3.CTRDataV3(dev, a.gen_dirs.split(","), a.text)
    pools = build_pools(data)
    strata = strata_names(pools)
    print(f"[data] units={data.d.n_units} real_imgs={len(data.X_real)} gen_items={len(data.gen['items'])} "
          f"tie_pairs={len(data.gen['pairs'])} garble_pairs={len(pools['garble']['pairs'])} "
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
            s0, n = compute_sigma0(data, a.ctrl_exp, split, seeds, dev)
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
            r = run_one(a, data, pools, strata, split, seed, rd, sig[split])
            print(f"[run] {a.name} {split} s{seed} {json.dumps(r)}", flush=True)
    print("CFG_DONE", a.name, flush=True)


if __name__ == "__main__":
    main()
