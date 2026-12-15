"""CTR RM v3 训练入口（从 ``model/ctr_rm_v3.py`` 的 ``__main__`` 循环原样搬出）。

命令行参数与训练循环逐行不变；模型/数据容器与投影、探针拟合仍留在 ``model/ctr_rm_v3.py``。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.eval import v3common as C  # noqa: E402
from code.reward.ctr.model import ctr_rm_v2 as v2  # noqa: E402
from code.reward.ctr.model.ctr_rm_v3 import (  # noqa: E402
    SPLITS,
    TDIM,
    CTRDataV3,
    CTRRewardModelV3,
    fit_probe,
    fit_projection,
    gen_train_mask,
    split_real,
    split_sets,
    tdim_of,
    train_unit_mask,
)


def run_one(a, data, split, seed, rd):
    """执行单个 `(split, seed)` 的投影/探针拟合、within-ad pairwise + tie/garble 联合训练与全量/生成打分落盘。"""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed * 1000 + SPLITS.index(split))
    dev = data.dev
    d = data.d
    items, camps, test_u = split_sets(data, split)
    pairs = data.gen["pairs"]
    gmask = gen_train_mask(data, split, pairs, a.gen_date_filter)
    tr_all = [p for p, m in zip(pairs, gmask) if m]
    sel = lambda lst, names: [p for p in lst if not names or p[0]["src"] in names]  # noqa: E731
    pc_pairs = sel(tr_all, a.pc_dirs.split(",") if a.pc_dirs else [])
    tr_pairs = sel(tr_all, a.tie_dirs.split(",") if a.tie_dirs else [])
    gp = data.gen["garble"]
    gb_pairs = []
    if a.garble_w > 0 and gp:
        gmask2 = gen_train_mask(data, split, gp, a.gen_date_filter)
        gb_pairs = sel([p for p, m in zip(gp, gmask2) if m], a.garble_dirs.split(",") if a.garble_dirs else [])
    model = CTRRewardModelV3(v2.STRUCT_DIM, text_mode=a.text, dropout=a.dropout, t_clip=a.t_clip).to(dev)
    real = split_real(data, split, a.fit_scope)
    U = fit_projection(data, a, pc_pairs, real)
    model.mu.copy_(torch.tensor(real[2])); model.U = torch.tensor(U, device=dev)
    if a.text == "probe":
        W, b = fit_probe(data, real)
        model.probe_w.copy_(torch.tensor(W)); model.probe_b.copy_(torch.tensor(b))
    if a.t_clip:
        aw_tr = np.zeros(len(data.aw_max_date), bool)
        aw_tr[data.u_awi[train_unit_mask(data, split)]] = True
        aw_tr &= data.aw_has_ocr
        model.t_max.copy_(torch.tensor(np.quantile(data.T_aw[:, :TDIM].cpu().numpy()[aw_tr], 0.99, axis=0), dtype=torch.float32))
    g_params = list(model.g.parameters()) if hasattr(model, "g") else []
    gid = {id(p) for p in g_params}
    groups = [{"params": [p for p in model.parameters() if id(p) not in gid], "lr": a.lr, "weight_decay": a.wd}]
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
                    t_max=model.t_max.tolist() if a.t_clip else None, proj_dim=int(U.shape[0]),
                    total_steps=total, feed=str(C.FEED), gen_dirs=a.gen_dirs, label="ctr20", samp="cap",
                    started_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(rd, exist_ok=True)
    json.dump(settings, open(os.path.join(rd, "settings.json"), "w"), indent=1)
    mf = open(os.path.join(rd, "metrics.jsonl"), "w")
    ua = torch.tensor(d.p_ua[items], device=dev); ub = torch.tensor(d.p_ub[items], device=dev)
    tgt = torch.tensor(d.p_y20[items], device=dev)
    if a.tie_w > 0 and tr_pairs:
        TO = data.gen_tensors([o for o, _ in tr_pairs]); TN = data.gen_tensors([n for _, n in tr_pairs])
    if gb_pairs:
        GC = data.gen_tensors([c for c, _ in gb_pairs]); GG = data.gen_tensors([g for _, g in gb_pairs])
    step, t0, run_l, run_t = 0, time.time(), [], []
    model.train()
    for ep in range(a.epochs):
        order = v2.epoch_items(items, camps, "cap", rng)
        for s in range(0, len(order), a.batch):
            j = torch.tensor(order[s:s + a.batch], device=dev)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lam(step)
            logit = model.score(*data.unit_inputs(ua[j])) - model.score(*data.unit_inputs(ub[j]))
            loss = F.binary_cross_entropy_with_logits(logit, tgt[j])
            run_l.append(float(loss))
            if a.tie_w > 0 and tr_pairs:
                k = torch.tensor(rng.choice(len(tr_pairs), min(a.tie_batch, len(tr_pairs)), replace=False), device=dev)
                lt = model.score(*[x[k] for x in TO]) - model.score(*[x[k] for x in TN])
                tl = F.binary_cross_entropy_with_logits(lt, torch.full_like(lt, a.tie_target))
                loss = loss + a.tie_w * tl
                run_t.append(float(tl))
            if gb_pairs:   # v3.1: clean overlay text must score above the same text garbled (same area, same image)
                k = torch.tensor(rng.choice(len(gb_pairs), min(a.tie_batch, len(gb_pairs)), replace=False), device=dev)
                lg = model.score(*[x[k] for x in GC]) - model.score(*[x[k] for x in GG])
                loss = loss + a.garble_w * F.softplus(-lg / a.garble_temp).mean()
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
        gsc = torch.cat([model.score(*data.gen_tensors(gits[i:i + 512])) for i in range(0, len(gits), 512)]).cpu().numpy() if gits else []
    ck = {"model": model.state_dict(), "model_kind": "ctr_rm_v3", "text_mode": a.text, "t_clip": bool(a.t_clip), "tdim": tdim_of(a.text), "struct_dim": v2.STRUCT_DIM, "dim": 768,
          "settings": settings, "proj_dim": int(U.shape[0])}
    torch.save(ck, os.path.join(rd, "best.pt"))
    np.savez(os.path.join(rd, "scores.npz"), unit=test_u, score=sc_all[test_u].astype(np.float32))
    np.save(os.path.join(rd, "all_unit_scores.npy"), sc_all.astype(np.float32))
    json.dump({it["key"] + "@" + it["src"]: float(s) for it, s in zip(gits, gsc)}, open(os.path.join(rd, "gen_scores.json"), "w"))
    done = {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": step, "secs": round(time.time() - t0, 1)}
    json.dump(done, open(os.path.join(rd, "done.json"), "w"))
    return done


def main():
    """CLI 入口：装载 `CTRDataV3`，遍历 `--seeds × --splits` 训练并产出模型与诊断分数。"""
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
    data = CTRDataV3(dev, a.gen_dirs.split(","), a.text)
    print(f"[data] units={data.d.n_units} real_imgs={len(data.X_real)} gen_items={len(data.gen['items'])} "
          f"tie_pairs={len(data.gen['pairs'])} load={time.time()-t0:.0f}s dev={dev}", flush=True)
    for seed in [int(s) for s in a.seeds.split(",")]:
        for split in a.splits.split(","):
            rd = os.path.join(a.exp, "runs", a.name, f"{split}_s{seed}")
            if os.path.exists(os.path.join(rd, "done.json")):
                print("skip", rd, flush=True)
                continue
            r = run_one(a, data, split, seed, rd)
            print(f"[run] {a.name} {split} s{seed} {json.dumps(r)}", flush=True)
    print("CFG_DONE", a.name, flush=True)


if __name__ == "__main__":
    main()
