"""CTR RM v2 训练入口（从 ``model/ctr_rm_v2.py`` 的 ``__main__`` 循环原样搬出）。

请求二进制/参数与 ``model/ctr_rm_v2.py`` 的 ``main`` 完全一致；训练循环 ``run_one`` 逐行未改，
只把模型模块里的模块级名字显式导入。用法示例：

  python -m code.reward.ctr.train.train_ctr_rm_v2 --model I0 --label ctr20 --samp isq \
      --splits f0 --seeds 42 --total-steps 2 --device cpu --allow-cpu --exp <exp>   # CPU 仅限 smoke
"""
from __future__ import annotations

import argparse
import collections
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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.model.ctr_rm_v2 import (  # noqa: E402
    CAP,
    FEED,
    FEATS,
    REPO,
    SPLIT,
    SPLITS,
    STRUCT_DIM,
    CTRDataV2,
    build_net,
    epoch_items,
    norm_bt_weights,
    split_sets,
)


def run_one(a, data, split, seed, rd):
    """在指定 `(split, seed)` 上执行固定步数/epoch 训练（无早停），落盘 `best.pt`（末步）、`scores.npz` 与 `done.json`。"""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed * 1000 + SPLITS.index(split))
    items, camps, test_u = split_sets(data, split, a.label)
    cnt = collections.Counter(camps)
    w_isq = np.array([1.0 / math.sqrt(cnt[c]) for c in camps], np.float32)
    w_isq /= w_isq.mean()
    model = build_net(a.model, data, a.dropout).to(data.dev)
    params = [{"params": model.parameters(), "weight_decay": a.wd}]
    alpha = None
    if a.label == "pt":
        cl = sorted(cnt)
        cix = {c: i for i, c in enumerate(cl)}
        S = collections.Counter(); C = collections.Counter()
        for i in items:
            S[data.u_camp[i]] += data.u_show[i]; C[data.u_camp[i]] += data.u_click[i]
        init = torch.tensor([math.log((C[c] + 0.5) / (S[c] - C[c] + 0.5)) for c in cl], device=data.dev)
        alpha = torch.nn.Parameter(init.clone())
        params.append({"params": [alpha], "weight_decay": 0.0, "lr": a.alpha_lr})
        item_camp = torch.tensor([cix[c] for c in camps], device=data.dev)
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
                    folds_file=os.path.relpath(data.folds_path, REPO),
                    pairs_file=os.path.relpath(data.pairs_path, REPO),
                    units_file=os.path.relpath(data.units_path, REPO),
                    data_dir=os.path.relpath(data.data_dir, REPO), oot_split=data.split,
                    vocab_source=data.vocab_source, n_vocab={k: len(v) for k, v in data.vocab.items()},
                    title_emb=getattr(data, "title_emb_path", None),
                    title_emb_coverage=data.title_coverage,
                    plan_emb=getattr(data, "vis_path", None) if a.model == "S0" else None,
                    vision_emb=getattr(data, "vis_path", None) if a.model == "I0" else None,
                    s1_feats=FEATS if a.model == "S1" else None,
                    started_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(rd, exist_ok=True)
    json.dump(settings, open(os.path.join(rd, "settings.json"), "w"), indent=1, ensure_ascii=False)
    mf = open(os.path.join(rd, "metrics.jsonl"), "w")
    dv = data.dev
    if a.label == "pt":
        ui = torch.tensor(items, device=dv)
        show_t = torch.tensor(data.u_show, device=dv); click_t = torch.tensor(data.u_click, device=dv)
    else:
        ua = torch.tensor(data.p_ua[items], device=dv); ub = torch.tensor(data.p_ub[items], device=dv)
        if a.label == "ctr20":
            tgt = torch.tensor(data.p_y20[items], device=dv); wl = torch.ones(len(items), device=dv); off = torch.zeros(len(items), device=dv)
        else:
            tgt = torch.tensor(data.p_btt[items], device=dv)
            wl = torch.tensor(norm_bt_weights(data.p_btn[items], camps, a.bt_weight), device=dv)   # P0-3
            off = torch.tensor(data.p_lsr[items], device=dv)
    wisq = torch.tensor(w_isq if a.samp == "isq" else np.ones_like(w_isq), device=dv)
    step, t0, run_loss = 0, time.time(), []
    model.train()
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
                # Pointwise 二项对数似然：click ~ Binomial(show, σ(α_campaign + f(x)))，按有效展示加权平均
                u = ui[j]
                z = alpha[item_camp[j]] + data.score(model, u)
                sh, ck = show_t[u], click_t[u]
                nll = -(ck * F.logsigmoid(z) + (sh - ck) * F.logsigmoid(-z))
                w = wisq[j]
                loss = (w * nll).sum() / (w * sh).sum()
            else:
                # Pairwise（ctr20 时 off=0, wl=1；bt 时 off=log(show_a/show_b) 抵消曝光量，目标为点击份额）
                logit = data.score(model, ua[j]) - data.score(model, ub[j]) + off[j]
                w = wl[j] * wisq[j]
                loss = (w * F.binary_cross_entropy_with_logits(logit, tgt[j], reduction="none")).sum() / w.sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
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
    model.eval()
    with torch.no_grad():
        sc = torch.cat([data.score(model, torch.tensor(test_u[i:i + 4096], device=dv)) for i in range(0, len(test_u), 4096)]).cpu().numpy()
    torch.save({"model": model.state_dict(), "model_kind": a.model, "struct_dim": STRUCT_DIM, "dim": data.dim,
                "vocab": data.vocab, "cat_fields": data.cat_fields, "vocab_source": data.vocab_source,   # P0-4
                "bt_weight": a.bt_weight, "settings": settings,
                "alpha": None if alpha is None else alpha.detach().cpu()}, os.path.join(rd, "best.pt"))
    np.savez(os.path.join(rd, "scores.npz"), unit=test_u, score=sc.astype(np.float32))
    done = {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": step, "secs": round(time.time() - t0, 1),
            "total_steps": total, "bt_weight": a.bt_weight, "vocab_source": data.vocab_source,
            "title_emb_coverage": data.title_coverage}
    json.dump(done, open(os.path.join(rd, "done.json"), "w"))
    return done


def main():
    """CLI 入口：解析参数、自动复用已有 ckpt 词表并循环运行 `--seeds × --splits`。"""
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
    ap.add_argument("--folds", default=None,
                    help="折/分组 json（默认 <data-dir>/train_val_test/*/cv_folds_v2.json，取最新）")
    ap.add_argument("--title-emb", default=None,
                    help="P0-4：title embedding npz（默认 I0 自动找 <data-dir>/feature/20261205_text_embedding_clip-L14/"
                         "text_emb_l14.npz 或 30d 目录，S0 用 tmp/cache/data/text_emb.npz）")
    ap.add_argument("--vision-emb", default=None,
                    help="I0 vision npz（默认自动找 <data-dir>/feature/20261205_image_embedding_clip-L14/"
                         "vision_emb_l14.npz，再回退 30d 目录；也可用 CTR_V2_VISION_EMB）")
    ap.add_argument("--text-emb", default=None,
                    help="I0 title embedding npz（覆盖 --title-emb；也可用 CTR_V2_TEXT_EMB）")
    ap.add_argument("--plan-emb", default=None,
                    help="S0 plan embedding npz（默认自动找 <data-dir>/feature/20261205_plan_emb_e0-en_b32/"
                         "plan_emb_E0_en.npz，再回退 30d 目录；也可用 CTR_V2_PLAN_EMB）")
    ap.add_argument("--vocab-from", default=None,
                    help="P0-4：从已有 best.pt（或其 run 目录）复用词表；默认自动复用 <exp>/runs 下的第一个 best.pt")
    ap.add_argument("--allow-vocab-mismatch", action="store_true",
                    help="P0-4：词表/字段顺序与 checkpoint 不一致时仍然继续（默认直接拒绝）")
    ap.add_argument("--device", default="cuda", help="cuda（默认）/ cpu（必须同时给 --allow-cpu）")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="显式允许 CPU（仅限单测 / smoke）；训练入口禁止默认 CPU")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    if a.device == "auto":
        if not torch.cuda.is_available():
            raise SystemExit("--device auto 需要 CUDA；只跑单测请显式 --device cpu --allow-cpu")
        dev = torch.device("cuda")
    else:
        dev = torch.device(a.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用：--device cuda 需要 GPU；只跑单测请显式 --device cpu --allow-cpu")
    if dev.type == "cpu":
        if not getattr(a, "allow_cpu", False):
            raise SystemExit("--device cpu 需要同时给 --allow-cpu（训练入口禁止默认 CPU）")
        print("[WARN] 使用 CPU 训练（--allow-cpu）：仅限单测 / smoke，不能作为训练结果", flush=True)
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
    data = CTRDataV2(a.model, dev, data_dir=a.data_dir, folds_path=a.folds, title_emb=a.title_emb,
                     vision_emb=a.vision_emb, text_emb=a.text_emb, plan_emb=a.plan_emb,
                     vocab=vocab, allow_vocab_mismatch=a.allow_vocab_mismatch, split=a.split)
    print(f"[data] {a.model} units={data.n_units} pairs={len(data.p_camp)} dev={dev} vocab={data.vocab_source} "
          f"load={time.time()-t0:.0f}s", flush=True)
    cfg = f"{a.model}_{a.label}_{a.samp}{a.tag}"
    for seed in [int(s) for s in a.seeds.split(",")]:
        for split in a.splits.split(","):
            rd = os.path.join(a.exp, "runs", cfg, f"{split}_s{seed}")
            if os.path.exists(os.path.join(rd, "done.json")):
                print("skip", rd, flush=True)
                continue
            r = run_one(a, data, split, seed, rd)
            print(f"[run] {cfg} {split} s{seed} {json.dumps(r)}", flush=True)
    print("CFG_DONE", cfg, flush=True)


if __name__ == "__main__":
    main()
