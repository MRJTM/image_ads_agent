"""plan RM 交叉验证训练入口（从 ``model/plan_rm_cv.py`` 的 ``__main__`` 循环原样搬出）。

``run_one`` / ``main`` 逐行未改；数据容器、模型与指标函数仍在 ``model/plan_rm_cv.py``。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.model.plan_rm_cv import (  # noqa: E402
    STRUCT_DIM,
    PlanRMDataCV,
    auc,
    build_model,
    camp_eq,
    internal_val,
    predict,
    score_rows,
)


def run_one(a, data, fold, seed, run_dir):
    """执行单个 `(fold, seed)` 的 within-ad pairwise 训练、内部验证选模及 OOF 原始/打乱双打分，落盘全部产物并返回 `done` dict。"""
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
    """CLI 入口：装载单种 cfg 数据，依次遍历 `--seeds × --folds`（已有 `done.json` 自动跳过）。"""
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
    data = PlanRMDataCV(a.cfg, dev)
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
