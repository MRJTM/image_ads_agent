#!/usr/bin/env python3
"""item 49 Step 3 的 runner：83d OOT 上比较 C1/C2/C3 三种融合结构（与 B1 同输入、同 3 seeds）。

与 `train_ctr_rm_v4.py` 同构（复用其数据/pairwise 训练循环与评估器，仅将模型切换为 C1/C2/C3 融合变体），各入口差异见 `code/reward/ctr/train/README.md`。

Step 1+2 的结论（见 shared_context/code_dev/20261206_ctr_rm_v4_step12.md）：
  - Step 1 修口径 PASS：B0/B1/B2 与冻结基线逐位相同；
  - Step 2 FAIL，且**不是欠拟合**：lr 3e-4 / wd 0.05 / dropout 0.15 在 4k 步就把 B1 从 0.5788 拉到 0.5642，
    16k 继续掉到 0.5567。所以 Step 3 **超参回到冻结基线**（lr 1e-4 / wd 0.1 / dropout 0.3），
    只改融合结构；预算 4k（主表，与 B1 同预算）+ 8k（看容量是否欠/过拟合）两档。

实验组（每组 3 seeds：42/43/44；目标都是 pairwise BT，与 B1 相同）：
  C1_4k / C1_8k   DCN-V2 cross×2（rank 32）+ 双流 MLP
  C2_4k / C2_8k   FinalMLP 双流 + SENet 门控
  C3_4k / C3_8k   target-aware pooling + 1 层跨模态 self-attn
所有结构：img/plan/text/struct 各自编码，[MISSING]（img/plan/struct 各一个向量 + 指示位）保留，
不加 BatchNorm；训练时 plan_drop=0.1（否则 [MISSING]_plan 学不到，与 Step 2 的 B1list 一致）。

评估：camp-eq + 两层 bootstrap（B=2000）+ camp_all + pair AUC；Δ 对 B1（冻结 I1）和 B0（冻结 I0）
都给（同一套重采样配对）；中间 checkpoint 每 4000 步打一次测试诊断曲线，但主表只取预定的 4k / 8k 末步。

  python3 code/reward/ctr/train/train_ctr_rm_v4_step3.py train --out <run> --device cuda
  python3 code/reward/ctr/train/train_ctr_rm_v4_step3.py eval  --out <run> --frozen <baseline run> --B 2000
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)

from code.reward.ctr.model import ctr_rm_v4 as V4  # noqa: E402
from code.reward.ctr.train import train_ctr_rm_v4 as S  # 复用同一评估器 / 画图 / 读文件（不重写指标）
from code.tools.train_config import apply_config, find_config_path, load_train_config, resolved_config_yaml
from code.reward.ctr.eval.ctr_rm_v2_eval import Evaluator  # noqa: E402,F401

FROZEN = os.path.join(REPO, "tmp/output/20261206_002058_imgctr_83d_baseline_noattr")
BASE_HYP = dict(lr=1e-4, wd=0.1, dropout=0.3, batch=128, plan_drop=0.1)
# *_4k_nodrop：plan_drop=0、4000 步，与 B1 严格同训练口径 → 主对比。
# *_4k / *_8k：plan_drop=0.1（训练 [MISSING]_plan），只做结构间相对比较，不直接跟 B1 比。
GROUPS3 = collections.OrderedDict([
    ("C1_4k_nodrop", dict(model="C1", steps=4000, plan_drop=0.0)),
    ("C2_4k_nodrop", dict(model="C2", steps=4000, plan_drop=0.0)),
    ("C3_4k_nodrop", dict(model="C3", steps=4000, plan_drop=0.0)),
    ("C1_4k", dict(model="C1", steps=4000, plan_drop=0.1)),
    ("C1_8k", dict(model="C1", steps=8000, plan_drop=0.1)),
    ("C2_4k", dict(model="C2", steps=4000, plan_drop=0.1)),
    ("C2_8k", dict(model="C2", steps=8000, plan_drop=0.1)),
    ("C3_4k", dict(model="C3", steps=4000, plan_drop=0.1)),
    ("C3_8k", dict(model="C3", steps=8000, plan_drop=0.1)),
])
STRICT_GROUPS = [g for g, s in GROUPS3.items() if s["plan_drop"] == 0]
DROP_GROUPS = [g for g, s in GROUPS3.items() if s["plan_drop"] > 0]
ND_OF = {g: f"{g.replace('_4k', '_4k_nodrop')}" for g in DROP_GROUPS if g.endswith("_4k")}
PALETTE = S.PALETTE


def log(msg):
    print(msg, flush=True)


def run_dir(out, group, seed):
    return os.path.join(out, "runs", f"{group}_s{seed}")


# ---------------------------------------------------------------- train
def cmd_train(a):
    dev = torch.device(a.device)
    if dev.type == "cuda":
        assert torch.cuda.is_available(), "CUDA 不可用"
        torch.cuda.set_device(0)
    t0 = time.time()
    train_idx, test_idx, split = V4.load_split(a.split_dir)
    assert int(len(train_idx)) == int(split["n_train_pairs"]) and int(len(test_idx)) == int(split["n_test_pairs"]), \
        "split.json 与 train/test 索引数量不一致"
    assert int(split["split_date"]) == int(a.split), "split.json 的 split_date 与 --split 不一致"
    bad = [g for g in a.groups if g not in GROUPS3]
    assert not bad, f"未知实验组 {bad}（可选：{list(GROUPS3)}）"
    want = [g for g in GROUPS3 if g in a.groups]
    assert all(GROUPS3[g]["model"] in V4.C_MODELS for g in want)

    # C1/C2/C3 的输入完全相同（I0 视觉/文本 + plan），只加载一次数据
    d = V4.CTRDataV4("C1", dev, data_dir=a.data_dir, folds_path=a.folds, split=a.split, plan_path=a.plan_emb,
                  check_struct=not a.no_struct_check)
    if d.struct_check is not None:
        log(f"[struct-check] {d.struct_check}")
        assert d.struct_check["equal"], "build_struct_vec 与 ctr_rm_v2.CTRDataV2 的 struct 不一致（P0-2 回归失败）"
    test_units = np.unique(np.concatenate([d.p_ua[test_idx], d.p_ub[test_idx]]))
    log(f"[data] units={d.n_units} pairs={len(d.p_camp)} plan={'yes' if d.plan else 'no'} "
        f"train_pairs(all)={len(train_idx)} ctr20={int(d.p_is20[train_idx].sum())} test_pairs={len(test_idx)} "
        f"test_units={len(test_units)} load={time.time() - t0:.0f}s")

    for g in want:
        spec = GROUPS3[g]
        cfg = dict(model=spec["model"], steps=spec["steps"], use_missing=False, **BASE_HYP)
        cfg["plan_drop"] = spec["plan_drop"]          # 组级覆盖：严格对照组 = 0
        for seed in a.seeds:
            rd = run_dir(a.out, g, seed)
            if os.path.exists(os.path.join(rd, "done.json")):
                log("skip", rd)
                continue
            os.makedirs(rd, exist_ok=True)
            curve_steps = set(range(a.curve_every, cfg["steps"], a.curve_every)) if a.curve_every > 0 else set()
            ns = S.make_namespace(a, cfg, cfg["model"], d, train_idx, test_idx, test_units)
            t1 = time.time()
            done = V4.run_pairwise(ns, d, train_idx, seed, rd, curve_steps)
            log(f"[run] {g} s{seed} model={cfg['model']} steps={done['steps']} secs={done['secs']} "
                f"({done['secs_per_step']:.4f}s/step) wall={time.time() - t1:.0f}s -> {os.path.relpath(rd, REPO)}")
    log(f"[train] ALL_TRAIN_DONE {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- eval
def collect(E, key, paths, prep5, prep1, y, test_idx, is20):
    per, dv = {}, {}
    for seed, p in sorted(paths.items()):
        if p and os.path.exists(p):
            dv[seed] = S.load_score_file(p, test_idx, is20)
            per[seed] = S.metrics(prep5, prep1, y, dv[seed])
    if per:
        E[key] = {"per": per,
                  "ens": S.metrics(prep5, prep1, y, np.mean([dv[s] for s in sorted(dv)], 0)),
                  "src": {s: p for s, p in paths.items() if s in per}}
    else:
        log(f"WARN {key}: 没有可用的 scores.npz（{list(paths.values())[:1]}）")
    return per


def cmd_eval(a):
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    curves_dir = os.path.join(a.out, "curves")
    os.makedirs(curves_dir, exist_ok=True)
    test_idx, y_all, camp_all, is20 = S.load_test_labels(a)
    n_pairs = int(is20.sum())
    y, camp = y_all[is20], camp_all[is20]        # 与冻结基线/Step 2 同一 ctr20 口径
    prep5 = S.Ev(a.B, seed=0).prepare(camp, y, outer=True)
    prep1 = S.Ev(a.B, seed=0).prepare(camp, y, outer=True, min_pairs=1)
    log(f"[eval] test pairs={len(test_idx)} ctr20={n_pairs} campaigns(ctr20)={len(set(camp))} "
        f"camp_eq eligible={len(prep5['camps'])} camp_all eligible={len(prep1['camps'])} B={a.B}")

    E = collections.OrderedDict()
    frozen_eval = S.read_json(os.path.join(a.frozen, "eval.json"))
    frozen_diffs = []
    for m, label in (("I0", "B0"), ("I1", "B1")):     # 冻结基线在本报告里按 Step 1 的组名 B0/B1 引用
        per = collect(E, label, {s: os.path.join(a.frozen, "runs", f"{m}_ctr20_isq_s{s}", "scores.npz")
                                 for s in a.seeds}, prep5, prep1, y, test_idx, is20)
        if frozen_eval and m in frozen_eval.get("models", {}):
            frozen_diffs += [abs(frozen_eval["models"][m]["per_seed"][str(s)]["camp_eq"] - per[s]["camp_eq"])
                             for s in per if str(s) in frozen_eval["models"][m]["per_seed"]]
    for g in GROUPS3:
        collect(E, g, {s: os.path.join(run_dir(a.out, g, s), "scores.npz") for s in a.seeds},
                prep5, prep1, y, test_idx, is20)
        if any(os.path.exists(os.path.join(run_dir(a.out, g, s), "scores_imgview.npz")) for s in a.seeds):
            collect(E, f"{g}[img]", {s: os.path.join(run_dir(a.out, g, s), "scores_imgview.npz") for s in a.seeds},
                    prep5, prep1, y, test_idx, is20)
    frozen_worst = max(frozen_diffs) if frozen_diffs else None
    frozen_pass = None if not frozen_diffs else bool(frozen_worst < 1e-9)
    for key, e in E.items():
        for s, m in sorted(e["per"].items()):
            log(f"[{key} s{s}] camp_eq={m['camp_eq']:.4f} [{m['camp_eq_ci'][0]:.4f},{m['camp_eq_ci'][1]:.4f}] "
                f"camp_all={m['camp_all']:.4f} pair_auc={m['pair_auc']:.4f}")
        log(f"[{key}] seed-mean camp_eq={S.mean_std([m['camp_eq'] for m in e['per'].values()])[0]:.4f}")
    if frozen_worst is not None:
        log(f"[frozen-check] 与冻结 eval.json 的 camp_eq 最大偏差 {frozen_worst:.3e} → "
            f"{'PASS' if frozen_pass else 'MISMATCH'}")

    def pt(key, k="camp_eq"):
        return float(np.mean([E[key]["per"][s][k] for s in sorted(E[key]["per"])])) if key in E else None

    def sd(key, k="camp_eq"):
        return S.mean_std([E[key]["per"][s][k] for s in sorted(E[key]["per"])])[1] if key in E else None

    def cmp(x, z):
        if x not in E or z not in E:
            return None
        seeds = sorted(set(E[x]["per"]) & set(E[z]["per"]))
        return {"camp_eq": S.delta(E[x]["ens"]["_g5"], E[z]["ens"]["_g5"], pt(x), pt(z)),
                "camp_all": S.delta(E[x]["ens"]["_g1"], E[z]["ens"]["_g1"], pt(x, "camp_all"), pt(z, "camp_all")),
                "pair_auc_delta": pt(x, "pair_auc") - pt(z, "pair_auc"),
                "per_seed_camp_eq": {str(s): E[x]["per"][s]["camp_eq"] - E[z]["per"][s]["camp_eq"] for s in seeds}}

    vs_frozen = {}
    # 只有 plan_drop=0 的严格对照组才直接跟冻结 B1/B0 比（drop=0.1 组改了训练口径）
    for g in STRICT_GROUPS:
        for base in ("B1", "B0"):
            r = cmp(g, base)
            if r:
                vs_frozen[f"{g}-{base}"] = {"group": g, "vs": base, **r}
    within = []
    for c in ("C1", "C2", "C3"):
        within.append((f"{c}_4k_nodrop", "B1"))              # 严格口径 vs B1
        within.append((f"{c}_4k", f"{c}_4k_nodrop"))         # plan_drop 的效应
        within.append((f"{c}_8k", f"{c}_4k"))                # 预算效应（同为 drop=0.1）
    for a_, b_ in (("C2_4k_nodrop", "C1_4k_nodrop"), ("C3_4k_nodrop", "C1_4k_nodrop"),
                   ("C2_4k", "C1_4k"), ("C3_4k", "C1_4k"), ("C2_8k", "C1_8k"), ("C3_8k", "C1_8k")):
        within.append((a_, b_))
    d_within = {}
    for x, z in within:
        r = cmp(x, z)
        if r:
            d_within[f"{x}-{z}"] = r

    # loss 与 checkpoint 诊断曲线
    seed_ix = {s: i for i, s in enumerate(a.seeds)}
    loss_tab, loss_figs, settings = [], {}, {}
    for g in GROUPS3:
        rows = {s: S.read_jsonl(os.path.join(run_dir(a.out, g, s), "metrics.jsonl")) for s in a.seeds}
        rows = {s: r for s, r in rows.items() if r}
        if not rows:
            continue
        settings[g] = S.read_json(os.path.join(run_dir(a.out, g, sorted(rows)[0]), "settings.json")) or {}
        last = max(r[-1]["step"] for r in rows.values())
        series = [(f"{g} s{s}", [r["step"] for r in r_], [r.get("loss") for r in r_], PALETTE[seed_ix[s]], 2)
                  for s, r_ in sorted(rows.items())]
        fn = os.path.join(curves_dir, f"loss_{g}.svg")
        open(fn, "w").write(S.svg_lines(series, "训练步数", "training loss", f"{g}：training loss（每 100 步的批均值）",
                                        note=f"{len(series)} 个 seed 各一条线；末值标在线端"))
        loss_figs[g] = os.path.relpath(fn, a.out)
        loss_tab.append({"group": g, "last_step": last, **{
            f"loss@{st}": float(np.mean([next((r["loss"] for r in r_ if r["step"] == st), float("nan"))
                                         for r_ in rows.values()])) for st in S.LOSS_GRID if st <= last}})
    curve = {}
    for g in GROUPS3:
        for s in a.seeds:
            p = os.path.join(run_dir(a.out, g, s), "curve_scores.npz")
            base = os.path.join(run_dir(a.out, g, s), "scores.npz")
            if not (os.path.exists(p) and os.path.exists(base)):
                continue
            z, zb = np.load(p), np.load(base)
            for k in z.files:
                if k.startswith("step_"):
                    dd = S.score_to_diffs(z["unit"], z[k], zb["ua"], zb["ub"], is20)
                    curve.setdefault(g, {}).setdefault(int(k[5:]), {})[s] = {
                        "camp_eq": S.camp_eq_point(prep5, y, dd), "camp_all": S.camp_eq_point(prep1, y, dd)}
    curve_figs = {}
    for g, steps in curve.items():
        if len(steps) < 2:
            continue
        sts = sorted(steps)
        seeds = sorted(next(iter(steps.values())))
        series = [(f"{g} 均值", sts, [float(np.mean([steps[s][x]["camp_eq"] for x in steps[s]])) for s in sts], S.INK, 3)]
        series += [(f"{g} s{x}", sts, [steps[s][x]["camp_eq"] for s in sts], PALETTE[seed_ix[x]], 1.5) for x in seeds]
        fn = os.path.join(curves_dir, f"ckpt_{g}.svg")
        open(fn, "w").write(S.svg_lines(series, "训练步数", "测试集 camp-eq AUC（点估计）",
                                        f"{g}：测试集 camp-eq 随训练步数变化（诊断，不用于选模）",
                                        note="主表只取预定的 4k / 8k 末步；中间 checkpoint 仅用于判断欠/过拟合"))
        curve_figs[g] = os.path.relpath(fn, a.out)

    models = {}
    for k, e in E.items():
        seeds = sorted(e["per"])
        models[k] = {"camp_eq_seed_mean": pt(k), "camp_eq_seed_std": sd(k),
                     "camp_eq_seed_vals": [e["per"][s]["camp_eq"] for s in seeds],
                     "camp_eq_ci95_ensemble": e["ens"]["camp_eq_ci"],
                     "camp_all_seed_mean": pt(k, "camp_all"), "camp_all_seed_std": sd(k, "camp_all"),
                     "camp_all_ci95_ensemble": e["ens"]["camp_all_ci"],
                     "pair_auc_seed_mean": pt(k, "pair_auc"), "pair_auc_seed_std": sd(k, "pair_auc"),
                     "per_seed": {str(s): {kk: vv for kk, vv in e["per"][s].items() if not kk.startswith("_")}
                                  for s in seeds}}
    res = {
        "B": a.B, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seeds": a.seeds, "split_date": a.split,
        "n_test_pairs": int(len(test_idx)), "n_test_ctr20_pairs": n_pairs,
        "n_camp_eq_eligible": len(prep5["camps"]), "n_camp_all_eligible": len(prep1["camps"]),
        "metric": "camp-eq AUC (>=5 ctr20 pairs & both classes) + camp_all (both classes on ctr20 pairs); "
                  "two-layer bootstrap B; point = mean of per-seed camp_eq; paired delta on same resamples",
        "frozen_check": {"dir": a.frozen, "max_abs_diff_camp_eq": frozen_worst, "pass": frozen_pass},
        "models": models, "deltas_vs_frozen": vs_frozen, "deltas_within": d_within,
        "loss_table": loss_tab, "loss_figs": loss_figs,
        "checkpoint_curve": {g: {str(st): {kk: float(np.mean([v[s][kk] for s in sorted(v)])) for kk in ("camp_eq", "camp_all")}
                                 for st, v in steps.items()} for g, steps in curve.items()},
        "checkpoint_figs": curve_figs,
        "settings": {g: {k: (st or {}).get(k) for k in (
            "objective", "model", "mode", "total_steps", "lr", "wd", "dropout", "plan_drop", "n_params",
            "config", "struct_check")} for g, st in settings.items()},
    }
    json.dump(res, open(os.path.join(a.out, "eval.json"), "w"), ensure_ascii=False, indent=1, default=float)
    write_report(a, res, E, prep5, prep1, loss_tab, loss_figs, curve, curve_figs, settings, n_pairs, test_idx)
    log(f"[eval] wrote {os.path.join(a.out, 'report_step3.md')} ({time.time() - t0:.0f}s) EVAL_DONE")


def _ci(c, nd=4, sign=False):
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    return f"[{f.format(c[0])}, {f.format(c[1])}]"


def frozen_params(a, model):
    """冻结基线 run 的参数量（直接从 best.pt 的 state_dict 数）。"""
    p = os.path.join(a.frozen, "runs", f"{model}_ctr20_isq_s{a.seeds[0]}", "best.pt")
    if not os.path.exists(p):
        return None
    sd = torch.load(p, map_location="cpu")["model"]
    return int(sum(v.numel() for v in sd.values()))


def write_report(a, res, E, prep5, prep1, loss_tab, loss_figs, curve, curve_figs, settings, n_pairs, test_idx):
    M = res["models"]
    order = [k for k in E if not k.endswith("[img]")]
    fc = res["frozen_check"]
    fc_txt = "PASS" if fc["pass"] else ("FAIL" if fc["pass"] is False else "未跑")
    md = [f"# CTR RM v4 Step 3 — 融合结构 C1/C2/C3（83d OOT，camp-eq AUC，{len(a.seeds)} seeds）", "",
          f"- 评估集：test = period L 且两侧日期 ≥ {a.split}（{len(test_idx):,} pairs，ctr20 {n_pairs:,}）；"
          f"camp-eq 有效 campaign {len(prep5['camps']):,}（≥5 ctr20 pair 且两类齐全），"
          f"camp_all 有效 campaign {len(prep1['camps']):,}（ctr20 pair 上两类齐全的 campaign）。",
          f"- 两层 bootstrap（外层 campaign、内层 pair）B={a.B}，与 Step 1+2/冻结基线同一评估器、同一随机数序列；"
          "点估计 = 各 seed camp_eq 的均值（± 为 seed 间 std），CI = seed 平均分数在同一套重采样上的 2.5/97.5 分位；"
          "Δ 用同一套重采样配对。",
          "- 训练口径：pairwise BT（与 B1 相同），超参回到冻结基线 lr 1e-4 / wd 0.1 / dropout 0.3；"
          "主表只取预定的 4000 / 8000 末步，中间 checkpoint 曲线不用于选模。",
          "- 两套对照：`C?_4k_nodrop`（plan_drop=0，与 B1 严格同口径，主对比）与 "
          "`C?_4k`/`C?_8k`（plan_drop=0.1，训练 [MISSING]_plan；只做结构间相对比较）。",
          f"- 冻结基线复算：{fc_txt}（本评估器重算 I0/I1 与冻结 `eval.json` 的最大偏差 "
          f"{'—' if fc['max_abs_diff_camp_eq'] is None else format(fc['max_abs_diff_camp_eq'], '.2e')}）。",
          ""]
    md += ["## 1. 主表（每组的 camp-eq / camp_all / pair AUC，mean ± std over seeds）", "",
           "| 组 | 结构 | 目标 | 步数 | plan_drop | 参数量 | camp-eq | camp-eq 95% CI | camp_all | pair AUC |",
           "|---|---|---|---:|---:|---:|---|---:|---|---:|"]
    for k in order:
        st = settings.get(k) or {}
        if k in ("B0", "B1"):
            m = "I0" if k == "B0" else "I1"
            st = S.read_json(os.path.join(a.frozen, "runs", f"{m}_ctr20_isq_s{a.seeds[0]}", "settings.json")) or {}
            md.append(f"| {k}（冻结 {m}） | {'img-only' if m == 'I0' else 'both'} | pairwise | "
                      f"{st.get('total_steps', '—')} | — | {frozen_params(a, m) or '—'} | "
                      f"**{S.pm(M[k]['camp_eq_seed_mean'], M[k]['camp_eq_seed_std'])}** | "
                      f"{_ci(M[k]['camp_eq_ci95_ensemble'])} | "
                      f"{S.pm(M[k]['camp_all_seed_mean'], M[k]['camp_all_seed_std'])} | "
                      f"{S.pm(M[k]['pair_auc_seed_mean'], M[k]['pair_auc_seed_std'])} |")
            continue
        cfg = json.loads(json.dumps(st.get("config") or {}))
        md.append(f"| {k} | {cfg.get('model_class', st.get('model', '—'))} | pairwise | {st.get('total_steps', '—')} | "
                  f"{st.get('plan_drop', '—')} | {st.get('n_params', '—')} | "
                  f"**{S.pm(M[k]['camp_eq_seed_mean'], M[k]['camp_eq_seed_std'])}** | "
                  f"{_ci(M[k]['camp_eq_ci95_ensemble'])} | "
                  f"{S.pm(M[k]['camp_all_seed_mean'], M[k]['camp_all_seed_std'])} | "
                  f"{S.pm(M[k]['pair_auc_seed_mean'], M[k]['pair_auc_seed_std'])} |")
    md += ["", "参数量是实际 `sum(p.numel())`；C1/C2/C3 的输入与 B1 完全相同（img 8×768、plan ≤8×512、"
           "L14 title/query 768、struct 88），[MISSING] 三向量 + 指示位，无 BatchNorm。"
           "`*_nodrop` = 训练时 plan_drop=0（与 B1 严格同口径）；其余 C 组 plan_drop=0.1。"]
    md += ["", "## 2. 每 seed 明细", "", "| 组 | seed | camp_eq | camp-eq 95% CI | camp_all | pair AUC | pair 准确率 |",
           "|---|---:|---:|---|---:|---:|---:|"]
    for k in order:
        for s, m in M[k]["per_seed"].items():
            md.append(f"| {k} | {s} | {m['camp_eq']:.4f} | {_ci(m['camp_eq_ci'])} | {m['camp_all']:.4f} | "
                      f"{m['pair_auc']:.4f} | {m['pair_acc']:.4f} |")
    md += ["", "## 3. 严格口径（plan_drop=0, 4000 步）：C1/C2/C3 vs 冻结 B1（0.5788）", "",
           "与 B1 同预算、同超参、同 seeds、同评估器；**这是 Step 3 的主对比**。", "",
           "| 组 | camp-eq（mean±std） | Δ vs B1 | 95% CI | 双侧 p | 逐 seed Δ（mean±std） | Δ camp_all | pair AUC |",
           "|---|---:|---:|---|---:|---|---:|---:|"]
    for g in STRICT_GROUPS:
        r = res["deltas_vs_frozen"].get(f"{g}-B1")
        if not r:
            continue
        md.append(f"| {g} | {S.pm(M[g]['camp_eq_seed_mean'], M[g]['camp_eq_seed_std'])} | "
                  f"{r['camp_eq']['delta']:+.4f} | {_ci(r['camp_eq']['ci95'], sign=True)} | "
                  f"{r['camp_eq']['p_two_sided']:.3f} | {S.pm(*S.mean_std(r['per_seed_camp_eq'].values()))} | "
                  f"{r['camp_all']['delta']:+.4f} | {M[g]['pair_auc_seed_mean']:.4f} |")
    md += ["", "## 4. plan_drop=0.1 组：只做结构间相对比较", "",
           "> 这些 run 训练时以 0.1 概率把 unit 的 plan 整块换成 `[MISSING]_plan`，**与 B1 的训练口径不同**，"
           "不直接跟 B1 比；它们的用途是量 [MISSING]_plan 训练的效果，以及同口径下的结构排序。", "",
           "### 4a. plan_drop 的效应（C?_4k − C?_4k_nodrop）", "",
           "| 比较 | Δ camp-eq | 95% CI | 双侧 p | 逐 seed Δ（mean±std） | Δ camp_all |",
           "|---|---:|---|---:|---|---:|"]
    for c in ("C1", "C2", "C3"):
        key = f"{c}_4k-{c}_4k_nodrop"
        r = res["deltas_within"].get(key)
        if not r:
            continue
        md.append(f"| {key} | {r['camp_eq']['delta']:+.4f} | {_ci(r['camp_eq']['ci95'], sign=True)} | "
                  f"{r['camp_eq']['p_two_sided']:.3f} | {S.pm(*S.mean_std(r['per_seed_camp_eq'].values()))} | "
                  f"{r['camp_all']['delta']:+.4f} |")
    md += ["", "### 4b. 同口径结构间对比（4k 与 8k 各一套）", "",
           "| 比较 | Δ camp-eq | 95% CI | 双侧 p | 逐 seed Δ（mean±std） | Δ camp_all |",
           "|---|---:|---|---:|---|---:|"]
    for key in ("C2_4k_nodrop-C1_4k_nodrop", "C3_4k_nodrop-C1_4k_nodrop",
                "C2_4k-C1_4k", "C3_4k-C1_4k", "C2_8k-C1_8k", "C3_8k-C1_8k"):
        r = res["deltas_within"].get(key)
        if not r:
            continue
        md.append(f"| {key} | {r['camp_eq']['delta']:+.4f} | {_ci(r['camp_eq']['ci95'], sign=True)} | "
                  f"{r['camp_eq']['p_two_sided']:.3f} | {S.pm(*S.mean_std(r['per_seed_camp_eq'].values()))} | "
                  f"{r['camp_all']['delta']:+.4f} |")
    md += ["", "### 4c. drop=0.1 组的绝对指标（只在本组内部可比）", "",
           "| 组 | camp-eq（mean±std） | camp_all | pair AUC | 参数量 |", "|---|---:|---:|---:|---:|"]
    for g in DROP_GROUPS:
        if g not in M:
            continue
        st = settings.get(g) or {}
        md.append(f"| {g} | {S.pm(M[g]['camp_eq_seed_mean'], M[g]['camp_eq_seed_std'])} | "
                  f"{S.pm(M[g]['camp_all_seed_mean'], M[g]['camp_all_seed_std'])} | "
                  f"{M[g]['pair_auc_seed_mean']:.4f} | {st.get('n_params', '—')} |")
    md += ["", "## 5. 所有配对比较（同套两层 bootstrap 配对）", "",
           "| 比较 | Δ camp-eq | 95% CI | 双侧 p | 逐 seed Δ（mean ± std） | Δ camp_all |",
           "|---|---:|---|---:|---|---:|"]
    for k_, r in res["deltas_within"].items():
        md.append(f"| {k_} | {r['camp_eq']['delta']:+.4f} | {_ci(r['camp_eq']['ci95'], sign=True)} | "
                  f"{r['camp_eq']['p_two_sided']:.3f} | {S.pm(*S.mean_std(r['per_seed_camp_eq'].values()))} | "
                  f"{r['camp_all']['delta']:+.4f} |")
    md += ["", "## 6. 训练 loss 曲线", "",
           "| 组 | " + " | ".join(f"loss@{st:,}" for st in S.LOSS_GRID) + " |", "|---|" + "---:|" * len(S.LOSS_GRID)]
    for row in loss_tab:
        md.append(f"| {row['group']} | " + " | ".join(
            (f"{row[f'loss@{st}']:.4f}" if f"loss@{st}" in row and math.isfinite(row[f'loss@{st}']) else "—")
            for st in S.LOSS_GRID) + " |")
    md.append("")
    for g, rel in sorted(loss_figs.items()):
        md += [f"{g}：各 seed 的 training loss（线端标 seed 与末值）", "", f"![{g} loss]({rel})", ""]
    md += ["## 7. checkpoint 诊断曲线（测试集 camp-eq 点估计，seed 均值；不用于选模）", ""]
    sts = sorted({int(k) for g in curve for k in curve[g]})
    if sts:
        md += ["| 组 | " + " | ".join(f"step {s:,}" for s in sts) + " |", "|---|" + "---:|" * len(sts)]
        for g in curve:
            md.append(f"| {g} | " + " | ".join(
                (f"{res['checkpoint_curve'][g][str(s)]['camp_eq']:.4f}" if str(s) in res["checkpoint_curve"][g] else "—")
                for s in sts) + " |")
    md.append("")
    for g, rel in sorted(curve_figs.items()):
        md += [f"![{g} ckpt]({rel})", ""]
    md += ["## 8. 等价性 / 一致性检查", "",
           f"- **同一评估器**：重算冻结基线 I0/I1 的 camp_eq，与冻结 `eval.json` 的最大偏差 "
           f"{'—' if fc['max_abs_diff_camp_eq'] is None else format(fc['max_abs_diff_camp_eq'], '.2e')} → {fc_txt}。"]
    for g, st in settings.items():
        sc = (st or {}).get("struct_check")
        if sc:
            md.append(f"- **struct 口径（{g}）**：`build_struct_vec` 与 `ctr_rm_v2.CTRDataV2` 内联实现在 "
                      f"{sc['n_units']:,} 个 unit 上不一致数 = {sc['n_mismatch']}。")
    md += ["", "## 9. 解读", "",
           "- 主对比只有一组：**C?_4k_nodrop vs B1（0.5788）**——同预算、同超参、同 seeds、同评估器、"
           "plan 分支都不做训练期 mask；Step 3 spec 未预设 PASS/FAIL 阈值，review §6.3 的参考区间是相对 B1 +0.005 ~ +0.015。",
           "- `C?_4k` / `C?_8k`（plan_drop=0.1）与 B1 训练口径不同，只能看**同口径结构排序**与"
           "**C?_4k − C?_4k_nodrop**（[MISSING]_plan 训练的效应）；Step 2 的孤立估计是 [MISSING] 约 +0.006（CI 跨 0）。",
           "- **C?_8k vs C?_4k** 看容量/预算是否还有收益；Step 2 已证明单纯加步数配合更强正则/学习率会掉分，"
           "所以 8k 仍用基线超参。"]
    open(os.path.join(a.out, "report_step3.md"), "w").write("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="", help="训练配置：code/reward/ctr/config/<模型名>_<配置名>.yaml；命令行上另给的参数覆盖它")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--groups", default=",".join(GROUPS3), help="逗号分隔，默认全部")
    t.add_argument("--seeds", type=int, nargs="+", default=V4.SEEDS)
    t.add_argument("--batch", type=int, default=BASE_HYP["batch"])
    t.add_argument("--lr", type=float, default=BASE_HYP["lr"])
    t.add_argument("--wd", type=float, default=BASE_HYP["wd"])
    t.add_argument("--dropout", type=float, default=BASE_HYP["dropout"])
    t.add_argument("--plan-drop", type=float, default=BASE_HYP["plan_drop"])
    t.add_argument("--curve-every", type=int, default=4000, help="每 N 步打一次测试诊断曲线；0 = 关")
    t.add_argument("--device", default="cuda")
    t.add_argument("--split", type=int, default=V4.SPLIT_DATE)
    t.add_argument("--split-dir", default=V4.SPLIT_DIR)
    t.add_argument("--data-dir", default=V4.DATA)
    t.add_argument("--folds", default=V4.FOLDS)
    t.add_argument("--plan-emb", default=None)
    t.add_argument("--no-struct-check", action="store_true")
    t.set_defaults(func=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--out", required=True)
    e.add_argument("--frozen", default=FROZEN)
    e.add_argument("--B", type=int, default=2000)
    e.add_argument("--groups", default=",".join(GROUPS3))
    e.add_argument("--seeds", type=int, nargs="+", default=V4.SEEDS)
    e.add_argument("--split", type=int, default=V4.SPLIT_DATE)
    e.add_argument("--split-dir", default=V4.SPLIT_DIR)
    e.add_argument("--data-dir", default=V4.DATA)
    e.set_defaults(func=cmd_eval)
    cfg_path = find_config_path()
    cfg = load_train_config(cfg_path) if cfg_path else {}
    apply_config(cfg, ap, t, e, source=cfg_path or "")
    a = ap.parse_args()
    a.groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    if cfg and a.cmd == "train":
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "config_resolved.yaml"), "w", encoding="utf-8") as f:
            f.write(resolved_config_yaml(cfg, a))
    a.func(a)


if __name__ == "__main__":
    main()