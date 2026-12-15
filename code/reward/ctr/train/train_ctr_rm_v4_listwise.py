#!/usr/bin/env python3
"""CTR RM v4 — listwise 单因素消融（83d OOT）：B1 完全不动，只把 pairwise BT 换成 listwise Plackett-Luce。

与 `train_ctr_rm_v4.py` 同构（复用其模型、评估器与画图工具，仅隔离验证纯 Plackett-Luce 单因素），各入口差异见 `code/reward/ctr/train/README.md`。

背景：Step 2 的 listwise 包（L_list + 0.5·L_bt、group sampler、w_rel 软权重、[MISSING]、16k 步 lr 3e-4）整体 FAIL，
但当时同时改了多个因素，判断不了"排序损失"本身有没有用。本脚本严格单因素：

  臂 A（对照，默认 1 seed = 42）  B1 原样复跑：配置逐字段取自 run_v4_83d.GROUPS["B1"]，不覆盖任何字段，不打中间 checkpoint。
                                   只用于确认本 job 的环境 / 评估器仍复现冻结基线
                                   （I1 s42 camp-eq = 0.5778；测试集分数应与冻结 run 逐位相同）。
  臂 B（主实验，3 seeds）          唯一改动 = 训练损失：pairwise BT → listwise Plackett-Luce + group sampler。
                                   L = L_list（纯 PL：bt_coef=0，BT 辅助项不进损失，L_bt 只作诊断记录）；
                                   目标 p_u ∝ ctr_smooth_u = (click+1)/(show+1+40.17)，campaign 片内归一，每片等权；
                                   组 = campaign 的全部 aweme（每个 (campaign, aweme) 取 show 最大的 unit 作代表），
                                   |组| > 12 每 epoch 随机均分；按 ≥ batch(128) 个 unit 打包成一个 batch。
                                   其余与 B1 逐字段相同：模型 I1（无 [MISSING]）、lr 1e-4 / wd 0.1 / dropout 0.3、
                                   batch 128、4000 步、plan_drop=0、seeds 42/43/44、同一评估器。
                                   不含：预算、w_rel 软权重 / BT 辅助项、[MISSING]、结构改动。

判据（跑前写死，跑完不改）：Δ = camp-eq(臂 B, seed 均值) − camp-eq(B1 冻结, 0.5788)，同一套两层 bootstrap
（B=2000，外层 campaign / 内层 pair）上配对：
  PASS    Δ ≥ +0.005 且 95% CI 不含 0
  SIGNAL  0 < Δ < +0.005 且 95% CI 不含 0（有信号，未达门槛）
  FAIL    CI 跨 0，或 Δ ≤ 0
同时报 camp_all、pair AUC、loss 曲线、每 seed。臂 B 的中间 checkpoint（每 --curve-every 步）只画诊断曲线，不参与判据。

实现全部复用 Step 2 已 review 的代码：ctr_rm_v4.run_pairwise / run_listwise / build_groups_np / epoch_shards /
pack_batches / listwise_ce；评估复用 run_v4_83d.Ev / metrics / delta（不重写指标）。

  python3 code/reward/ctr/train/train_ctr_rm_v4_listwise.py train --out <run> --device cuda
  python3 code/reward/ctr/train/train_ctr_rm_v4_listwise.py eval  --out <run>
"""
from __future__ import annotations

import argparse
import collections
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
from code.reward.ctr.train import train_ctr_rm_v4 as S  # noqa: E402  同一评估器 / 画图 / 读文件（不重写指标）
from code.tools.train_config import apply_config, find_config_path, load_train_config, resolved_config_yaml  # noqa: E402

FROZEN = S.FROZEN                      # 冻结基线（只读）：runs/I1_ctr20_isq_s{42,43,44}/scores.npz + eval.json
FROZEN_B1 = "I1"                       # 冻结基线里 B1 的模型名
ARM_A, ARM_B = "A_B1", "B_PL"
PASS_THR = 0.005
# listwise 旋钮 = Step 2 的默认值，只把 bt_coef 关到 0（纯 PL）。bt_coef>0 会把 w_rel 软权重的 BT 辅助项带进损失。
LIST_ARGS = dict(S.LIST_DEFAULTS, bt_coef=0.0)
LIST_KEYS = tuple(S.LIST_DEFAULTS)     # cap / list_tau / bt_coef / rel_thr / bt_weight / isq / a0
LOSS_GRID = (100, 500, 1000, 2000, 3000, 4000)
PALETTE, INK, INK2 = S.PALETTE, S.INK, S.INK2
COLOR = {"B1": PALETTE[0], ARM_A: PALETTE[2], ARM_B: PALETTE[1]}
CRITERION = {"PASS": "Δ camp-eq ≥ +0.005 且 95% CI 不含 0",
             "SIGNAL": "0 < Δ camp-eq < +0.005 且 95% CI 不含 0",
             "FAIL": "95% CI 跨 0，或 Δ camp-eq ≤ 0"}


def log(msg):
    print(msg, flush=True)


def run_dir(out, arm, seed):
    return os.path.join(out, "runs", f"{arm}_s{seed}")


# ---------------------------------------------------------------- 实验臂
def arm_cfg(a, arm):
    """实验臂的完整配置。臂 A 逐字段取 B1 的组表（不覆盖）；臂 B = 臂 A + obj=listwise + listwise 旋钮。"""
    cfg = dict(S.GROUPS["B1"])                 # I1 / pairwise / 4000 / 1e-4 / 0.1 / 0.3 / 无 [MISSING] / plan_drop 0
    if arm == ARM_B:
        cfg["obj"] = "listwise"
        cfg.update({k: getattr(a, k, LIST_ARGS[k]) for k in LIST_KEYS})
    if getattr(a, "steps_override", 0):
        cfg["steps"] = int(a.steps_override)   # 只给合成数据自检用
    return cfg


def single_factor_diff(a):
    """臂 B 相对臂 A 的差异字段 {key: [臂 A 的值, 臂 B 的值]}。应恰好是 obj + listwise 旋钮。"""
    x, y = arm_cfg(a, ARM_A), arm_cfg(a, ARM_B)
    return {k: [x.get(k), y.get(k)] for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)}


def curve_steps_of(a, arm, steps):
    """只有臂 B 打中间 checkpoint；臂 A 必须与 B1 原样一致（不打）。"""
    if arm != ARM_B or a.curve_every <= 0:
        return set()
    return set(range(a.curve_every, steps, a.curve_every))


# ---------------------------------------------------------------- train
def list_diag(ld, cap, seed=0):
    """纯 PL 目标的"可学信号"（不训练）：分数处处相等时 L_list = mean log(片大小)，理论下界 = mean H(p)，
    两者之差 = mean KL(p ‖ uniform)，即 L_list 最多还能降多少。片取一个 epoch 的随机切分。"""
    rng = np.random.default_rng(seed)
    shards = V4.epoch_shards(ld, rng, cap)
    cs = ld.ctr_smooth.detach().cpu().numpy().astype(np.float64)
    ce0, ent, top = [], [], []
    for _, g in shards:
        p = cs[g]
        p = p / p.sum()
        ce0.append(math.log(len(p)))
        ent.append(float(-(p * np.log(p)).sum()))
        top.append(float(p.max()))
    sizes = np.array([len(g) for _, g in shards], float)
    return {"n_shards_per_epoch": len(shards), "mean_shard_size": float(sizes.mean()),
            "median_shard_size": float(np.median(sizes)), "max_shard_size": float(sizes.max()),
            "frac_shard_size_le3": float((sizes <= 3).mean()),
            "l_list_at_flat_scores": float(np.mean(ce0)), "target_entropy": float(np.mean(ent)),
            "max_ce_drop_kl": float(np.mean(ce0) - np.mean(ent)), "mean_top_prob": float(np.mean(top)),
            "frac_shards_top_gt_half": float((np.array(top) > 0.5).mean())}


def build_list_data(a, d, train_idx, test_idx, ns):
    gn = V4.build_groups_np(d.u_camp, d.u_aw_np, d.u_show, d.u_click, d.u_date, train_idx,
                            d.p_ua, d.p_ub, d.p_camp, d.p_btn, d.p_btt, d.p_lsr, test_idx,
                            split=a.split, rel_thr=ns.rel_thr, bt_weight=ns.bt_weight, isq=ns.isq, a0=ns.a0)
    ld = V4.CTRListDataV4(gn, d.dev)
    diag = list_diag(ld, ns.cap)
    json.dump(diag, open(os.path.join(a.out, "list_diag.json"), "w"), ensure_ascii=False, indent=1)
    log(f"[groups] {json.dumps(gn['stats'], ensure_ascii=False)} shards/epoch(cap={ns.cap})={ld.shards_per_epoch(ns.cap)}")
    log(f"[list-diag] {json.dumps(diag, ensure_ascii=False)}")
    return ld


def train_arms(a, d, train_idx, test_idx, test_units):
    """两臂的训练循环（数据已加载好；合成数据自检也走这里）。返回本次新跑的 [(arm, seed)]。"""
    os.makedirs(a.out, exist_ok=True)
    arms = {ARM_A: arm_cfg(a, ARM_A), ARM_B: arm_cfg(a, ARM_B)}
    diff = single_factor_diff(a)
    json.dump({"arms": arms, "single_factor_diff": diff, "batch": a.batch,
               "seeds": {ARM_A: list(a.ctrl_seeds), ARM_B: list(a.seeds)},
               "curve_steps": {arm: sorted(curve_steps_of(a, arm, arms[arm]["steps"])) for arm in arms}},
              open(os.path.join(a.out, "arms.json"), "w"), ensure_ascii=False, indent=1)
    log(f"[arms] {json.dumps(arms, ensure_ascii=False)} batch={a.batch} "
        f"seeds A={list(a.ctrl_seeds)} B={list(a.seeds)}")
    log(f"[single-factor] 臂 B 相对臂 A 的差异字段 {sorted(diff)}: {json.dumps(diff, ensure_ascii=False)}")
    ld, made = None, []
    for arm, seeds in ((ARM_A, a.ctrl_seeds), (ARM_B, a.seeds)):
        cfg = arms[arm]
        curve_steps = curve_steps_of(a, arm, cfg["steps"])
        for seed in seeds:
            rd = run_dir(a.out, arm, seed)
            if os.path.exists(os.path.join(rd, "done.json")):
                log(f"skip {os.path.relpath(rd, REPO)}")
                continue
            os.makedirs(rd, exist_ok=True)
            ns = S.make_namespace(a, cfg, cfg["model"], d, train_idx, test_idx, test_units)
            t1 = time.time()
            if cfg["obj"] == "pairwise":
                done = V4.run_pairwise(ns, d, train_idx, seed, rd, curve_steps)
            else:
                if ld is None:
                    ld = build_list_data(a, d, train_idx, test_idx, ns)
                done = V4.run_listwise(ns, d, ld, seed, rd, curve_steps)
            made.append((arm, seed))
            log(f"[run] {arm} s{seed} obj={done['objective']} steps={done['steps']} secs={done['secs']} "
                f"({done['secs_per_step']:.4f}s/step) wall={time.time() - t1:.0f}s -> {os.path.relpath(rd, REPO)}")
    return made


def cmd_train(a):
    dev = torch.device(a.device)
    if dev.type == "cuda":
        assert torch.cuda.is_available(), "CUDA 不可用"
        torch.cuda.set_device(0)
    assert float(a.bt_coef) == 0.0 or a.allow_bt_aux, (
        f"本实验是纯 Plackett-Luce（bt_coef=0）；bt_coef={a.bt_coef} 会把 w_rel 软权重的 BT 辅助项带进损失。"
        "确实要跑请加 --allow-bt-aux（那就不再是本实验的臂 B）")
    t0 = time.time()
    train_idx, test_idx, split = V4.load_split(a.split_dir)
    assert int(len(train_idx)) == int(split["n_train_pairs"]) and int(len(test_idx)) == int(split["n_test_pairs"]), \
        "split.json 与 train/test 索引数量不一致"
    assert int(split["split_date"]) == int(a.split), "split.json 的 split_date 与 --split 不一致"
    d = V4.CTRDataV4("I1", dev, data_dir=a.data_dir, folds_path=a.folds, split=a.split, plan_path=a.plan_emb,
                  check_struct=not a.no_struct_check)
    if d.struct_check is not None:
        log(f"[struct-check] {d.struct_check}")
        assert d.struct_check["equal"], "build_struct_vec 与 ctr_rm_v2.CTRDataV2 的 struct 不一致（P0-2 回归失败）"
    test_units = np.unique(np.concatenate([d.p_ua[test_idx], d.p_ub[test_idx]]))
    log(f"[data] units={d.n_units} pairs={len(d.p_camp)} plan={'yes' if d.plan else 'no'} "
        f"train_pairs(all)={len(train_idx)} ctr20={int(d.p_is20[train_idx].sum())} test_pairs={len(test_idx)} "
        f"test_units={len(test_units)} load={time.time() - t0:.0f}s")
    train_arms(a, d, train_idx, test_idx, test_units)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    log(f"[train] ALL_TRAIN_DONE {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- eval
def collect(E, key, paths, prep5, prep1, y, test_idx, is20):
    per, dv = {}, {}
    for seed, p in sorted(paths.items()):
        if p and os.path.exists(p):
            dv[seed] = S.load_score_file(p, test_idx, is20)
            per[seed] = S.metrics(prep5, prep1, y, dv[seed])
    if per:
        seeds = sorted(dv)
        E[key] = {"per": per, "dv": dv, "ens_seeds": seeds,
                  "ens": S.metrics(prep5, prep1, y, np.mean([dv[s] for s in seeds], 0)),
                  "src": {s: p for s, p in paths.items() if s in per}}
    else:
        log(f"WARN {key}: 没有可用的 scores.npz（{list(paths.values())[:1]}）")
    return per


def verdict(delta, ci, thr=PASS_THR):
    """跑前写死的判据 → (结论, 说明)。"""
    if delta is None or ci is None or not math.isfinite(delta):
        return "FAIL", "缺少可判定的 Δ"
    lo, hi = float(ci[0]), float(ci[1])
    if delta >= thr and lo > 0:
        return "PASS", f"Δ ≥ +{thr:.3f} 且 95% CI 不含 0"
    if delta > 0 and hi < 0:
        return "FAIL", "Δ > 0 但 95% CI 全为负（点估计与重采样矛盾，需排查）"
    if delta > 0 and lo > 0:
        return "SIGNAL", f"0 < Δ < +{thr:.3f} 且 95% CI 不含 0（有信号，未达门槛）"
    if delta >= thr:
        return "FAIL", f"Δ ≥ +{thr:.3f} 但 95% CI 跨 0"
    if delta < 0 and hi < 0:
        return "FAIL", "Δ < 0 且 95% CI 全为负（显著低于 B1）"
    if delta <= 0:
        return "FAIL", "Δ ≤ 0（95% CI 跨 0）" if lo <= 0 <= hi else "Δ ≤ 0"
    return "FAIL", "95% CI 跨 0"


def _f(x, nd=4, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return f"{x:{'+' if sign else ''}.{nd}f}"


def _ci(c, nd=4, sign=False):
    return "—" if not c else f"[{_f(c[0], nd, sign)}, {_f(c[1], nd, sign)}]"


def _pm(m, s, nd=4):
    if m is None:
        return "—"
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def cmd_eval(a):
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    curves_dir = os.path.join(a.out, "curves")
    os.makedirs(curves_dir, exist_ok=True)
    test_idx, y_all, camp_all, is20 = S.load_test_labels(a)
    n_pairs = int(is20.sum())
    y, camp = y_all[is20], camp_all[is20]            # 与冻结基线 / Step 2 / Step 3 同一 ctr20 口径
    prep5 = S.Ev(a.B, seed=0).prepare(camp, y, outer=True)              # 第一处随机数调用：与冻结基线一致
    prep1 = S.Ev(a.B, seed=0).prepare(camp, y, outer=True, min_pairs=1)
    log(f"[eval] test pairs={len(test_idx)} ctr20={n_pairs} campaigns(ctr20)={len(set(camp))} "
        f"camp_eq eligible={len(prep5['camps'])} camp_all eligible={len(prep1['camps'])} B={a.B}")

    E = collections.OrderedDict()      # key → {"per": {seed: metrics}, "dv": {seed: 分差}, "ens": metrics, "src": ...}
    frozen_eval = S.read_json(os.path.join(a.frozen, "eval.json"))
    frozen_paths = {s: os.path.join(a.frozen, "runs", f"{FROZEN_B1}_ctr20_isq_s{s}", "scores.npz") for s in a.seeds}
    per = collect(E, "B1", frozen_paths, prep5, prep1, y, test_idx, is20)
    frozen_diffs = []
    if frozen_eval and FROZEN_B1 in (frozen_eval.get("models") or {}):
        fpe = frozen_eval["models"][FROZEN_B1]["per_seed"]
        frozen_diffs = [abs(float(fpe[str(s)]["camp_eq"]) - per[s]["camp_eq"]) for s in per if str(s) in fpe]
    arm_paths = {ARM_A: {s: run_dir(a.out, ARM_A, s) for s in a.ctrl_seeds},
                 ARM_B: {s: run_dir(a.out, ARM_B, s) for s in a.seeds}}
    for arm in (ARM_A, ARM_B):
        collect(E, arm, {s: os.path.join(p, "scores.npz") for s, p in arm_paths[arm].items()},
                prep5, prep1, y, test_idx, is20)

    # 臂 A 复现：同 seed 的测试 unit 分数应与冻结 run 逐位相同（Step 1 已验证过 B1 ≡ 冻结 I1）
    ident, repro = {}, {}
    for s in a.ctrl_seeds:
        pn, po = os.path.join(arm_paths[ARM_A][s], "scores.npz"), frozen_paths.get(s)
        if os.path.exists(pn) and po and os.path.exists(po):
            zn, zo = np.load(pn), np.load(po)
            assert np.array_equal(zn["unit"], zo["unit"]), "臂 A 与冻结 run 的测试 unit 集合 / 顺序不一致"
            ident[f"{ARM_A}_s{s}"] = float(np.abs(zn["score"].astype(np.float64) - zo["score"].astype(np.float64)).max())
        if s in E.get(ARM_A, {}).get("per", {}) and s in E["B1"]["per"]:
            repro[str(s)] = E[ARM_A]["per"][s]["camp_eq"] - E["B1"]["per"][s]["camp_eq"]
    frozen_worst = max(frozen_diffs) if frozen_diffs else None
    frozen_pass = None if not frozen_diffs else bool(frozen_worst < 1e-9)
    ident_worst = max(ident.values()) if ident else None
    for key, e in E.items():
        for s, m in sorted(e["per"].items()):
            log(f"[{key} s{s}] camp_eq={m['camp_eq']:.4f} [{m['camp_eq_ci'][0]:.4f},{m['camp_eq_ci'][1]:.4f}] "
                f"camp_all={m['camp_all']:.4f} pair_auc={m['pair_auc']:.4f}")
        log(f"[{key}] seed-mean camp_eq={S.mean_std([m['camp_eq'] for m in e['per'].values()])[0]:.4f}")
    if frozen_worst is not None:
        log(f"[frozen-check] 与冻结 eval.json 的 camp_eq 最大偏差 {frozen_worst:.3e} → {'PASS' if frozen_pass else 'MISMATCH'}")
    log(f"[arm-a-reproduction] camp_eq 差={json.dumps(repro)} 分数最大绝对偏差={ident_worst}")

    def pt(key, k="camp_eq"):
        return float(np.mean([E[key]["per"][s][k] for s in sorted(E[key]["per"])])) if key in E else None

    def sd(key, k="camp_eq"):
        return S.mean_std([E[key]["per"][s][k] for s in sorted(E[key]["per"])])[1] if key in E else None

    def ens_of(key, seeds):
        e = E[key]
        if list(seeds) == e["ens_seeds"]:
            return e["ens"]
        return S.metrics(prep5, prep1, y, np.mean([e["dv"][s] for s in seeds], 0))

    def cmp(x, z):
        """x − z：只取两边都有的 seed，各自先做 seed 均值集成，再在同一套重采样上配对。
        点估计也必须只用这些共同 seed（与 CI 同口径）：B_PL−A_B1 只有 s42 一个共同 seed。"""
        if x not in E or z not in E:
            return None
        seeds = sorted(set(E[x]["per"]) & set(E[z]["per"]))
        ex, ez = ens_of(x, seeds), ens_of(z, seeds)

        def pt_s(key, k="camp_eq"):
            return float(np.mean([E[key]["per"][s][k] for s in seeds]))

        return {"n_seeds": len(seeds), "seeds": seeds,
                "camp_eq": S.delta(ex["_g5"], ez["_g5"], pt_s(x), pt_s(z)),
                "camp_all": S.delta(ex["_g1"], ez["_g1"], pt_s(x, "camp_all"), pt_s(z, "camp_all")),
                "pair_auc_delta": pt_s(x, "pair_auc") - pt_s(z, "pair_auc"),
                "per_seed_camp_eq": {str(s): E[x]["per"][s]["camp_eq"] - E[z]["per"][s]["camp_eq"] for s in seeds}}

    deltas = collections.OrderedDict()
    for x, z in ((ARM_B, "B1"), (ARM_B, ARM_A)):
        r = cmp(x, z)
        if r:
            deltas[f"{x}-{z}"] = r
    main = deltas.get(f"{ARM_B}-B1")
    if main:
        v, why = verdict(main["camp_eq"]["delta"], main["camp_eq"]["ci95"])
        hi = float(main["camp_eq"]["ci95"][1])
        if hi < PASS_THR:
            equi = (f"95% CI 上界 {hi:+.4f} < +{PASS_THR:.3f}：可以排除"
                    f"\"排序损失单独带来 ≥ +{PASS_THR:.3f}\"。")
        else:
            equi = (f"95% CI 上界 {hi:+.4f} ≥ +{PASS_THR:.3f}：不能排除 ≥ +{PASS_THR:.3f} 的效应"
                    f"（点估计 {main['camp_eq']['delta']:+.4f}）。")
        log(f"[verdict] {v} Δ camp-eq={main['camp_eq']['delta']:+.4f} CI={main['camp_eq']['ci95']} "
            f"p={main['camp_eq']['p_two_sided']:.3f} | {why}")
    else:
        v, why, equi = "FAIL", "无法判定：臂 B 或冻结 B1 没有可用分数（按 FAIL 处理，不是实验结论）", "—"

    # 分数尺度诊断：臂 B 学到的分数与 B1 比，离散度和相关（同一批测试 unit）
    score_diag = {}
    for s in sorted(a.seeds):
        pb, pp = frozen_paths.get(s), os.path.join(arm_paths[ARM_B][s], "scores.npz")
        if not (os.path.exists(pp) and os.path.exists(pb)):
            continue
        zb_, zp_ = np.load(pb), np.load(pp)
        if not np.array_equal(zb_["unit"], zp_["unit"]):
            continue
        xb, xp = zb_["score"].astype(np.float64), zp_["score"].astype(np.float64)
        score_diag[str(s)] = {"std_B1": float(xb.std()), "std_B_PL": float(xp.std()),
                              "pearson_B_PL_vs_B1": float(np.corrcoef(xp, xb)[0, 1])}

    # loss 曲线
    seed_ix = {s: i for i, s in enumerate(sorted(set(a.seeds) | set(a.ctrl_seeds)))}
    loss_tab, loss_figs, settings, metrics_rows = [], {}, {}, {}
    for arm, keys in ((ARM_A, ("loss",)), (ARM_B, ("loss", "l_list", "l_bt"))):
        rows = {s: S.read_jsonl(os.path.join(p, "metrics.jsonl")) for s, p in arm_paths[arm].items()}
        rows = {s: r for s, r in rows.items() if r}
        if not rows:
            continue
        metrics_rows[arm] = rows
        last = max(r[-1]["step"] for r in rows.values())
        grid = [st for st in LOSS_GRID if st <= last] or [last]
        tab = {"arm": arm, "last_step": last, "n_seeds": len(rows)}
        for k in keys:
            for st in grid:
                tab[f"{k}@{st}"] = float(np.mean([next((x[k] for x in r if x["step"] == st), float("nan"))
                                                  for r in rows.values()]))
        loss_tab.append(tab)
        settings[arm] = S.read_json(os.path.join(arm_paths[arm][sorted(rows)[0]], "settings.json")) or {}
        for k in keys:
            series = [(f"{arm} s{s}", [x["step"] for x in r], [x.get(k) for x in r], PALETTE[seed_ix[s]], 2)
                      for s, r in sorted(rows.items())]
            fn = os.path.join(curves_dir, f"{k}_{arm}.svg")
            open(fn, "w").write(S.svg_lines(series, "训练步数", k, f"{arm}：{k}（每 100 步的批均值）",
                                            note=f"{len(series)} 个 seed 各一条线；末值标在线端"))
            loss_figs[f"{k}_{arm}"] = os.path.relpath(fn, a.out)

    # checkpoint 诊断曲线（只有臂 B 打了中间 checkpoint；臂 A / 冻结 B1 只有 4k 末步，画成水平参考线）
    curve = collections.OrderedDict()
    for arm, paths in arm_paths.items():
        for s, p in sorted(paths.items()):
            pc, pb = os.path.join(p, "curve_scores.npz"), os.path.join(p, "scores.npz")
            if not (os.path.exists(pc) and os.path.exists(pb)):
                continue
            z, zb = np.load(pc), np.load(pb)
            for k in z.files:
                if k.startswith("step_"):
                    dd = S.score_to_diffs(z["unit"], z[k], zb["ua"], zb["ub"], is20)
                    curve.setdefault(arm, collections.OrderedDict()).setdefault(int(k[5:]), {})[s] = {
                        "camp_eq": S.camp_eq_point(prep5, y, dd), "camp_all": S.camp_eq_point(prep1, y, dd)}
    curve_figs = {}
    for arm, steps in curve.items():
        if len(steps) < 2:
            continue
        sts = sorted(steps)
        series = [(f"{arm} 均值", sts, [float(np.mean([steps[s][x]["camp_eq"] for x in steps[s]])) for s in sts], COLOR[arm], 3)]
        series += [(f"{arm} s{x}", sts, [steps[s][x]["camp_eq"] for s in sts], INK2, 1.2) for x in sorted(steps[sts[0]])]
        for ref, lab in (("B1", "B1（冻结，4k 末步）"), (ARM_A, f"{ARM_A}（4k 末步）")):
            if pt(ref) is not None:
                series.append((lab, [sts[0], sts[-1]], [pt(ref)] * 2, COLOR[ref], 1.5))
        fn = os.path.join(curves_dir, f"ckpt_{arm}.svg")
        open(fn, "w").write(S.svg_lines(series, "训练步数", "测试集 camp-eq AUC（点估计）",
                                        f"{arm}：测试集 camp-eq 随训练步数变化（诊断，不参与判据）",
                                        note=f"主表只取预定末步 {sts[-1]}；细灰线 = 各 seed"))
        curve_figs[arm] = os.path.relpath(fn, a.out)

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
    arms_json = S.read_json(os.path.join(a.out, "arms.json")) or {}
    res = {
        "experiment": "CTR RM v4 listwise single-factor ablation (B1 unchanged, pairwise BT -> listwise PL + group sampler)",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "B": a.B, "seeds": list(a.seeds),
        "ctrl_seeds": list(a.ctrl_seeds), "split_date": a.split,
        "n_test_pairs": int(len(test_idx)), "n_test_ctr20_pairs": n_pairs,
        "n_camp_eq_eligible": len(prep5["camps"]), "n_camp_all_eligible": len(prep1["camps"]),
        "metric": "camp-eq AUC (>=5 ctr20 pairs & both classes) + camp_all (both classes on ctr20 pairs); "
                  "two-layer bootstrap B; point = mean of per-seed camp_eq; paired delta on same resamples",
        "criterion": CRITERION, "verdict": {"result": v, "reason": why, "equivalence": equi},
        "arm_configs": arms_json.get("arms") or {ARM_A: arm_cfg(a, ARM_A), ARM_B: arm_cfg(a, ARM_B)},
        "single_factor_diff": arms_json.get("single_factor_diff") or single_factor_diff(a),
        "frozen_check": {"dir": a.frozen, "max_abs_diff_camp_eq": frozen_worst, "pass": frozen_pass},
        "arm_a_reproduction": {"camp_eq_diff_vs_frozen_same_seed": repro, "score_identity_max_abs": ident,
                               "score_identity_worst": ident_worst,
                               "score_identity_pass": None if ident_worst is None else bool(ident_worst == 0.0)},
        "models": models, "deltas": deltas,
        "loss_table": loss_tab, "loss_figs": loss_figs,
        "checkpoint_curve": {arm: {str(st): {kk: float(np.mean([v[s][kk] for s in sorted(v)]))
                                             for kk in ("camp_eq", "camp_all")} for st, v in steps.items()}
                             for arm, steps in curve.items()},
        "checkpoint_figs": curve_figs,
        "score_diag": score_diag, "list_diag": S.read_json(os.path.join(a.out, "list_diag.json")),
        "settings": {arm: {k: (st or {}).get(k) for k in (
            "objective", "label", "loss_formula", "model", "mode", "total_steps", "batch", "lr", "wd", "dropout",
            "plan_drop", "use_missing", "bt_coef", "cap", "list_tau", "a0", "n_params", "shards_per_epoch",
            "unit_passes_equiv", "epochs_equiv", "warmup", "list_stats")} for arm, st in settings.items()},
    }
    json.dump(res, open(os.path.join(a.out, "eval.json"), "w"), ensure_ascii=False, indent=1, default=float)
    write_report(a, res)
    log(f"[eval] wrote {os.path.join(a.out, 'report.md')} ({time.time() - t0:.0f}s) EVAL_DONE")


# ---------------------------------------------------------------- report
def write_report(a, res):
    M, V = res["models"], res["verdict"]
    main = (res.get("deltas") or {}).get(f"{ARM_B}-B1")
    b1, bb, ba = M.get("B1"), M.get(ARM_B), M.get(ARM_A)
    ca, cb = res["arm_configs"].get(ARM_A) or {}, res["arm_configs"].get(ARM_B) or {}
    rep, fc = res["arm_a_reproduction"], res["frozen_check"]
    md = ["# CTR RM v4 — listwise 单因素消融（B1 不动，只换排序损失；83d OOT）", ""]
    P = md.append

    def _fin(*xs):
        return all(x is not None and math.isfinite(x) for x in xs)

    tab = {t["arm"]: t for t in res.get("loss_table", [])}
    steps = sorted({int(k.split("@")[1]) for t in tab.values() for k in t if "@" in k})
    ld = res.get("list_diag") or {}
    kl = ld.get("max_ce_drop_kl")
    # 纯 PL 在同 lr / 步数下训到了什么程度（只陈述实测，不预设结论）
    l_first = l_last = None
    if steps:
        l_first = (tab.get(ARM_B) or {}).get(f"l_list@{steps[0]}")
        l_last = (tab.get(ARM_B) or {}).get(f"l_list@{steps[-1]}")
    if _fin(l_first, l_last, kl) and kl > 0:
        frac = (l_first - l_last) / kl
        fit_txt = (f"L_list 从开头 {steps[0]} 步均值 {l_first:.4f} 降到末段 {l_last:.4f}"
                   f"（可降上限 {kl:.4f} 的 {frac:.0%}）")
    else:
        fit_txt = "L_list 曲线见第 4 节"
    cc = (res.get("checkpoint_curve") or {}).get(ARM_B) or {}
    ck_txt = " → ".join(f"{st}:{v['camp_eq']:.4f}" for st, v in cc.items()) if cc else "无"
    P(f"生成 {res['created_at']}；产物目录 `{os.path.relpath(a.out, REPO)}`；测试 ctr20 pair {res['n_test_ctr20_pairs']}，"
      f"camp-eq 可用 campaign {res['n_camp_eq_eligible']}，bootstrap B={res['B']}。")
    P("")
    P("设计：臂 A（对照）= B1 原样复跑 s42；臂 B（主实验，s42/43/44）唯一改动 = 训练损失 pairwise BT → listwise "
      "Plackett-Luce + group sampler（纯 PL，无 BT 辅助项 / 软权重），其余（模型 I1、输入特征、lr 1e-4、wd 0.1、"
      "dropout 0.3、batch 128、4000 步、plan_drop=0、评估器）与 B1 相同。")
    P("")
    P("判据（跑前写死）：PASS = " + CRITERION["PASS"] + "；SIGNAL = " + CRITERION["SIGNAL"] +
      "；FAIL = " + CRITERION["FAIL"] + "。Δ = 臂 B − B1（冻结 0.5788），同一套两层 bootstrap（外层 campaign / 内层 pair）配对。")

    # ------------------------------------------------ 结论
    P("")
    P("## 结论")
    if main is None:
        P(f"**{V['result']}** — {V['reason']}。")
    else:
        ce, call = main["camp_eq"], main["camp_all"]
        P(f"**{V['result']}** — {V['reason']}。")
        P(f"- 主对比 Δ camp-eq（臂 B − B1 冻结，{main['n_seeds']} seeds）= **{_f(ce['delta'], 4, True)}**，"
          f"95% CI {_ci(ce['ci95'], 4, True)}，p = {_f(ce['p_two_sided'], 3)}。")
        P(f"- camp-eq：臂 B（纯 PL）{_pm(bb['camp_eq_seed_mean'], bb['camp_eq_seed_std'])}；"
          f"B1（冻结）{_pm(b1['camp_eq_seed_mean'], b1['camp_eq_seed_std'])}"
          + (f"；臂 A（B1 原样复跑）{_pm(ba['camp_eq_seed_mean'], ba['camp_eq_seed_std'])}" if ba else "") + "。")
        P(f"- camp_all：臂 B {_f(bb['camp_all_seed_mean'])}，B1 {_f(b1['camp_all_seed_mean'])}，"
          f"Δ {_f(call['delta'], 4, True)} {_ci(call['ci95'], 4, True)}；"
          f"pair AUC：臂 B {_f(bb['pair_auc_seed_mean'])}，B1 {_f(b1['pair_auc_seed_mean'])}，"
          f"Δ {_f(main['pair_auc_delta'], 4, True)}。")
        P("- 每 seed Δ camp-eq（同 seed 号）："
          + "，".join(f"s{s} {_f(x, 4, True)}" for s, x in main["per_seed_camp_eq"].items()) + "。")
        P(f"- {V['equivalence']}")
    ident = rep.get("score_identity_worst")
    fc_txt = ("—" if fc.get("max_abs_diff_camp_eq") is None else format(fc["max_abs_diff_camp_eq"], ".3e")) + \
        (" → PASS（同一评估器）" if fc.get("pass") else " → MISMATCH")
    if ba:
        rd_ = rep.get("camp_eq_diff_vs_frozen_same_seed") or {}
        P(f"- 对照：臂 A（B1 原样复跑，{'/'.join(str(s) for s in ba['per_seed'])}）camp-eq {_f(ba['camp_eq_seed_mean'])}"
          + (f"，与冻结同 seed 相差 {rd_[next(iter(rd_))]:+.2e}" if rd_ else "，冻结目录缺同 seed 的分数，无法逐位比对")
          + f"；测试集分数最大绝对偏差 {'—' if ident is None else format(ident, '.3e')} → "
          f"{'逐位相同' if rep.get('score_identity_pass') else '有偏差（见 1.3）'}；"
          f"frozen-check（本评估器重算冻结 B1）{fc_txt}。")
    else:
        P(f"- 对照：臂 A 没有可用分数，本 job 的环境复现检查缺失；frozen-check {fc_txt}。")

    # ------------------------------------------------ 产物路径
    P("")
    P("## 产物路径")
    P(f"- 本目录：`{os.path.relpath(a.out, REPO)}/` — `report.md`（本文）、`eval.json`、`arms.json`、`list_diag.json`、"
      f"`run.log`、`logs/`、`curves/`、`runs/{ARM_A}_s42/`、`runs/{ARM_B}_s42..s44/`（settings / metrics / scores / ckpt / done）。")
    P("- 代码：`code/reward/ctr/train/train_ctr_rm_v4_listwise.py`（runner）；`code/reward/ctr/model/ctr_rm_v4.py`"
      "（Step 2 的 listwise 实现，本次只改了 bt_coef=0 时的 objective 标注）；"
      "`code/reward/ctr/tests/test_ctr_rm_listwise.py`（单测）。")
    P(f"- 冻结基线（只读）：`{os.path.relpath(a.frozen, REPO)}`；B1 冻结口径见 `tmp/output/20261206_045041_imgctr_v4_step3/report_step3.md`。")
    P("- 记录：`shared_context/code_dev/20261206_ctr_rm_v4_listwise.md`（顶部状态卡）。")

    # ------------------------------------------------ 未决问题
    P("")
    P("## 未决问题（等 owner 决定）")
    P(f"1. 判定是 **{V['result']}**。是否就此冻结\"结构 / 损失\"这条线、把后续预算转去归因特征（无广告归因基线之上的特征侧）。")
    P("2. 本实验的 listwise 是**纯 PL**（为了满足\"不加软权重\"）。Step 2 实际用的是 L_list + 0.5·L_bt，其中 L_bt 带 w_rel 软权重；"
      "要不要补一个\"PL + 0.5·BT\"对照（同 B1 配方、3 个 run），由 owner 决定。")
    P(f"3. 同 lr / 步数下纯 PL 的每步梯度（softmax − 软目标）远小于 pairwise 的硬标签 BCE，可能欠训：{fit_txt}；"
      f"测试集 camp-eq 随步数 {ck_txt}。要不要补\"对齐 lr / 加步数\"的实验（属于调参，不在本次判据内），由 owner 决定。")

    # ------------------------------------------------ 1 设计与核对
    P("")
    P("---")
    P("")
    P("## 1. 设计与单因素核对")
    P("### 1.1 两臂配置（`arms.json`）")
    P("")
    P("| 字段 | 臂 A（B1 原样） | 臂 B（纯 PL） |")
    P("|---|---|---|")
    for k in sorted(set(ca) | set(cb), key=lambda k: (k != "obj", k)):
        x, y = ca.get(k), cb.get(k)
        P(f"| {k} | {'—' if x is None else x} | {'—' if y is None else y} |")
    diff = res.get("single_factor_diff") or {}
    P("")
    P(f"- 臂 A 逐字段取自 `run_v4_83d.GROUPS[\"B1\"]`，不覆盖；臂 B − 臂 A 的差异字段共 {len(diff)} 个："
      f"{', '.join(diff)}。除 `obj` 外全是 listwise 自身的旋钮（与 Step 2 默认值相同，只把 `bt_coef` 关到 0）；"
      f"`bt_coef=0` 时 `rel_thr / bt_weight / isq` 不进损失，只影响诊断量 L_bt 的记录。")
    sb = res["settings"].get(ARM_B) or {}
    if sb:
        P(f"- 臂 B 实际训练口径（settings.json）：objective=`{sb.get('objective')}`，loss=`{sb.get('loss_formula')}`，"
          f"shards/epoch={sb.get('shards_per_epoch')}，unit passes≈{round(sb.get('unit_passes_equiv') or 0, 2)}，"
          f"参数量 {sb.get('n_params')}。")
    P("")
    P("### 1.2 冻结基线复算（frozen-check）")
    P("")
    P(f"- 本评估器重算冻结 B1 的 camp-eq，对冻结 `eval.json` 的最大偏差："
      f"{'—' if fc.get('max_abs_diff_camp_eq') is None else format(fc['max_abs_diff_camp_eq'], '.3e')}"
      f" → {'PASS（同一评估器）' if fc.get('pass') else 'MISMATCH'}。")
    P("")
    P("### 1.3 臂 A 复现检查（B1 原样复跑）")
    P("")
    for s, x in (rep.get("camp_eq_diff_vs_frozen_same_seed") or {}).items():
        P(f"- s{s}：camp-eq 与冻结同 seed 之差 {x:+.2e}；测试集分数最大绝对偏差 "
          f"{rep['score_identity_max_abs'].get(ARM_A + '_s' + s, float('nan')):.3e}。")
    if not rep.get("camp_eq_diff_vs_frozen_same_seed"):
        P("- 无（臂 A 缺失）。")
    P("")
    P("### 1.4 listwise 数据侧")
    P("")
    ls = sb.get("list_stats") or {}
    if ls:
        P(f"- 分组统计（`build_groups_np`）：`{json.dumps(ls, ensure_ascii=False)}`")
    if ld:
        P(f"- 目标诊断（`list_diag.json`）：每 epoch {ld.get('n_shards_per_epoch')} 片，平均片大小 "
          f"{ld.get('mean_shard_size', float('nan')):.2f}（中位 {ld.get('median_shard_size', float('nan')):.0f}）；"
          f"分数处处相等时 L_list = {ld.get('l_list_at_flat_scores', float('nan')):.4f}，目标熵 "
          f"{ld.get('target_entropy', float('nan')):.4f}，可降上限 mean KL(p‖uniform) = "
          f"{ld.get('max_ce_drop_kl', float('nan')):.4f}；片内最大目标概率均值 "
          f"{ld.get('mean_top_prob', float('nan')):.3f}（>0.5 的片占 {ld.get('frac_shards_top_gt_half', float('nan')):.1%}）。")

    # ------------------------------------------------ 2 主表
    P("")
    P("## 2. 主表（测试集，ctr20 pair，末步 4000）")
    P("")
    P("| 组 | 目标 | camp-eq（seed 均值 ± std） | 95% CI（集成） | camp_all | pair AUC | seeds |")
    P("|---|---|---|---|---|---|---|")
    for k, name in (("B1", "B1（冻结）"), (ARM_A, "A_B1（本 job 复跑）"), (ARM_B, "B_PL（纯 listwise PL）")):
        if k not in M:
            P(f"| {name} | — | — | — | — | — | — |")
            continue
        m = M[k]
        P(f"| {name} | {'pairwise BT' if k != ARM_B else 'listwise PL + group sampler'} | "
          f"{_pm(m['camp_eq_seed_mean'], m['camp_eq_seed_std'])} | {_ci(m['camp_eq_ci95_ensemble'])} | "
          f"{_pm(m['camp_all_seed_mean'], m['camp_all_seed_std'])} | "
          f"{_pm(m['pair_auc_seed_mean'], m['pair_auc_seed_std'])} | "
          f"{'/'.join(str(s) for s in m['per_seed'])} |")
    P("")
    P("每 seed：")
    P("")
    P("| seed | B1 camp-eq | B_PL camp-eq | Δ | B1 camp_all | B_PL camp_all | B1 pair AUC | B_PL pair AUC |")
    P("|---|---|---|---|---|---|---|---|")
    for s in res["seeds"]:
        f1 = (M.get("B1") or {}).get("per_seed", {}).get(str(s))
        fb = (M.get(ARM_B) or {}).get("per_seed", {}).get(str(s))
        P(f"| {s} | {_f((f1 or {}).get('camp_eq'))} | {_f((fb or {}).get('camp_eq'))} | "
          f"{_f((fb or {}).get('camp_eq', float('nan')) - (f1 or {}).get('camp_eq', float('nan')), 4, True) if f1 and fb else '—'} | "
          f"{_f((f1 or {}).get('camp_all'))} | {_f((fb or {}).get('camp_all'))} | "
          f"{_f((f1 or {}).get('pair_auc'))} | {_f((fb or {}).get('pair_auc'))} |")

    # ------------------------------------------------ 3 Δ
    P("")
    P("## 3. Δ（同一套两层 bootstrap 配对，B=" + str(res["B"]) + "）")
    P("")
    P("| 对比 | Δ camp-eq | 95% CI | p | 每 seed Δ | Δ camp_all [95% CI] | Δ pair AUC |")
    P("|---|---|---|---|---|---|---|")
    for name, r in (res.get("deltas") or {}).items():
        ce, call = r["camp_eq"], r["camp_all"]
        P(f"| {name} | {_f(ce['delta'], 4, True)} | {_ci(ce['ci95'], 4, True)} | {_f(ce['p_two_sided'], 3)} | "
          f"{'，'.join('s' + s + ' ' + _f(x, 4, True) for s, x in r['per_seed_camp_eq'].items())} | "
          f"{_f(call['delta'], 4, True)} {_ci(call['ci95'], 4, True)} | {_f(r['pair_auc_delta'], 4, True)} |")
    P("")
    P(f"- `{ARM_B}-B1` 是判据用的主对比（两边都是 3 个 seed 的集成）。`{ARM_B}-{ARM_A}` 是同 job 内的对照，"
      "只取两边都有的 seed（s42 对 s42）：臂 A 与冻结 B1 逐位相同时，它应等于上面每 seed 表里 s42 那一行的 Δ，"
      "用来确认主对比没有混进 job 间的环境差异。")
    if res.get("score_diag"):
        sd_ = res["score_diag"]
        P("- 分数尺度诊断（同一批测试 unit）："
          + "；".join(f"s{s} std(B1)={x['std_B1']:.4f} / std(B_PL)={x['std_B_PL']:.4f}，"
                     f"r(B_PL, B1)={x['pearson_B_PL_vs_B1']:+.3f}" for s, x in sd_.items()) + "。")

    # ------------------------------------------------ 4 loss
    P("")
    P("## 4. 训练 loss 曲线（每 100 步的批均值，再对 seed 取均值）")
    P("")
    keys = [(ARM_A, "loss", "A_B1 pairwise BCE"), (ARM_B, "loss", "B_PL loss"),
            (ARM_B, "l_list", "B_PL L_list"), (ARM_B, "l_bt", "B_PL L_bt（诊断，不进损失）")]
    P("| 量 | " + " | ".join(f"@{st}" for st in steps) + " |")
    P("|---|" + "---|" * len(steps))
    for arm, k, lab in keys:
        if arm in tab:
            P(f"| {lab} | " + " | ".join(_f(tab[arm].get(f"{k}@{st}")) for st in steps) + " |")
    P("")
    for k, p in sorted((res.get("loss_figs") or {}).items()):
        P(f"- `{p}`")
    if tab.get(ARM_B) and tab.get(ARM_A) and steps:
        st0, st1 = str(steps[0]), str(steps[-1])
        l0, l1 = l_first, l_last
        a0_, a1_ = tab[ARM_A].get(f"loss@{st0}"), tab[ARM_A].get(f"loss@{st1}")
        if _fin(l0, l1):
            P(f"- 读数：臂 B 的 L_list @{st0}（开头 {st0} 步的批均值）{l0:.4f} → @{st1}（最后 100 步的批均值）{l1:.4f}，"
              f"下降 {l0 - l1:.4f}" + (f"，= 可降上限 {kl:.4f} 的 {(l0 - l1) / kl:.1%}" if _fin(kl) and kl > 0 else "")
              + "。")
        if _fin(a0_, a1_):
            P(f"- 臂 A 的 pairwise BCE @{st0} {a0_:.4f} → @{st1} {a1_:.4f}（下降 {a0_ - a1_:.4f}；"
              f"常数 0.5 预测的 BCE = ln2 = 0.6931）。")

    # ------------------------------------------------ 5 checkpoint
    P("")
    P("## 5. checkpoint 诊断曲线（只有臂 B 打了中间 checkpoint；不参与判据）")
    P("")
    cc = res.get("checkpoint_curve") or {}
    if cc.get(ARM_B):
        P("| 步数 | " + " | ".join(cc[ARM_B]) + " |")
        P("|---|" + "---|" * len(cc[ARM_B]))
        P("| B_PL camp-eq（seed 均值） | " + " | ".join(_f(v["camp_eq"]) for v in cc[ARM_B].values()) + " |")
        P("| B_PL camp_all（seed 均值） | " + " | ".join(_f(v["camp_all"]) for v in cc[ARM_B].values()) + " |")
        P("")
    for k, p in sorted((res.get("checkpoint_figs") or {}).items()):
        P(f"- `{p}`")

    # ------------------------------------------------ 6 读数注意
    P("")
    P("## 6. 读数注意事项（跑前写下的）")
    P("1. \"listwise\" 的口径：spec 要求不加软权重，所以臂 B 是纯 Plackett-Luce（bt_coef=0），不是 Step 2 的 "
      "L_list + 0.5·L_bt。本实验回答的是\"纯排序损失单独有没有用\"。")
    P("2. \"换损失\"这一个因子同时带进三样东西：目标形式（软目标交叉熵 vs 硬标签 BCE）、样本组织（campaign 片 vs "
      "isq 采样的 ctr20 pair）、用到的数据（campaign 内全部 aweme 代表 vs 仅高置信 pair）。这是\"排序损失\"的定义本身，无法再拆。")
    n_sh = (f"约 {128 / ld['mean_shard_size']:.0f} 片" if _fin(ld.get("mean_shard_size")) and ld["mean_shard_size"] > 0
            else "若干片")
    P("3. 预算按\"步数\"对齐，而不是按\"梯度信号量\"对齐：pairwise 每步 128 个高置信 pair（硬标签，logit≈0 时梯度约 0.5）；"
      f"纯 PL 每步 ≥128 个 unit（{n_sh}），梯度 = softmax − 软目标，目标越接近均匀越小。所以同 lr / 步数下 PL 可能欠训——"
      "第 4、5 节就是给这个判断用的；但结论只看预定末步（4000），不拿中间 checkpoint 或别的 lr 事后挑选。")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="", help="训练配置：code/reward/ctr/config/<模型名>_<配置名>.yaml；命令行上另给的参数覆盖它")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--seeds", type=int, nargs="+", default=V4.SEEDS, help="臂 B（纯 PL）的 seeds")
    t.add_argument("--ctrl-seeds", type=int, nargs="+", default=[42], help="臂 A（B1 原样复跑）的 seeds")
    t.add_argument("--batch", type=int, default=128, help="pairwise = 每 step 的 pair 数；listwise = 每 batch 的 unit 数下限")
    for k in LIST_KEYS:
        t.add_argument("--" + k.replace("_", "-"), type=float if k != "bt_weight" else str, default=LIST_ARGS[k],
                       help="listwise 旋钮（默认 = Step 2 默认值；bt_coef 默认 0 = 纯 PL）")
    t.add_argument("--allow-bt-aux", action="store_true", help="允许 bt_coef>0（会带进 w_rel 软权重，不再是本实验的臂 B）")
    t.add_argument("--curve-every", type=int, default=1000, help="臂 B 每 N 步在测试集上打一次分（诊断曲线）；0 = 关")
    t.add_argument("--steps-override", type=int, default=0, help="仅合成数据自检用：两臂强制改成该步数（0 = 不改）")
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
    e.add_argument("--frozen", default=FROZEN, help="冻结基线 run 目录（只读）")
    e.add_argument("--B", type=int, default=2000)
    e.add_argument("--seeds", type=int, nargs="+", default=V4.SEEDS)
    e.add_argument("--ctrl-seeds", type=int, nargs="+", default=[42])
    e.add_argument("--split", type=int, default=V4.SPLIT_DATE)
    e.add_argument("--split-dir", default=V4.SPLIT_DIR)
    e.add_argument("--data-dir", default=V4.DATA)
    e.set_defaults(func=cmd_eval)
    cfg_path = find_config_path()
    cfg = load_train_config(cfg_path) if cfg_path else {}
    apply_config(cfg, ap, t, e, source=cfg_path or "")
    a = ap.parse_args()
    if cfg and a.cmd == "train":
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "config_resolved.yaml"), "w", encoding="utf-8") as f:
            f.write(resolved_config_yaml(cfg, a))
    a.func(a)


if __name__ == "__main__":
    main()
