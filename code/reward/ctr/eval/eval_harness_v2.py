#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM 评测 harness v2（只读：不改训练代码、不改数据/标签/feature 目录、不重训）。

派活：Orca task_cebe68bd3de1。审计（ctr_audit_report_20261206.md §3、§6-P0）指出现有评测的四个问题：
  ① 主口径 campaign 等权（camp-eq）不对应「全部 ctr20 pair」的线上目标；
  ② 点估计（逐 seed 指标均值）与 CI（3-seed 平均分数的 ensemble）来自两个不同的估计量；
  ③ bootstrap 只有 campaign 外层一种；
  ④ OOT 评估只有 L 一期，CI 半宽≈0.02，Step 1–3 的差异全部 p>0.05。

本文件只做评测，三个子命令：
  rescore  用已有 ckpt 在 CPU 上重打分（不重训），并与训练时存下的 scores.npz 逐 unit 对账
  eval     统一估计量 + campaign / group 两种外层 bootstrap + 多窗口 → eval.json + report.md
            （内含 legacy：逐行复刻旧评估器 run_v4_83d.Ev.prepare / Evaluator.agg，复现旧 eval.json）
  report   由 eval.json 重新生成 report.md

口径（跑之前写死，理由见 shared_context/code_dev/20261207_0738_eval_harness_v2.md）：
  主指标 pair_auc = 全部 ctr20 pair 上的 pooled AUC（pair 等权；曝光加权 pair_auc_show / pair_auc_lshow 只作补充）
  副指标 camp_eq = campaign 内 AUC 的 campaign 等权均值（≥5 pair 且两类都有；沿用旧口径）
  估计量        = seed 均值：点估计 = 逐 seed 指标均值；第 b 次重采样同样先逐 seed 算指标再对 seed 取均值；
                  第 0 行权重全 1，所以 rep[0] == 点估计（点估计与 CI 来自同一个估计量）
  重采样        = 同一套重采样权重用于所有模型 × seed（配对）
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as _dt
import json
import math
import multiprocessing as mp
import os
import sys
import time
import zlib
from statistics import NormalDist

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)
from code.reward.ctr.eval.ctr_rm_v2_eval import holm, wauc  # noqa: E402  （numpy-only 模块，不 import torch）

DATA = os.path.join(REPO, "tmp/benchmark/20260809_20261129_feed")
SPLIT_DIR = os.path.join(DATA, "train_val_test/20261205_image_ctr_reward")
FOLDS = os.path.join(DATA, "train_val_test/20261203_image_ctr_reward/cv_folds_v2.json")
OUTROOT = os.path.join(REPO, "tmp/output")
SPLIT_DATE = 20261116      # train ≤ 20261115 / test ≥ 20261116（沿用，不改）
X_START = 20261016         # 派活要求的扩展窗口起点
MIN_PAIRS_EQ = 5           # camp-eq 资格：campaign 内 ≥5 个 ctr20 pair 且两类都有（沿用旧口径）
SEEDS = (42, 43, 44)
B_DEFAULT = 2000
PRIMARY, SECONDARY = "pair_auc", "camp_eq"
# 双侧 α=.05、80% 功效的最小可检测效应 = (z_.975 + z_.80) · SE = 2.8016 · SE
Z_MDE = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.80)

SCHEMES = {
    "camp2": "campaign 外层 + campaign 内 pair（两层；旧评估器的重采样结构，只换成统一估计量）",
    "grp2": "group 外层 + group 内 pair（两层；group = campaign/aweme/advertiser/图片 URI/title 连通分量）",
    "camp1": "只有 campaign 外层（单层，敏感性用）",
    "grp1": "只有 group 外层（单层，敏感性用）",
    "grp3": "group 外层 + group 内 campaign + campaign 内 pair（三层，敏感性用）",
}

# ------------------------------------------------------------------ 组注册表（只读已有 ckpt）
BASE = "20261206_002058_imgctr_83d_baseline_noattr"
STEP12 = "20261206_024328_imgctr_v4_step12"
STEP3 = "20261206_045041_imgctr_v4_step3"
LIST = "20261206_060827_imgctr_v4_listwise"
GROUPS = collections.OrderedDict([
    ("I0", dict(root=BASE, tmpl="I0_ctr20_isq_s{seed}", tier="main", desc="img-only 4k（冻结基线；B0 同配方）")),
    ("I1", dict(root=BASE, tmpl="I1_ctr20_isq_s{seed}", tier="main", desc="img+plan 4k（冻结基线；= B1 4k）")),
    ("P0", dict(root=BASE, tmpl="P0_ctr20_isq_s{seed}", tier="main", desc="plan-only 4k（冻结基线；B2 同配方）")),
    ("B1long", dict(root=STEP12, tmpl="B1long_s{seed}", tier="main", desc="I1 配方 16k 步（lr 3e-4 / wd .05 / dropout .15）")),
    ("B_PL", dict(root=LIST, tmpl="B_PL_s{seed}", tier="step2", desc="纯 Plackett-Luce 4k（B1 配方）")),
    ("B1list", dict(root=STEP12, tmpl="B1list_s{seed}", tier="step2", desc="listwise + 0.5·BT 16k（带 [MISSING]）")),
    ("B1list_nomiss", dict(root=STEP12, tmpl="B1list_nomiss_s{seed}", tier="step2", desc="listwise + 0.5·BT 16k（无 [MISSING]）")),
    ("C1_4k_nodrop", dict(root=STEP3, tmpl="C1_4k_nodrop_s{seed}", tier="step3", desc="C1 DCN-V2 4k（Step 3 严格对照）")),
    ("C2_4k_nodrop", dict(root=STEP3, tmpl="C2_4k_nodrop_s{seed}", tier="step3", desc="C2 FinalMLP 4k（Step 3 严格对照）")),
    ("C3_4k_nodrop", dict(root=STEP3, tmpl="C3_4k_nodrop_s{seed}", tier="step3", desc="C3 attention 4k（Step 3 严格对照）")),
    ("C1_4k", dict(root=STEP3, tmpl="C1_4k_s{seed}", tier="step3", desc="C1 4k（plan_drop .1，次要臂）")),
    ("C2_4k", dict(root=STEP3, tmpl="C2_4k_s{seed}", tier="step3", desc="C2 4k（plan_drop .1，次要臂）")),
    ("C3_4k", dict(root=STEP3, tmpl="C3_4k_s{seed}", tier="step3", desc="C3 4k（plan_drop .1，次要臂）")),
    ("C1_8k", dict(root=STEP3, tmpl="C1_8k_s{seed}", tier="step3", desc="C1 8k（次要臂）")),
    ("C2_8k", dict(root=STEP3, tmpl="C2_8k_s{seed}", tier="step3", desc="C2 8k（次要臂）")),
    ("C3_8k", dict(root=STEP3, tmpl="C3_8k_s{seed}", tier="step3", desc="C3 8k（次要臂）")),
    ("B0", dict(root=STEP12, tmpl="B0_s{seed}", tier="alias", desc="I0 同配方复跑（Step 1 分数一致性；本次核对：同 seed 权重与 I0 逐位相同）")),
    ("B1", dict(root=STEP12, tmpl="B1_s{seed}", tier="alias", desc="I1 同配方复跑 = 派活里的「B1(4k)」（同 seed 权重与 I1 逐位相同）")),
    ("B2", dict(root=STEP12, tmpl="B2_s{seed}", tier="alias", desc="P0 同配方复跑（Step 1 分数一致性；同 seed 权重与 P0 逐位相同）")),
    ("A_B1", dict(root=LIST, tmpl="A_B1_s{seed}", tier="alias", desc="I1 同配方复跑（listwise 任务对照臂，仅 s42；权重与 I1/B1 s42 逐位相同）")),
])
IMG_VIEW = {"B1list[img]": "B1list"}        # B1list 的 ckpt，打分时把 plan 整块置 [MISSING]
ALIAS_OF = {"B0": "I0", "B1": "I1", "B2": "P0", "A_B1": "I1"}
STORED_NAME = {"I1": "B1", "I0": "B0", "P0": "B2"}       # 旧 eval.json（step12/step3/list）里冻结基线的名字
TABLE_ORDER = ["I0", "I1", "P0", "B1long", "B_PL", "B1list", "B1list_nomiss", "B1list[img]",
               "C1_4k_nodrop", "C2_4k_nodrop", "C3_4k_nodrop", "C1_4k", "C2_4k", "C3_4k", "C1_8k", "C2_8k", "C3_8k"]
TIER = {**{g: r["tier"] for g, r in GROUPS.items()}, "B1list[img]": "step2"}
EXTRA_GROUPS = ("I0", "I1", "P0", "B1long", "B_PL", "B1list", "B1list[img]")   # XS / ALL / Xin 窗口只跑这些
SHOW_GROUPS = ("I0", "I1", "P0", "B1long", "B_PL")                              # 曝光加权只算这些
POWER_GROUPS = ("I1", "I0", "B_PL")                                             # 功效敏感性（camp1/grp1/grp3）

# 配对比较。primary = Step 1–3 各自预注册的主对比（Holm 校正在这一族内做）；其余为探索性
CMP_PRIMARY = [("I1", "I0"), ("B1long", "I1"), ("B1list", "I1"),
               ("C1_4k_nodrop", "I1"), ("C2_4k_nodrop", "I1"), ("C3_4k_nodrop", "I1")]
CMP_OTHER = [("B_PL", "I1"), ("I1", "P0"), ("P0", "I0"), ("B1list_nomiss", "I1"), ("B1list_nomiss", "B1list"),
             ("B1list_nomiss", "B1long"), ("B1list", "B1long"), ("B1list[img]", "I0"), ("B1list[img]", "B1list"),
             ("C1_4k", "C1_4k_nodrop"), ("C2_4k", "C2_4k_nodrop"), ("C3_4k", "C3_4k_nodrop"),
             ("C1_8k", "C1_4k_nodrop"), ("C2_8k", "C2_4k_nodrop"), ("C3_8k", "C3_4k_nodrop"),
             ("C3_4k_nodrop", "C1_4k_nodrop"), ("C3_4k_nodrop", "C2_4k_nodrop")]
FAMILIES = {"primary": CMP_PRIMARY, "other": CMP_OTHER}

# 归因特征消融臂：root 由 CTR_ATTR_ROOT 给（训练 run 时间戳未知）；默认不注册，旧 run 的复现结果不变。
ATTR_ROOT = os.environ.get("CTR_ATTR_ROOT", "").strip()
CMP_ATTR = []
if ATTR_ROOT:
    GROUPS["B1attr"] = dict(root=ATTR_ROOT, tmpl="B1attr_s{seed}", tier="attr",
                            desc="B1（I1 4k 同配方）+ attr 149d + mask 23 + truncated 1（单变量消融）")
    TIER["B1attr"] = "attr"
    TABLE_ORDER.append("B1attr")
    CMP_ATTR = [("B1attr", "I1")]
    FAMILIES["attr"] = CMP_ATTR

OLD_VERDICT = {     # 旧口径（L / camp-eq / 旧估计量）下各 Step 的结论，出自各 run 的 eval.json / shared_context 记录
    "I1-I0": "Step 1：Δ camp-eq +0.0117 [−0.0026, +0.0299]，p=.104（有增益但未达显著）",
    "B1long-I1": "Step 2 FAIL：Δ camp-eq −0.0221 [−0.0441, +0.0120]，p=.237",
    "B1list-I1": "Step 2 FAIL：Δ camp-eq −0.0199 [−0.0490, +0.0111]，p=.190",
    "C1_4k_nodrop-I1": "Step 3 FAIL：Δ camp-eq −0.0010 [−0.0207, +0.0140]，p=.694",
    "C2_4k_nodrop-I1": "Step 3 FAIL：Δ camp-eq −0.0011 [−0.0186, +0.0137]，p=.740",
    "C3_4k_nodrop-I1": "Step 3 FAIL：Δ camp-eq +0.0009 [−0.0214, +0.0144]，p=.693",
    "B_PL-I1": "listwise FAIL：Δ camp-eq −0.0061 [−0.0257, +0.0140]，p=.532（事后 pair AUC +0.0198，p=.052）",
}

_CTX = {}       # fork 出来的 worker 直接读（避免每个 task pickle 一份大表）


def root_path(root):
    """组 root：绝对路径原样用；`tmp/output/...` 视为仓库相对；其余视为 OUTROOT 下的 run 目录名。"""
    if os.path.isabs(root):
        return root
    if root.replace("\\", "/").startswith("tmp/output/"):
        return os.path.join(REPO, root)
    return os.path.join(OUTROOT, root)


def run_dir(g, seed):
    r = GROUPS[IMG_VIEW.get(g, g)]
    return os.path.join(root_path(r["root"]), "runs", r["tmpl"].format(seed=seed))


def ckpt_path(rd):
    p = os.path.join(rd, "ckpt.pt")
    return p if os.path.exists(p) else os.path.join(rd, "best.pt")     # 冻结基线目录只存了 best.pt


def feat_kind(model):
    """视觉分支用哪套特征：P0 用 plan 向量（S0-kind），其余用 CLIP-L14 图像向量（I0-kind）。"""
    return "S0" if model == "P0" else "I0"


def now_utc():
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ================================================================== 表与窗口
def load_pairs(data_dir=DATA):
    p = os.path.join(data_dir, "base_data", "labels_v2_pairs.csv")
    cols = ("campaign_id", "group", "ua", "ub", "date_a", "date_b", "show_a", "show_b", "is_ctr20", "y_ctr20")
    buf = collections.defaultdict(list)
    with open(p, newline="") as f:
        rd = csv.reader(f)
        head = next(rd)
        ix = [head.index(c) for c in cols]
        for row in rd:
            for c, i in zip(cols, ix):
                buf[c].append(row[i])
    T = {"camp": np.array(buf["campaign_id"]), "grp": np.array(buf["group"]),
         "ua": np.array(buf["ua"], np.int64), "ub": np.array(buf["ub"], np.int64),
         "da": np.array(buf["date_a"], np.int64), "db": np.array(buf["date_b"], np.int64),
         "sa": np.rint(np.array(buf["show_a"], np.float64)).astype(np.int64),      # csv 里是 "5407.0" 这种写法
         "sb": np.rint(np.array(buf["show_b"], np.float64)).astype(np.int64),
         "is20": np.array([v == "1" for v in buf["is_ctr20"]]),
         "y": np.array([v == "1" for v in buf["y_ctr20"]])}
    n = len(buf["ua"])
    assert all(len(v) == n for v in T.values()), "pairs 表列长不一致"
    return T


def load_split(split_dir=SPLIT_DIR):
    s = json.load(open(os.path.join(split_dir, "split.json")))
    return np.asarray(s["train_idx"], np.int64), np.asarray(s["test_idx"], np.int64), s


def folds_group_check(T, folds=FOLDS):
    """labels 的 group 列与 cv_folds_v2.json 的 group_of_campaign 是否逐 campaign 一致（同一套连通分量）。"""
    if not os.path.exists(folds):
        return {"checked": False}
    g2c = json.load(open(folds)).get("group_of_campaign", {})
    cu, first = np.unique(T["camp"], return_index=True)
    mine = dict(zip(cu.tolist(), T["grp"][first].tolist()))
    # g2c 的值是 int，T["grp"] 是 str，必须统一成 str 再比（否则会把全部 campaign 都误判成 mismatch）
    return {"checked": True, "n_campaigns": len(mine), "n_groups_folds": len(g2c),
            "n_campaign_missing_in_folds": sum(1 for c in mine if str(c) not in g2c),
            "n_mismatch": sum(1 for c, g in mine.items() if str(g2c.get(str(c))) != str(g))}


def build_windows(T, tr, te):
    """campaign 级 OOT 窗口。已有 ckpt 的训练集 = 两侧日期都 < 20261116 且 campaign ∉ test campaign 的 pair，
    所以只有「训练没见过的 campaign」的 pair 才是 OOT；训练 campaign 的 X 期 pair 是 in-sample（Xin，只作诊断）。"""
    n = len(T["y"])
    camp, da, db, is20 = T["camp"], T["da"], T["db"], T["is20"]
    train_camps = np.unique(camp[tr])
    unseen = ~np.isin(camp, train_camps)
    late = (da >= SPLIT_DATE) & (db >= SPLIT_DATE)
    early = (da < SPLIT_DATE) & (db < SPLIT_DATE)
    cross = ~late & ~early
    span = np.minimum(da, db) >= X_START
    in_tr = np.zeros(n, bool)
    in_tr[tr] = True
    in_te = np.zeros(n, bool)
    in_te[te] = True
    L = late & is20
    X = early & span & unseen & is20
    Xin = early & span & ~unseen & is20
    XS = cross & span & unseen & is20
    dates = np.unique(np.minimum(da, db))
    gaps = [(int(a), int(b)) for a, b in zip(dates[:-1], dates[1:]) if b - a > 1]
    all_early_span = early & span & is20
    diag = {
        "n_pairs_total": int(n), "n_ctr20": int(is20.sum()),
        "L_equals_test_ctr20": bool(np.array_equal(L, in_te & is20)),
        "n_L_not_in_test": int((L & ~in_te).sum()), "n_test_ctr20_not_L": int((in_te & is20 & ~L).sum()),
        "n_test_campaigns_in_train": int(np.isin(np.unique(camp[te]), train_camps).sum()),
        "n_train_campaigns": int(len(train_camps)),
        "x_window_early_span_ctr20_pairs": int(all_early_span.sum()),
        "x_window_by_unseen": {"oot_valid(unseen campaign)": int(X.sum()), "in_sample(train campaign)": int(Xin.sum())},
        "X_in_train_pairs": int((X & in_tr).sum()), "Xin_in_train_pairs": int((Xin & in_tr).sum()),
        "XS_in_train_pairs": int((XS & in_tr).sum()),
        "x_window_unseen_out_of_span_ctr20": int((early & unseen & ~span & is20).sum()),
        "date_min": int(dates.min()), "date_max": int(dates.max()), "date_gaps": gaps,
    }
    W = collections.OrderedDict([
        ("L", dict(idx=np.flatnonzero(L), schemes=("camp2", "grp2"), oot=True,
                   label="20261116–29，两侧日期都 ≥ 20261116；= 原测试集的 ctr20 pair")),
        ("X", dict(idx=np.flatnonzero(X), schemes=("camp2", "grp2"), oot=True,
                   label="X 期（两侧都 < 20261116，min(date) ≥ 20261016）里训练没见过的 campaign")),
        ("XL", dict(idx=np.flatnonzero(X | L), schemes=("camp2", "grp2"), oot=True, label="X ∪ L（pooled）")),
        ("XS", dict(idx=np.flatnonzero(XS), schemes=("camp2", "grp2"), oot=True,
                    label="跨 1116 的 pair（一侧 < 20261116、一侧 ≥ 20261116；训练没见过的 campaign）")),
        ("ALL", dict(idx=np.flatnonzero(X | L | XS), schemes=("camp2", "grp2"), oot=True, label="X ∪ L ∪ XS（pooled）")),
        ("Xin", dict(idx=np.flatnonzero(Xin), schemes=("camp2",), oot=False,
                     label="X 期里训练 campaign 的 pair（in-sample，不是 OOT；只作诊断）")),
    ])
    return W, diag


def groups_for_window(name, avail):
    if name in ("L", "X", "XL"):
        return [g for g in TABLE_ORDER if g in avail]
    return [g for g in EXTRA_GROUPS if g in avail]


# ================================================================== bootstrap 引擎
def _dense(values):
    uniq, inv = np.unique(np.asarray(values), return_inverse=True)
    return uniq, inv.astype(np.int64)


def _within_counts(rng, code, B):
    """簇内 pair 多项重采样计数 (B+1, n) int16：簇按码升序逐簇抽；第 0 行全 1（点估计）。"""
    M = np.ones((B + 1, len(code)), np.int16)
    order = np.argsort(code, kind="stable")
    cs = code[order]
    ks = np.arange(int(cs.max()) + 1)
    st, en = np.searchsorted(cs, ks), np.searchsorted(cs, ks, "right")
    for a, b in zip(st, en):
        if b - a > 1:
            M[1:, order[a:b]] = rng.multinomial(b - a, np.ones(b - a) / (b - a), size=B)
    return M


def _cluster_counts(rng, code, B):
    """外层簇多项重采样计数 (B+1, K) int16：第 0 行全 1。"""
    K = int(code.max()) + 1
    O = np.ones((B + 1, K), np.int16)
    O[1:] = rng.multinomial(K, np.ones(K) / K, size=B)
    return O


def _nested_counts(rng, parent, child, B):
    """父簇内对子簇做多项重采样 → 每个子簇的计数 (B+1, C) int16（父簇按码升序逐簇抽）。"""
    C = int(child.max()) + 1
    O = np.ones((B + 1, C), np.int16)
    po = np.argsort(parent, kind="stable")
    parent_of_child = np.full(C, -1, np.int64)
    parent_of_child[child[po]] = parent[po]
    for g in range(int(parent.max()) + 1):
        kids = np.flatnonzero(parent_of_child == g)          # 升序
        if len(kids) > 1:
            O[1:, kids] = rng.multinomial(len(kids), np.ones(len(kids)) / len(kids), size=B)
    return O


class Plan:
    """一个窗口 × 一种重采样方案。所有模型 × seed 共用同一套权重（配对）。"""

    def __init__(self, code, B, seed, tag, inner=False, middle=None):
        rng = np.random.default_rng([int(seed), zlib.crc32(tag.encode("utf-8"))])
        self.B, self.n, self.tag = B, len(code), tag
        self.M, self.outer = None, []
        if middle is not None:                                   # 三层：子簇内 pair → 父簇内子簇 → 父簇
            self.M = _within_counts(rng, middle, B)
            self.outer.append((middle, _nested_counts(rng, code, middle, B)))
            self.outer.append((code, _cluster_counts(rng, code, B)))
        else:
            if inner:
                self.M = _within_counts(rng, code, B)
            self.outer.append((code, _cluster_counts(rng, code, B)))

    def weights(self, rows):
        W = self.M[rows].astype(np.float64) if self.M is not None else np.ones((len(rows), self.n))
        for code, O in self.outer:
            W *= O[rows][:, code]
        return W

    def camp_weight(self, camp_pair_pos):
        """每个 campaign 取一个 pair 下标 → 该 campaign 的外层权重 (B+1, C)。"""
        w = np.ones((self.B + 1, len(camp_pair_pos)))
        for code, O in self.outer:
            w *= O[:, code[camp_pair_pos]]
        return w


def make_plan(scheme, win, B, seed):
    tag = f"{win.name}/{scheme}"
    if scheme == "camp2":
        return Plan(win.cc, B, seed, tag, inner=True)
    if scheme == "grp2":
        return Plan(win.gc, B, seed, tag, inner=True)
    if scheme == "camp1":
        return Plan(win.cc, B, seed, tag, inner=False)
    if scheme == "grp1":
        return Plan(win.gc, B, seed, tag, inner=False)
    if scheme == "grp3":
        return Plan(win.gc, B, seed, tag, inner=False, middle=win.cc)
    raise ValueError(scheme)


class Win:
    """一个评估窗口的 pair 子表 + campaign 结构。"""

    def __init__(self, name, T, idx):
        self.name, self.idx = name, np.asarray(idx, np.int64)
        self.y = T["y"][self.idx]
        self.ua, self.ub = T["ua"][self.idx], T["ub"][self.idx]
        self.camp, self.cc = _dense(T["camp"][self.idx])
        self.grp, self.gc = _dense(T["grp"][self.idx])
        self.sa, self.sb = T["sa"][self.idx], T["sb"][self.idx]
        self.da, self.db = T["da"][self.idx], T["db"][self.idx]
        self.n = len(self.y)
        K = len(self.camp)
        order = np.argsort(self.cc, kind="stable")
        cs = self.cc[order]
        st, en = np.searchsorted(cs, np.arange(K)), np.searchsorted(cs, np.arange(K), "right")
        self.camp_ix = [order[a:b] for a, b in zip(st, en)]
        self.n_c = np.array([len(x) for x in self.camp_ix])
        self.n1_c = np.array([int(self.y[x].sum()) for x in self.camp_ix])
        self.both = (self.n1_c > 0) & (self.n1_c < self.n_c)
        self.sel = np.flatnonzero(self.both)                       # 两类都有的 campaign
        self.sel_eq = np.flatnonzero(self.both & (self.n_c >= MIN_PAIRS_EQ))
        self.camp_pos = np.array([x[0] for x in self.camp_ix])


def camp_auc(win, plan, d):
    """两类都有的 campaign 内 AUC (B+1, C_sel)。只用簇内权重：外层权重是 campaign 级公因子，会被 AUC 约掉，
    所以放到聚合里乘（与旧评估器 camp_auc / agg 的分工一致）。单层方案下 AUC 不随重采样变。"""
    sel = win.sel
    if plan.M is None:
        a = np.array([wauc(win.y[win.camp_ix[c]], d[win.camp_ix[c]], np.ones((1, len(win.camp_ix[c]))))[0] for c in sel])
        return np.repeat(a[None, :], plan.B + 1, 0), sel
    A = np.empty((plan.B + 1, len(sel)))
    for j, c in enumerate(sel):
        ix = win.camp_ix[c]
        A[:, j] = wauc(win.y[ix], d[ix], plan.M[:, ix].astype(np.float64))
    return A, sel


def camp_aggs(win, plan, A, sel):
    """campaign 等权（≥5 pair）/ 全 campaign 等权 / campaign 内 pair 加权，三种聚合的 (B+1,) 重采样。"""
    Om = plan.camp_weight(win.camp_pos)[:, sel]
    n1, n0 = win.n1_c[sel], win.n_c[sel] - win.n1_c[sel]
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for name, m, extra in (("camp_all", np.ones(len(sel), bool), np.ones(len(sel))),
                               ("camp_eq", win.n_c[sel] >= MIN_PAIRS_EQ, np.ones(len(sel))),
                               ("camp_pw", np.ones(len(sel), bool), (n1 * n0).astype(np.float64))):
            Wm = Om[:, m] * extra[m][None, :]                   # camp-eq：资格掩码同时作用于 AUC 和权重
            Msk = Wm * ~np.isnan(A[:, m])
            out[name] = np.nansum(np.nan_to_num(A[:, m]) * Msk, 1) / Msk.sum(1)
    return out


class PairAcc:
    """全部 pair 上的 AUC（可带每 pair 价值权重 v）与 pair 准确率；按重采样行分块累加。ties 记 0.5。"""

    def __init__(self, y, d, R, values):
        o = np.argsort(d, kind="stable")
        ds = d[o]
        pos = y[o]
        lo = np.searchsorted(ds, ds, "left")
        hi = np.searchsorted(ds, ds, "right")
        self.o, self.pos_ix = o, np.flatnonzero(pos)
        self.negm = (~pos).astype(np.float64)
        self.correct = ((d > 0) == y)[o].astype(np.float64)
        self.pl, self.ph = lo[pos], hi[pos]                        # 每个正例：严格更小的负例数 / ≤ 的负例数
        self.vals = {k: np.asarray(v, np.float64)[o] for k, v in values.items()}
        self.ones = [k for k, v in values.items() if np.all(np.asarray(v) == 1)]
        self.out = {k: np.full(R, np.nan) for k in values}
        self.acc = np.full(R, np.nan)

    def add(self, r0, W):
        Wo = W[:, self.o]
        rows = slice(r0, r0 + len(W))
        self.acc[rows] = (Wo * self.correct).sum(1) / Wo.sum(1)
        pl, ph, pix = self.pl, self.ph, self.pos_ix
        for k, v in self.vals.items():
            Wv = Wo if k in self.ones else Wo * v
            negm = self.negm
            cs = np.cumsum(Wv * negm, 1)                           # 含端累加：cs[:, j] = Σ_{i≤j} neg_i
            less = np.where(pl > 0, cs[:, np.maximum(pl - 1, 0)], 0.0)       # 只取正例所在列
            eq = cs[:, np.maximum(ph - 1, 0)] - less
            wp = Wv[:, pix]
            num, wn = (wp * (less + 0.5 * eq)).sum(1), (Wv * negm).sum(1)
            wp = wp.sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                self.out[k][rows] = np.where((wp > 0) & (wn > 0), num / (wp * wn), np.nan)


def eval_window(task):
    """一个窗口 × 若干方案 × 若干组。返回 {scheme: {(group, seed): {metric: (B+1,)}}}。"""
    t0 = time.time()
    name, idx, schemes, groups, B, seed, want_show, chunk = task
    T, SC, POS = _CTX["T"], _CTX["scores"], _CTX["pos"]
    win = Win(name, T, idx)
    assert (POS[win.ua] >= 0).all() and (POS[win.ub] >= 0).all(), f"{name}: 窗口里有 unit 没有重打分（rescore 的 --windows 覆盖不够）"
    keys = [(g, s) for g in groups for s in sorted(SC[g])]
    D = {k: (SC[k[0]][k[1]][POS[win.ua]] - SC[k[0]][k[1]][POS[win.ub]]).astype(np.float64) for k in keys}
    values = {PRIMARY: np.ones(win.n)}
    if want_show:
        m = np.minimum(win.sa, win.sb).astype(np.float64)
        values["pair_auc_show"], values["pair_auc_lshow"] = m, np.log1p(m)
    out = {}
    for scheme in schemes:
        plan = make_plan(scheme, win, B, seed)
        accs = {k: PairAcc(win.y, D[k], B + 1, values) for k in keys}
        step = max(1, chunk // max(1, win.n * len(values)))
        for r0 in range(0, B + 1, step):
            rows = np.arange(r0, min(r0 + step, B + 1))
            W = plan.weights(rows)
            for k in keys:
                accs[k].add(r0, W)
        for k in keys:
            A, sel = camp_auc(win, plan, D[k])
            res = {m: accs[k].out[m] for m in values}
            res["pair_acc"] = accs[k].acc
            res.update(camp_aggs(win, plan, A, sel))
            out.setdefault(scheme, {})[k] = res
        log(f"{name}/{scheme} done n={win.n} vectors={len(keys)} t={time.time() - t0:.0f}s")
    return name, out


def run_pool(fn, tasks, workers):
    if workers <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    with mp.get_context("fork").Pool(min(workers, len(tasks))) as pool:
        return pool.map(fn, tasks, chunksize=1)


# ================================================================== 统计
def level_stats(R):
    """R: (S, B+1) 逐 seed 的指标重采样（第 0 列 = 原始权重点估计）。统一估计量 = seed 均值。"""
    R = np.asarray(R, np.float64)
    reps = R.mean(0)                               # 第 b 次重采样下的 seed 均值；reps[0] == 点估计
    b = reps[1:]
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    ps = R[:, 0]
    sd = float(np.std(ps, ddof=1)) if len(ps) > 1 else 0.0
    return {"point": float(reps[0]), "ci95": [float(lo), float(hi)], "half_width": float((hi - lo) / 2),
            "se_boot": float(np.nanstd(b, ddof=1)), "seed_vals": [float(x) for x in ps], "seed_sd": sd,
            "se_seed": sd / math.sqrt(len(ps)), "n_boot_nan": int(np.isnan(b).sum())}


def delta_stats(Rx, Ry):
    """配对 Δ = x − y（同一套重采样权重）。p_boot = 旧评估器的双侧百分位 p；p_norm = 正态近似。"""
    Rx, Ry = np.asarray(Rx, np.float64), np.asarray(Ry, np.float64)
    dd = (Rx - Ry).mean(0)
    b = dd[1:]
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    se = float(np.nanstd(b, ddof=1))
    p = min(1.0, 2 * min(float(np.nanmean(b <= 0)), float(np.nanmean(b >= 0))))
    ps = Rx[:, 0] - Ry[:, 0]
    sd = float(np.std(ps, ddof=1)) if len(ps) > 1 else 0.0
    z = float(dd[0]) / se if se > 0 else float("inf")
    return {"delta": float(dd[0]), "ci95": [float(lo), float(hi)], "half_width": float((hi - lo) / 2),
            "p_boot": p, "p_norm": float(min(1.0, 2 * (1 - NormalDist().cdf(abs(z))))), "se": se, "z": z,
            "mde80": Z_MDE * se, "se_comb": math.sqrt(se * se + sd * sd / len(ps)), "mde80_comb": Z_MDE * math.sqrt(se * se + sd * sd / len(ps)),
            "per_seed_delta": [float(x) for x in ps], "n_pos": int((ps > 0).sum()), "n_neg": int((ps < 0).sum()),
            "se_seed": sd / math.sqrt(len(ps)), "sig": bool(lo > 0 or hi < 0)}


def assemble(res, cmp_all):
    """res[win][scheme][(g, s)][metric] → levels / deltas / holm。"""
    levels, deltas, holm_adj = {}, {}, {}
    for name, bys in res.items():
        levels[name], deltas[name], holm_adj[name] = {}, {}, {}
        for scheme, byk in bys.items():
            gs = sorted({g for g, _ in byk})
            seeds_of = {g: sorted(s for gg, s in byk if gg == g) for g in gs}
            metrics_of = {g: sorted(byk[(g, seeds_of[g][0])]) for g in gs}       # 曝光加权只算了部分组 → 各组指标集可不同
            levels[name][scheme] = {g: {m: level_stats(np.stack([byk[(g, s)][m] for s in seeds_of[g]])) for m in metrics_of[g]}
                                    for g in gs}
            deltas[name][scheme], holm_adj[name][scheme] = {}, {}
            for m in sorted(set().union(*metrics_of.values())):
                dd = {}
                for x, y in cmp_all:
                    if x in seeds_of and y in seeds_of and seeds_of[x] == seeds_of[y] and m in metrics_of[x] and m in metrics_of[y]:
                        dd[f"{x}-{y}"] = delta_stats(np.stack([byk[(x, s)][m] for s in seeds_of[x]]),
                                                     np.stack([byk[(y, s)][m] for s in seeds_of[y]]))
                deltas[name][scheme][m] = dd
                holm_adj[name][scheme][m] = {}
                for fam, cmps in FAMILIES.items():
                    keys = [f"{x}-{y}" for x, y in cmps if f"{x}-{y}" in dd]
                    if keys:
                        holm_adj[name][scheme][m][fam] = dict(zip(keys, (float(v) for v in holm([dd[k]["p_boot"] for k in keys]))))
    return levels, deltas, holm_adj


def campaign_sensitivity(name, T, idx, SC, POS, groups, top_k=(1, 3), n_show=5):
    """大 campaign 诊断（点估计，不做 bootstrap）：pair 数最多的几个 campaign 的 campaign 内 pair AUC，
    以及去掉前 K 大 campaign 之后的 pooled pair AUC。pair AUC 对每个 pair 等权，少数大 campaign 的权重很大。"""
    win = Win(name, T, idx)
    keys = [(g, s) for g in groups for s in sorted(SC[g])]
    D = {k: (SC[k[0]][k[1]][POS[win.ua]] - SC[k[0]][k[1]][POS[win.ub]]).astype(np.float64) for k in keys}
    per = {}
    for k in keys:
        a = np.full(len(win.camp), np.nan)
        for c in win.sel:
            ix = win.camp_ix[c]
            a[c] = wauc(win.y[ix], D[k][ix], np.ones((1, len(ix))))[0]
        per[k] = a
    gs = [g for g in TABLE_ORDER if g in groups]
    order = np.argsort(-win.n_c, kind="stable")
    top = order[:n_show]
    out = {"top_campaigns": [], "drop_top": {}}
    for c in top:
        ix = win.camp_ix[c]
        out["top_campaigns"].append({"campaign": str(win.camp[c]), "pairs": int(len(ix)), "pos": int(win.y[ix].sum()),
                                     "units": int(len(np.unique(np.concatenate([win.ua[ix], win.ub[ix]])))),
                                     "dates": int(len(np.unique(np.concatenate([win.da[ix], win.db[ix]])))),
                                     "both_class": bool(win.both[c]),
                                     "pair_auc": {g: float(np.mean([per[(g, s)][c] for s in sorted(SC[g])])) if win.both[c] else None
                                                  for g in gs}})
    for K in top_k:
        keep = np.ones(win.n, bool)
        for c in order[:K]:
            keep[win.camp_ix[c]] = False
        out["drop_top"][str(K)] = {"n_pairs": int(keep.sum()), "n_campaigns": int(len(win.camp) - K),
                                   "per_seed": {f"{g}_s{s}": float(wauc(win.y[keep], D[(g, s)][keep], np.ones((1, int(keep.sum()))))[0])
                                                for g, s in keys}}
    return out


def sens_stats(sens):
    """campaign_sensitivity 的输出 → {K: {"levels": {g: seed 均值}, "deltas": {对比: {delta, per_seed_delta}}}}。"""
    out = {}
    for K, v in sens["drop_top"].items():
        by = collections.defaultdict(dict)
        for k, x in v["per_seed"].items():
            g, s = k.rsplit("_s", 1)
            by[g][int(s)] = x
        lv = {g: float(np.mean([d[s] for s in sorted(d)])) for g, d in by.items()}
        dl = {}
        for x, y in CMP_PRIMARY + CMP_OTHER + [("B_PL", "I1")]:
            if x in by and y in by and sorted(by[x]) == sorted(by[y]):
                per = [by[x][s] - by[y][s] for s in sorted(by[x])]
                dl[f"{x}-{y}"] = {"delta": float(np.mean(per)), "per_seed_delta": per}
        out[K] = {"levels": lv, "deltas": dl}
    return out


# ================================================================== 旧评估器复刻（只读，不改原文件）
def legacy_prepare(rng, camp, y, B, min_pairs):
    """逐行复刻 run_v4_83d.Ev.prepare：外层 campaign + campaign 内 pair 的两层 multinomial。
    随机数调用顺序必须与原实现一致（先按 campaign 升序逐簇抽内层，再抽外层），否则复现不出旧数字。"""
    by = collections.defaultdict(list)
    for i, c in enumerate(camp):
        by[c].append(i)
    cl = [c for c, ix in by.items() if len(ix) >= min_pairs and 0 < y[ix].sum() < len(ix)]
    cl.sort()
    inner = []
    for c in cl:
        n = len(by[c])
        W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.ones(n) / n, size=B)]).astype(np.float32)
        inner.append((np.array(by[c]), W))
    C = len(cl)
    Mo = np.vstack([np.ones((1, C)), rng.multinomial(C, np.ones(C) / C, size=B)]).astype(np.float32)
    return {"camps": cl, "inner": inner, "outer": Mo}


def legacy_agg(prep, y, d):
    """= Evaluator.camp_auc + Evaluator.agg（float32，与旧数字逐位一致）。"""
    A = np.stack([wauc(y[ix], d[ix], W) for ix, W in prep["inner"]], 1)
    M = prep["outer"] * ~np.isnan(A)
    return np.nansum(np.nan_to_num(A) * M, 1) / M.sum(1)


def legacy_metrics(prep5, prep1, y, d):
    """= run_v4_83d.metrics。"""
    def one(prep):
        agg = legacy_agg(prep, y, d)
        ci = np.nanpercentile(agg[1:], [2.5, 97.5])
        return float(agg[0]), [float(ci[0]), float(ci[1])], agg
    ce, ce_ci, g5 = one(prep5)
    ca, ca_ci, g1 = one(prep1)
    return {"camp_eq": ce, "camp_eq_ci": ce_ci, "camp_all": ca, "camp_all_ci": ca_ci,
            "pair_auc": float(wauc(y, d, np.ones((1, len(d))))[0]), "pair_acc": float(((d > 0) == y).mean()),
            "_g5": g5, "_g1": g1}


def legacy_delta(gx, gy, pt_x, pt_y):
    """= run_v4_83d.delta。"""
    dd = gx - gy
    ci = np.nanpercentile(dd[1:], [2.5, 97.5])
    p = 2 * min((dd[1:] <= 0).mean(), (dd[1:] >= 0).mean())
    return {"delta": float(pt_x - pt_y), "ci95": [float(ci[0]), float(ci[1])], "p_two_sided": float(min(1.0, p))}


def stored_eval_tables():
    """旧 eval.json 的 models / deltas 表（base 与 step12/3/list 字段命名不同，这里原样收集）。"""
    models, deltas = {}, collections.OrderedDict()
    for root, mk, dk in ((BASE, "models", "deltas"), (STEP12, "models", "deltas_within"),
                         (STEP3, "models", "deltas_within"), (LIST, "models", "deltas")):
        p = os.path.join(OUTROOT, root, "eval.json")
        if not os.path.exists(p):
            continue
        e = json.load(open(p))
        for k, v in e.get(mk, {}).items():
            models.setdefault(k, {})[root] = v
        for k, v in e.get(dk, {}).items():
            deltas.setdefault(k, {})[root] = v
    return models, deltas


def legacy_cmp_list(old_deltas):
    """旧 eval.json 里出现过的全部对比（用旧名字）∪ 本 harness 的对比。"""
    out = []
    for k in old_deltas:
        x, y = k.split("-")
        if x in GROUPS or x in IMG_VIEW:
            out.append((x, y))
    for x, y in CMP_PRIMARY + CMP_OTHER:
        out.append((x, y))
        if x in STORED_NAME:
            out.append((STORED_NAME[x], y))
        if y in STORED_NAME:
            out.append((x, STORED_NAME[y]))
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def legacy_task(task):
    """在 L（原测试集，test_idx 顺序）上用复刻的旧评估器重算一遍。
    kind = stored（训练时存下的 scores.npz）/ rescored（本次 CPU 重打分）。"""
    kind, groups, B, cmps = task
    Lt = _CTX["legacy"]
    T, te, SC, POS, paths = Lt["T"], Lt["te"], Lt["scores"], Lt["pos"], Lt["paths"]
    is20 = T["is20"]
    idx = te[is20[te]]
    y, camp = T["y"][idx], T["camp"][idx]
    prep5 = legacy_prepare(np.random.default_rng(0), camp, y, B, MIN_PAIRS_EQ)
    prep1 = legacy_prepare(np.random.default_rng(0), camp, y, B, 1)
    out, t0 = {}, time.time()
    for g in groups:
        per, ds = {}, {}
        for s in sorted(SC[g]):
            if kind == "stored":
                z = np.load(paths[g][s])
                assert np.array_equal(z["test_pair_idx"], te), f"{paths[g][s]}: test_pair_idx 与划分不一致"
                sc = np.full(int(max(z["unit"].max(), z["ua"].max(), z["ub"].max())) + 1, np.nan, np.float32)
                sc[z["unit"]] = z["score"]
                d = (sc[z["ua"]] - sc[z["ub"]])[is20[te]].astype(np.float64)      # = run_v4_83d.score_to_diffs
            else:
                sc = SC[g][s]
                d = (sc[POS[T["ua"][idx]]] - sc[POS[T["ub"][idx]]]).astype(np.float64)
            ds[s] = d
            per[s] = legacy_metrics(prep5, prep1, y, d)
        ss = sorted(per)
        ens = legacy_metrics(prep5, prep1, y, np.mean([ds[s] for s in ss], 0))
        rec = {"per_seed": {str(s): {k: v for k, v in per[s].items() if not k.startswith("_")} for s in ss},
               "ens": {k: v for k, v in ens.items() if not k.startswith("_")}}
        for k in ("camp_eq", "camp_all", "pair_auc", "pair_acc"):
            rec[f"{k}_seed_mean"] = float(np.mean([per[s][k] for s in ss]))
        rec["_g5"], rec["_g1"] = ens["_g5"], ens["_g1"]
        out[g] = rec
    dl = {}
    for x, y_ in cmps:
        if x in out and y_ in out and sorted(out[x]["per_seed"]) == sorted(out[y_]["per_seed"]):
            a = legacy_delta(out[x]["_g5"], out[y_]["_g5"], out[x]["camp_eq_seed_mean"], out[y_]["camp_eq_seed_mean"])
            a["camp_all"] = legacy_delta(out[x]["_g1"], out[y_]["_g1"], out[x]["camp_all_seed_mean"], out[y_]["camp_all_seed_mean"])
            a["pair_auc_delta"] = out[x]["pair_auc_seed_mean"] - out[y_]["pair_auc_seed_mean"]
            dl[f"{x}-{y_}"] = a
    out["_deltas"] = dl
    log(f"legacy/{kind} done groups={len(groups)} t={time.time() - t0:.0f}s")
    return kind, {g: r for g, r in out.items()}


def legacy_vs_stored_json(lg_stored, lg_rescored):
    """复刻的旧评估器喂训练时存下的分数，必须逐位复现旧 eval.json；喂 CPU 重打分的分数只应差浮点误差。"""
    models, deltas = stored_eval_tables()
    out = {"per_group": {}, "per_delta": {}, "max_abs_stored": 0.0, "max_abs_rescored": 0.0}

    def worst(rec, m):
        w = abs(rec["camp_eq_seed_mean"] - m["camp_eq_seed_mean"])
        ci = m.get("camp_eq_ci95_ensemble") or m.get("ci95_ensemble_scores")
        if ci:
            w = max(w, abs(rec["ens"]["camp_eq_ci"][0] - ci[0]), abs(rec["ens"]["camp_eq_ci"][1] - ci[1]))
        w = max(w, abs(rec["pair_auc_seed_mean"] - m.get("pair_auc_seed_mean", rec["pair_auc_seed_mean"])))
        for s, ps in rec["per_seed"].items():
            if s in m.get("per_seed", {}):
                ms = m["per_seed"][s]
                w = max(w, abs(ps["camp_eq"] - ms["camp_eq"]))
                if "ci95" in ms:
                    w = max(w, abs(ps["camp_eq_ci"][0] - ms["ci95"][0]), abs(ps["camp_eq_ci"][1] - ms["ci95"][1]))
        return w

    def wd(v, m):        # v: 本 harness 复刻的 delta；m: eval.json 里的（base 直接是 delta 字典，其余在 ["camp_eq"] 下）
        mc = m.get("camp_eq", m)
        return max(abs(v["delta"] - mc["delta"]), abs(v["ci95"][0] - mc["ci95"][0]),
                   abs(v["ci95"][1] - mc["ci95"][1]), abs(v["p_two_sided"] - mc["p_two_sided"]))

    for g, rec in lg_stored.items():
        if g.startswith("_"):
            continue
        e = {root: worst(rec, m) for root, m in models.get(g, {}).items()}
        out["per_group"][g] = {"stored": e, "rescored": ({root: worst(lg_rescored[g], m) for root, m in models.get(g, {}).items()}
                                                         if g in lg_rescored else {})}
        out["max_abs_stored"] = max([out["max_abs_stored"]] + list(e.values()))
        if g in lg_rescored:
            out["max_abs_rescored"] = max([out["max_abs_rescored"]] + list(out["per_group"][g]["rescored"].values()))
    for k, per_root in deltas.items():
        for root, m in per_root.items():
            if k in lg_stored.get("_deltas", {}):
                w = wd(lg_stored["_deltas"][k], m)
                out["per_delta"].setdefault(k, {})[root] = {"stored": w}
                out["max_abs_stored"] = max(out["max_abs_stored"], w)
            if k in lg_rescored.get("_deltas", {}):
                w = wd(lg_rescored["_deltas"][k], m)
                out["per_delta"].setdefault(k, {})[root] = {**out["per_delta"].get(k, {}).get(root, {}), "rescored": w}
                out["max_abs_rescored"] = max(out["max_abs_rescored"], w)
    return out


# ================================================================== rescore（CPU，不重训）
def load_units(data_dir=DATA, cat_fields=()):
    """units 表（只读）。保留评估要用的列 + 全部类别列（词表按全部 units 的类别取值计数重建）。"""
    p = os.path.join(data_dir, "base_data", "labels_v2_units.csv")
    keys = ("campaign_id", "aweme", "date", "creative_create_date", "title") + tuple(n for n, _ in cat_fields)
    rows = []
    with open(p, newline="") as f:
        rd = csv.DictReader(f)
        missing = [k for k in keys if k not in rd.fieldnames]
        assert not missing, f"units 表缺列: {missing}"
        for i, u in enumerate(rd):
            assert int(u["unit"]) == i, "units 表的 unit 列必须是 0..n-1 连续"
            rows.append({k: u.get(k) for k in keys})
    return rows


def fresh_vocab(units, cat_fields):
    """与 ctr_rm_v2.CTRDataV2 同一套 fresh vocab（按全部 units 计数，频次 ≥5 才入表）。"""
    vocab = {}
    for name, _ in cat_fields:
        c = collections.Counter((u.get(name) or "__MISSING__").strip() for u in units)
        vocab[name] = {k: i + 1 for i, (k, n) in enumerate(c.most_common()) if n >= 5}
    return vocab


class LeanData:
    """只装评估所需 unit 的特征；属性名与 ctr_rm_v2.CTRDataV2 / ctr_rm_v4.CTRDataV4 对齐，可直接喂 ctr_rm_v4.score_units。"""

    def __init__(self, kind, need, vocab, data_dir=DATA, want_plan=False, attr_path=None):
        import torch
        from code.reward.ctr.model import ctr_rm_v2 as V2
        from code.reward.ctr.model import ctr_rm_v4 as V4
        from code.reward.ctr.data import dataset as DS
        if kind == "I0":
            vis_p = V2._feature_file(data_dir, ["feature/20261205_image_embedding_clip-L14/vision_emb_l14.npz",
                                                "feature/20261104_image_embedding_clip-L14/vision_emb_l14.npz"], "CTR_V2_VISION_EMB")
            te_p = V2._feature_file(data_dir, ["feature/20261205_text_embedding_clip-L14/text_emb_l14.npz",
                                               "feature/20261104_image_embedding_clip-L14/text_emb_l14.npz"], "CTR_V2_TEXT_EMB")
            dim = 768
        else:
            vis_p = V2._feature_file(data_dir, V4.PLAN_RELS, "CTR_V2_PLAN_EMB")
            te_p = V2._s0_title_emb(data_dir)
            dim = 512
        self.dim, self.vis_path, self.text_path = dim, vis_p, te_p
        aws = sorted({u["aweme"] for u in need})
        aw_ix = {a: i for i, a in enumerate(aws)}

        def table(path, width):                                  # 按 aweme 取 (N, width) 序列，补齐到 MAX_IMAGES
            X = np.zeros((len(aws), DS.MAX_IMAGES, width), np.float32)
            Mk = np.zeros((len(aws), DS.MAX_IMAGES), bool)
            with np.load(path, allow_pickle=False) as z:
                files = set(z.files)
                for i, a in enumerate(aws):
                    if a in files:
                        v = np.asarray(z[a], np.float32)[:DS.MAX_IMAGES]
                        X[i, :len(v)] = v
                        Mk[i, :len(v)] = True
            return X, Mk
        V, M = table(vis_p, dim)
        # 与 Data.load_plan 相同的两条断言：有效槽非零、padding 槽为零
        l2 = np.linalg.norm(V, axis=-1)
        assert not (M & (l2 == 0)).any(), f"{os.path.basename(vis_p)}: 有效槽出现零向量"
        assert not ((~M) & (l2 > 0)).any(), f"{os.path.basename(vis_p)}: padding 槽出现非零向量"
        self.u_aw = torch.tensor([aw_ix[u["aweme"]] for u in need], dtype=torch.long)
        titles = [(u.get("title") or "").strip() or "[FEED]" for u in need]
        te = V2.load_npz(te_p)
        feed = te["[FEED]"].astype(np.float32)
        # 与 ctr_rm_v2.CTRDataV2 一致：text_emb npz 是 float16 存的，喂网络前转 float32
        self.title = torch.tensor(np.stack([te.get(t, feed) for t in titles])).float()
        self.query = torch.tensor(feed).float()
        nslots = M.sum(1)[self.u_aw.numpy()]                     # I0-kind：图片张数；S0-kind：plan chunk 数
        st = np.stack([DS.build_struct_vec(vocab, u, n_img=int(k), age=DS.age_days(u["date"], u.get("creative_create_date")))
                       for u, k in zip(need, nslots)])
        self.struct = torch.tensor(np.asarray(st, np.float32))
        self.V, self.M = torch.tensor(V), torch.tensor(M)
        self.attr_dim, self.struct_aug = 0, None
        if attr_path:
            X, msk, trc, _rows, _meta = V4.attr_for_units(attr_path, [u["aweme"] for u in need])
            self.attr_dim = X.shape[1] + msk.shape[1] + 1
            self.struct_aug = torch.cat([self.struct,
                                         torch.as_tensor(X, dtype=torch.float32),
                                         torch.as_tensor(msk, dtype=torch.float32),
                                         torch.as_tensor(trc, dtype=torch.float32).unsqueeze(1)], dim=1)
        self.plan = None
        if want_plan:
            P, Pm = table(V2._feature_file(data_dir, V4.PLAN_RELS, "CTR_V2_PLAN_EMB"), 512)
            self.plan = (torch.tensor(P), torch.tensor(Pm))


def rescore_jobs(groups=None, seeds=None):
    """已有 ckpt 清单（不补训）：{组}_{seed} → job。img 视图与 B1list 共用 ckpt。"""
    jobs = []
    for g in list(GROUPS) + list(IMG_VIEW):
        for s in SEEDS:
            rd = run_dir(g, s)
            sp = os.path.join(rd, "settings.json")
            if not os.path.isdir(rd) or not os.path.exists(sp):
                continue
            st = json.load(open(sp))
            stored = os.path.join(rd, "scores_imgview.npz" if g in IMG_VIEW else "scores.npz")
            jobs.append(dict(key=f"{g}_s{s}", group=g, seed=s, model=st["model"], ckpt=ckpt_path(rd),
                             dropout=float(st.get("dropout", 0.0)), use_missing=bool(st.get("use_missing", False)),
                             attr=st.get("attr"), img_view=g in IMG_VIEW, steps=int(st.get("total_steps", 0)),
                             stored=stored if os.path.exists(stored) else None))
    if groups:
        jobs = [j for j in jobs if j["group"] in groups]
    if seeds:
        jobs = [j for j in jobs if j["seed"] in seeds]
    return jobs


def cmd_rescore(a):
    t0 = time.time()
    import torch
    from code.reward.ctr.model import ctr_rm_v4 as V4
    from code.reward.ctr.data import dataset as DS
    torch.set_num_threads(a.threads)
    os.makedirs(os.path.join(a.out, "rescore"), exist_ok=True)
    T = load_pairs(a.data_dir)
    tr, te, _ = load_split(a.split_dir)
    W, _ = build_windows(T, tr, te)
    names = a.windows.split(",") if a.windows else list(W)
    idx = np.concatenate([W[w]["idx"] for w in names])
    unit_ids = np.unique(np.concatenate([T["ua"][idx], T["ub"][idx]]))
    pos_of = np.full(int(unit_ids.max()) + 1, -1, np.int64)
    pos_of[unit_ids] = np.arange(len(unit_ids))
    units = load_units(a.data_dir, DS.CAT_FIELDS)
    need = [units[i] for i in unit_ids]
    vocab = fresh_vocab(units, DS.CAT_FIELDS)
    jobs = rescore_jobs(a.groups.split(",") if a.groups else None, [int(x) for x in a.seeds.split(",")] if a.seeds else None)
    log(f"rescore: windows={names} units={len(unit_ids)} jobs={len(jobs)} load={time.time() - t0:.0f}s")
    check = {"units": int(len(unit_ids)), "windows": names, "jobs": {}, "identity": {},
             "missing_checkpoints": [f"{g}_s{s}" for g in list(GROUPS) for s in SEEDS
                                     if not os.path.exists(ckpt_path(run_dir(g, s)))]}
    groups = sorted({(feat_kind(j["model"]), j.get("attr")) for j in jobs},
                    key=lambda x: (str(x[0]), str(x[1])))
    for kind, attr in groups:
        mine = [j for j in jobs if feat_kind(j["model"]) == kind and j.get("attr") == attr]
        if not mine:
            continue
        d = LeanData(kind, need, vocab, a.data_dir, want_plan=any(j["model"] != "I0" for j in mine),
                     attr_path=attr)
        log(f"LeanData[{kind} attr={'yes' if attr else 'no'}] ready dim={d.dim} attr_dim={d.attr_dim} "
            f"awemes={len(d.M)} plan={d.plan is not None} t={time.time() - t0:.0f}s")
        for j in mine:
            t1 = time.time()
            ck = torch.load(j["ckpt"], map_location="cpu", weights_only=False)
            assert ck["vocab"] == vocab, f"{j['key']}: ckpt vocab 与 units 重建的 vocab 不一致"
            assert list(ck["cat_fields"]) == [n for n, _ in DS.CAT_FIELDS], j["key"]
            net = V4.build_net(j["model"], d, j["dropout"], use_missing=j["use_missing"])
            net.load_state_dict(ck["model"], strict=True)
            net.eval()
            drop = np.ones(len(unit_ids), bool) if j["img_view"] else None
            sc = V4.score_units(net, d, j["model"], np.arange(len(unit_ids)), d.plan, drop)
            assert np.isfinite(sc).all(), j["key"]
            np.savez(os.path.join(a.out, "rescore", j["key"] + ".npz"), unit=unit_ids, score=sc)
            rec = {"model": j["model"], "ckpt": os.path.relpath(j["ckpt"], REPO), "use_missing": j["use_missing"],
                   "n_params": int(sum(p.numel() for p in net.parameters())), "steps": j["steps"], "secs": round(time.time() - t1, 1)}
            if j["stored"]:
                z = np.load(j["stored"])
                keep = pos_of[z["unit"]] >= 0                       # 只对账本次重打分覆盖到的 unit
                dif = sc[pos_of[z["unit"][keep]]] - z["score"][keep]
                rec["stored_check"] = {"file": os.path.relpath(j["stored"], REPO), "n_units": int(len(dif)),
                                       "max_abs": float(np.abs(dif).max()), "mean_abs": float(np.abs(dif).mean())}
            check["jobs"][j["key"]] = rec
            log(f"  {j['key']}: {rec['n_params']} params {rec.get('stored_check')}")
        del d
    for alias, base in ALIAS_OF.items():
        for s in SEEDS:
            fa, fb = os.path.join(a.out, "rescore", f"{alias}_s{s}.npz"), os.path.join(a.out, "rescore", f"{base}_s{s}.npz")
            if os.path.exists(fa) and os.path.exists(fb):
                za, zb = np.load(fa), np.load(fb)
                assert np.array_equal(za["unit"], zb["unit"])
                check["identity"][f"{alias}_s{s}"] = float(np.abs(za["score"] - zb["score"]).max())
    check["secs"] = round(time.time() - t0, 1)
    json.dump(check, open(os.path.join(a.out, "rescore_check.json"), "w"), ensure_ascii=False, indent=1)
    log(f"RESCORE_DONE secs={check['secs']} identity={check['identity']}")


# ================================================================== eval
def load_rescored(out, res_dir=None):
    res_dir = res_dir or os.path.join(out, "rescore")
    SC, POS, units = {}, None, None
    for f in sorted(os.listdir(res_dir)):
        if not f.endswith(".npz"):
            continue
        z = np.load(os.path.join(res_dir, f))
        g, s = f[:-4].rsplit("_s", 1)
        if units is None:
            units = z["unit"]
            POS = np.full(int(units.max()) + 1, -1, np.int64)
            POS[units] = np.arange(len(units))
        assert np.array_equal(z["unit"], units), "rescore/*.npz 的 unit 顺序必须一致（同一批 windows）"
        SC.setdefault(g, {})[int(s)] = z["score"].astype(np.float32)
    return SC, POS, units


def win_stats(win, T, tr, te, meta):
    P = int(win.y.sum())
    N = win.n - P
    in_tr = np.zeros(len(T["y"]), bool)
    in_tr[tr] = True
    in_te = np.zeros(len(T["y"]), bool)
    in_te[te] = True
    units = np.unique(np.concatenate([win.ua, win.ub]))
    mn, mx = np.minimum(win.da, win.db), np.maximum(win.da, win.db)
    s = win.sel
    return {"pairs": int(win.n), "pos": P, "neg": N, "campaigns": int(len(win.camp)), "groups": int(len(win.grp)),
            "units": int(len(units)), "campaigns_both_class": int(win.both.sum()),
            "camp_eq_eligible": int(len(win.sel_eq)), "pairs_camp_eq_eligible": int(win.n_c[win.sel_eq].sum()),
            "date_min": int(mn.min()), "date_max": int(mx.max()),
            "in_train_pairs": int(in_tr[win.idx].sum()), "in_test_pairs": int(in_te[win.idx].sum()),
            # labeled pair 全部是 campaign 内的（pair 只在同一 campaign 的 unit 之间构造），不存在跨 campaign 的 pair。
            # 这里 = 两类都有的 campaign 里，pos×neg 组合被标成 pair 的比例
            "labeled_pairs_over_within_posneg": float(win.n_c[s].sum() / float((win.n1_c[s] * (win.n_c[s] - win.n1_c[s])).sum())),
            "largest_campaign_pairs": int(win.n_c.max()), "largest_campaign_pair_share": float(win.n_c.max() / win.n),
            "largest_campaign_id": str(win.camp[int(np.argmax(win.n_c))]),
            "largest_campaign_n1n0_share": float((win.n1_c[s] * (win.n_c[s] - win.n1_c[s])).max()
                                                / float((win.n1_c[s] * (win.n_c[s] - win.n1_c[s])).sum())) if len(s) else None,
            "top5_campaign_pair_share": float(np.sort(win.n_c)[::-1][:5].sum() / win.n),
            "n_campaigns_ge50_pairs": int((win.n_c >= 50).sum()), "pairs_in_campaigns_ge50": int(win.n_c[win.n_c >= 50].sum()),
            "def": meta["label"], "oot": meta["oot"]}


def stored_legacy_delta(x, y):
    """旧 eval.json 里同一对比的 camp-eq Δ（L / 旧估计量 / campaign 外层）。"""
    for root, key in ((BASE, "deltas"), (STEP12, "deltas_within"), (STEP3, "deltas_within"), (LIST, "deltas")):
        p = os.path.join(OUTROOT, root, "eval.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p)).get(key, {})
        for k in (f"{x}-{y}", f"{STORED_NAME.get(x, x)}-{STORED_NAME.get(y, y)}"):
            if k in d:
                v = d[k].get("camp_eq", d[k])
                if "delta" in v:
                    return {"source": f"{root}/eval.json", "key": k, "delta": v["delta"], "ci95": v["ci95"],
                            "p": v["p_two_sided"], "pair_auc_delta": d[k].get("pair_auc_delta")}
    return None


def cmd_eval(a):
    t0 = time.time()
    B, seed = a.B, a.seed
    T = load_pairs(a.data_dir)
    tr, te, split = load_split(a.split_dir)
    W, diag = build_windows(T, tr, te)
    SC, POS, units = load_rescored(a.out, a.rescore_dir)
    avail = [g for g in TABLE_ORDER if g in SC]
    if a.groups:
        avail = [g for g in avail if g in a.groups.split(",")]
    log(f"eval: windows={[w for w in (a.windows.split(',') if a.windows else list(W))]} groups={len(avail)} "
        f"units={len(units)} load={time.time() - t0:.0f}s")
    _CTX.update(T=T, scores=SC, pos=POS)
    tasks = []
    for name in (a.windows.split(",") if a.windows else list(W)):
        w = W[name]
        groups = groups_for_window(name, avail)
        if not groups:
            continue
        want = [g for g in groups if g in SHOW_GROUPS] if name in ("L", "XL") else []     # 曝光加权只在 L / XL 算
        rest = [g for g in groups if g not in want]                                        # 其余组（非 L/XL 窗口 = 全部组）
        if want:
            tasks.append((name, w["idx"], w["schemes"], want, B, seed, True, a.chunk))      # 带曝光加权
        if rest:
            tasks.append((name, w["idx"], w["schemes"], rest, B, seed, False, a.chunk))
    pw = ("camp1", "grp1", "grp3")
    for name in ("XL", "L"):
        if name in W and all(g in avail for g in POWER_GROUPS) and not a.groups and (not a.windows or name in a.windows.split(",")):
            tasks.append((name, W[name]["idx"], pw, list(POWER_GROUPS), B, seed, False, a.chunk))
    res = collections.OrderedDict()
    for name, out in run_pool(eval_window, tasks, a.workers):
        for scheme, byk in out.items():
            res.setdefault(name, collections.OrderedDict()).setdefault(scheme, {}).update(byk)
    log(f"eval tasks done t={time.time() - t0:.0f}s")
    stats = {name: win_stats(Win(name, T, w["idx"]), T, tr, te, w) for name, w in W.items()}
    levels, deltas, holm_adj = assemble(res, [c for fam in FAMILIES.values() for c in fam])
    sens = {}
    for name in ("L", "X", "XL"):
        if name not in W or (a.windows and name not in a.windows.split(",")):
            continue
        groups = groups_for_window(name, avail)
        if groups:
            sens[name] = campaign_sensitivity(name, T, W[name]["idx"], SC, POS, groups)
            sens[name]["stats"] = sens_stats(sens[name])
    log(f"campaign sensitivity done t={time.time() - t0:.0f}s")
    # 旧评估器复刻（L，test_idx 顺序）：stored = 训练时存下的分数；rescored = 本次 CPU 重打分
    models, old_deltas = stored_eval_tables()
    paths = {}
    for j in rescore_jobs():
        if j["stored"]:
            paths.setdefault(j["group"], {})[j["seed"]] = j["stored"]
    lg_groups = sorted(g for g in SC if g in paths)
    legacy = {}
    if lg_groups and not a.no_legacy:
        _CTX["legacy"] = {"T": T, "te": te, "scores": SC, "pos": POS, "paths": paths}
        lg = dict(run_pool(legacy_task, [("stored", lg_groups, B, legacy_cmp_list(old_deltas)),
                                         ("rescored", lg_groups, B, legacy_cmp_list(old_deltas))], a.workers))
        legacy = {"B": B, "seed": 0, "order": "test_idx 顺序（与旧评估器一致）",
                  "note": "逐行复刻 run_v4_83d.Ev.prepare + Evaluator.agg（float32，同随机数顺序）",
                  "stored": lg["stored"], "rescored": lg["rescored"], "check": legacy_vs_stored_json(lg["stored"], lg["rescored"])}
        for kind in ("stored", "rescored"):                     # 逐 campaign 的 agg 曲线 (_g5/_g1) 不进 json
            for g, rec in lg[kind].items():
                if not g.startswith("_"):
                    rec.pop("_g5", None)
                    rec.pop("_g1", None)
    meta = {"created_at": now_utc(), "task": "task_cebe68bd3de1 eval_harness_v2", "B": B, "seed": seed,
            "split_date": SPLIT_DATE, "x_start": X_START, "min_pairs_eq": MIN_PAIRS_EQ, "estimator": "seed_mean",
            "primary_metric": PRIMARY, "secondary_metric": SECONDARY, "schemes": SCHEMES, "z_mde": Z_MDE,
            "data_dir": os.path.relpath(a.data_dir, REPO), "n_units_scored": int(len(units)), "groups": {},
            "numpy": np.__version__, "python": sys.version.split()[0], "workers": a.workers, "secs": None}
    for g in avail:
        meta["groups"][g] = dict(tier=TIER[g], desc=GROUPS[IMG_VIEW.get(g, g)]["desc"], seeds=sorted(SC[g]))
    rc_path = os.path.join(a.out, "rescore_check.json")
    if os.path.exists(rc_path):
        rc = json.load(open(rc_path))
        jobs = rc.get("jobs", {})
        meta["rescore_check"] = {
            "n_jobs": len(jobs), "missing_checkpoints": rc.get("missing_checkpoints", []),
            "stored_score_max_abs": max((j.get("stored_check", {}).get("max_abs", 0.0) for j in jobs.values()), default=None),
            "identity_max_abs": rc.get("identity", {}),
            "jobs": {k: {kk: v for kk, v in j.items() if kk in ("model", "ckpt", "n_params", "steps", "stored_check")}
                     for k, j in jobs.items()}}
    E = {"meta": meta, "split_diag": diag, "folds_group_check": folds_group_check(T), "windows": stats,
         "levels": levels, "deltas": deltas, "holm": holm_adj, "sensitivity": sens, "legacy": legacy}
    meta["secs"] = round(time.time() - t0, 1)
    json.dump(E, open(os.path.join(a.out, "eval.json"), "w"), ensure_ascii=False, default=_json_default)
    write_report(E, os.path.join(a.out, "report.md"), os.path.join(a.out, "report_notes.md"))
    write_extras(E, a.out)
    log(f"EVAL_DONE secs={meta['secs']}")


def write_extras(E, out):
    """run 目录约定文件：eval_settings.json / results.txt（overview 的「评估记录」只读 AUC= / ΔAUC= 行）/
    metrics.jsonl（每个 窗口 × 方案 × 组 × 指标 一行）/ done.json。"""
    M, LV, DL = E["meta"], E["levels"], E["deltas"]
    st = {k: M.get(k) for k in ("created_at", "task", "B", "seed", "split_date", "x_start", "min_pairs_eq", "estimator",
                                 "primary_metric", "secondary_metric", "schemes", "z_mde", "data_dir", "n_units_scored",
                                 "workers", "secs", "numpy", "python")}
    st["windows"] = {w: {k: v[k] for k in ("def", "oot", "pairs", "campaigns", "groups")} for w, v in E["windows"].items()}
    st["groups"] = M["groups"]
    st["rescore_check"] = {k: v for k, v in (M.get("rescore_check") or {}).items() if k != "jobs"}
    st["code"] = ["code/reward/ctr/eval/eval_harness_v2.py", "code/reward/ctr/tests/test_eval_harness_v2.py"]
    st["how_to_rerun"] = ("OMP_NUM_THREADS=8 .venv/bin/python code/reward/ctr/eval/eval_harness_v2.py rescore --out <run_dir> && "
                          "OMP_NUM_THREADS=1 .venv/bin/python code/reward/ctr/eval/eval_harness_v2.py eval --out <run_dir> --B 2000 --workers 4")
    json.dump(st, open(os.path.join(out, "eval_settings.json"), "w"), ensure_ascii=False, indent=1, default=_json_default)
    lines = ["# eval_harness_v2：主口径 pair AUC / 副口径 camp-eq（campaign 等权）；统一估计量 = seed 均值；"
             f"B={M['B']}；CI = campaign 外层 bootstrap 95% 分位。完整表（group 外层 CI、逐 seed、p、Holm）见 report.md / eval.json"]
    for w in ("XL", "L"):
        if w not in LV:
            continue
        tag = "pooled(X+L)" if w == "XL" else w
        for g in TABLE_ORDER:
            if g not in ("I0", "I1", "P0", "B1long", "B1list", "B_PL"):          # overview 的内容格只放 headline，其余看 report.md
                continue
            lv = LV[w]["camp2"].get(g)
            if lv:
                lines.append(f"[{tag}] {g}  AUC(pair)={lv[PRIMARY]['point']:.4f}  95%CI={fci(lv[PRIMARY]['ci95'], False)}  "
                             f"AUC(camp-eq)={lv[SECONDARY]['point']:.4f}  95%CI={fci(lv[SECONDARY]['ci95'], False)}"
                             f"  (n={E['windows'][w]['pairs']} pairs, campaigns={E['windows'][w]['campaigns']})")
        for x, y in CMP_PRIMARY + [("B_PL", "I1")] + CMP_ATTR:
            k = f"{x}-{y}"
            r1, r2 = DL[w]["camp2"].get(PRIMARY, {}).get(k), DL[w]["camp2"].get(SECONDARY, {}).get(k)
            if r1 and r2:
                lines.append(f"ΔAUC({x} - {y}) [{tag}]  pair={r1['delta']:+.4f}  95%CI={fci(r1['ci95'])}  p={fp(r1['p_boot'])}  |  "
                             f"camp-eq={r2['delta']:+.4f}  95%CI={fci(r2['ci95'])}  p={fp(r2['p_boot'])}")
    open(os.path.join(out, "results.txt"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(out, "metrics.jsonl"), "w") as f:
        for w, bys in LV.items():
            for scheme, byg in bys.items():
                for g, bym in byg.items():
                    for m, r in bym.items():
                        f.write(json.dumps({"window": w, "scheme": scheme, "group": g, "metric": m, **r}, ensure_ascii=False,
                                           default=_json_default) + "\n")
    json.dump({"status": "done", "finished_at": now_utc(), "eval_secs": M.get("secs"),
               "missing_checkpoints": st["rescore_check"].get("missing_checkpoints", []),
               "n_groups": len(M["groups"]), "n_units_scored": M.get("n_units_scored")},
              open(os.path.join(out, "done.json"), "w"), ensure_ascii=False, indent=1)


# ================================================================== report
def f4(x, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return f"{x:{'+' if sign else ''}.4f}"


def fci(ci, sign=True):
    return "—" if not ci else f"[{f4(ci[0], sign)}, {f4(ci[1], sign)}]"


def fp(p):
    if p is None or not math.isfinite(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def pct(x):
    return f"{100 * x:.1f}%"


def fe(x):
    return "—" if x is None else f"{x:.2e}"


def _json_default(o):
    """json.dump 兜底：numpy 标量 / 数组（正常路径不应该走到数组分支）。"""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"不可 JSON 序列化: {type(o)}")


def dcell(E, win, scheme, metric, key):
    """(delta_stats, Holm 校正后的 p)；缺就 None。"""
    d = E["deltas"].get(win, {}).get(scheme, {}).get(metric, {}).get(key)
    if not d:
        return None
    hp = None
    for adj in E["holm"].get(win, {}).get(scheme, {}).get(metric, {}).values():
        if key in adj:
            hp = adj[key]
    return d, hp


def fam_of(key):
    return "primary" if tuple(key.split("-")) in CMP_PRIMARY else "other"


def write_report(E, path, notes_path=None):
    M, Wn, LV, DL = E["meta"], E["windows"], E["levels"], E["deltas"]
    gs = [g for g in TABLE_ORDER if g in M["groups"]]
    main = [g for g in gs if M["groups"][g]["tier"] == "main"]
    wins = [w for w in ("L", "X", "XL", "XS", "ALL", "Xin") if w in LV]
    o = []

    def level_table(win, groups=None, metrics=(PRIMARY, SECONDARY)):
        groups = groups or gs
        rows = ["| 组 | " + " | ".join(f"{m}（{'主' if m == PRIMARY else '副'}） | 95% CI campaign 外层 | 95% CI group 外层" for m in metrics)
                + " | seed sd (pair / camp-eq) |", "|---|" + "---|---:|---|" * len(metrics) + "---|"]
        for g in groups:
            if g not in LV[win]["camp2"]:
                continue
            a, b = LV[win]["camp2"][g], LV[win].get("grp2", {}).get(g, {})
            cells = []
            for m in metrics:
                cells += [f4(a[m]["point"]), fci(a[m]["ci95"], False), fci(b[m]["ci95"], False) if m in b else "（未跑）"]
            cells.append(f"{a[PRIMARY]['seed_sd']:.4f} / {a[SECONDARY]['seed_sd']:.4f}")
            rows.append("| " + " | ".join([g] + cells) + " |")
        return "\n".join(rows)

    def delta_table(win, metric, cmps, schemes=("camp2", "grp2")):
        rows = ["| 对比 | Δ | 95% CI（campaign 外层） | p | Holm p | 95% CI（group 外层） | p | Holm p | 逐 seed Δ |",
                "|---|---:|---|---:|---:|---|---:|---:|---|"]
        for x, y in cmps:
            k = f"{x}-{y}"
            r1 = dcell(E, win, "camp2", metric, k)
            if not r1:
                continue
            r2 = dcell(E, win, "grp2", metric, k)
            d1, h1 = r1
            c2 = [fci(r2[0]["ci95"]), fp(r2[0]["p_boot"]), fp(r2[1])] if r2 else ["—", "—", "—"]
            rows.append(f"| {k} | {f4(d1['delta'], True)} | {fci(d1['ci95'])} | {fp(d1['p_boot'])} | {fp(h1)} | "
                        + " | ".join(c2) + f" | {' / '.join(f4(v, True) for v in d1['per_seed_delta'])} |")
        return "\n".join(rows)

    def sig(d):
        return "CI 不含 0" if d["sig"] else "CI 含 0"

    o.append("# CTR RM 评测 harness v2 — report\n")
    o.append(f"- 生成：{M['created_at']}；B = {M['B']}，bootstrap seed = {M['seed']}；"
             f"数据 `{M['data_dir']}`（只读）；已有 ckpt 在 CPU 上重打分 {M['n_units_scored']} 个 unit，**没有重训**。\n"
             f"- 主指标 **pair AUC**（全部 ctr20 pair 的 pooled AUC）；副指标 **camp-eq**（campaign 等权，旧口径）。"
             f"点估计与 CI 都是 **seed 均值估计量**。CI 的外层重采样同时报 campaign（camp2）与 group（grp2）两种。\n"
             f"- 配套：`eval.json`（全部数字）、`rescore/`（重打分）、`rescore_check.json`（与训练时存分的对账）、"
             f"设计说明 `shared_context/code_dev/20261207_0738_eval_harness_v2.md`。\n")

    # ---------------- 0. 速览
    def lv(win, scheme, g):
        return LV.get(win, {}).get(scheme, {}).get(g) or {}

    def ci2(win, g, m):
        """95% CI：campaign 外层 / group 外层（缺的方案画 —）。"""
        a, b = lv(win, "camp2", g), lv(win, "grp2", g)
        if m not in a:
            return "—"
        return f"{fci(a[m]['ci95'], False)} / {fci(b[m]['ci95'], False)}" if m in b else f"{fci(a[m]['ci95'], False)} / —"

    def hw2(win, g, m):
        a, b = lv(win, "camp2", g), lv(win, "grp2", g)
        if m not in a:
            return "—"
        return f"±{a[m]['half_width']:.4f} / ±{b[m]['half_width']:.4f}" if m in b else f"±{a[m]['half_width']:.4f} / —"

    o.append("## 0. 速览\n")
    for win in ("L", "XL", "X"):
        if win not in LV:
            continue
        rows = ["| 组 | pair AUC（主） | 95% CI（camp / grp 外层） | camp-eq（副） | 95% CI（camp / grp 外层） |",
                "|---|---:|---|---:|---|"]
        for g in main + [x for x in gs if x not in main]:
            if not lv(win, "camp2", g):
                continue
            a = lv(win, "camp2", g)
            rows.append(f"| {g} | {f4(a[PRIMARY]['point'])} | {ci2(win, g, PRIMARY)} | {f4(a[SECONDARY]['point'])} | {ci2(win, g, SECONDARY)} |")
        o.append(f"### {win}（{Wn[win]['def']}）\n\n" + "\n".join(rows) + "\n")
    # 两口径总表：每个 run 一行，X / L / pooled 三列 × 两个口径
    rows = ["| 组 | pair AUC · X | pair AUC · L | pair AUC · pooled(X+L) | camp-eq · X | camp-eq · L | camp-eq · pooled(X+L) |",
            "|---|---|---|---|---|---|---|"]
    n_rows = 0
    for g in gs:
        if not lv("XL", "camp2", g) and not lv("L", "camp2", g):
            continue
        cells = [f"{f4(lv(w, 'camp2', g)[m]['point'])} ({hw2(w, g, m)})" if m in lv(w, "camp2", g) else "—" for m in (PRIMARY, SECONDARY)
                 for w in ("X", "L", "XL")]
        rows.append("| " + " | ".join([g] + cells) + " |")
        n_rows += 1
    if n_rows:
        o.append("### 两口径总表（点估计；括号 = 95% CI 半宽，campaign 外层 / group 外层；seed 均值估计量）\n\n" + "\n".join(rows) + "\n")
        ident = (M.get("rescore_check") or {}).get("identity_max_abs") or {}
        if ident and max(ident.values()) == 0.0:
            o.append("B0 / B1 / B2 / A_B1 是 I0 / I1 / P0 的同 seed 复跑，权重逐位相同（§6），数字与原组完全一致，列出只为对账。\n")
    SN = E.get("sensitivity") or {}
    if "XL" in SN and "1" in SN["XL"]["stats"] and "XL" in LV:
        st1 = SN["XL"]["stats"]["1"]
        sh = {g: st1["levels"][g] - LV["XL"]["camp2"][g][PRIMARY]["point"] for g in main
              if g in st1["levels"] and PRIMARY in LV["XL"]["camp2"].get(g, {})}
        if sh:
            o.append(f"- 敏感性：pooled 里最大的 campaign `{Wn['XL']['largest_campaign_id']}` 占 {pct(Wn['XL']['largest_campaign_pair_share'])} 的 pair，"
                     f"去掉它之后主组 pair AUC 上移 {f4(min(sh.values()), True)} ~ {f4(max(sh.values()), True)}"
                     f"（各组同向平移，配对 Δ 基本不变；见 §7.5）。\n")
    o.append("### Step 1–3 主对比：旧口径 vs 新口径（Δ，括号内 95% CI，p）\n")
    o.append("结论先看「未校正的 95% CI 是否含 0」，再要求 **Holm p < 0.05 且 group 外层 CI 不含 0** 才算「改变」；"
             "只满足前者、不满足后者的记为「口径敏感」，避免把探索性边界结果写成结论。\n")
    o.append("| 对比 | 旧：L / camp-eq / 旧估计量 | 新：L pair AUC（camp2） | 新：XL pair AUC（camp2） | 新：XL pair AUC（grp2） | "
             "新：L camp-eq | 新：XL camp-eq（camp2） | 结论 |")
    o.append("|---|---|---|---|---|---|---|---|")
    concl = []
    for x, y in CMP_PRIMARY + [("B_PL", "I1")] + CMP_ATTR:
        k = f"{x}-{y}"
        old = stored_legacy_delta(x, y)
        cells = [f"{f4(old['delta'], True)} {fci(old['ci95'])} ({fp(old['p'])})" if old else "（旧 eval.json 无此对比）"]
        new = {}
        spec = [("L", "camp2", PRIMARY), ("XL", "camp2", PRIMARY), ("XL", "grp2", PRIMARY), ("L", "camp2", SECONDARY), ("XL", "camp2", SECONDARY)]
        for win, scheme, metric in spec:
            r = dcell(E, win, scheme, metric, k)
            new[(win, scheme, metric)] = r[0] if r else None
            cells.append(f"{f4(r[0]['delta'], True)} {fci(r[0]['ci95'])} ({fp(r[0]['p_boot'])})" if r else "—")
        old_sig = bool(old and old["ci95"][0] > 0 or old and old["ci95"][1] < 0) if old else None
        new_l = new[("L", "camp2", PRIMARY)]
        new_xl = new[("XL", "camp2", PRIMARY)]
        holm_note = ""
        if new_l is not None or new_xl is not None:
            ref_win = "XL" if new_xl is not None else "L"
            rd = dcell(E, ref_win, "camp2", PRIMARY, k)
            rg = dcell(E, ref_win, "grp2", PRIMARY, k)
            if rd:
                holm_note = (f"<br>（{ref_win}：Holm p = {fp(rd[1])}）" if not rg else
                             f"<br>（{ref_win}：Holm p = {fp(rd[1])}；group 外层 Δ {f4(rg[0]['delta'], True)} {fci(rg[0]['ci95'])}，Holm p = {fp(rg[1])}）")
        if new_l is None and new_xl is None:
            verdict = "（窗口未跑）"
        else:
            ref = new_xl or new_l
            rd_chk = dcell(E, "XL" if new_xl is not None else "L", "camp2", PRIMARY, k)
            rg_chk = dcell(E, "XL" if new_xl is not None else "L", "grp2", PRIMARY, k)
            sig_holm = bool(rd_chk and rd_chk[1] < 0.05 and (rg_chk is None or rg_chk[0]["sig"]))
            same_sign = bool(old and np.sign(ref["delta"]) == np.sign(old["delta"]))
            if old_sig is None:
                verdict = sig(ref) if sig_holm else "未校正显著" if ref["sig"] else sig(ref)
            elif old_sig and ref["sig"]:
                verdict = "不变（都显著）" if same_sign else "方向反转（都显著）"
            elif old_sig and not ref["sig"]:
                verdict = "**改变：旧显著 → 新不显著**"
            elif ref["sig"] and sig_holm:
                verdict = "**改变：旧不显著 → 新显著**" if same_sign else "**改变：方向反转且显著**"
            elif ref["sig"]:
                verdict = "**口径敏感**：未校正显著，但 Holm/group 外层不显著"
            else:
                verdict = "不变（都不显著）" + ("" if same_sign or not old else "（点估计符号随窗口变化）")
            verdict += holm_note
        o.append("| " + " | ".join([k, OLD_VERDICT.get(k, "") + "<br>Δ " + cells[0]] + cells[1:] + [verdict]) + " |")
        concl.append({"cmp": k, "old": old, "new": {f"{w}/{s}/{m}": v for (w, s, m), v in new.items()}, "verdict": verdict})
    o.append("")
    if notes_path and os.path.exists(notes_path):
        o.append(open(notes_path).read().rstrip() + "\n")

    # ---------------- 1. 口径
    o.append("## 1. 口径与设计选择\n")
    o.append(
        "| 项 | 选择 | 理由 |\n|---|---|---|\n"
        "| 主 / 副口径 | **主 = pair AUC**（全部 ctr20 pair 的 pooled AUC，pair 等权；曝光加权版本见 §7.2）；"
        "**副 = camp-eq**（campaign 内 AUC 的 campaign 等权均值，≥5 pair 且两类都有） | "
        "pair AUC 对应「按 pair / 曝光加权」的线上目标；camp-eq 是历史口径，保留以便对账 |\n"
        "| 统一估计量 | **seed 均值**：点估计 = 逐 seed 指标均值；每次重采样也是先逐 seed 算指标、再对 seed 取均值；"
        "第 0 行权重全 1 ⇒ 点估计恰好是 CI 所在分布的中心行 | "
        "① 部署物是单 seed 模型，要估计的量是「单模型期望表现」，seed 均值正是它；"
        "② 历史所有点估计与 Δ 都是逐 seed 指标均值，只有 CI 用的是 3-seed 平均分数的 ensemble —— 旧做法的 CI 回答的是另一个问题（ensemble 的不确定性）；"
        "③ 旧口径的 camp-eq CI 同时报在 §6，方便对照 |\n"
        "| 重采样结构 | **camp2** = campaign 外层 + campaign 内 pair；**grp2** = group 外层 + group 内 pair；"
        "单层 camp1 / grp1 与三层 grp3 只作敏感性 | "
        "camp2 是旧评估器的结构（只换估计量）；grp2 把同素材 / 同广告主 / 同标题的 campaign 当成一个整体重采样，"
        "对应审计要求的 group 外层 |\n"
        "| 配对 | 所有模型 × seed 共用同一套重采样权重 | Δ 的 CI 只反映模型间差异，不掺评估集重采样的噪声 |\n"
        "| p 值 | `p_boot` = 2·min(P(Δ≤0), P(Δ≥0))（旧评估器写法，分辨率 2/B = 0.001）；"
        "`p_norm` = 正态近似；Holm 校正分两族（primary = Step 1–3 的 6 个预注册对比；other = 其余） | 与旧结论可比 |\n"
        "| MDE80 | 2.8016 × SE（双侧 α=.05、80% 功效） | 把 CI 半宽换算成「能分辨多大的效应」 |\n")

    # ---------------- 2. 窗口
    o.append("## 2. 评估窗口（campaign 级 OOT）\n")
    d = E["split_diag"]
    o.append("| 窗口 | 定义 | pairs | pos | campaigns | groups | units | camp-eq eligible（pairs） | 日期范围 | 落在 train_idx 里的 pair | "
             "最大 campaign 占比 / 前 5 大合计 |\n|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|")
    for w in wins:
        s = Wn[w]
        o.append(f"| {w} | {s['def']} | {s['pairs']:,} | {s['pos']:,} | {s['campaigns']:,} | {s['groups']:,} | {s['units']:,} | "
                 f"{s['camp_eq_eligible']:,}（{s['pairs_camp_eq_eligible']:,}） | {s['date_min']}–{s['date_max']} | {s['in_train_pairs']:,} | "
                 f"{pct(s['largest_campaign_pair_share'])} / {pct(s['top5_campaign_pair_share'])} |")
    o.append("")
    gx = d["x_window_by_unseen"]
    big = Wn.get("XL") or next(iter(Wn.values()))
    o.append(f"- **labeled pair 全部是 campaign 内的**（pair 只在同一 campaign 的 unit 之间构造），所以主口径 pair AUC = 「campaign 内排序，按 pair 数加权」；"
             f"它只覆盖 campaign 内 pos×neg 组合的 {pct(big['labeled_pairs_over_within_posneg'])}（pooled），且对少数大 campaign 敏感（§7.5）。\n")
    o.append(
        f"- 数据里 pair 的最早日期是 {d['date_min']}、最晚 {d['date_max']}；日期缺口：{d['date_gaps']}。"
        f"派活要求的 X 窗口起点 {X_START} 之前没有数据，**X 期实际是 20261031–20261115**。\n"
        f"- 「L = 原测试集的 ctr20 pair」校验：{d['L_equals_test_ctr20']}；test campaign 出现在 train 里的个数：{d['n_test_campaigns_in_train']}。\n"
        f"- 已有 ckpt 的训练集是「两侧日期 < {SPLIT_DATE} 且 campaign ∉ test campaign」的全部 pair。所以 X 期（两侧 < {SPLIT_DATE}）的 ctr20 pair 里：\n"
        f"  - **{gx['oot_valid(unseen campaign)']:,} 个 pair 属于训练没见过的 campaign → OOT 有效**，即 **X** 窗口（落在 train_idx 的 pair 数 = {d['X_in_train_pairs']}）；\n"
        f"  - **{gx['in_sample(train campaign)']:,} 个 pair 属于训练 campaign → in-sample**，其中 {d['Xin_in_train_pairs']:,} 个就是训练 pair 本身。\n"
        f"- 因此 **pooled = X ∪ L 是在不重训前提下能得到的最大 campaign 级 OOT 评估集**。审计里「campaign 数 ×2–4」需要把 X 期的 campaign 也留出来重训才能达到，"
        f"见 §9。\n")

    # ---------------- 3. 水平
    o.append("## 3. 各组水平（点估计 = seed 均值；CI = 同一估计量的 bootstrap 95% 分位）\n")
    for w in ("L", "X", "XL"):
        if w in LV:
            o.append(f"### {w}\n\n" + level_table(w) + "\n")
    o.append("XS / ALL 窗口见 §7.3，Xin（in-sample 诊断）见 §7.4。\n")

    # ---------------- 4. Δ
    o.append("## 4. 配对 Δ 与 p\n")
    o.append("Δ = 前者 − 后者（3 seeds 配对，seed 均值估计量，同一套重采样权重）。Holm p 在各自族内校正（primary 6 个对比 / other 其余）。\n")
    for w in ("L", "X", "XL"):
        if w not in DL:
            continue
        for metric in (PRIMARY, SECONDARY):
            o.append(f"### {w} · {'pair AUC' if metric == PRIMARY else 'camp-eq'}\n\n")
            o.append(delta_table(w, metric, CMP_PRIMARY, ) + "\n")
            o.append("探索性：\n\n" + delta_table(w, metric, CMP_OTHER) + "\n")

    # ---------------- 5. 功效
    o.append("## 5. 功效：SE / CI 半宽 / MDE80\n")
    o.append("MDE80 = 2.8016 × SE(Δ)：在这个评估集上、双侧 α=.05，有 80% 把握检出的最小真实差异（只算评估集重采样方差；"
             "`se_comb` 另外把 seed 间方差叠加进去，见 eval.json）。\n")
    rows = ["| 窗口 | 方案 | I1 水平的 SE（pair / camp-eq） | I1 水平的 CI 半宽（pair / camp-eq） | "
            "Δ(I1−I0) 的 SE（pair / camp-eq） | Δ(I1−I0) 的 MDE80（pair / camp-eq） | Δ(B_PL−I1) 的 SE（pair / camp-eq） | Δ(B_PL−I1) 的 MDE80 |",
            "|---|---|---|---|---|---|---|---|---|"]
    for w in wins:
        for scheme in ("camp2", "grp2", "camp1", "grp1", "grp3"):
            if scheme not in LV.get(w, {}):
                continue
            lv = LV[w][scheme]
            dd = DL[w][scheme]

            def two(fn):
                return " / ".join(f4(fn(m)) for m in (PRIMARY, SECONDARY))
            se_l = two(lambda m: lv["I1"][m]["se_boot"])
            hw_l = two(lambda m: lv["I1"][m]["half_width"])

            def dd_(k):
                return dd[PRIMARY].get(k)
            a, b = dd_("I1-I0"), dd_("B_PL-I1")
            if not a:
                continue
            se_a = two(lambda m: a["se"] if m == PRIMARY else dd[SECONDARY]["I1-I0"]["se"])
            md_a = two(lambda m: a["mde80"] if m == PRIMARY else dd[SECONDARY]["I1-I0"]["mde80"])
            if b:
                se_b = two(lambda m: b["se"] if m == PRIMARY else dd[SECONDARY]["B_PL-I1"]["se"])
                md_b = f4(b["mde80"]) + " / " + f4(dd[SECONDARY]["B_PL-I1"]["mde80"])
            else:
                se_b = md_b = "—"
            rows.append(f"| {w} | {scheme} | {se_l} | {hw_l} | {se_a} | {md_a} | {se_b} | {md_b} |")
    o.append("\n".join(rows) + "\n")
    o.append("campaign 外层 vs group 外层：\n")
    rows = ["| 窗口 | 指标 | 对比 | SE camp2 | SE grp2 | 比值 grp/camp | CI 半宽 camp2 | CI 半宽 grp2 |", "|---|---|---|---:|---:|---:|---|---|"]
    for w in ("L", "XL"):
        if w not in DL:
            continue
        for metric in (PRIMARY, SECONDARY):
            for x, y in CMP_PRIMARY + [("B_PL", "I1")]:
                k = f"{x}-{y}"
                r1, r2 = dcell(E, w, "camp2", metric, k), dcell(E, w, "grp2", metric, k)
                if r1 and r2:
                    a, b = r1[0], r2[0]
                    rows.append(f"| {w} | {metric} | {k} | {a['se']:.4f} | {b['se']:.4f} | {b['se'] / a['se']:.2f}× | "
                                f"{a['half_width']:.4f} | {b['half_width']:.4f} |")
    o.append("\n".join(rows) + "\n")

    # ---------------- 6. legacy
    o.append("## 6. 旧评估器复现与两种估计量的 CI\n")
    LG = E.get("legacy") or {}
    ck = LG.get("check") or {}
    if ck:
        o.append(f"- 复刻的旧评估器 + 训练时存下的 `scores.npz` → 旧 `eval.json` 的数字：最大绝对偏差 **{fe(ck.get('max_abs_stored'))}**（应当逐位复现）。\n"
                 f"- 复刻的旧评估器 + 本次 CPU 重打分 → 旧 `eval.json`：最大绝对偏差 **{fe(ck.get('max_abs_rescored'))}**（只剩 GPU/CPU 浮点差）。\n")
    rc = M.get("rescore_check") or {}
    if rc:
        ident = rc.get("identity_max_abs") or {}
        o.append(f"- CPU 重打分 vs 训练时存下的 L 测试 unit 分数：逐 ckpt 最大绝对偏差见 §8 的表（全局最大 **{fe(rc.get('stored_score_max_abs'))}**）；"
                 f"同配方复跑（B0/B1/B2/A_B1 对 I0/I1/P0）在全部 {M['n_units_scored']} 个评估 unit 上的最大分差："
                 + (f"**{max(ident.values()):.3e}**" if ident else "—")
                 + ("。**逐位相同**：B0/B1/B2/A_B1 与 I0/I1/P0 同 seed 的两次训练得到的是同一个模型（权重张量逐位相等），"
                    "所以它们不是独立重复，表里数字与 I0/I1/P0 完全一致；派活里的「B1(4k)」= I1 = B1。\n" if ident and max(ident.values()) == 0.0
                    else "（独立重训的相同配方，分数不可能逐位相同，看量级即可）。\n"))
    if LG.get("rescored"):
        rows = ["| 组 | camp-eq 点估计（seed 均值） | 旧 CI：3-seed 平均分数的 ensemble | 旧 CI：逐 seed 的 CI 范围 | "
                "新 CI：seed 均值 / campaign 外层 | 新 CI：seed 均值 / group 外层 |", "|---|---:|---|---|---|---|"]
        for g in gs:
            r = LG["rescored"].get(g)
            if not r or g not in LV["L"]["camp2"]:
                continue
            los = [r["per_seed"][s]["camp_eq_ci"][0] for s in r["per_seed"]]
            his = [r["per_seed"][s]["camp_eq_ci"][1] for s in r["per_seed"]]
            rows.append(f"| {g} | {f4(r['camp_eq_seed_mean'])} | {fci(r['ens']['camp_eq_ci'], False)} | [{min(los):.4f}, {max(his):.4f}] | "
                        f"{fci(LV['L']['camp2'][g][SECONDARY]['ci95'], False)} | {fci(LV['L']['grp2'][g][SECONDARY]['ci95'], False)} |")
        o.append("\n".join(rows) + "\n")
        rows = ["| 对比 | 旧 Δ camp-eq（L，旧估计量） | Δ camp-eq（L，seed 均值，campaign 外层） | Δ pair AUC（L，旧点估计） | Δ pair AUC（L，seed 均值，campaign 外层） |",
                "|---|---|---|---|---|"]
        for x, y in CMP_PRIMARY + [("B_PL", "I1")]:
            k = f"{x}-{y}"
            old = LG["rescored"]["_deltas"].get(k)
            r1 = dcell(E, "L", "camp2", SECONDARY, k)
            r2 = dcell(E, "L", "camp2", PRIMARY, k)
            if not (old and r1):
                continue
            rows.append(f"| {k} | {f4(old['delta'], True)} {fci(old['ci95'])} ({fp(old['p_two_sided'])}) | "
                        f"{f4(r1[0]['delta'], True)} {fci(r1[0]['ci95'])} ({fp(r1[0]['p_boot'])}) | "
                        f"{f4(old['pair_auc_delta'], True)} | {f4(r2[0]['delta'], True)} {fci(r2[0]['ci95'])} ({fp(r2[0]['p_boot'])}) |")
        o.append("\n".join(rows) + "\n")

    # ---------------- 7. 补充
    o.append("## 7. 补充口径（不参与主结论）\n")
    o.append("### 7.1 camp_all（两类都有的全部 campaign 等权）与 camp_pw（campaign 内按 pair 加权）\n")
    if "XL" in Wn and Wn["XL"].get("largest_campaign_n1n0_share") is not None:
        o.append(f"camp_pw = campaign 内 AUC 按 n1·n0 加权（≈ 把 campaign 内全部 pos×neg 组合展开后的 AUC）。pooled 里最大的 campaign "
                 f"`{Wn['XL']['largest_campaign_id']}` 占 Σ n1·n0 的 **{pct(Wn['XL']['largest_campaign_n1n0_share'])}**，"
                 f"而它在所有模型上的 campaign 内 AUC 都明显 < 0.5（§7.5），所以 camp_pw 的绝对值被这一个 campaign 单独压低，只作诊断。\n")
    for w in ("L", "XL"):
        if w not in LV:
            continue
        rows = ["| 组 | camp_all（camp2 / grp2 外层 CI） | camp_pw（camp2 / grp2 外层 CI） | pair acc |", "|---|---|---|---:|"]
        for g in gs:
            if g not in LV[w]["camp2"]:
                continue
            a, b = LV[w]["camp2"][g], LV[w].get("grp2", {}).get(g, {})
            if "camp_pw" not in a:
                continue
            rows.append(f"| {g} | {f4(a['camp_all']['point'])} {fci(a['camp_all']['ci95'], False)} / {fci(b['camp_all']['ci95'], False)} | "
                        f"{f4(a['camp_pw']['point'])} {fci(a['camp_pw']['ci95'], False)} / {fci(b['camp_pw']['ci95'], False)} | {f4(a['pair_acc']['point'])} |")
        o.append(f"**{w}**\n\n" + "\n".join(rows) + "\n")
    o.append("### 7.2 曝光加权 pair AUC（每 pair 权重 = min(show_a, show_b)，及其 log1p；campaign 外层 CI）\n")
    rows = ["| 窗口 | 组 | pair AUC（pair 等权） | 曝光加权 | log1p 曝光加权 |", "|---|---|---|---|---|"]
    for w in ("L", "XL"):
        if w not in LV:
            continue
        for g in SHOW_GROUPS:
            a = LV[w]["camp2"].get(g)
            if not a or "pair_auc_show" not in a:
                continue
            rows.append(f"| {w} | {g} | {f4(a[PRIMARY]['point'])} {fci(a[PRIMARY]['ci95'], False)} | "
                        f"{f4(a['pair_auc_show']['point'])} {fci(a['pair_auc_show']['ci95'], False)} | "
                        f"{f4(a['pair_auc_lshow']['point'])} {fci(a['pair_auc_lshow']['ci95'], False)} |")
    for x, y in CMP_PRIMARY + [("B_PL", "I1")]:
        for w in ("L", "XL"):
            if w not in DL:
                continue
            r = dcell(E, w, "camp2", "pair_auc_show", f"{x}-{y}")
            if r:
                rows.append(f"| {w} | Δ {x}−{y} | {f4(dcell(E, w, 'camp2', PRIMARY, f'{x}-{y}')[0]['delta'], True)} | "
                            f"{f4(r[0]['delta'], True)} {fci(r[0]['ci95'])} | "
                            f"{f4(dcell(E, w, 'camp2', 'pair_auc_lshow', f'{x}-{y}')[0]['delta'], True)} {fci(dcell(E, w, 'camp2', 'pair_auc_lshow', f'{x}-{y}')[0]['ci95'])} |")
    o.append("\n".join(rows) + "\n")
    o.append("### 7.3 其他窗口的水平与 Δ（XS = 跨 1116 的 pair；ALL = X ∪ L ∪ XS）\n")
    for w in ("XS", "ALL"):
        if w in LV:
            o.append(f"**{w}**\n\n" + level_table(w, [g for g in EXTRA_GROUPS if g in M["groups"]]) + "\n")
            o.append("pair AUC 的 Δ（campaign 外层 CI；括号 = group 外层 CI）\n\n")
            rows = ["| 对比 | Δ pair AUC（XS/ALL，campaign 外层） | p | Δ pair AUC（group 外层） | p |", "|---|---|---:|---|---:|"]
            for x, y in CMP_PRIMARY + [("B_PL", "I1"), ("I1", "P0"), ("P0", "I0"), ("B1list[img]", "I0"), ("B1list[img]", "B1list")]:
                r1, r2 = dcell(E, w, "camp2", PRIMARY, f"{x}-{y}"), dcell(E, w, "grp2", PRIMARY, f"{x}-{y}")
                if r1:
                    rows.append(f"| {x}−{y} | {f4(r1[0]['delta'], True)} {fci(r1[0]['ci95'])} | {fp(r1[0]['p_boot'])} | "
                                + (f"{f4(r2[0]['delta'], True)} {fci(r2[0]['ci95'])} | {fp(r2[0]['p_boot'])} |" if r2 else "— | — |"))
            o.append("\n".join(rows) + "\n")
    o.append("### 7.4 Xin：in-sample 诊断\n")
    if "Xin" in LV:
        o.append(level_table("Xin", [g for g in EXTRA_GROUPS if g in M["groups"]]) + "\n")
    o.append("Xin 的 campaign 全部在训练集里（AUC 偏高是预期内的），只跑 campaign 外层，不能当 OOT 结论。\n")

    # ---------------- 7.5 大 campaign 敏感性
    o.append("### 7.5 大 campaign 敏感性（点估计，不做 bootstrap）\n")
    risk_sens = ""
    sg = [g for g in ("I0", "I1", "P0", "B1long", "B_PL", "B1list", "B1list[img]")]
    for w in ("XL", "L", "X"):
        if w not in SN or "1" not in SN[w]["stats"]:
            continue
        sn, st1, st3 = SN[w], SN[w]["stats"]["1"], SN[w]["stats"]["3"]
        present = [g for g in sg if g in st1["levels"]]
        tot = Wn[w]["pairs"]
        rows = ["| campaign | pairs | 占窗口 pair | pos | units | dates | " + " | ".join(f"campaign 内 pair AUC · {g}" for g in present) + " |",
                "|---|---:|---:|---:|---:|---:|" + "---:|" * len(present)]
        for t in sn["top_campaigns"]:
            rows.append(f"| `{t['campaign']}` | {t['pairs']:,} | {pct(t['pairs'] / tot)} | {t['pos']:,} | {t['units']:,} | {t['dates']} | "
                        + " | ".join(f4(t["pair_auc"][g]) if t["pair_auc"].get(g) is not None else "—" for g in present) + " |")
        o.append(f"**{w}** — pair 数最多的 5 个 campaign 的 campaign 内 pair AUC（seed 均值；< 0.5 = 该 campaign 内模型把标签排反了）\n\n"
                 + "\n".join(rows) + "\n")
        lvw = LV[w]["camp2"]
        show = gs if w == "XL" else main + [g for g in sg if g not in main]
        rows = ["| 组 | pair AUC（全部） | 去掉最大 1 个 campaign | 去掉最大 3 个 |", "|---|---:|---:|---:|"]
        for g in show:
            if g in st1["levels"] and PRIMARY in lvw.get(g, {}):
                a = lvw[g][PRIMARY]["point"]
                rows.append(f"| {g} | {f4(a)} | {f4(st1['levels'][g])}（{f4(st1['levels'][g] - a, True)}） | {f4(st3['levels'][g])}（{f4(st3['levels'][g] - a, True)}） |")
        o.append(f"**{w}** — 去掉前 K 大 campaign 后的 pooled pair AUC（括号 = 相对全部的变化；去掉后剩 {sn['drop_top']['1']['n_pairs']:,} / "
                 f"{sn['drop_top']['3']['n_pairs']:,} 个 pair）\n\n" + "\n".join(rows) + "\n")
        rows = ["| 对比 | Δ pair AUC（全部） | 去掉最大 1 个 | 去掉最大 3 个 |", "|---|---:|---:|---:|"]
        for x, y in CMP_PRIMARY + [("B_PL", "I1")]:
            k = f"{x}-{y}"
            r = dcell(E, w, "camp2", PRIMARY, k)
            if r and k in st1["deltas"] and k in st3["deltas"]:
                rows.append(f"| {k} | {f4(r[0]['delta'], True)} | {f4(st1['deltas'][k]['delta'], True)} | {f4(st3['deltas'][k]['delta'], True)} |")
        o.append(f"**{w}** — 同一敏感性下的配对 Δ（逐 seed 配对后取均值）\n\n" + "\n".join(rows) + "\n")
        if w == "XL":
            sh = [st1["levels"][g] - lvw[g][PRIMARY]["point"] for g in gs if g in st1["levels"] and PRIMARY in lvw.get(g, {})]
            dd_ = [abs(st1["deltas"][f"{x}-{y}"]["delta"] - dcell(E, w, "camp2", PRIMARY, f"{x}-{y}")[0]["delta"])
                   for x, y in CMP_PRIMARY if f"{x}-{y}" in st1["deltas"] and dcell(E, w, "camp2", PRIMARY, f"{x}-{y}")]
            if sh:
                risk_sens = (f"- **pair AUC 的绝对水平对少数大 campaign 敏感**：pooled 里最大的 campaign `{Wn['XL']['largest_campaign_id']}` 占 "
                             f"{pct(Wn['XL']['largest_campaign_pair_share'])} 的 pair，去掉它之后各组 pair AUC 上移 {f4(min(sh), True)} ~ {f4(max(sh), True)}；"
                             + (f"Step 1–3 的配对 Δ 最多变 {f4(max(dd_))}。" if dd_ else "")
                             + "跨模型比较请看配对 Δ，绝对水平要连同 §7.5 一起读。\n")
    if not SN:
        o.append("（本次 eval 没有跑敏感性）\n")

    # ---------------- 8. ckpt 清单
    o.append("## 8. checkpoint 清单\n")
    rc = M.get("rescore_check") or {}
    jobs = rc.get("jobs") or {}
    o.append(f"- 重打分了 {rc.get('n_jobs', len(jobs))} 个 ckpt（全部是已有 run 目录里的 `ckpt.pt` / `best.pt`，只做前向）；"
             f"**缺的 ckpt：{rc.get('missing_checkpoints', [])}**（A_B1 是 listwise 任务的单 seed 对照臂，本来就只有 s42）。**没有补训任何模型。**\n")
    rows = ["| 组 | 说明 | ckpt（相对仓库根） | 步数 | 参数量 | 与训练时存分的最大偏差 |", "|---|---|---|---:|---:|---:|"]
    for g in gs:
        for s in M["groups"][g]["seeds"]:
            j = jobs.get(f"{g}_s{s}")
            if not j:
                continue
            rows.append(f"| {g}_s{s} | {M['groups'][g]['desc']} | `{j.get('ckpt', '—')}` | {j.get('steps', '—')} | {j.get('n_params', '—')} | "
                        f"{fe((j.get('stored_check') or {}).get('max_abs'))} |")
    if rows:
        o.append("\n".join(rows) + "\n")

    # ---------------- 9. 风险
    o.append("## 9. 风险与未完成\n")
    o.append("- **X 窗口的 OOT 有效部分很小**（见 §2）：已有 ckpt 的训练集包含了 X 期全部非 test campaign 的 pair，"
             "所以 X 期只有训练没见过的 campaign 能用。审计要的「campaign 数 ×2–4」需要把 X 期 campaign 也留出来重训，本任务不做。\n"
             "- **campaign 级 OOT 不是实体级 OOT**：56% 的 train pair 与 test 共享 group（审计 §2），本 harness 只在重采样层面加了 group 外层，"
             "没有改训练划分。\n"
             "- **p_boot 的分辨率是 2/B = 0.001**；B = 2000 时 CI 端点的蒙特卡洛误差约 0.1–0.2 个百分点， borderline 的结论应以 `p_norm` 复核。\n"
             "- **Xin 窗口是 in-sample**，只用于看「训练 campaign 在 X 期表现如何」，不能当 OOT。\n"
             "- 曝光加权只在 L / XL 上对 5 个组算了 campaign 外层 CI（没有 group 外层）。\n"
             + risk_sens +
             "- 旧评估器的口径（camp-eq + ensemble CI）没有改，本 harness 是新文件；历史 run 目录里的 `eval.json` 数字不变。\n")

    open(path, "w").write("\n".join(o))


# ================================================================== CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("rescore", "eval", "report"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True, help="run 目录（tmp/output/<ts>_ctr_eval_harness_v2）")
        if name != "report":
            s.add_argument("--data-dir", default=DATA)
            s.add_argument("--split-dir", default=SPLIT_DIR)
        if name == "rescore":
            s.add_argument("--threads", type=int, default=8)
            s.add_argument("--groups", default="", help="逗号分隔，默认全部")
            s.add_argument("--seeds", default="")
            s.add_argument("--windows", default="", help="只给这些窗口的 unit 打分（默认全部）")
        if name == "eval":
            s.add_argument("--B", type=int, default=B_DEFAULT)
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--workers", type=int, default=5)
            s.add_argument("--chunk", type=int, default=12_000_000, help="每个分块的重采样行 × pair 数")
            s.add_argument("--groups", default="")
            s.add_argument("--windows", default="")
            s.add_argument("--no-legacy", action="store_true")
            s.add_argument("--rescore-dir", default=None, help="默认 <out>/rescore；调试时可指向别的 run 的重打分")
    a = p.parse_args(argv)
    if a.cmd == "rescore":
        cmd_rescore(a)
    elif a.cmd == "eval":
        cmd_eval(a)
    else:
        E = json.load(open(os.path.join(a.out, "eval.json")))
        write_report(E, os.path.join(a.out, "report.md"), os.path.join(a.out, "report_notes.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
