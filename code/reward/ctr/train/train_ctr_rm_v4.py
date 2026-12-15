#!/usr/bin/env python3
"""item 49 Step 1+2 的 runner：83 天窗口 OOT 上跑 B0/B1/B2（修口径）→ B1-long（加预算）→ B1-list（listwise）。

核心作用：
  CTR RM v4 的主实验命令行入口（`train` / `eval` 两子命令，支持 `--config` YAML），在 83 天窗口严格 OOT 切分上
  统一编排 within-ad pairwise（B0/B1/B2/B1long/B1attr）与 campaign 整组 Plackett-Luce listwise+BT（B1list），
  并用与冻结基线相同的两层 bootstrap 评估器输出对比表、配对 Δ、SVG 曲线与自动判据。
  v4 三个入口及 v1..v5 完整差异见 `code/reward/ctr/train/README.md`。

输入（默认数据/输出根统一来自 `code.paths.REPO_ROOT` 下的 `<repo>/tmp/...`；URL 解析得到的图不进 CTR 输入）：
  - `train`：83d 窗口 `labels_v2_{units,pairs}.csv`、`20261205_image_ctr_reward/split.json`、
    carousel 视觉/title 向量、反推 plan 向量（`plan_emb_E0_en.npz`）及可选 173 维归因 `features.npz`；
  - `eval`：本次 `--out/runs/<group>_s<seed>/{scores.npz, curve_scores.npz, metrics.jsonl}` 与只读冻结基线 `--frozen`。

输出：
  - `train`：`<out>/runs/<group>_s<seed>/{ckpt.pt, scores.npz, curve_scores.npz, settings.json, metrics.jsonl, done.json}`
    （`--config` 时在 `<out>/config_resolved.yaml` 记录生效配置）；
  - `eval`：`<out>/{eval.json, report.md, curves/*.svg}`。

与其他模块的关系：
  - 委托 `model/ctr_rm_v4.py` 执行数据构造（`CTRDataV4`/`CTRListDataV4`）与训练循环（`run_pairwise`/`run_listwise`，
    不走 `trainer/ctr_rm_trainer.py`）；评估复用 `eval/ctr_rm_v2_eval.py`（`Evaluator`/`wauc`）；
  - 被 `train_ctr_rm_v4_step3.py` 与 `train_ctr_rm_v4_listwise.py` 导入复用其评估器 `Ev`、`metrics`、`delta` 与 `svg_lines`。

划分、特征、模型、seeds 全部沿用冻结基线 train_ctr_rm_v1_noattr.py（item 48）；本脚本不改它，也不重做划分。

实验组（每组 3 seeds：42/43/44）：
  组              模型   目标           步数   lr     wd    dropout  说明
  B0              I0     pairwise       4000  1e-4   0.1   0.3      = 冻结基线 I0 的配方，走 v4 口径重跑
  B1              I1     pairwise       4000  1e-4   0.1   0.3      = 冻结基线 I1
  B2              P0     pairwise       4000  1e-4   0.1   0.3      = 冻结基线 P0
  B1long          I1     pairwise      16000  3e-4   0.05  0.15     2a：只加预算（≈7.5 个 pair-epoch）
  B1list          I1     listwise+bt   16000  3e-4   0.05  0.15     2b：+ group sampler + 软权重 + [MISSING]（plan_drop 0.1）
  B1list_nomiss   I1     listwise+bt   16000  3e-4   0.05  0.15     消融：同 B1list 但不开 [MISSING] / 不丢 plan
  B1attr          I1     pairwise       4000  1e-4   0.1   0.3      单变量消融：B1 + attr（struct 输入 88→261）；需 --attr <features.npz>

判据（事先写死，跑完不改）：
  Step 1  Δ(B1−B0) 与冻结基线的 Δ(I1−I0) 相差 < 0.003（修的是 bug 不是模型）
  Step 2  B1list 相对 B1：camp-eq Δ ≥ +0.005，且 img 视图（plan→[MISSING]）不比 B0 低超过 0.005

评估：camp-eq AUC（campaign 内 pair AUC 等权平均，≥5 ctr20 pair 且两类齐全）+ 两层 bootstrap（B=2000，
  复用 ctr_rm_v2_eval.Evaluator，同一随机数序列），另报 camp_all（两类齐全的全部 campaign）。主表取最后一步；
  中间 checkpoint 的测试集曲线只作诊断，不参与选模。

  python3 code/reward/ctr/train/train_ctr_rm_v4.py train --out <run> --groups B0,B1,B1long,B1list --device cuda
  python3 code/reward/ctr/train/train_ctr_rm_v4.py eval  --out <run> --frozen <baseline run> --B 2000
"""
from __future__ import annotations

import argparse
import collections
import csv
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
from code.tools.train_config import apply_config, find_config_path, load_train_config, resolved_config_yaml  # noqa: E402
from code.reward.ctr.eval.ctr_rm_v2_eval import Evaluator, wauc  # noqa: E402

DEFAULT_OUT = os.path.join(REPO, "tmp/output/20261206_024328_imgctr_v4_step12")
FROZEN = os.path.join(REPO, "tmp/output/20261206_002058_imgctr_83d_baseline_noattr")
GROUPS = collections.OrderedDict([
    ("B0", dict(model="I0", obj="pairwise", steps=4000, lr=1e-4, wd=0.1, dropout=0.3, use_missing=False, plan_drop=0.0)),
    ("B1", dict(model="I1", obj="pairwise", steps=4000, lr=1e-4, wd=0.1, dropout=0.3, use_missing=False, plan_drop=0.0)),
    ("B2", dict(model="P0", obj="pairwise", steps=4000, lr=1e-4, wd=0.1, dropout=0.3, use_missing=False, plan_drop=0.0)),
    # 归因特征消融臂：与冻结 B1 完全同配方（4k / 1e-4 / 0.1 / 0.3），唯一变量是 struct 输入多了 173d attr。
    ("B1attr", dict(model="I1", obj="pairwise", steps=4000, lr=1e-4, wd=0.1, dropout=0.3, use_missing=False,
                    plan_drop=0.0, attr=True)),
    ("B1long", dict(model="I1", obj="pairwise", long=True, use_missing=False, plan_drop=0.0)),
    ("B1list", dict(model="I1", obj="listwise", long=True, use_missing=True)),
    ("B1list_nomiss", dict(model="I1", obj="listwise", long=True, use_missing=False, plan_drop=0.0)),
])
LONG_DEFAULTS = dict(steps=16000, lr=3e-4, wd=0.05, dropout=0.15)
LIST_DEFAULTS = dict(cap=12, list_tau=1.0, bt_coef=0.5, rel_thr=0.2, bt_weight="log1p", isq=0.5, a0=1.0)
FROZEN_OF = {"B0": "I0", "B1": "I1", "B2": "P0", "B1attr": "I1", "B1long": "I1", "B1list": "I1",
             "B1list_nomiss": "I1"}
MODE_OF = {"I0": "img-only", "I1": "both", "P0": "plan-only"}
STEP1_OLD_GAP = 0.0117   # 冻结基线的 Δ(I1−I0)
STEP1_TOL, STEP2_MAIN, STEP2_GUARD = 0.003, 0.005, -0.005
LOSS_GRID = (500, 1000, 2000, 4000, 8000, 12000, 16000)

# 折线图配色：dataviz 参考调色板的深色档（类别槽位 1..8 的 dark 步），按 seed 固定分配（不循环、不按排名换色）。
# 图自带深色底：这组颜色在 #191919 上全部 ≥ 3:1（浅色档的橙 / 青在白底上只有 2.9 / 2.5），两个校验器均通过。
PALETTE = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
INK, INK2, GRID, SURFACE = "#efefef", "#9c9c9c", "#383838", "#191919"


def log(msg):
    """实时刷新打印一行日志。"""
    print(msg, flush=True)


def run_dir(out, group, seed):
    """返回单个 `(group, seed)` 运行产物目录 `<out>/runs/<group>_s<seed>`。"""
    return os.path.join(out, "runs", f"{group}_s{seed}")


# ---------------------------------------------------------------- train
def group_cfg(a, g):
    """实验组的完整配置：组表 + --long-* 预算覆盖 + listwise 默认值。"""
    spec = dict(GROUPS[g])
    if spec.pop("long", False):
        spec.update(steps=a.long_steps, lr=a.long_lr, wd=a.long_wd, dropout=a.long_dropout)
    if spec["obj"] == "listwise":
        spec.update({k: getattr(a, k) for k in LIST_DEFAULTS})
        if g == "B1list":
            spec["plan_drop"] = a.plan_drop
    if getattr(a, "steps_override", 0):
        spec["steps"] = int(a.steps_override)          # 只给合成数据自检用
    return spec


def make_namespace(a, cfg, model, d, train_idx, test_idx, test_units):
    """ctr_rm_v4.run_pairwise / run_listwise 需要的参数包（训练循环只认这些字段）。"""
    return argparse.Namespace(model=model, steps=cfg["steps"], batch=a.batch, lr=cfg["lr"], wd=cfg["wd"],
                              dropout=cfg["dropout"], use_missing=cfg["use_missing"],
                              plan_drop=cfg.get("plan_drop", 0.0), cap=cfg.get("cap", 12),
                              list_tau=cfg.get("list_tau", 1.0), bt_coef=cfg.get("bt_coef", 0.5),
                              rel_thr=cfg.get("rel_thr", 0.2), bt_weight=cfg.get("bt_weight", "log1p"),
                              isq=cfg.get("isq", 0.5), a0=cfg.get("a0", 1.0),
                              test_units=test_units, test_idx=test_idx, train_idx=train_idx,
                              folds_path=d.folds_path, plan_path=getattr(a, "plan_emb", None))


def cmd_train(a):
    """`train` 子命令：按模型（I0/I1/P0）分批装载 `CTRDataV4`，顺序跑完指定实验组 × seeds（已有 `done.json` 跳过）。"""
    dev = torch.device(a.device)
    if dev.type == "cuda":
        assert torch.cuda.is_available(), "CUDA 不可用"
        torch.cuda.set_device(0)
    t0 = time.time()
    train_idx, test_idx, split = V4.load_split(a.split_dir)
    assert int(len(train_idx)) == int(split["n_train_pairs"]) and int(len(test_idx)) == int(split["n_test_pairs"]), \
        "split.json 与 train/test 索引数量不一致"
    assert int(split["split_date"]) == int(a.split), "split.json 的 split_date 与 --split 不一致"
    bad = [g for g in a.groups if g not in GROUPS]
    assert not bad, f"未知实验组 {bad}（可选：{list(GROUPS)}）"
    want = [g for g in GROUPS if g in a.groups]
    models = [m for m in ("I0", "I1", "P0") if m in {GROUPS[g]["model"] for g in want}]
    attr_groups = [g for g in want if GROUPS[g].get("attr")]
    if attr_groups:
        assert a.attr, f"{attr_groups} 需要 --attr <features.npz>"
        assert not [g for g in want if not GROUPS[g].get("attr")], "attr 组不能与非 attr 组同批（struct 输入形状不同）"
        assert models == ["I1"], f"attr 只支持 B1（I1），当前 models={models}"
    attr_path = a.attr if attr_groups else None
    log(f"[train] groups={want} models={models} seeds={a.seeds} device={dev} attr={attr_path or 'none'} "
        f"split_dir={a.split_dir}")
    for model in models:
        d = V4.CTRDataV4(model, dev, data_dir=a.data_dir, folds_path=a.folds, split=a.split, plan_path=a.plan_emb,
                      check_struct=not a.no_struct_check, attr_path=attr_path)
        if attr_path:
            V4.verify_attr_join(d, attr_path, train_idx, test_idx)
        if d.struct_check is not None:
            log(f"[struct-check] model={model} {d.struct_check}")
            assert d.struct_check["equal"], "build_struct_vec 与 ctr_rm_v2.CTRDataV2 的 struct 不一致（P0-2 回归失败）"
        test_units = np.unique(np.concatenate([d.p_ua[test_idx], d.p_ub[test_idx]]))
        log(f"[data] model={model} units={d.n_units} pairs={len(d.p_camp)} plan={'yes' if d.plan else 'no'} "
            f"train_pairs(all)={len(train_idx)} ctr20={int(d.p_is20[train_idx].sum())} test_pairs={len(test_idx)} "
            f"test_units={len(test_units)} load={time.time() - t0:.0f}s")
        ld = None
        for g in want:
            if GROUPS[g]["model"] != model:
                continue
            cfg = group_cfg(a, g)
            curve_steps = set(range(a.curve_every, cfg["steps"], a.curve_every)) if a.curve_every > 0 else set()
            for seed in a.seeds:
                rd = run_dir(a.out, g, seed)
                if os.path.exists(os.path.join(rd, "done.json")):
                    log("skip", rd)
                    continue
                os.makedirs(rd, exist_ok=True)
                ns = make_namespace(a, cfg, model, d, train_idx, test_idx, test_units)
                t1 = time.time()
                if cfg["obj"] == "pairwise":
                    done = V4.run_pairwise(ns, d, train_idx, seed, rd, curve_steps)
                else:
                    if ld is None:
                        gn = V4.build_groups_np(d.u_camp, d.u_aw_np, d.u_show, d.u_click, d.u_date, train_idx,
                                                d.p_ua, d.p_ub, d.p_camp, d.p_btn, d.p_btt, d.p_lsr, test_idx,
                                                split=a.split, rel_thr=ns.rel_thr, bt_weight=ns.bt_weight,
                                                isq=ns.isq, a0=ns.a0)
                        ld = V4.CTRListDataV4(gn, dev)
                        log(f"[groups] {json.dumps(gn['stats'], ensure_ascii=False)} "
                            f"shards/epoch(cap={ns.cap})={ld.shards_per_epoch(ns.cap)}")
                    done = V4.run_listwise(ns, d, ld, seed, rd, curve_steps)
                log(f"[run] {g} s{seed} obj={cfg['obj']} steps={done['steps']} secs={done['secs']} "
                    f"({done['secs_per_step']:.4f}s/step) wall={time.time() - t1:.0f}s -> {os.path.relpath(rd, REPO)}")
        del d, ld
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    log(f"[train] ALL_TRAIN_DONE {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- eval
class Ev(Evaluator):
    """两层 bootstrap，门槛可配：min_pairs=5（camp_eq，与冻结基线同一随机数序列）/ 1（camp_all）。"""

    def prepare(self, camp, y, outer=True, min_pairs=5):
        """生成两层 bootstrap 权重矩阵：外层按有效 campaign 有放回，内层按 campaign 内 pair 有放回（第 0 行恒 1 = 点估计）。"""
        by = collections.defaultdict(list)
        for i, c in enumerate(camp):
            by[c].append(i)
        cl = [c for c, ix in by.items() if len(ix) >= min_pairs and 0 < y[ix].sum() < len(ix)]
        cl.sort()
        inner = []
        for c in cl:
            n = len(by[c])
            W = np.vstack([np.ones((1, n)), self.rng.multinomial(n, np.ones(n) / n, size=self.B)]).astype(np.float32)
            inner.append((np.array(by[c]), W))
        C = len(cl)
        if outer:
            Mo = np.vstack([np.ones((1, C)), self.rng.multinomial(C, np.ones(C) / C, size=self.B)]).astype(np.float32)
        else:
            Mo = np.ones((self.B + 1, C), np.float32)
        return {"camps": cl, "inner": inner, "outer": Mo}


def load_test_labels(a):
    """测试 pair 的标签：ctr20 标记 / 方向 / campaign（与 run_noattr_83d.cmd_eval 同口径）。"""
    train_idx, test_idx, split = V4.load_split(a.split_dir)
    with open(os.path.join(a.data_dir, "base_data/labels_v2_pairs.csv"), newline="") as f:
        rd = csv.reader(f)
        ix = {k: i for i, k in enumerate(next(rd))}
        c20, cy, cc = ix["is_ctr20"], ix["y_ctr20"], ix["campaign_id"]
        rows = [(r[c20], r[cy], r[cc]) for r in rd]
    assert len(rows) == int(split["n_pairs_total"]), "labels_v2_pairs.csv 行数与 split.json 不一致"
    is20 = np.array([rows[i][0] == "1" for i in test_idx])
    y = np.array([rows[i][1] == "1" for i in test_idx], bool)   # wauc 需要 bool（内部用 ~ys）
    camp = np.array([rows[i][2] for i in test_idx])
    return test_idx, y, camp, is20


def score_to_diffs(unit, score, ua, ub, is20):
    """unit 分数 → 测试 ctr20 pair 的分差 s_a − s_b。"""
    assert np.isfinite(score).all(), "分数含 NaN"
    sc = np.full(int(unit.max()) + 1, np.nan, np.float32)
    sc[unit] = score
    d = sc[ua] - sc[ub]
    assert np.isfinite(d).all(), "有 pair 两侧没有分数"
    return d[is20].astype(np.float64)


def load_score_file(path, test_idx, is20):
    """加载 `scores.npz`，校验 `test_pair_idx` 与切分一致，返回测试 ctr20 pair 的分差向量 `(N_ctr20,)` float64。"""
    z = np.load(path)
    assert np.array_equal(z["test_pair_idx"], test_idx), f"{path}: test_pair_idx 与当前划分不一致"
    return score_to_diffs(z["unit"], z["score"], z["ua"], z["ub"], is20)


def camp_eq_point(prep, y, d):
    """camp-eq 点估计（不做 bootstrap）。"""
    return float(np.mean([wauc(y[ix], d[ix], np.ones((1, len(ix))))[0] for ix, _ in prep["inner"]]))


def metrics(prep5, prep1, y, d):
    """基于预生成的 `prep5`（min_pairs=5）与 `prep1`（min_pairs=1）计算 camp_eq / camp_all（含 95% CI 与原始 bootstrap 向量）及 pair_auc/acc。"""
    def one(prep):
        agg = Evaluator.agg(prep, Evaluator.camp_auc(prep, y, d))
        ci = np.nanpercentile(agg[1:], [2.5, 97.5])
        return float(agg[0]), [float(ci[0]), float(ci[1])], agg
    ce, ce_ci, g5 = one(prep5)
    ca, ca_ci, g1 = one(prep1)
    return {"camp_eq": ce, "camp_eq_ci": ce_ci, "camp_all": ca, "camp_all_ci": ca_ci,
            "pair_auc": float(wauc(y, d, np.ones((1, len(d))))[0]), "pair_acc": float(((d > 0) == y).mean()),
            "_g5": g5, "_g1": g1}


def delta(gx, gy, pt_x, pt_y):
    """同一套重采样上的配对差：点 = 两侧点估计之差，CI = 逐 bootstrap 行差值的 2.5/97.5 分位。"""
    dd = gx - gy
    ci = np.nanpercentile(dd[1:], [2.5, 97.5])
    p = 2 * min((dd[1:] <= 0).mean(), (dd[1:] >= 0).mean())
    return {"delta": float(pt_x - pt_y), "ci95": [float(ci[0]), float(ci[1])], "p_two_sided": float(min(1.0, p))}


def mean_std(vals):
    """返回序列的 `(mean, sample_std)`（ddof=1；单元素 std=0，空序列返回 `(None, None)`）。"""
    v = [float(x) for x in vals]
    if not v:
        return None, None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def pm(m, s, nd=4):
    """格式化均值±标准差字符串（`None` 输出 `—`）。"""
    return "—" if m is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def _nice_step(raw):
    """1/2/5 × 10^k 里第一个不小于 raw 的步长（刻度小数位因此总能精确表示）。"""
    if not (raw > 0) or not math.isfinite(raw):
        return 1.0
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag * (1 + 1e-9):
            return m * mag
    return 10 * mag


def _ticks(lo, hi, n=5):
    step = _nice_step((hi - lo) / n)
    first = math.floor(lo / step + 1e-9) * step
    return [first + k * step for k in range(int(math.floor((hi - first) / step + 1e-9)) + 1)], step


def svg_lines(series, xlabel, ylabel, title, W=860, H=430, note=""):
    """静态折线图（训练环境里没有 matplotlib）。series = [(label, xs, ys, color, width)]。

    - 一条 y 轴；线 2px、圆角连接；网格 1px 实线、比底色浅一档；文字一律用文本色，不用系列色
    - ≥2 条线：图例常驻 + 线端直接标名；每条 polyline 带 <title>（浏览器原生悬停提示）
    - markdown 里另有数值表（表视图），不靠颜色单独承载信息
    """
    L, R, T, B = 92, 200, 96, 58
    xs = np.concatenate([np.asarray(x, float) for _, x, _, _, _ in series if len(x)])
    ys = np.array([v for _, _, y, _, _ in series for v in np.asarray(y, float)])
    ys = ys[np.isfinite(ys)]
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    if ymax <= ymin:
        ymax = ymin + (abs(ymin) or 1.0) * 1e-3
    ymin -= 0.05 * (ymax - ymin)
    ymax += 0.05 * (ymax - ymin)
    if xmax <= xmin:
        xmax = xmin + 1
    pw, ph = W - L - R, H - T - B

    def X(x):
        return L + (x - xmin) / (xmax - xmin) * pw

    def Y(y):
        return H - B - (y - ymin) / (ymax - ymin) * ph

    def num(v, step):
        dec = 0 if step >= 1 else int(math.ceil(-math.log10(step) - 1e-9))
        return f"{v:.{dec}f}" if abs(v) < 1e6 else f"{v:.3g}"

    def esc(s):
        return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    yt, ystep = _ticks(ymin, ymax)
    xt, xstep = _ticks(xmin, xmax)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
           f'aria-labelledby="t d" font-family="Helvetica,Arial,sans-serif" font-size="12">',
           f'<title id="t">{esc(title)}</title><desc id="d">{esc(note or title)}；数值见 report.md 的表格。</desc>',
           f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
           f'<text x="16" y="24" font-size="15" font-weight="600" fill="{INK}">{esc(title)}</text>']
    if note:
        out.append(f'<text x="16" y="42" font-size="11" fill="{INK2}">{esc(note)}</text>')
    # 图例（≥2 条线常驻）：最多两行，放不下就折行
    lx, ly = 16, 62
    for label, _, _, color, _ in series:
        need = 24 + 7 * len(label) + 22
        if lx + need > W - 16:
            lx, ly = 16, ly + 18
        out.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{color}" stroke-width="2" '
                   f'stroke-linecap="round"/>')
        out.append(f'<text x="{lx + 24}" y="{ly}" fill="{INK2}">{esc(label)}</text>')
        lx += need
    for v in yt:
        yy = Y(v)
        out.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{W - R}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{L - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="{INK2}">{num(v, ystep)}</text>')
    for v in xt:
        xx = X(v)
        out.append(f'<line x1="{xx:.1f}" y1="{T}" x2="{xx:.1f}" y2="{H - B}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{xx:.1f}" y="{H - B + 18}" text-anchor="middle" fill="{INK2}">{num(v, xstep)}</text>')
    out.append(f'<text x="{L + pw / 2:.0f}" y="{H - 12}" text-anchor="middle" fill="{INK2}">{esc(xlabel)}</text>')
    out.append(f'<text x="18" y="{T + ph / 2:.0f}" text-anchor="middle" transform="rotate(-90 18 {T + ph / 2:.0f})" '
               f'fill="{INK2}">{esc(ylabel)}</text>')
    ends = []
    for label, x, y, color, width in series:
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = np.isfinite(y)
        if not ok.any():
            continue
        pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(x[ok], y[ok]))
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" '
                   f'stroke-linecap="round" points="{pts}"><title>{esc(label)}：末值 {y[ok][-1]:.4f}</title></polyline>')
        ends.append([Y(y[ok][-1]), f"{label} {y[ok][-1]:.4f}"])
    # 线端直接标名：按 y 排序后把过近的标签推开（间距 ≥ 14px）；越过绘图区底边就整体上移
    ends.sort(key=lambda e: e[0])
    for j in range(1, len(ends)):
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 14)
    if ends:
        over = ends[-1][0] - (H - B + 4)
        if over > 0:
            for e in ends:
                e[0] -= over
    for yy, text in ends:
        out.append(f'<text x="{W - R + 10:.1f}" y="{yy + 4:.1f}" fill="{INK}">{esc(text)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def read_jsonl(p):
    """读取 JSONL 文件为 dict 列表；文件不存在时返回空列表。"""
    rows = []
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def read_json(p):
    """读取单个 JSON 文件；路径为空或不存在时返回 None。"""
    return json.load(open(p)) if p and os.path.exists(p) else None


def cmd_eval(a):
    """`eval` 子命令：重算冻结基线校验一致性，汇总各组指标/配对 Δ/Step 1-2 判据，并输出 `eval.json`、`report.md` 与 SVG 曲线。"""
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    curves_dir = os.path.join(a.out, "curves")
    os.makedirs(curves_dir, exist_ok=True)
    test_idx, y_all, camp_all, is20 = load_test_labels(a)
    n_pairs = int(is20.sum())
    # 评估只用 ctr20 pair（与冻结基线 ctr_rm_v2_eval 口径一致）：prep 里的索引必须和分差数组
    # （score_to_diffs 已按 is20 过滤）同一坐标，否则 camp_auc 会拿全量索引去切 ctr20 分差。
    y, camp = y_all[is20], camp_all[is20]
    prep5 = Ev(a.B, seed=0).prepare(camp, y, outer=True)            # 第一处随机数调用：与冻结基线一致
    prep1 = Ev(a.B, seed=0).prepare(camp, y, outer=True, min_pairs=1)
    log(f"[eval] test pairs={len(test_idx)} ctr20={n_pairs} campaigns(ctr20)={len(set(camp))} "
        f"camp_eq eligible={len(prep5['camps'])} camp_all eligible={len(prep1['camps'])} B={a.B}")
    groups = [g for g in GROUPS if g in a.groups]
    E = collections.OrderedDict()      # key → {"per": {seed: metrics}, "ens": metrics, "src": {seed: path}}

    def collect(key, paths):
        per, dv = {}, {}
        for seed, p in sorted(paths.items()):
            if p and os.path.exists(p):
                dv[seed] = load_score_file(p, test_idx, is20)
                per[seed] = metrics(prep5, prep1, y, dv[seed])
        if per:
            E[key] = {"per": per, "ens": metrics(prep5, prep1, y, np.mean([dv[s] for s in sorted(dv)], 0)),
                      "src": {s: p for s, p in paths.items() if s in per}}
        else:
            log(f"WARN {key}: 没有可用的 scores.npz（{list(paths.values())[:1]}）")
        return per

    # 1) 冻结基线（同一评估器重算）→ 2) 各实验组 → 3) img 视图诊断
    frozen_eval, frozen_diffs, ident = None, [], {}
    has_frozen = bool(a.frozen) and os.path.isdir(os.path.join(a.frozen, "runs"))
    if has_frozen:
        frozen_eval = read_json(os.path.join(a.frozen, "eval.json"))
        for m in ("I0", "I1", "P0"):
            paths = {s: os.path.join(a.frozen, "runs", f"{m}_ctr20_isq_s{s}", "scores.npz") for s in a.seeds}
            per = collect(m, paths)
            if frozen_eval and m in frozen_eval.get("models", {}):
                frozen_diffs += [abs(frozen_eval["models"][m]["per_seed"][str(s)]["camp_eq"] - per[s]["camp_eq"])
                                 for s in per if str(s) in frozen_eval["models"][m]["per_seed"]]
    for g in groups:
        collect(g, {s: os.path.join(run_dir(a.out, g, s), "scores.npz") for s in a.seeds})
        if any(os.path.exists(os.path.join(run_dir(a.out, g, s), "scores_imgview.npz")) for s in a.seeds):
            collect(f"{g}[img]", {s: os.path.join(run_dir(a.out, g, s), "scores_imgview.npz") for s in a.seeds})
    if has_frozen:
        # 基线复刻：B0/B1/B2 与 I0/I1/P0 同 seed 的测试 unit 分数应逐位相同
        for g, m in (("B0", "I0"), ("B1", "I1"), ("B2", "P0")):
            for s in a.seeds:
                pn = os.path.join(run_dir(a.out, g, s), "scores.npz")
                po = os.path.join(a.frozen, "runs", f"{m}_ctr20_isq_s{s}", "scores.npz")
                if os.path.exists(pn) and os.path.exists(po):
                    zn, zo = np.load(pn), np.load(po)
                    assert np.array_equal(zn["unit"], zo["unit"])
                    ident[f"{g}_s{s}"] = float(np.abs(zn["score"].astype(np.float64) - zo["score"].astype(np.float64)).max())
    frozen_worst = max(frozen_diffs) if frozen_diffs else None
    frozen_pass = None if not has_frozen else bool(frozen_worst is not None and frozen_worst < 1e-9)
    for key, e in E.items():
        for s, m in sorted(e["per"].items()):
            log(f"[{key} s{s}] camp_eq={m['camp_eq']:.4f} [{m['camp_eq_ci'][0]:.4f},{m['camp_eq_ci'][1]:.4f}] "
                f"camp_all={m['camp_all']:.4f} pair_auc={m['pair_auc']:.4f}")
        log(f"[{key}] seed-mean camp_eq={mean_std([m['camp_eq'] for m in e['per'].values()])[0]:.4f} "
            f"CI(ensemble)={e['ens']['camp_eq_ci'][0]:.4f},{e['ens']['camp_eq_ci'][1]:.4f}")
    if frozen_worst is not None:
        log(f"[frozen-check] 本评估器重算冻结基线 camp_eq，与冻结 eval.json 最大偏差 {frozen_worst:.3e} → "
            f"{'PASS（同一评估器）' if frozen_pass else 'MISMATCH'}")
    elif has_frozen:
        log("WARN [frozen-check] 冻结目录里没有可对照的 eval.json / scores.npz，跳过复算检查")
    if ident:
        log("[score-identity] " + json.dumps(ident))

    # ---------------- 汇总与 Δ
    def pt(key, k="camp_eq"):
        return float(np.mean([E[key]["per"][s][k] for s in sorted(E[key]["per"])])) if key in E else None

    def sd(key, k="camp_eq"):
        return mean_std([E[key]["per"][s][k] for s in sorted(E[key]["per"])])[1] if key in E else None

    def cmp(x, z):
        if x not in E or z not in E:
            return None
        seeds = sorted(set(E[x]["per"]) & set(E[z]["per"]))
        return {"camp_eq": delta(E[x]["ens"]["_g5"], E[z]["ens"]["_g5"], pt(x), pt(z)),
                "camp_all": delta(E[x]["ens"]["_g1"], E[z]["ens"]["_g1"], pt(x, "camp_all"), pt(z, "camp_all")),
                "pair_auc_delta": pt(x, "pair_auc") - pt(z, "pair_auc"),
                "per_seed_camp_eq": {str(s): E[x]["per"][s]["camp_eq"] - E[z]["per"][s]["camp_eq"] for s in seeds}}

    res_frozen = {}
    for g in groups:
        r = cmp(g, FROZEN_OF[g])
        if r:
            res_frozen[g] = {"vs": FROZEN_OF[g], **r}
    within = [("B1", "B0"), ("B1long", "B1"), ("B1long", "B0"), ("B1list", "B1long"), ("B1list", "B1"),
              ("B1list_nomiss", "B1long"), ("B1list_nomiss", "B1list"), ("B1list_nomiss", "B1"),
              ("B1list[img]", "B1list"), ("B1list[img]", "B0")]
    res_within = {}
    for x, z in within:
        r = cmp(x, z)
        if r:
            res_within[f"{x}-{z}"] = r
    step1 = step2 = None
    if all(k in E for k in ("B1", "B0", "I1", "I0")):
        new, old = pt("B1") - pt("B0"), pt("I1") - pt("I0")
        dd = (E["B1"]["ens"]["_g5"] - E["B0"]["ens"]["_g5"]) - (E["I1"]["ens"]["_g5"] - E["I0"]["ens"]["_g5"])
        ci = np.nanpercentile(dd[1:], [2.5, 97.5])
        step1 = {"gap_B1_B0": new, "gap_I1_I0": old, "diff": new - old, "diff_vs_published": new - STEP1_OLD_GAP,
                 "diff_ci95": [float(ci[0]), float(ci[1])], "tol": STEP1_TOL, "pass": bool(abs(new - old) < STEP1_TOL)}
    if all(k in E for k in ("B1list", "B1", "B0")):
        img = pt("B1list[img]") if "B1list[img]" in E else None
        step2 = {"B1list_minus_B1": pt("B1list") - pt("B1"), "main_thr": STEP2_MAIN,
                 "main_pass": bool(pt("B1list") - pt("B1") >= STEP2_MAIN),
                 "imgview_minus_B0": None if img is None else img - pt("B0"), "guard": STEP2_GUARD,
                 "guard_pass": None if img is None else bool(img - pt("B0") >= STEP2_GUARD)}

    # ---------------- 训练 loss 曲线
    seed_ix = {s: i for i, s in enumerate(a.seeds)}
    loss_tab, loss_figs, settings = [], {}, {}
    for g in groups:
        rows = {s: read_jsonl(os.path.join(run_dir(a.out, g, s), "metrics.jsonl")) for s in a.seeds}
        rows = {s: r for s, r in rows.items() if r}
        if not rows:
            continue
        settings[g] = read_json(os.path.join(run_dir(a.out, g, sorted(rows)[0]), "settings.json")) or {}
        last = max(r[-1]["step"] for r in rows.values())
        for key, ylab in (("loss", "training loss"), ("l_list", "L_list"), ("l_bt", "L_bt")):
            if key != "loss" and not any(key in r_[0] for r_ in rows.values()):
                continue
            series = [(f"{g} s{s}", [r["step"] for r in r_], [r.get(key) for r in r_], PALETTE[seed_ix[s]], 2)
                      for s, r_ in sorted(rows.items())]
            fn = os.path.join(curves_dir, f"{key}_{g}.svg")
            open(fn, "w").write(svg_lines(series, "训练步数", ylab, f"{g}：{ylab}（每 100 步的批均值）",
                                          note=f"{len(series)} 个 seed 各一条线；末值标在线端"))
            loss_figs[(g, key)] = os.path.relpath(fn, a.out)
        loss_tab.append({"group": g, "last_step": last, **{
            f"loss@{st}": float(np.mean([next((r["loss"] for r in r_ if r["step"] == st), float("nan"))
                                         for r_ in rows.values()])) for st in LOSS_GRID if st <= last}})
    # ---------------- checkpoint 诊断曲线
    curve = {}
    for g in groups:
        for s in a.seeds:
            p = os.path.join(run_dir(a.out, g, s), "curve_scores.npz")
            base = os.path.join(run_dir(a.out, g, s), "scores.npz")
            if not (os.path.exists(p) and os.path.exists(base)):
                continue
            z, zb = np.load(p), np.load(base)
            for k in z.files:
                if k.startswith("step_"):
                    dd = score_to_diffs(z["unit"], z[k], zb["ua"], zb["ub"], is20)
                    curve.setdefault(g, {}).setdefault(int(k[5:]), {})[s] = {
                        "camp_eq": camp_eq_point(prep5, y, dd), "camp_all": camp_eq_point(prep1, y, dd)}
    curve_figs = {}
    for g, steps in curve.items():
        if len(steps) < 2:
            continue
        sts = sorted(steps)
        seeds = sorted(next(iter(steps.values())))
        series = [(f"{g} 均值", sts, [float(np.mean([steps[s][x]["camp_eq"] for x in steps[s]])) for s in sts], INK, 3)]
        series += [(f"{g} s{x}", sts, [steps[s][x]["camp_eq"] for s in sts], PALETTE[seed_ix[x]], 1.5) for x in seeds]
        fn = os.path.join(curves_dir, f"ckpt_{g}.svg")
        open(fn, "w").write(svg_lines(series, "训练步数", "测试集 camp-eq AUC（点估计）",
                                      f"{g}：测试集 camp-eq 随训练步数变化（诊断，不用于选模）",
                                      note="主表只取最后一步；中间 checkpoint 仅用于判断是否训够/过训"))
        curve_figs[g] = os.path.relpath(fn, a.out)
    # ---------------- eval.json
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
        "metric": "camp-eq AUC: mean over campaigns of within-campaign pair AUC (>=5 ctr20 pairs & both classes); "
                  "camp_all: same over all campaigns with both classes; two-layer bootstrap; point = mean of per-seed "
                  "camp_eq, CI = percentiles of the seed-averaged pair-diff scores on the same resamples",
        "frozen_check": {"dir": a.frozen, "max_abs_diff_camp_eq": frozen_worst, "pass": frozen_pass},
        "score_identity_max_abs": ident,
        "models": models,
        "deltas_vs_frozen": res_frozen, "deltas_within": res_within,
        "step1_criterion": step1, "step2_criterion": step2,
        "loss_table": loss_tab, "loss_figs": {f"{g}:{k}": v for (g, k), v in loss_figs.items()},
        "checkpoint_curve": {g: {str(st): {kk: float(np.mean([v[s][kk] for s in sorted(v)])) for kk in ("camp_eq", "camp_all")}
                                 for st, v in steps.items()} for g, steps in curve.items()},
        "checkpoint_figs": curve_figs,
        "settings": {g: {k: (st or {}).get(k) for k in (
            "objective", "model", "mode", "total_steps", "lr", "wd", "dropout", "plan_drop", "use_missing", "cap",
            "list_tau", "bt_coef", "rel_thr", "bt_weight", "isq", "n_params", "shards_per_epoch", "list_stats",
            "struct_check")} for g, st in settings.items()},
    }
    json.dump(res, open(os.path.join(a.out, "eval.json"), "w"), ensure_ascii=False, indent=1, default=float)
    write_report(a, res, E, prep5, prep1, loss_tab, loss_figs, curve, curve_figs, settings, n_pairs, test_idx)
    log(f"[eval] wrote {os.path.join(a.out, 'report.md')} ({time.time() - t0:.0f}s) EVAL_DONE")


def _ci(c, nd=4, sign=False):
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    return f"[{f.format(c[0])}, {f.format(c[1])}]"


def write_report(a, res, E, prep5, prep1, loss_tab, loss_figs, curve, curve_figs, settings, n_pairs, test_idx):
    """将 `cmd_eval` 汇总结果渲染为完整 Markdown 报告 `report.md`（主表、每 seed、配对 Δ、判据、loss/ckpt 曲线与一致性检查）。"""
    M = res["models"]
    order = [k for k in E if not k.endswith("[img]")] + [k for k in E if k.endswith("[img]")]
    fc = res["frozen_check"]
    fc_txt = "PASS" if fc["pass"] else ("FAIL" if fc["pass"] is False else "未跑")
    md = [f"# CTR RM v4 Step 1+2 — 83d OOT 结果（camp-eq AUC，{len(a.seeds)} seeds）", "",
          f"- 评估集：test = period L 且两侧日期 ≥ {a.split}（{len(test_idx):,} pairs，ctr20 {n_pairs:,}）；"
          f"camp-eq 有效 campaign {len(prep5['camps']):,}（≥5 ctr20 pair 且两类齐全），"
          f"camp_all 有效 campaign {len(prep1['camps']):,}（ctr20 pair 上两类齐全的全部 campaign；"
          "单 pair campaign 只有一类、AUC 无定义，不计）。",
          f"- 两层 bootstrap（外层 campaign、内层 campaign 内 pair，均放回）B={a.B}，与冻结基线同一评估器、同一随机数序列；"
          "点估计 = 各 seed camp_eq 的均值（± 为 seed 间 std），CI = seed 平均分数在同一套重采样上的 2.5/97.5 分位；"
          "Δ 用同一套重采样配对。",
          "- 模型选择：固定步数、无 val、无早停，**主表只取最后一步**；中间 checkpoint 的测试集曲线仅作诊断。",
          f"- 冻结基线复算：{fc_txt}（本评估器重算 I0/I1/P0 与冻结 `eval.json` 的最大偏差 "
          f"{'—' if fc['max_abs_diff_camp_eq'] is None else format(fc['max_abs_diff_camp_eq'], '.2e')}）。",
          ""]
    # 1 主表
    md += ["## 1. 主表（每组的 camp-eq / camp_all / pair AUC，mean ± std over seeds）", "",
           "| 组 | 模式 | 模型 | 目标 | 步数 | lr / wd / dropout | camp-eq | camp-eq 95% CI | camp_all | pair AUC |",
           "|---|---|---|---|---:|---|---:|---|---:|---:|"]
    for k in order:
        base = k[:-5] if k.endswith("[img]") else k
        if k in ("I0", "I1", "P0"):
            s = read_json(os.path.join(a.frozen, "runs", f"{k}_ctr20_isq_s{a.seeds[0]}", "settings.json")) or {}
            mode, model, obj, steps = MODE_OF[k], k, "pairwise（冻结基线）", s.get("total_steps", "—")
            hyp = (f"{s['lr']:g} / {s['wd']:g} / {s['dropout']:g}" if s else "—")
        else:
            st = settings.get(base) or {}
            mode = st.get("mode") or MODE_OF[GROUPS[base]["model"]]
            if k.endswith("[img]"):
                mode += "（plan→[MISSING]）"
            model, obj, steps = st.get("model") or GROUPS[base]["model"], st.get("objective") or "—", st.get("total_steps") or "—"
            hyp = (f"{st['lr']:g} / {st['wd']:g} / {st['dropout']:g}" if st else "—")
            if st.get("plan_drop"):
                hyp += f"；plan_drop {st['plan_drop']:g}"
        md.append(f"| {k} | {mode} | {model} | {obj} | {steps} | {hyp} | "
                  f"**{pm(M[k]['camp_eq_seed_mean'], M[k]['camp_eq_seed_std'])}** | "
                  f"{_ci(M[k]['camp_eq_ci95_ensemble'])} | "
                  f"{pm(M[k]['camp_all_seed_mean'], M[k]['camp_all_seed_std'])} | "
                  f"{pm(M[k]['pair_auc_seed_mean'], M[k]['pair_auc_seed_std'])} |")
    # 2 每 seed
    md += ["", "## 2. 每 seed 明细", "", "| 组 | seed | camp_eq | camp_eq 95% CI | camp_all | pair AUC | pair 准确率 |",
           "|---|---:|---:|---|---:|---:|---:|"]
    for k in order:
        for s, m in M[k]["per_seed"].items():
            md.append(f"| {k} | {s} | {m['camp_eq']:.4f} | {_ci(m['camp_eq_ci'])} | {m['camp_all']:.4f} | "
                      f"{m['pair_auc']:.4f} | {m['pair_acc']:.4f} |")
    # 3 vs 冻结
    md += ["", "## 3. vs 冻结基线的 Δ（同套两层 bootstrap 配对）", "",
           "| 组 | vs | Δ camp-eq | 95% CI | 双侧 p | 逐 seed Δ（mean ± std） | Δ camp_all | 95% CI | Δ pair AUC |",
           "|---|---|---:|---|---:|---|---:|---|---:|"]
    for g, r in res["deltas_vs_frozen"].items():
        md.append(f"| {g} | {r['vs']} | {r['camp_eq']['delta']:+.4f} | {_ci(r['camp_eq']['ci95'], sign=True)} | "
                  f"{r['camp_eq']['p_two_sided']:.3f} | {pm(*mean_std(r['per_seed_camp_eq'].values()))} | "
                  f"{r['camp_all']['delta']:+.4f} | {_ci(r['camp_all']['ci95'], sign=True)} | {r['pair_auc_delta']:+.4f} |")
    # 4 组内
    md += ["", "## 4. 组内 Δ（同套两层 bootstrap 配对）", "",
           "| 比较 | Δ camp-eq | 95% CI | 双侧 p | 逐 seed Δ（mean ± std） | Δ camp_all | 95% CI |",
           "|---|---:|---|---:|---|---:|---|"]
    for k_, r in res["deltas_within"].items():
        md.append(f"| {k_} | {r['camp_eq']['delta']:+.4f} | {_ci(r['camp_eq']['ci95'], sign=True)} | "
                  f"{r['camp_eq']['p_two_sided']:.3f} | {pm(*mean_std(r['per_seed_camp_eq'].values()))} | "
                  f"{r['camp_all']['delta']:+.4f} | {_ci(r['camp_all']['ci95'], sign=True)} |")
    # 5 判据
    s1, s2 = res["step1_criterion"], res["step2_criterion"]
    md += ["", "## 5. 预先写死的判据", ""]
    if s1:
        md.append(f"- **Step 1（修的是 bug 不是模型）**：Δ(B1−B0) = {s1['gap_B1_B0']:+.4f}，冻结基线 Δ(I1−I0) = "
                  f"{s1['gap_I1_I0']:+.4f}，相差 {s1['diff']:+.4f}（bootstrap 95% CI "
                  f"{_ci(s1['diff_ci95'], sign=True)}）；阈值 |差| < {s1['tol']} → **{'PASS' if s1['pass'] else 'FAIL'}**")
    else:
        md.append("- **Step 1**：B0/B1 或冻结基线 I0/I1 不齐，未判定")
    if s2:
        g_ = "—" if s2["imgview_minus_B0"] is None else f"{s2['imgview_minus_B0']:+.4f}"
        gp = "—" if s2["guard_pass"] is None else ("PASS" if s2["guard_pass"] else "FAIL")
        md.append(f"- **Step 2（目标改造的收益）**：B1list − B1 = {s2['B1list_minus_B1']:+.4f}"
                  f"（阈值 ≥ +{s2['main_thr']:.3f} → **{'PASS' if s2['main_pass'] else 'FAIL'}**）；"
                  f"img 视图（plan→[MISSING]）− B0 = {g_}（护栏 ≥ {s2['guard']:+.3f} → **{gp}**）")
    else:
        md.append("- **Step 2**：B1list / B1 / B0 不齐，未判定")
    # 6 loss
    md += ["", "## 6. 训练 loss 曲线", "",
           "| 组 | " + " | ".join(f"loss@{st:,}" for st in LOSS_GRID) + " |", "|---|" + "---:|" * len(LOSS_GRID)]
    for row in loss_tab:
        md.append(f"| {row['group']} | " + " | ".join(
            (f"{row[f'loss@{st}']:.4f}" if f"loss@{st}" in row and math.isfinite(row[f'loss@{st}']) else "—")
            for st in LOSS_GRID) + " |")
    md.append("")
    for (g, key), rel in sorted(loss_figs.items()):
        if key == "loss":
            md.append(f"{g}：各 seed 的训练 loss（线端标 seed 与末值；数值见上表）")
            md.append("")
            md.append(f"![{g} 各 seed 的训练 loss 随训练步数变化，线端标 seed 与末值]({rel})")
            md.append("")
    for (g, key), rel in sorted(loss_figs.items()):
        if key != "loss":
            md.append(f"![{g} 各 seed 的 {key} 随训练步数变化，线端标 seed 与末值]({rel})")
            md.append("")
    # 7 checkpoint
    md += ["", "## 7. checkpoint 诊断曲线（测试集 camp-eq 点估计，seed 均值；不用于选模）", ""]
    sts = sorted({int(k) for g in curve for k in curve[g]})
    if sts:
        md += ["| 组 | " + " | ".join(f"step {s:,}" for s in sts) + " |", "|---|" + "---:|" * len(sts)]
        for g in curve:
            md.append(f"| {g} | " + " | ".join(
                (f"{res['checkpoint_curve'][g][str(s)]['camp_eq']:.4f}" if str(s) in res["checkpoint_curve"][g] else "—")
                for s in sts) + " |")
    md.append("")
    for g, rel in sorted(curve_figs.items()):
        md.append(f"![{g} 的测试集 camp-eq AUC 随训练步数变化，粗线为 seed 均值，细线为各 seed]({rel})")
        md.append("")
    # 8 等价性检查
    md += ["", "## 8. 等价性 / 一致性检查", ""]
    md.append(f"- **同一评估器**：用本脚本重算冻结基线 I0/I1/P0 的 camp_eq，与冻结 `eval.json` 的最大偏差 "
              f"{'—' if fc['max_abs_diff_camp_eq'] is None else format(fc['max_abs_diff_camp_eq'], '.2e')} → {fc_txt}。")
    if res["score_identity_max_abs"]:
        ident = res["score_identity_max_abs"]
        md.append("- **基线复刻**（B0/B1/B2 vs I0/I1/P0，同 seed 测试 unit 分数的最大绝对差；0 = 逐位相同）："
                  + "、".join(f"{k} {v:.2e}" for k, v in ident.items())
                  + f"；最大 {max(ident.values()):.2e}。")
    for g, st in settings.items():
        sc = (st or {}).get("struct_check")
        if sc:
            md.append(f"- **struct 口径（{g}，模型 {st.get('model')}）**：`build_struct_vec` 与 `ctr_rm_v2.CTRDataV2` 内联实现"
                      f"在 {sc['n_units']:,} 个 unit 上不一致数 = {sc['n_mismatch']}。")
    for g, st in settings.items():
        ls = (st or {}).get("list_stats")
        if ls:
            fr = "—" if ls.get("frac_w_rel_lt1") is None else format(ls["frac_w_rel_lt1"], ".1%")
            md.append(f"- **listwise 分组（{g}）**：训练 unit {ls['n_train_units']:,} → 代表 unit（按 aweme 去重）"
                      f"{ls['n_reps']:,}；campaign {ls['n_groups']:,}（≥2 个 aweme 的 {ls['n_groups_ge2']:,}，"
                      f">12 的 {ls['n_groups_gt_cap12']:,}，最大 {ls['max_group']}，中位数 {ls['median_group']:g}）；"
                      f"BT pair {ls['n_bt_pairs']:,}（w_rel<1 的占 {fr}）；"
                      f"每 epoch {st.get('shards_per_epoch')} 片；CTR 先验均值 {ls['prior_ctr_m0']:.4f}。")
    md.append("")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(md))


def main():
    """CLI 入口：解析 `--config` YAML（CLI 优先覆盖）并分发至 `train` / `eval` 子命令。"""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="", help="训练配置：code/reward/ctr/config/<模型名>_<配置名>.yaml；命令行上另给的参数覆盖它")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--groups", default=",".join(g for g in GROUPS if not GROUPS[g].get("attr")),
                   help="逗号分隔，默认全部非 attr 组（B1attr 需显式指定 + --attr）")
    t.add_argument("--seeds", type=int, nargs="+", default=V4.SEEDS)
    t.add_argument("--batch", type=int, default=128, help="pairwise = 每 step 的 pair 数；listwise = 每 batch 的 unit 数下限")
    t.add_argument("--long-steps", type=int, default=LONG_DEFAULTS["steps"])
    t.add_argument("--long-lr", type=float, default=LONG_DEFAULTS["lr"])
    t.add_argument("--long-wd", type=float, default=LONG_DEFAULTS["wd"])
    t.add_argument("--long-dropout", type=float, default=LONG_DEFAULTS["dropout"])
    t.add_argument("--plan-drop", type=float, default=0.1, help="B1list：训练时把 plan 整块换成 [MISSING]_plan 的概率")
    t.add_argument("--cap", type=int, default=LIST_DEFAULTS["cap"])
    t.add_argument("--list-tau", type=float, default=LIST_DEFAULTS["list_tau"])
    t.add_argument("--bt-coef", type=float, default=LIST_DEFAULTS["bt_coef"])
    t.add_argument("--rel-thr", type=float, default=LIST_DEFAULTS["rel_thr"])
    t.add_argument("--bt-weight", choices=["raw", "log1p", "norm"], default=LIST_DEFAULTS["bt_weight"])
    t.add_argument("--isq", type=float, default=LIST_DEFAULTS["isq"])
    t.add_argument("--a0", type=float, default=LIST_DEFAULTS["a0"])
    t.add_argument("--curve-every", type=int, default=4000, help="每 N 步在测试集上打一次分（诊断曲线）；0 = 关")
    t.add_argument("--steps-override", type=int, default=0, help="仅合成数据自检用：所有组强制改成该步数（0 = 不改）")
    t.add_argument("--device", default="cuda")
    t.add_argument("--split", type=int, default=V4.SPLIT_DATE)
    t.add_argument("--split-dir", default=V4.SPLIT_DIR)
    t.add_argument("--data-dir", default=V4.DATA)
    t.add_argument("--folds", default=V4.FOLDS)
    t.add_argument("--plan-emb", default=None)
    t.add_argument("--attr", default="none", help="归因特征 features.npz 路径；none = 关（B1 行为逐位不变）")
    t.add_argument("--no-struct-check", action="store_true")
    t.set_defaults(func=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--out", required=True)
    e.add_argument("--frozen", default=FROZEN, help="冻结基线 run 目录（只读）")
    e.add_argument("--B", type=int, default=2000)
    e.add_argument("--groups", default=",".join(GROUPS))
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
    if hasattr(a, "attr") and a.attr in ("", "none", "None", "false", "False"):
        a.attr = None
    if cfg and a.cmd == "train":
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "config_resolved.yaml"), "w", encoding="utf-8") as f:
            f.write(resolved_config_yaml(cfg, a))
    a.func(a)


if __name__ == "__main__":
    main()
