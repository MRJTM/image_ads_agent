#!/usr/bin/env python3
"""CTR RM v3.2 E1 训练脚本：在 `CTRRewardModelV3` 之上加入锚定蒸馏、有界乱码 margin 与文字面积带约束。

核心作用：
  复用 v3.1 的网络结构（`ctr_rm_v3.CTRRewardModelV3`）与数据容器（`CTRDataV3`），针对合成叠加文字实验
  增加三项正则/约束：真实 pair 差分锚定蒸馏（保住真实排序能力）、按冻结 `sigma0` 归一化的有界乱码 margin 损失、
  以及 light/heavy/full 文字面积分层约束（area belt），并按 (面积层 × 生成源) 做分层均衡采样。
  v1..v5 与 v3.x 演进对照见 `code/reward/ctr/model/README.md`。

输入（默认路径通过 `v3common.REPO` 指向 `<repo>/tmp/...`）：
  - 真实与生成数据：通过 `ctr_rm_v3.CTRDataV3` 加载（carousel 视觉特征 + OCR + struct，URL 解析得到的图不进 CTR 输入）；
  - 冻结分母 `--sigma0-json`（由 `--sigma0-only` 基于对照组 V0=I0 预先算出并冻结）；
  - 冻结锚定模型 `--anchor-exp` / `--anchor-name`（默认 V2 同折同 seed `best.pt`）。

输出：
  - 每个 `<name>/<split>_s<seed>/` 产出与 `ctr_rm_v3.py` 同构的 `best.pt`、`scores.npz`、`all_unit_scores.npy`、
    `gen_scores.json`、`settings.json`、`metrics.jsonl`、`done.json`，外加 `margins.json` 诊断文件；
  - 供 `eval/eval_v32.py` 按预注册协议（`eval/PREREGISTRATION.md`）跑门禁检验。

与其他模块的关系：
  - 依赖 `ctr_rm_v3.py`（模型/数据/投影/折切分）、`eval/v3common.py`、`eval/v32common.py`（分层标签与 `sigma0` 读取）；
  - 训练入口见 `train/train_ctr_rm_v3_2.py`，支持 `--sigma0-only` 与正式训练两种模式。

CTR RM v3.2 E1 training: V4-Bounded (bounded clean>garbled margin + real-pair differential anchor + area belt).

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
  python ctr_rm_v32.py --sigma0-only --exp tmp/output/<ts>_ctr_rm_v32_e1 --sigma0-json <exp>/sigma0.json \
      --ctrl-exp tmp/output/20261201_235007_ctr_rm_v31_rehearsal
  # 2) train one m
  python ctr_rm_v32.py --exp <exp> --name M02 --m 0.2 --sigma0-json <exp>/sigma0.json \
      --anchor-exp tmp/output/20261201_235007_ctr_rm_v31_rehearsal --anchor-name V2 \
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

import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.eval import v3common as C
from code.reward.ctr.eval import v32common as W
from code.reward.ctr.model import ctr_rm_v3 as V3

LEVELS = W.LEVELS
DEFAULT_CTRL = str(C.REPO / "tmp/output/20261201_235007_ctr_rm_v31_rehearsal")


# ------------------------------------------------------------------ data
def index_gen(data):
    """(src, pair-key) -> variant -> item, reusing the items CTRDataV3 already loaded (no second npz read)."""
    by = collections.defaultdict(dict)
    for it in data.gen["items"]:
        by[(it["src"], it["key"].rsplit("|", 1)[0])][it["variant"]] = it
    return by


def build_pools(data):
    """Flat (clean, other) pair lists for the garbled / area terms + the stratum name of every pair.

    Stratum = area layer x source generator. Pools are NOT split-filtered here; the per-split mask is applied in
    `run_one`, because the tensor packs are built once for the whole run.
    """
    by = index_gen(data)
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
    """提取 `garble` 与 `area` 池中全部 `(area_level, gen_tag)` 分层键并按字典序排序。"""
    return sorted({s for kind in pools.values() for s in kind["strat"]})


def split_strata(data, pools, kind, strata, split, date_filter):
    """(allowed global pair indices, stratum ids of those pairs, per-stratum index arrays into `allowed`)."""
    ids = np.array([strata.index(s) for s in pools[kind]["strat"]], np.int64)
    keep = np.array(V3.gen_train_mask(data, split, pools[kind]["pairs"], date_filter), bool)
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


def hard_weights(model, GC, GG, allowed, s0, m, boost, dev, bs=512):
    """1 + boost for the pairs that still violate the margin (G > -m·σ0); rescored once per epoch."""
    model.eval()
    out = np.zeros(len(allowed), np.float64)
    with torch.no_grad():
        for i in range(0, len(allowed), bs):
            idx = torch.from_numpy(allowed[i:i + bs]).to(dev)
            lg = model.score(*[x[idx] for x in GG]) - model.score(*[x[idx] for x in GC])
            out[i:i + len(idx)] = (lg / s0).cpu().numpy()
    model.train()
    return 1.0 + boost * (out > -m), out


# ------------------------------------------------------------------ checkpoints
def load_net(path, dev):
    """从 v3/v3.2 `best.pt` 复原 `CTRRewardModelV3`（eval 模式并移至 `dev`），返回 `(model, ckpt_dict)`。"""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = V3.CTRRewardModelV3(ck["struct_dim"], text_mode=ck["text_mode"], t_clip=ck.get("t_clip", False))
    model.load_state_dict(ck["model"])
    return model.eval().to(dev), ck


def anchor_ckpt(exp, name, split, seed):
    """定位冻结对照/锚定模型 `best.pt`（优先同 seed，缺失时回退 seed 42）。"""
    for sd in (seed, 42):
        p = Path(exp) / "runs" / name / f"{split}_s{sd}" / "best.pt"
        if p.is_file():
            return p
    raise SystemExit(f"[anchor] no checkpoint under {exp}/runs/{name}/{split}_s<seed>/best.pt")


# ------------------------------------------------------------------ sigma0
def base_plan_groups(data):
    """case -> indices in data.gen['items'] of the 4 RL plans of gen_textabl/base (variant 'orig')."""
    g = collections.defaultdict(list)
    for i, it in enumerate(data.gen["items"]):
        if it["src"] != "gen_textabl" or it["variant"] != "orig":
            continue
        if str(it["key"]).split("|")[0] != "base":
            continue
        g[it["case"]].append(i)
    return g


def compute_sigma0(data, ctrl_exp, split, seeds, dev):
    """sigma0 of one split = mean over that split's *training* cases of the within-case SD of the 4 plans under
    the seed-mean V0 (=I0) model of that split. No generated guard item and no candidate score enters."""
    groups = base_plan_groups(data)
    cases = [(c, ix) for c, ix in groups.items()
             if len(ix) >= 2 and data.u_fold[data.gen["items"][ix[0]]["uid"]] != split[1:]]
    nets = [load_net(anchor_ckpt(ctrl_exp, "V0", split, sd), dev)[0] for sd in seeds]
    sds = []
    for c, ix in cases:
        tens = data.gen_tensors([data.gen["items"][i] for i in ix])
        s = np.mean([W.net_scores(net, tens) for net in nets], 0)
        sds.append(float(np.std(s, ddof=1)))
    return (float(np.mean(sds)) if sds else float("nan")), len(sds)

