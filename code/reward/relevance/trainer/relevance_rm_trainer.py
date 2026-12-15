"""CLIP-L/14 相关性微调（Relevance RM）的 HF-shaped 训练器、多任务 Loss 与评估可视化模块。

核心作用：
  提供相关性 RM 的完整训练、验证、阈值校准（4 档分类）、指标计算、模型存取与出图逻辑。
  刻意不继承 ``transformers.Trainer``，因为被优化对象是 ``(CLIPModel + CarouselFusion + 可学习 log_tau)``
  三件套组合，且评估/推理管线依赖自定义 ``best.pt`` checkpoint 字典结构。

输入：
  - 训练/校准/验证数据集：``code/reward/relevance/data/dataset.py`` 产出的 ``GroupDataset`` + ``collate``，
    每批包含 ``images [B, N_img, 3, H, W]``、``image_mask [B, N_img]``、``queries``（``B x Nq`` 字符串）、
    ``labels [B, Nq]``、``scores [B, Nq]``、``qmask [B, Nq]``、``l2``、``campaign_id``（全坏图批为 ``None``）。
  - 模型与超参：``build_model`` 返回的 ``(model, processor, fusion)``、可学习标量 ``log_tau`` 与 ``TrainingArguments``。

输出：
  - 磁盘产物（写入 ``args.output_dir``）：``train_log.txt``、最优模型 ``best.pt``（含 ``model``/``fusion``/``tau``/``metrics``）、
    ``predictions.csv``、``metrics.json``、混淆矩阵 / pairwise 一致性 / 分数分布 PNG。
  - ``Trainer.train()`` 返回最优 epoch 的 ``(select_metric_value, metrics_dict, val_rows)``。

与其他模块的关系：
  - 由 ``code/reward/relevance/train/train_relevance_rm.py`` 构造 ``TrainingArguments`` 与 ``Trainer`` 并驱动训练。
  - 依赖 ``code/reward/relevance/data/dataset.py`` 的 ``LEVELS`` / ``ID_TO_LABEL`` 与 batch 契约，以及
    ``code/reward/relevance/model/relevance_rm.py`` 的 ``CarouselFusion``（其中 ``mode="max"`` 在本文件 ``forward_scores`` 中直算）。
  - 保存的 ``best.pt`` 被 ``code/reward/relevance/inference/scorer.py`` 加载用于推理与 agent relevance gate，
    也被 ``code/reward/relevance/eval/plot_finetune_results.py`` 读取分析。
  - 重要变更说明：训练循环已修改为空 batch（``batch is None``）不参与梯度累积（按有效步 ``n_steps`` 计数 +
    epoch 末尾 ``pending_grads`` flush），数值行为与早期未修该 bug 的历史 run 不可逐位比较。
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from code.reward.relevance.data.dataset import ID_TO_LABEL, LEVELS

PLOT_LEVELS = ["irrelevant", "low", "medium", "high"]


def _text_inputs(processor, queries, device):
    flat = [q for group in queries for q in group]
    inp = processor(text=flat, return_tensors="pt", padding=True,
                    truncation=True, max_length=64)
    return {k: v.to(device) for k, v in inp.items()}


def current_tau(log_tau):
    """将可学习对数温度 ``log_tau`` 钳位到 ``[log(0.02), log(1.0)]`` 后取指数返回正温度 ``tau``。

    防止训练早期温度坍缩到 0 导致 sigmoid 梯度饱和，或发散过大导致分数失去区分度。
    """
    # Keep the learnable temperature in a numerically sane range.
    return log_tau.clamp(min=math.log(0.02), max=math.log(1.0)).exp()


def forward_scores(model, processor, batch, device, tau, fusion):
    """执行一次双塔前向 + 多图融合 + 温度缩放 sigmoid，输出余弦分与相关性预测分。

    形状链路：
      - ``images [B, N, 3, H, W]`` 展平为 ``[B*N, 3, H, W]`` 过 CLIP 视觉塔 -> L2 归一化 -> ``img [B, N, D]``；
      - ``queries``（``B x Nq``）展平编码过 CLIP 文本塔 -> L2 归一化 -> ``txt [B, Nq, D]``；
      - 若 ``fusion.mode == "max"``，直接算 ``einsum("bqd,bnd->bqn")``，无效图位置填 ``-1.0`` 后取 ``max(-1)``；
        否则交给 ``fusion(txt, img, image_mask)`` 得到 ``max_cos [B, Nq]``；
      - 同时用 ``image_mask`` 算一份 L2 归一化的均值图向量 ``c_mean [B, D]`` 供 ``hard_negative_loss`` 使用；
      - 最终预测分 ``score = sigmoid(max_cos / tau)``，形状 ``[B, Nq]``。

    参数：
      model: CLIPModel（或其 PEFT LoRA 包装）。
      processor: CLIPProcessor，用于动态 tokenize 当前 batch 的全部 query。
      batch (dict): ``collate`` 产出的非空 batch 字典。
      device (str | torch.device): 计算设备。
      tau (Tensor): 当前正温度标量（来自 ``current_tau(log_tau)``）。
      fusion (CarouselFusion): 多图融合模块。

    返回：
      tuple[Tensor, Tensor, dict]: ``(max_cos [B, Nq], score [B, Nq], {"q": txt [B, Nq, D], "c_mean": [B, D]})``。
    """
    images = batch["images"].to(device, non_blocking=True)
    image_mask = batch["image_mask"].to(device)
    b, n, c, h, w = images.shape
    # 图像和文本都在 float32 下做 L2 归一化（即使外层开了 bf16 autocast），保证余弦相似度精度稳定。
    img = model.get_image_features(pixel_values=images.view(b * n, c, h, w))
    img = F.normalize(img.float(), dim=-1).view(b, n, -1)
    text = _text_inputs(processor, batch["queries"], device)
    txt = model.get_text_features(**text)
    q = txt.size(0) // b
    txt = F.normalize(txt.float(), dim=-1).view(b, q, -1)
    if fusion.mode == "max":
        # max 模式不经过 CarouselFusion.forward，直接在余弦矩阵上屏蔽 padding 图（填 -1.0，单位向量余弦下界）后取 max。
        cos = torch.einsum("bqd,bnd->bqn", txt, img)
        cos = cos.masked_fill(~image_mask[:, None, :], -1.0)
        max_cos = cos.max(dim=-1).values
    else:
        max_cos = fusion(txt, img, image_mask)
    # 额外计算与 fusion 模式无关的 mean-pooled 图特征，确保 in-batch hard negative loss 在各 fusion 消融间口径一致。
    m = image_mask.float().unsqueeze(-1)
    c_mean = F.normalize((img * m).sum(1) / m.sum(1).clamp(min=1.0), dim=-1)
    score = torch.sigmoid(max_cos / tau)
    return max_cos, score, {"q": txt, "c_mean": c_mean}


def hard_negative_loss(aux, batch, args):
    """计算 batch 内同二级类目（``l2``）但不同 ``campaign_id`` 的难负样本 margin-ranking loss。

    使用 ``aux["c_mean"]``（而非各模式专属的 fusion 输出）确保不同 fusion 变体间可比：
    对每个样本的每个 query，在同 l2 且不同 campaign 的其他 carousel 中取相似度最高的最难负样本
    ``neg``，施加 ``softplus(neg - pos + hard_margin)`` 惩罚。若当前 batch 内无合法难负对则返回 0。

    参数：
      aux (dict): ``forward_scores`` 返回的 ``{"q": [B, Nq, D], "c_mean": [B, D]}``。
      batch (dict): 含 ``l2`` 与 ``campaign_id`` 元信息的 batch 字典。
      args (TrainingArguments): 读取 ``hard_margin``。

    返回：
      Tensor: 标量难负样本 loss。
    """
    q = aux["q"]                       # (b, nq, d), L2-normalized
    c = aux["c_mean"]                  # (b, d), L2-normalized mean image emb
    b, nq, d = q.shape
    # S[i, k, j] = 第 i 个 carousel 的第 k 条 query 与第 j 个 carousel 均值图向量的余弦相似度。
    S = torch.einsum("bqd,jd->bqj", q, c)
    l2 = batch.get("l2") or [""] * b
    camp = batch.get("campaign_id") or [""] * b
    # 构造 [B, B] 合法难负掩码：同非空 l2 且不同 campaign（避免把同计划相似素材误当负样本）。
    valid = torch.zeros(b, b, dtype=torch.bool, device=q.device)
    for i in range(b):
        for j in range(b):
            if i != j and l2[i] and l2[i] == l2[j] and camp[i] != camp[j]:
                valid[i, j] = True
    rows = valid.any(dim=1)
    if not rows.any():
        return q.new_zeros(())
    idx = torch.arange(b, device=q.device)
    pos = S[idx, :, idx]               # (b, nq)
    # 非难负列填 -1e4 后取 max，挑出每条 query 的最难负样本（hardest negative mining）。
    neg = S.masked_fill(~valid[:, None, :], -1e4).max(dim=-1).values
    return F.softplus(neg[rows] - pos[rows] + args.hard_margin).mean()


def compute_loss(score, max_cos, batch, args, aux=None):
    """计算相关性 RM 的四项联合损失：``L = L_reg + λ_pair·L_pair + λ_list·L_list + λ_hard·L_hard``。

    各分项含义与形状约定（所有计算都在 ``[B, Nq]`` 上按 ``qmask`` 屏蔽 padding query）：
      - ``reg``      : Smooth L1 (Huber) 回归损失，拟合细粒度真值分 ``y``。
      - ``pair``     : 同一 carousel 内、真值差 ``y_i - y_j > pair_margin`` 的有效序对上的加权
                       logistic pairwise loss，权重为真值差 ``dy``（可选再乘 focal 权重集中惩罚排反难对）。
      - ``list_loss``: 同一 carousel 内 query 分布的 listwise KL 散度 ``KL(softmax(y/T) || softmax(s/T))``。
      - ``hard``     : ``lambda_hard > 0`` 时调用 ``hard_negative_loss``。

    参数：
      score (Tensor): 预测概率分 ``[B, Nq]``（float32）。
      max_cos (Tensor): 融合余弦分 ``[B, Nq]``（保留签名供自定义 loss 扩展）。
      batch (dict): 含 ``scores [B, Nq]``、``qmask [B, Nq]`` 及 ``l2``/``campaign_id``。
      args (TrainingArguments): 损失权重与超参。
      aux (dict | None): ``forward_scores`` 返回的辅助特征，用于 ``hard_negative_loss``。

    返回：
      tuple[Tensor, ...]: ``(total_loss, reg_det, pair_det, list_det, hard_det)``。
    """
    y = batch["scores"].to(score.device)
    qmask = batch["qmask"].to(score.device)
    # 1) 点粒度回归项：只在真实 query 位置（qmask=True）计算 Huber 损失。
    reg = F.smooth_l1_loss(score[qmask], y[qmask], beta=args.huber_delta)
    # 2) carousel 内 pairwise 排序项：构造 [B, Nq, Nq] 序对差值矩阵，仅保留两端均有效且
    #    真值分差超过 pair_margin 的有序对 (i, j)，并以 dy 加权（跨档位差距越大权重越高）。
    dy = y[:, :, None] - y[:, None, :]
    valid = (dy > args.pair_margin) & qmask[:, :, None] & qmask[:, None, :]
    ds = score[:, :, None] - score[:, None, :]
    pair = -F.logsigmoid(ds / args.pair_tau)
    if args.hard_pair_gamma > 0:
        # Focal 风格难对加权：排反或接近平局的对 (1 - sigmoid) 更大；用 no_grad 截断权重梯度，
        # 避免模型通过扭曲权重系数而非拉大 ds 来降 loss。
        with torch.no_grad():
            hard_w = (1.0 - torch.sigmoid(ds / args.pair_tau)).clamp_min(0.0) ** args.hard_pair_gamma
        pair = pair * hard_w
    w = dy.clamp(min=0) * valid
    pair = (pair * w).sum() / w.sum().clamp(min=1e-6)
    # 3) carousel 内 listwise KL 项：padding 位填有限大负数 -1e9（不能用 -inf，否则 tgt=0 与
    #    logp=-inf 相乘产生 NaN），并对 tgt 做 clamp_min(1e-9) 防止 log(0)。
    mask_fill = -1e9
    tgt = torch.softmax(y.masked_fill(~qmask, mask_fill) / args.list_tau, dim=-1)
    logp = torch.log_softmax(score.masked_fill(~qmask, mask_fill) / args.list_tau, dim=-1)
    kl = (tgt * (torch.log(tgt.clamp_min(1e-9)) - logp)).sum(-1)
    list_loss = kl[qmask.any(dim=-1)].mean()
    hard = score.new_zeros(())
    if args.lambda_hard > 0 and aux is not None:
        hard = hard_negative_loss(aux, batch, args)
    total = (reg + args.lambda_pair * pair + args.lambda_list * list_loss
             + args.lambda_hard * hard)
    return total, reg.detach(), pair.detach(), list_loss.detach(), hard.detach()


_DEFAULT_COMPUTE_LOSS = compute_loss


def assign_levels(scores, thresholds):
    """按升序三元组阈值 ``(t3, t2, t1)`` 将连续相关性分数离散化为 4 档整数标签（0~3）。

    参数：
      scores (np.ndarray): 连续分数数组（通常为 ``max_cos``）。
      thresholds (tuple[float, float, float]): ``(低相关下限 t3, 中相关下限 t2, 高相关下限 t1)``。

    返回：
      np.ndarray: int64 预测档位数组，元素取值 ``0(不相关) / 1(低) / 2(中) / 3(高)``。
    """
    t3, t2, t1 = thresholds
    return np.where(scores >= t1, 3, np.where(scores >= t2, 2,
                    np.where(scores >= t3, 1, 0))).astype(np.int64)


def fit_thresholds(scores, labels, n_quantiles=19):
    """在分位数候选网格上暴力搜索最优 3 个单调阈值，最大化 4 档分类准确率。

    参数：
      scores (np.ndarray): 校准集连续分数 ``[N]``。
      labels (np.ndarray): 校准集真实档位 ``[N]``（0~3）。
      n_quantiles (int): 在 ``[0.05, 0.95]`` 分位区间采样的候选点数。

    返回：
      tuple[tuple[float, float, float], float]: ``((t3, t2, t1), best_accuracy)``。
    """
    qs = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, n_quantiles)))
    if len(qs) < 4:
        # Degenerate calibration set; fall back to evenly spaced thresholds.
        qs = np.linspace(float(scores.min()), float(scores.max()), 4)
    best = None
    for i in range(len(qs)):
        for j in range(i + 1, len(qs)):
            for k in range(j + 1, len(qs)):
                pred = assign_levels(scores, (qs[i], qs[j], qs[k]))
                acc = float((pred == labels).mean())
                if best is None or acc > best[0]:
                    best = (acc, (qs[i], qs[j], qs[k]))
    return best[1], best[0]


@torch.no_grad()
def collect_scores(model, processor, loader, device, tau, fusion):
    """在 eval 模式下遍历整个 DataLoader，收集每条有效 (carousel, query) 的余弦分与真值元信息。

    自动跳过 ``batch is None`` 的全坏图批次，并按 ``qmask`` 还原真实 query 条数。

    返回：
      list[dict]: 每条记录含 ``carousel_id``/``query``/``gt_label``/``gt_level``/``gt_score``/``max_cos``/``n_images``。
    """
    model.eval()
    fusion.eval()
    rows = []
    for batch in loader:
        if batch is None:
            continue
        max_cos, _, _ = forward_scores(model, processor, batch, device, tau, fusion)
        max_cos = max_cos.detach().cpu()
        labels = batch["labels"].cpu()
        scores = batch["scores"].cpu()
        for b, cid in enumerate(batch["carousel_id"]):
            n = int(batch["qmask"][b].sum())
            n_images = int(batch["image_mask"][b].sum())
            for j in range(n):
                rows.append({
                    "carousel_id": cid,
                    "query": batch["queries"][b][j],
                    "gt_label": ID_TO_LABEL[int(labels[b, j])],
                    "gt_level": int(labels[b, j]),
                    "gt_score": float(scores[b, j]),
                    "max_cos": float(max_cos[b, j]),
                    "n_images": n_images,
                })
    return rows


def cv_predict(rows, n_splits=5, seed=42):
    """按 ``carousel_id`` 做 K 折交叉验证，输出每条样本的折外（OOF）4 档预测标签。

    按 carousel 切分而非按 query 切分，避免同一广告素材的 query 同时出现在阈值拟合集与验证折中。

    返回：
      np.ndarray: 形状 ``[len(rows)]`` 的 int64 折外预测档位数组。
    """
    cids = np.array(sorted({r["carousel_id"] for r in rows}))
    rng = np.random.RandomState(seed)
    rng.shuffle(cids)
    folds = np.array_split(cids, n_splits)
    idx_by_cid = defaultdict(list)
    for i, r in enumerate(rows):
        idx_by_cid[r["carousel_id"]].append(i)
    preds = np.zeros(len(rows), dtype=np.int64)
    cos = np.array([r["max_cos"] for r in rows])
    lev = np.array([r["gt_level"] for r in rows])
    for k in range(n_splits):
        val_cids = set(folds[k].tolist())
        val_idx = [i for c in folds[k] for i in idx_by_cid[c]]
        cal_idx = [i for c in cids if c not in val_cids for i in idx_by_cid[c]]
        thr, _ = fit_thresholds(cos[cal_idx] if cal_idx else cos,
                                lev[cal_idx] if cal_idx else lev)
        if val_idx:
            preds[val_idx] = assign_levels(cos[val_idx], thr)
    return preds


def cv_accuracy(rows, n_splits=5, seed=42):
    """计算按 carousel 切分的 K 折 OOF 4 档分类准确率。"""
    preds = cv_predict(rows, n_splits=n_splits, seed=seed)
    lev = np.array([r["gt_level"] for r in rows])
    return float((preds == lev).mean())


def metrics_from_rows(rows, thresholds):
    """基于收集的打分记录与校准阈值，汇总分类指标（原阈值 + 5 折 CV）与 carousel 内 pairwise 排序一致性。

    参数：
      rows (list[dict]): ``collect_scores`` 的输出。
      thresholds (tuple[float, float, float]): 由独立校准集拟合的三元组阈值。

    返回：
      dict: 含 ``accuracy``/``accuracy_cv``/``macro_f1``/``macro_f1_cv``/``confusion_matrix``/``pairwise``/``predictions``。
    """
    preds = assign_levels(np.array([r["max_cos"] for r in rows]), thresholds)
    labels = np.array([r["gt_level"] for r in rows])
    cm = np.zeros((4, 4), dtype=np.int64)
    for y, p in zip(labels, preds):
        cm[y, p] += 1
    acc = float((labels == preds).mean())
    oof = cv_predict(rows)
    cm_cv = np.zeros((4, 4), dtype=np.int64)
    for y, p in zip(labels, oof):
        cm_cv[y, p] += 1
    per_cv = {}
    for i, name in enumerate(LEVELS):
        tp = int(cm_cv[i, i]); fn = int(cm_cv[i].sum() - tp); fp = int(cm_cv[:, i].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_cv[name] = {"precision": prec, "recall": rec, "f1": f1,
                        "support": int(cm_cv[i].sum())}
    macro_f1_cv = float(np.mean([v["f1"] for v in per_cv.values()]))
    per = {}
    for i, name in enumerate(LEVELS):
        tp = int(cm[i, i]); fn = int(cm[i].sum() - tp); fp = int(cm[:, i].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[name] = {"precision": prec, "recall": rec, "f1": f1, "support": int(cm[i].sum())}
    macro_f1 = float(np.mean([v["f1"] for v in per.values()]))

    by_car = defaultdict(lambda: defaultdict(list))
    for r, p in zip(rows, preds):
        by_car[r["carousel_id"]][r["gt_level"]].append(r["max_cos"])
    wins = np.zeros((4, 4)); ties = np.zeros((4, 4)); total = np.zeros((4, 4), dtype=np.int64)
    for cid, buckets in by_car.items():
        for a in range(4):
            for b in range(a):
                sa = np.array(buckets.get(a, [])); sb = np.array(buckets.get(b, []))
                if not len(sa) or not len(sb):
                    continue
                wins[a, b] += float((sa[:, None] > sb[None, :]).sum())
                ties[a, b] += float(np.isclose(sa[:, None], sb[None, :], atol=1e-9).sum())
                total[a, b] += int(sa.size * sb.size)
    pair_mat = np.full((4, 4), np.nan)
    for a in range(4):
        pair_mat[a, a] = 1.0
        for b in range(a):
            if total[a, b]:
                pair_mat[a, b] = pair_mat[b, a] = (wins[a, b] + 0.5 * ties[a, b]) / total[a, b]
    overall_pair = (wins.sum() + 0.5 * ties.sum()) / max(1, total.sum())
    by_gap = {}
    for gap in (1, 2, 3):
        w = sum(wins[a, b] for a in range(4) for b in range(a) if a - b == gap)
        t = sum(ties[a, b] for a in range(4) for b in range(a) if a - b == gap)
        n = sum(total[a, b] for a in range(4) for b in range(a) if a - b == gap)
        by_gap[gap] = {"accuracy": float((w + 0.5 * t) / n) if n else 0.0,
                       "n": int(n), "ties": int(t)}
    by_pair = {}
    for a in range(4):
        for b in range(a):
            if total[a, b]:
                by_pair[f"{LEVELS[a]}>{LEVELS[b]}"] = {
                    "accuracy": float((wins[a, b] + 0.5 * ties[a, b]) / total[a, b]),
                    "n": int(total[a, b]), "ties": int(ties[a, b])}
    return {
        "accuracy": acc, "accuracy_cv": float((oof == labels).mean()),
        "macro_f1": macro_f1, "macro_f1_cv": macro_f1_cv,
        "per_class": per, "per_class_cv": per_cv,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_cv": cm_cv.tolist(),
        "pairwise": {"overall_accuracy": float(overall_pair),
                     "matrix": [[None if math.isnan(x) else x for x in row]
                                for row in pair_mat.tolist()],
                     "counts": total.tolist(), "by_gap": by_gap, "by_level_pair": by_pair},
        "predictions": preds,
    }


def plot_confusion(cm, path):
    """绘制按行归一化的 4x4 混淆矩阵热力图并保存为 PNG（缺少 matplotlib 时安全跳过）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[plot] skipped: {e}", flush=True)
        return
    plt.rcParams["font.family"] = "DejaVu Sans"
    row = cm.sum(axis=1, keepdims=True)
    norm = cm / np.maximum(row, 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=220)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(PLOT_LEVELS); ax.set_yticklabels(PLOT_LEVELS)
    ax.set_xlabel("Predicted level"); ax.set_ylabel("GT level")
    ax.set_title("CLIP relevance model: confusion matrix", fontsize=12)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.1%}", ha="center", va="center",
                    fontsize=9, color="white" if norm[i, j] > 0.55 else "#1F2937")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, facecolor="white", bbox_inches="tight"); plt.close(fig)


def plot_pairwise(matrix, counts, path):
    """绘制下三角 4x4 carousel 内 pairwise 排序一致性热力图并保存为 PNG。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[plot] skipped: {e}", flush=True)
        return
    plt.rcParams["font.family"] = "DejaVu Sans"
    mat = np.array([[np.nan if x is None else x for x in row] for row in matrix])
    masked = np.full((4, 4), np.nan)
    for a in range(4):
        for b in range(a):
            masked[a, b] = mat[a, b]
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=220)
    im = ax.imshow(masked, cmap="RdYlGn", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(PLOT_LEVELS, fontsize=10); ax.set_yticklabels(PLOT_LEVELS, fontsize=10)
    ax.set_title("Within-carousel ranking consistency (higher is better)", fontsize=12, pad=10)
    for i in range(4):
        for j in range(i):
            if mat[i, j] is None or np.isnan(mat[i, j]):
                continue
            ax.text(j, i, f"{mat[i, j]:.3f}\n(n={counts[i][j]})",
                    ha="center", va="center", fontsize=8,
                    color="white" if mat[i, j] < 0.7 else "#1F2937")
    ax.set_xlabel("GT level (lower)", fontsize=11)
    ax.set_ylabel("GT level (higher)", fontsize=11)
    ax.text(0.5, -0.18, "cell = P(score_row > score_col), ties = 0.5",
            transform=ax.transAxes, ha="center", fontsize=8, color="#666666")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, facecolor="white", bbox_inches="tight"); plt.close(fig)


def plot_scores(rows, path):
    """按 4 个真实相关性档位绘制 ``max_cos`` 箱线图并保存为 PNG。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[plot] skipped: {e}", flush=True)
        return
    plt.rcParams["font.family"] = "DejaVu Sans"
    data = [[r["max_cos"] for r in rows if r["gt_level"] == i] for i in range(4)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=220)
    bp = ax.boxplot(data, labels=PLOT_LEVELS, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], ["#E8A6B8", "#F3C08A", "#8FD0A8", "#9DB8E8"]):
        patch.set_facecolor(color); patch.set_alpha(0.85)
    ax.set_ylabel("max CLIP cosine", fontsize=10)
    ax.set_title("Score distribution by GT level", fontsize=12)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(path, facecolor="white", bbox_inches="tight"); plt.close(fig)


def save_predictions(rows, preds, path, tau=0.07):
    """将验证集逐条预测结果（含 ``sigmoid(max_cos / tau)`` 概率分与预测档位）写出为 UTF-8-BOM CSV。"""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["carousel_id", "query", "gt_label", "gt_level",
                                          "gt_score", "max_cos", "n_images", "pred_score",
                                          "pred_label", "pred_level"])
        w.writeheader()
        for r, p in zip(rows, preds):
            try:
                ps = 1.0 / (1.0 + math.exp(-r["max_cos"] / tau))
            except OverflowError:
                ps = 0.0 if r["max_cos"] < 0 else 1.0
            w.writerow({**r, "pred_score": ps,
                        "pred_label": ID_TO_LABEL[int(p)], "pred_level": int(p)})


def safe_plot(fn, *args):
    """安全调用绘图函数，捕获异常并打印日志，防止画图失败中断训练主流程。"""
    try:
        fn(*args)
    except Exception as e:
        print(f"[plot] {getattr(fn, '__name__', fn)} failed: {e}", flush=True)


# ---------------------------------------------------------------- HF-shaped Trainer
@dataclass
class TrainingArguments:
    """相关性 RM 训练与评估超参配置数据类（对齐 HF TrainingArguments 常见字段命名）。

    包含优化器/批大小/梯度累积/bf16 等通用训练字段，以及相关性任务专属的融合模式、
    四项损失权重/超参与选模指标（``select_metric``）。
    注：``num_train_steps``/``warmup``/``eval_steps``/``save_steps``/``fp16`` 为接口兼容保留字段，
    当前 ``Trainer.train()`` 按 epoch 循环并使用固定学习率与 bf16 autocast。
    """
    output_dir: str = "tmp/output/relevance_clip_ft/run"
    per_device_train_batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    num_train_steps: int = 0
    num_train_epochs: int = 2
    warmup: float = 0.0
    logging_steps: int = 20
    eval_steps: int = 0
    save_steps: int = 0
    seed: int = 42
    bf16: bool = False
    fp16: bool = False
    gradient_accumulation_steps: int = 1
    dataloader_num_workers: int = 8
    # Relevance-specific fields
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    mode: str = "lora"
    clip_name: str = "openai/clip-vit-large-patch14"
    fusion: str = "max"
    lambda_pair: float = 0.5
    lambda_list: float = 0.2
    lambda_hard: float = 0.0
    hard_margin: float = 0.05
    hard_pair_gamma: float = 0.0
    pair_margin: float = 0.1
    pair_tau: float = 0.1
    list_tau: float = 0.15
    huber_delta: float = 0.1
    select_metric: str = "pairwise"
    eval_baseline: bool = False
    raw_cli_args: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainerControl:
    """供 ``TrainerCallback`` 钩子读写的控制标志容器。"""
    should_log: bool = False
    should_evaluate: bool = False
    should_save: bool = False


class TrainerCallback:
    """HF 风格的训练生命周期回调基类，子类可按需覆写对应钩子。"""
    def on_train_begin(self, args: TrainingArguments, state: dict, control: TrainerControl, **kwargs):
        """训练循环开始前触发（baseline 评估之前）。"""
        pass

    def on_step_end(self, args: TrainingArguments, state: dict, control: TrainerControl, **kwargs):
        """每个非空有效训练步完成后触发。"""
        pass

    def on_evaluate(self, args: TrainingArguments, state: dict, control: TrainerControl, metrics=None, **kwargs):
        """每次 ``Trainer.evaluate()`` 计算完指标后触发。"""
        pass

    def on_save(self, args: TrainingArguments, state: dict, control: TrainerControl, **kwargs):
        """每次 ``Trainer.save_model()`` 写出最优模型后触发。"""
        pass

    def on_train_end(self, args: TrainingArguments, state: dict, control: TrainerControl, **kwargs):
        """整个训练流程结束前触发。"""
        pass


class Trainer:
    """相关性 RM（CLIP + CarouselFusion + log_tau）的训练、校准评估与模型存取管理器。

    核心职责：
      - 将 ``model`` 可训练参数、``fusion`` 参数与标量 ``log_tau`` 合并送入同一个 AdamW 优化器；
      - 按 epoch 训练（支持 bf16 autocast、梯度累积与 1.0 范数裁剪），并保证空 batch 不污染梯度累积周期；
      - 每个 epoch 结束先在独立 ``calib_dataset`` 上拟合 4 档阈值，再在 ``eval_dataset`` 上算分类与
        pairwise 指标，按 ``select_metric`` 择优持久化 ``best.pt`` 及全套诊断图表。
    """

    def __init__(
        self,
        model: Any,
        args: TrainingArguments,
        train_dataset: Any = None,
        eval_dataset: Any = None,
        data_collator: Callable | None = None,
        compute_loss: Callable | None = None,
        compute_metrics: Callable | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        lr_scheduler: Any = None,
        *,
        processor: Any = None,
        fusion: Any = None,
        log_tau: torch.nn.Parameter | None = None,
        calib_dataset: Any = None,
    ):
        """初始化训练器并组装待优化参数组与 AdamW 优化器。"""
        self.model = model
        self.args = args
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.calib_dataset = calib_dataset
        self.data_collator = data_collator
        self._compute_loss_fn = compute_loss or _DEFAULT_COMPUTE_LOSS
        self.compute_metrics = compute_metrics
        self.callbacks = list(callbacks or [])
        self.processor = processor
        self.fusion = fusion
        self.log_tau = log_tau
        self.lr_scheduler = lr_scheduler
        self.control = TrainerControl()
        self.state: dict[str, Any] = {"epoch": 0, "global_step": 0, "best_metric": None}
        self._best = None
        self._last_rows = None
        self._last_metrics = None

        # 待优化参数统一包含三部分：CLIP 可训练权重（LoRA 或全量）、多图融合头权重、可学习温度 log_tau，
        # 共享同一组 lr / weight_decay 和梯度裁剪范数上限。
        self.params = (
            [p for p in self.model.parameters() if p.requires_grad]
            + (list(self.fusion.parameters()) if self.fusion is not None else [])
            + ([self.log_tau] if self.log_tau is not None else [])
        )
        self.optimizer = optimizer or torch.optim.AdamW(
            self.params, lr=args.learning_rate, weight_decay=args.weight_decay
        )
        os.makedirs(args.output_dir, exist_ok=True)
        self.log_path = os.path.join(args.output_dir, "train_log.txt")

    def log(self, logs: dict[str, Any] | str):
        """将日志同时输出到标准输出并追加写入 ``train_log.txt``。"""
        if isinstance(logs, str):
            msg = logs
        else:
            msg = json.dumps(logs, ensure_ascii=False)
        print(msg, flush=True)
        with open(self.log_path, "a") as f:
            f.write(msg + "\n")

    def _make_loader(self, dataset, shuffle: bool, drop_last: bool = False):
        pw = self.args.dataloader_num_workers > 0
        return DataLoader(
            dataset,
            batch_size=self.args.per_device_train_batch_size,
            shuffle=shuffle,
            num_workers=self.args.dataloader_num_workers,
            collate_fn=self.data_collator,
            pin_memory=True,
            drop_last=drop_last,
            persistent_workers=pw,
            prefetch_factor=4 if pw else None,
        )

    def _eval_all(self, eval_dataset=None):
        ds = eval_dataset if eval_dataset is not None else self.eval_dataset
        calib_ds = self.calib_dataset
        val_loader = self._make_loader(ds, shuffle=False)
        calib_loader = self._make_loader(calib_ds, shuffle=False) if calib_ds is not None else val_loader
        tau = current_tau(self.log_tau).detach()
        calib_rows = collect_scores(self.model, self.processor, calib_loader, self.args.device, tau, self.fusion)
        calib_cos = np.array([r["max_cos"] for r in calib_rows])
        calib_y = np.array([r["gt_level"] for r in calib_rows])
        thr, thr_acc = fit_thresholds(calib_cos, calib_y)
        val_rows = collect_scores(self.model, self.processor, val_loader, self.args.device, tau, self.fusion)
        m = metrics_from_rows(val_rows, thr)
        m["thresholds"] = [float(x) for x in thr]
        m["tau"] = float(tau)
        m["calib_threshold_accuracy"] = float(thr_acc)
        mc = metrics_from_rows(calib_rows, thr)
        m["calib_pairwise"] = mc["pairwise"]["overall_accuracy"]
        m["calib_accuracy"] = mc["accuracy"]
        return m, val_rows

    def _persist_eval(self, tag: str, m: dict, rows: list[dict]):
        run_dir = self.args.output_dir
        save_predictions(rows, m["predictions"], os.path.join(run_dir, f"{tag}_predictions.csv"),
                         tau=float(current_tau(self.log_tau)))
        with open(os.path.join(run_dir, f"{tag}_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in m.items() if k != "predictions"}, f, ensure_ascii=False, indent=2)
        safe_plot(plot_confusion, np.array(m["confusion_matrix"]),
                  os.path.join(run_dir, f"{tag}_confusion_matrix.png"))
        safe_plot(plot_confusion, np.array(m["confusion_matrix_cv"]),
                  os.path.join(run_dir, f"{tag}_confusion_matrix_cv.png"))
        safe_plot(plot_pairwise, m["pairwise"]["matrix"], m["pairwise"]["counts"],
                  os.path.join(run_dir, f"{tag}_pairwise_consistency.png"))
        safe_plot(plot_scores, rows, os.path.join(run_dir, f"{tag}_score_by_level.png"))

    def evaluate(self, eval_dataset=None) -> dict:
        """在 ``calib_dataset`` 拟合阈值并在 ``eval_dataset`` 上评估，更新缓存并触发 ``on_evaluate`` 回调。"""
        m, rows = self._eval_all(eval_dataset)
        self._last_metrics = m
        self._last_rows = rows
        for cb in self.callbacks:
            cb.on_evaluate(self.args, self.state, self.control, metrics=m)
        return m

    def predict(self, dataset) -> dict:
        """对给定数据集执行纯推理打分，返回 ``{"rows": [...], "tau": float}``。"""
        loader = self._make_loader(dataset, shuffle=False)
        tau = current_tau(self.log_tau).detach()
        rows = collect_scores(self.model, self.processor, loader, self.args.device, tau, self.fusion)
        return {"rows": rows, "tau": float(tau)}

    def save_model(self, output_dir: str | None = None):
        """保存最优模型 ``best.pt`` 及配套预测 CSV、指标 JSON 与可视化 PNG。

        在 ``lora`` 模式下只保存含 ``"lora_"`` 的轻量 adapter 权重，与推理端 ``scorer.py`` 加载约定对齐。
        """
        run_dir = output_dir or self.args.output_dir
        os.makedirs(run_dir, exist_ok=True)
        args = self.args
        state = self.model.state_dict()
        if args.mode == "lora":
            state = {k: v for k, v in state.items() if "lora_" in k}
        m = self._last_metrics or {}
        rows = self._last_rows or []
        saved_args = args.raw_cli_args if args.raw_cli_args else vars(args)
        torch.save({
            "model": state,
            "fusion": self.fusion.state_dict(),
            "fusion_mode": args.fusion,
            "clip_name": args.clip_name,
            "mode": args.mode,
            "tau": float(current_tau(self.log_tau)),
            "args": saved_args,
            "metrics": m,
        }, os.path.join(run_dir, "best.pt"))
        if rows and "predictions" in m:
            save_predictions(rows, m["predictions"], os.path.join(run_dir, "predictions.csv"),
                             tau=float(current_tau(self.log_tau)))
            with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump({k: v for k, v in m.items() if k != "predictions"}, f, ensure_ascii=False, indent=2)
            safe_plot(plot_confusion, np.array(m["confusion_matrix"]),
                      os.path.join(run_dir, "confusion_matrix.png"))
            safe_plot(plot_confusion, np.array(m["confusion_matrix_cv"]),
                      os.path.join(run_dir, "confusion_matrix_cv.png"))
            safe_plot(plot_pairwise, m["pairwise"]["matrix"], m["pairwise"]["counts"],
                      os.path.join(run_dir, "pairwise_consistency.png"))
            safe_plot(plot_scores, rows, os.path.join(run_dir, "score_by_level.png"))
        for cb in self.callbacks:
            cb.on_save(self.args, self.state, self.control)

    def load_model(self, path: str):
        """从 ``best.pt`` 恢复模型（``strict=False`` 以兼容仅含 LoRA 键的 ckpt）、``fusion`` 与 ``log_tau``。"""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if "model" in ck:
            self.model.load_state_dict(ck["model"], strict=False)
        if "fusion" in ck and self.fusion is not None:
            self.fusion.load_state_dict(ck["fusion"])
        if "tau" in ck and self.log_tau is not None:
            with torch.no_grad():
                self.log_tau.fill_(math.log(max(float(ck["tau"]), 1e-6)))
        return ck

    def save_state(self, path: str | None = None):
        """持久化优化器动量与训练状态字典至 ``trainer_state.pt``。"""
        p = path or os.path.join(self.args.output_dir, "trainer_state.pt")
        torch.save({
            "optimizer": self.optimizer.state_dict(),
            "state": self.state,
        }, p)

    def load_state(self, path: str):
        """从 ``trainer_state.pt`` 恢复优化器与 ``self.state``。"""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if "optimizer" in ck:
            self.optimizer.load_state_dict(ck["optimizer"])
        if "state" in ck:
            self.state.update(ck["state"])

    def train(self, resume_from_checkpoint: str | None = None):
        """运行完整训练与每 epoch 评估选模循环，返回最优 ``(score, metrics, rows)``。

        空 batch 与梯度累积语义（重要，近期已修正，数值行为与历史 run 不可逐位比较）：
          - ``collate`` 在整批图片损坏时返回 ``None``；这类空 batch 直接 ``continue`` 跳过，
            既不前向/反传，也不递增有效步计数 ``n_steps`` 或 ``global_step``。
          - 是否触发 ``optimizer.step()`` 严格依据有效步数 ``n_steps % gradient_accumulation_steps == 0``
            （而非 DataLoader 原始 ``step`` 索引），避免空 batch 刚好落在整除边界时漏更新或提前更新。
          - 用 ``pending_grads`` 追踪是否存在未提交的累积梯度；epoch 末尾若 ``pending_grads`` 为 True
            （有效步数不能整除累积步数），统一补做一次 ``clip_grad_norm_`` + ``step()`` + ``zero_grad()``
            flush，防止尾部梯度泄露到下一个 epoch 或直接丢失。
        """
        if resume_from_checkpoint:
            self.load_model(resume_from_checkpoint)
        args = self.args
        run_dir = args.output_dir
        train_loader = self._make_loader(
            self.train_dataset,
            shuffle=True,
            drop_last=len(self.train_dataset) >= args.per_device_train_batch_size,
        )

        for cb in self.callbacks:
            cb.on_train_begin(args, self.state, self.control)

        if args.eval_baseline:
            m, rows = self._eval_all()
            self._persist_eval("baseline", m, rows)
            self.log(f"[baseline] acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
                     f"pair={m['pairwise']['overall_accuracy']:.4f} thr={m['thresholds']}")
            if args.num_train_epochs <= 0:
                self.log("[done] baseline only")
                for cb in self.callbacks:
                    cb.on_train_end(args, self.state, self.control)
                return self._best

        best = None
        for epoch in range(1, args.num_train_epochs + 1):
            self.state["epoch"] = epoch
            self.model.train()
            self.fusion.train()
            t0 = time.time()
            running = defaultdict(float)
            # n_steps 只统计非空有效 batch；pending_grads 标记当前是否存在尚未 step() 的累积梯度。
            # 注意：空 batch（batch is None）完全不参与梯度累积计数，且 epoch 末尾会 flush 残留梯度；
            # 此行为相对早期按原始 step 计数的版本有数值差异，不能与历史 run 逐位比对。
            n_steps = 0
            pending_grads = False
            for step, batch in enumerate(train_loader):
                if batch is None:
                    continue
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=args.bf16 and args.device.startswith("cuda")):
                    max_cos, score, aux = forward_scores(
                        self.model, self.processor, batch, args.device,
                        current_tau(self.log_tau), self.fusion
                    )
                # loss 始终转回 float32 计算，避免 log_softmax / KL / Huber 在 bf16 下精度损失。
                loss, reg, pair, list_loss, hard_loss = self._compute_loss_fn(
                    score.float(), max_cos.float(), batch, args, aux
                )
                loss = loss / args.gradient_accumulation_steps
                loss.backward()
                n_steps += 1
                pending_grads = True
                if n_steps % args.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.params, 1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    pending_grads = False
                running["loss"] += float(loss) * args.gradient_accumulation_steps
                running["reg"] += float(reg)
                running["pair"] += float(pair)
                running["list"] += float(list_loss)
                running["hard"] += float(hard_loss)
                self.state["global_step"] += 1
                for cb in self.callbacks:
                    cb.on_step_end(args, self.state, self.control)
                if args.logging_steps > 0 and step % args.logging_steps == 0:
                    self.log(f"[train] epoch={epoch} step={step}/{len(train_loader)} "
                             f"loss={running['loss']/max(1,n_steps):.4f} "
                             f"reg={running['reg']/max(1,n_steps):.4f} "
                             f"pair={running['pair']/max(1,n_steps):.4f} "
                             f"list={running['list']/max(1,n_steps):.4f} "
                             f"hard={running['hard']/max(1,n_steps):.4f} "
                             f"({time.time()-t0:.0f}s)")
            # 尾部残留梯度 flush：确保不足一个 gradient_accumulation_steps 的最后几步也能完成更新并清空梯度。
            if pending_grads:
                torch.nn.utils.clip_grad_norm_(self.params, 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
            self.log(f"[train] epoch={epoch} done steps={n_steps} "
                     f"loss={running['loss']/max(1,n_steps):.4f} ({time.time()-t0:.0f}s)")
            m = self.evaluate()
            rows = self._last_rows
            self.log(f"[eval] epoch={epoch} acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
                     f"pair={m['pairwise']['overall_accuracy']:.4f} thr={m['thresholds']}")
            key = m["accuracy"] if args.select_metric == "accuracy" else m["pairwise"]["overall_accuracy"]
            if best is None or key > best[0]:
                best = (key, m, rows)
                self._best = best
                self.state["best_metric"] = key
                self.save_model(run_dir)
                self.log(f"[save] new best {args.select_metric}={key:.4f}")

        if best is None:
            raise SystemExit("no best model")
        self.log(f"[done] best {args.select_metric}={best[0]:.4f} -> {run_dir}")
        for cb in self.callbacks:
            cb.on_train_end(args, self.state, self.control)
        return best
