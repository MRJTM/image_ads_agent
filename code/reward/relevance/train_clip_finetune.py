#!/usr/bin/env python3
"""Fine-tune CLIP-L/14 for query-carousel relevance.

Two modes:
  full : update all CLIP parameters (vision + text towers)
  lora : freeze CLIP and add LoRA adapters to both towers

Loss (from the 11-05 design):
  L = L_reg + λ1·L_pair + λ2·L_list
  L_reg  = Huber(s, y)
  L_pair = -log sigmoid((s_i - s_j)/τ_p) for within-carousel pairs with y_i > y_j + m
  L_list = KL(softmax(y/T) || softmax(s/T)) over the queries of one carousel
  s = sigmoid(cos(query, carousel)/τ), τ learnable

Input data:
  train queries: carousel_query_gen_train.json
  train scores : carousel_query_gen_train_scores.json
  val queries  : carousel_query_gen_res.json
  val scores   : carousel_query_gen_scores.json
  carousels    : carousel_info/carousels.json
  images       : tmp/cache/data/images/{carousel_id}/{i}.jpg (or download at prep time)

Outputs (out-dir/run-name):
  train_log.txt, metrics.json, predictions.csv,
  confusion_matrix.png, pairwise_consistency.png, best.pt / adapter/
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from collections import defaultdict

os.environ.setdefault("HF_HOME", "/mnt/bn/genai-global-apply-ml/zhijie/hf_cache")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

LEVELS = ["不相关", "低相关", "中相关", "高相关"]
LABEL_TO_ID = {name: i for i, name in enumerate(LEVELS)}
ID_TO_LABEL = {i: name for i, name in enumerate(LEVELS)}
FALLBACK_SCORE = {"不相关": 0.0, "低相关": 0.3, "中相关": 0.65, "高相关": 0.9}

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
BASE = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
DEFAULT_TRAIN = os.path.join(BASE, "carousel_query/carousel_query_gen_train.json")
DEFAULT_TRAIN_SCORES = os.path.join(BASE, "carousel_query/carousel_query_gen_train_scores.json")
DEFAULT_VAL = os.path.join(BASE, "carousel_query/carousel_query_gen_res.json")
DEFAULT_VAL_SCORES = os.path.join(BASE, "carousel_query/carousel_query_gen_scores.json")
DEFAULT_CARS = os.path.join(BASE, "carousel_info/carousels.json")
DEFAULT_IMAGES = os.path.join(REPO_ROOT, "tmp/cache/data/images")
CLIP_NAME = "openai/clip-vit-large-patch14"
PLOT_LEVELS = ["irrelevant", "low", "medium", "high"]


# ---------------------------------------------------------------- data
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_query_buckets(path):
    """Return {cid: [(query, label_id, gt_score), ...]}.

    Supports:
      {cid: {"高相关": [...], ...}}
      {cid: [{"query":..., "label":..., "score":...}, ...]}
      {cid: ["q1", "q2", ...]}  (labels/scores looked up separately)
    """
    raw = load_json(path)
    out = {}
    for cid, value in raw.items():
        items = []
        if isinstance(value, dict):
            for label, queries in value.items():
                if label not in LABEL_TO_ID:
                    continue
                for q in queries:
                    items.append((str(q).strip(), LABEL_TO_ID[label], FALLBACK_SCORE[label]))
        elif isinstance(value, list):
            for x in value:
                if isinstance(x, dict):
                    q = str(x.get("query") or x.get("q") or "").strip()
                    label = x.get("label")
                    if isinstance(label, str) and label in LABEL_TO_ID:
                        lid = LABEL_TO_ID[label]
                    else:
                        lid = int(x.get("label_id", 0))
                    score = float(x.get("score", FALLBACK_SCORE[ID_TO_LABEL[lid]]))
                    if q:
                        items.append((q, lid, score))
                else:
                    items.append((str(x).strip(), None, None))
        if items:
            out[str(cid)] = items
    return out


def merge_scores(groups, scores_path):
    """Attach GT scores/labels from the audit scores file when missing."""
    if not scores_path or not os.path.exists(scores_path):
        return groups
    scores = load_json(scores_path)
    for cid, items in groups.items():
        cid_scores = scores.get(cid, {})
        fixed = []
        for q, lid, score in items:
            meta = cid_scores.get(q, {})
            if lid is None:
                label = meta.get("label")
                lid = LABEL_TO_ID.get(label, 0)
            # Prefer the granular score from the audit file; the bucket JSON
            # only encodes the coarse level (0.0 / 0.3 / 0.65 / 0.9).
            if "score" in meta:
                score = float(meta["score"])
            elif score is None:
                score = FALLBACK_SCORE[ID_TO_LABEL[lid]]
            fixed.append((q, int(lid), float(score)))
        groups[cid] = fixed
    return groups


def image_paths_for(cid, cars, image_dir, max_images):
    paths = []
    d = os.path.join(image_dir, str(cid))
    if os.path.isdir(d):
        files = [f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        files.sort(key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else 10**9)
        paths = [os.path.join(d, f) for f in files[:max_images]]
    return paths


def build_groups(query_path, scores_path, cars_path, image_dir, max_images, max_queries,
                 exclude_ids=None, include_ids=None, max_groups=0):
    groups_by_cid = merge_scores(load_query_buckets(query_path), scores_path)
    cars = load_json(cars_path)
    exclude_ids = set(exclude_ids or [])
    include_ids = set(include_ids) if include_ids is not None else None
    groups = []
    skipped_no_img = 0
    skipped_one_level = 0
    for cid, items in groups_by_cid.items():
        if cid in exclude_ids:
            continue
        if include_ids is not None and cid not in include_ids:
            continue
        # dedupe by query, keep first
        seen = set()
        items = [(q, l, s) for q, l, s in items if q and (q not in seen and not seen.add(q))]
        if len({l for _, l, _ in items}) < 2:
            skipped_one_level += 1
            continue
        paths = image_paths_for(cid, cars, image_dir, max_images)
        if not paths:
            skipped_no_img += 1
            continue
        items = items[:max_queries]
        groups.append({
            "carousel_id": cid,
            "queries": [q for q, _, _ in items],
            "labels": [l for _, l, _ in items],
            "scores": [s for _, _, s in items],
            "image_paths": paths,
            "l2": str(cars.get(cid, {}).get("l2_vertical_tag", "")),
            "campaign_id": str(cars.get(cid, {}).get("campaign_id", "")),
        })
        if max_groups and len(groups) >= max_groups:
            break
    print(f"[data] {query_path}: groups={len(groups)} "
          f"skip_no_img={skipped_no_img} skip_one_level={skipped_one_level}", flush=True)
    return groups


# ---------------------------------------------------------------- dataset
class GroupDataset(Dataset):
    def __init__(self, groups, processor, max_images, max_queries):
        self.groups = groups
        self.processor = processor
        self.max_images = max_images
        self.max_queries = max_queries

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        g = self.groups[i]
        images = []
        for p in g["image_paths"][:self.max_images]:
            try:
                images.append(Image.open(p).convert("RGB"))
            except Exception:
                continue
        if not images:
            return None
        pix = self.processor(images=images, return_tensors="pt")["pixel_values"]
        # Keep only the real images; collate pads to the batch max so a batch of
        # single-image carousels does not pay for max_images vision forwards.
        mask = torch.ones(pix.shape[0], dtype=torch.bool)
        q = g["queries"][:self.max_queries]
        labels = g["labels"][:self.max_queries]
        scores = g["scores"][:self.max_queries]
        qmask = torch.zeros(self.max_queries, dtype=torch.bool)
        qmask[:len(q)] = True
        y = torch.zeros(self.max_queries, dtype=torch.float32)
        y[:len(scores)] = torch.tensor(scores, dtype=torch.float32)
        lid = torch.zeros(self.max_queries, dtype=torch.long)
        lid[:len(labels)] = torch.tensor(labels, dtype=torch.long)
        return {
            "carousel_id": g["carousel_id"],
            "queries": q + [""] * (self.max_queries - len(q)),
            "labels": lid,
            "scores": y,
            "qmask": qmask,
            "images": pix,
            "image_mask": mask,
            "l2": g.get("l2", ""),
            "campaign_id": g.get("campaign_id", ""),
        }


def collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    nmax = max(b["images"].shape[0] for b in batch)
    images = []
    image_masks = []
    for b in batch:
        n, c, h, w = b["images"].shape
        if n < nmax:
            pad = torch.zeros(nmax - n, c, h, w, dtype=b["images"].dtype)
            b_img = torch.cat([b["images"], pad], dim=0)
            b_mask = torch.cat([b["image_mask"], torch.zeros(nmax - n, dtype=torch.bool)])
        else:
            b_img, b_mask = b["images"], b["image_mask"]
        images.append(b_img); image_masks.append(b_mask)
    return {
        "carousel_id": [b["carousel_id"] for b in batch],
        "queries": [b["queries"] for b in batch],
        "labels": torch.stack([b["labels"] for b in batch]),
        "scores": torch.stack([b["scores"] for b in batch]),
        "qmask": torch.stack([b["qmask"] for b in batch]),
        "images": torch.stack(images),
        "image_mask": torch.stack(image_masks),
        "l2": [b.get("l2", "") for b in batch],
        "campaign_id": [b.get("campaign_id", "") for b in batch],
    }


# ---------------------------------------------------------------- model
class CarouselFusion(nn.Module):
    """Turn per-image embeddings into a query-conditioned / pooled carousel score.

    max  : late interaction, cos(query, image).max() — no parameters (baseline).
    mean : L2-normalized mean of valid image embeddings, cos(query, mean).
    mlp  : concat(mean, max) -> MLP -> normalize, cos(query, carousel).
    attn : query-conditioned cross-attention over image tokens (1 layer + FFN).
    """

    def __init__(self, mode, dim, hidden=0, dropout=0.1, n_heads=8):
        super().__init__()
        self.mode = mode
        hidden = hidden or dim
        if mode == "mlp":
            self.mlp = nn.Sequential(
                nn.Linear(dim * 2, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, dim))
            self.norm = nn.LayerNorm(dim)
        elif mode == "attn":
            self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
            self.norm1 = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(
                nn.Linear(dim, hidden * 2), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden * 2, dim))
            self.norm2 = nn.LayerNorm(dim)
            self.dropout = nn.Dropout(dropout)

    def forward(self, q, img, image_mask):
        if self.mode == "mean":
            m = image_mask.float().unsqueeze(-1)
            c = (img * m).sum(1) / m.sum(1).clamp(min=1.0)
            c = F.normalize(c, dim=-1)
            return torch.einsum("bqd,bd->bq", q, c)
        if self.mode == "mlp":
            m = image_mask.float().unsqueeze(-1)
            mean = (img * m).sum(1) / m.sum(1).clamp(min=1.0)
            maxv = img.masked_fill(~image_mask.unsqueeze(-1), -1.0).max(1).values
            c = self.norm(self.mlp(torch.cat([mean, maxv], dim=-1)))
            c = F.normalize(c, dim=-1)
            return torch.einsum("bqd,bd->bq", q, c)
        if self.mode == "attn":
            b, nq, d = q.shape
            n = img.size(1)
            q_flat = q.reshape(b * nq, 1, d)
            k_flat = img.unsqueeze(1).expand(b, nq, n, d).reshape(b * nq, n, d)
            pad = ~image_mask.unsqueeze(1).expand(b, nq, n).reshape(b * nq, n)
            attn, _ = self.attn(q_flat, k_flat, k_flat, key_padding_mask=pad,
                                need_weights=False)
            x = self.norm1(q_flat + attn)
            x = self.norm2(x + self.ffn(x))
            c = F.normalize(x.reshape(b, nq, d), dim=-1)
            return (q * c).sum(-1)
        raise ValueError(f"unknown fusion mode: {self.mode}")


def build_model(mode, device, clip_name=CLIP_NAME, lora_r=16, lora_alpha=32, lora_dropout=0.05,
                fusion_mode="max", fusion_hidden=0, fusion_dropout=0.1, fusion_heads=8):
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(clip_name, local_files_only=True)
    processor = CLIPProcessor.from_pretrained(clip_name, local_files_only=True)
    dim = model.config.projection_dim
    if mode == "lora":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            bias="none", target_modules=["q_proj", "k_proj", "v_proj",
                                         "out_proj", "fc1", "fc2"],
        )
        model = get_peft_model(model, cfg)
    elif mode == "full":
        for p in model.parameters():
            p.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = False
    model.to(device)
    fusion = CarouselFusion(fusion_mode, dim, fusion_hidden, fusion_dropout, fusion_heads).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    fusion_trainable = sum(p.numel() for p in fusion.parameters() if p.requires_grad)
    print(f"[model] mode={mode} clip={clip_name} fusion={fusion_mode} "
          f"trainable_clip={trainable/1e6:.1f}M trainable_fusion={fusion_trainable/1e6:.3f}M "
          f"total={total/1e6:.1f}M", flush=True)
    return model, processor, fusion


def _text_inputs(processor, queries, device):
    flat = [q for group in queries for q in group]
    inp = processor(text=flat, return_tensors="pt", padding=True,
                    truncation=True, max_length=64)
    return {k: v.to(device) for k, v in inp.items()}


def current_tau(log_tau):
    # Keep the learnable temperature in a numerically sane range.
    return log_tau.clamp(min=math.log(0.02), max=math.log(1.0)).exp()


def forward_scores(model, processor, batch, device, tau, fusion):
    images = batch["images"].to(device, non_blocking=True)
    image_mask = batch["image_mask"].to(device)
    b, n, c, h, w = images.shape
    img = model.get_image_features(pixel_values=images.view(b * n, c, h, w))
    img = F.normalize(img.float(), dim=-1).view(b, n, -1)
    text = _text_inputs(processor, batch["queries"], device)
    txt = model.get_text_features(**text)
    q = txt.size(0) // b
    txt = F.normalize(txt.float(), dim=-1).view(b, q, -1)
    if fusion.mode == "max":
        cos = torch.einsum("bqd,bnd->bqn", txt, img)
        cos = cos.masked_fill(~image_mask[:, None, :], -1.0)
        max_cos = cos.max(dim=-1).values
    else:
        max_cos = fusion(txt, img, image_mask)
    m = image_mask.float().unsqueeze(-1)
    c_mean = F.normalize((img * m).sum(1) / m.sum(1).clamp(min=1.0), dim=-1)
    score = torch.sigmoid(max_cos / tau)
    return max_cos, score, {"q": txt, "c_mean": c_mean}


def hard_negative_loss(aux, batch, args):
    """In-batch hard negatives: same l2 category, different campaign.

    The positive/negative scores use the mean-pooled image embedding so the
    term is comparable across fusion modes. For each query we take the hardest
    valid negative (max similarity) and apply a margin-ranking loss.
    """
    q = aux["q"]                       # (b, nq, d), L2-normalized
    c = aux["c_mean"]                  # (b, d), L2-normalized mean image emb
    b, nq, d = q.shape
    S = torch.einsum("bqd,jd->bqj", q, c)
    l2 = batch.get("l2") or [""] * b
    camp = batch.get("campaign_id") or [""] * b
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
    neg = S.masked_fill(~valid[:, None, :], -1e4).max(dim=-1).values
    return F.softplus(neg[rows] - pos[rows] + args.hard_margin).mean()


def compute_loss(score, max_cos, batch, args, aux=None):
    y = batch["scores"].to(score.device)
    qmask = batch["qmask"].to(score.device)
    # regression
    reg = F.smooth_l1_loss(score[qmask], y[qmask], beta=args.huber_delta)
    # pairwise (optionally focal-weighted toward misordered/hard pairs)
    dy = y[:, :, None] - y[:, None, :]
    valid = (dy > args.pair_margin) & qmask[:, :, None] & qmask[:, None, :]
    ds = score[:, :, None] - score[:, None, :]
    pair = -F.logsigmoid(ds / args.pair_tau)
    if args.hard_pair_gamma > 0:
        with torch.no_grad():
            hard_w = (1.0 - torch.sigmoid(ds / args.pair_tau)).clamp_min(0.0) ** args.hard_pair_gamma
        pair = pair * hard_w
    w = dy.clamp(min=0) * valid
    pair = (pair * w).sum() / w.sum().clamp(min=1e-6)
    # listwise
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


# ---------------------------------------------------------------- eval
def assign_levels(scores, thresholds):
    t3, t2, t1 = thresholds
    return np.where(scores >= t1, 3, np.where(scores >= t2, 2,
                    np.where(scores >= t3, 1, 0))).astype(np.int64)


def fit_thresholds(scores, labels, n_quantiles=19):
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
    """OOF 4-class predictions with thresholds fitted on 4/5 of the carousels.

    This mirrors the original baseline protocol (5-fold CV by carousel), so the
    fine-tuned number is directly comparable to the 0.4997 baseline.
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
        # Degenerate tiny sets can leave a fold with no calibration carousels.
        thr, _ = fit_thresholds(cos[cal_idx] if cal_idx else cos,
                                lev[cal_idx] if cal_idx else lev)
        if val_idx:
            preds[val_idx] = assign_levels(cos[val_idx], thr)
    return preds


def cv_accuracy(rows, n_splits=5, seed=42):
    preds = cv_predict(rows, n_splits=n_splits, seed=seed)
    lev = np.array([r["gt_level"] for r in rows])
    return float((preds == lev).mean())


def metrics_from_rows(rows, thresholds):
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
    try:
        fn(*args)
    except Exception as e:
        print(f"[plot] {getattr(fn, '__name__', fn)} failed: {e}", flush=True)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-json", default=DEFAULT_TRAIN)
    ap.add_argument("--train-ids-file", default="",
                    help="optional JSON list of carousel ids to keep (e.g. URL-disjoint train subset)")
    ap.add_argument("--train-scores-json", default=DEFAULT_TRAIN_SCORES)
    ap.add_argument("--val-json", default=DEFAULT_VAL)
    ap.add_argument("--val-scores-json", default=DEFAULT_VAL_SCORES)
    ap.add_argument("--carousels-json", default=DEFAULT_CARS)
    ap.add_argument("--image-dir", default=DEFAULT_IMAGES)
    ap.add_argument("--out-dir", default="outputs/relevance_clip_ft")
    ap.add_argument("--run-name", default="run")
    ap.add_argument("--mode", choices=["full", "lora"], default="lora")
    ap.add_argument("--clip-name", default=CLIP_NAME)
    ap.add_argument("--fusion", choices=["max", "mean", "mlp", "attn"], default="max")
    ap.add_argument("--fusion-hidden", type=int, default=0)
    ap.add_argument("--fusion-dropout", type=float, default=0.1)
    ap.add_argument("--fusion-heads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-groups", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lambda-pair", type=float, default=0.5)
    ap.add_argument("--lambda-list", type=float, default=0.2)
    ap.add_argument("--lambda-hard", type=float, default=0.0,
                    help="weight for in-batch same-l2/different-campaign hard negatives")
    ap.add_argument("--hard-margin", type=float, default=0.05)
    ap.add_argument("--hard-pair-gamma", type=float, default=0.0,
                    help="focal exponent on misordered within-carousel pairs; 0 = off")
    ap.add_argument("--pair-margin", type=float, default=0.1)
    ap.add_argument("--pair-tau", type=float, default=0.1)
    ap.add_argument("--list-tau", type=float, default=0.15)
    ap.add_argument("--huber-delta", type=float, default=0.1)
    ap.add_argument("--tau-init", type=float, default=0.07)
    ap.add_argument("--max-images", type=int, default=4)
    ap.add_argument("--eval-max-images", type=int, default=8)
    ap.add_argument("--max-queries", type=int, default=20)
    ap.add_argument("--max-train-groups", type=int, default=0)
    ap.add_argument("--max-val-groups", type=int, default=0)
    ap.add_argument("--calib-ratio", type=float, default=0.05)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--select-metric", choices=["accuracy", "pairwise"], default="pairwise")
    ap.add_argument("--eval-baseline", action="store_true",
                    help="evaluate the frozen pretrained model on the same calib/val split before training")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train_log.txt")

    def log(s):
        print(s, flush=True)
        with open(log_path, "a") as f:
            f.write(s + "\n")

    log(f"[args] {json.dumps(vars(args), ensure_ascii=False)}")
    with open(os.path.join(run_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    val_ids = set(load_json(args.val_json).keys())
    train_ids = set(load_json(args.train_ids_file)) if args.train_ids_file else None
    train_groups = build_groups(args.train_json, args.train_scores_json, args.carousels_json,
                                args.image_dir, args.max_images, args.max_queries,
                                exclude_ids=val_ids, include_ids=train_ids, max_groups=0)
    val_groups = build_groups(args.val_json, args.val_scores_json, args.carousels_json,
                              args.image_dir, args.eval_max_images, args.max_queries,
                              max_groups=args.max_val_groups)
    if not train_groups or not val_groups:
        raise SystemExit(f"empty data: train={len(train_groups)} val={len(val_groups)}")
    random.shuffle(train_groups)
    if args.max_train_groups:
        train_groups = train_groups[:args.max_train_groups]
    n_calib = max(1, int(len(train_groups) * args.calib_ratio))
    calib_groups, train_groups = train_groups[:n_calib], train_groups[n_calib:]
    log(f"[data] train={len(train_groups)} calib={len(calib_groups)} val={len(val_groups)}")

    model, processor, fusion = build_model(
        args.mode, args.device, args.clip_name, args.lora_r, args.lora_alpha,
        args.lora_dropout, args.fusion, args.fusion_hidden, args.fusion_dropout,
        args.fusion_heads)
    # tau is the sigmoid temperature in s = sigmoid(cos / tau); keep it positive.
    log_tau = torch.nn.Parameter(torch.tensor(math.log(args.tau_init), device=args.device))
    params = [p for p in model.parameters() if p.requires_grad] + list(fusion.parameters()) + [log_tau]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    train_ds = GroupDataset(train_groups, processor, args.max_images, args.max_queries)
    calib_ds = GroupDataset(calib_groups, processor, args.eval_max_images, args.max_queries)
    val_ds = GroupDataset(val_groups, processor, args.eval_max_images, args.max_queries)
    pw = args.num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_groups, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate,
                              pin_memory=True, drop_last=len(train_ds) >= args.batch_groups,
                              persistent_workers=pw, prefetch_factor=4 if pw else None)
    calib_loader = DataLoader(calib_ds, batch_size=args.batch_groups, shuffle=False,
                              num_workers=args.num_workers, collate_fn=collate, pin_memory=True,
                              persistent_workers=pw, prefetch_factor=4 if pw else None)
    val_loader = DataLoader(val_ds, batch_size=args.batch_groups, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate, pin_memory=True,
                            persistent_workers=pw, prefetch_factor=4 if pw else None)

    def eval_all():
        tau = current_tau(log_tau).detach()
        calib_rows = collect_scores(model, processor, calib_loader, args.device, tau, fusion)
        calib_cos = np.array([r["max_cos"] for r in calib_rows])
        calib_y = np.array([r["gt_level"] for r in calib_rows])
        thr, thr_acc = fit_thresholds(calib_cos, calib_y)
        val_rows = collect_scores(model, processor, val_loader, args.device, tau, fusion)
        m = metrics_from_rows(val_rows, thr)
        m["thresholds"] = [float(x) for x in thr]
        m["tau"] = float(tau)
        m["calib_threshold_accuracy"] = float(thr_acc)
        # Threshold-free train-side sanity check (calib carousels were not trained on).
        mc = metrics_from_rows(calib_rows, thr)
        m["calib_pairwise"] = mc["pairwise"]["overall_accuracy"]
        m["calib_accuracy"] = mc["accuracy"]
        return m, val_rows

    def persist_eval(tag, m, rows):
        save_predictions(rows, m["predictions"], os.path.join(run_dir, f"{tag}_predictions.csv"),
                         tau=float(current_tau(log_tau)))
        with open(os.path.join(run_dir, f"{tag}_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in m.items() if k != "predictions"}, f, ensure_ascii=False, indent=2)
        safe_plot(plot_confusion, np.array(m["confusion_matrix"]),
                  os.path.join(run_dir, f"{tag}_confusion_matrix.png"))
        safe_plot(plot_confusion, np.array(m["confusion_matrix_cv"]),
                  os.path.join(run_dir, f"{tag}_confusion_matrix_cv.png"))
        safe_plot(plot_pairwise, m["pairwise"]["matrix"], m["pairwise"]["counts"],
                  os.path.join(run_dir, f"{tag}_pairwise_consistency.png"))
        safe_plot(plot_scores, rows, os.path.join(run_dir, f"{tag}_score_by_level.png"))

    if args.eval_baseline:
        m, rows = eval_all()
        persist_eval("baseline", m, rows)
        log(f"[baseline] acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
            f"pair={m['pairwise']['overall_accuracy']:.4f} thr={m['thresholds']}")
        if args.epochs <= 0:
            log("[done] baseline only")
            return

    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        fusion.train()
        t0 = time.time()
        running = defaultdict(float)
        n_steps = 0
        for step, batch in enumerate(train_loader):
            if batch is None:
                continue
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=args.amp and args.device.startswith("cuda")):
                max_cos, score, aux = forward_scores(model, processor, batch, args.device,
                                                     current_tau(log_tau), fusion)
            loss, reg, pair, list_loss, hard_loss = compute_loss(
                score.float(), max_cos.float(), batch, args, aux)
            loss = loss / args.grad_accum
            loss.backward()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad()
            running["loss"] += float(loss) * args.grad_accum
            running["reg"] += float(reg); running["pair"] += float(pair)
            running["list"] += float(list_loss); running["hard"] += float(hard_loss)
            n_steps += 1
            if step % 20 == 0:
                log(f"[train] epoch={epoch} step={step}/{len(train_loader)} "
                    f"loss={running['loss']/max(1,n_steps):.4f} "
                    f"reg={running['reg']/max(1,n_steps):.4f} "
                    f"pair={running['pair']/max(1,n_steps):.4f} "
                    f"list={running['list']/max(1,n_steps):.4f} "
                    f"hard={running['hard']/max(1,n_steps):.4f} "
                    f"({time.time()-t0:.0f}s)")
        if n_steps % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad()
        log(f"[train] epoch={epoch} done steps={n_steps} "
            f"loss={running['loss']/max(1,n_steps):.4f} ({time.time()-t0:.0f}s)")
        m, rows = eval_all()
        log(f"[eval] epoch={epoch} acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
            f"pair={m['pairwise']['overall_accuracy']:.4f} thr={m['thresholds']}")
        key = m["accuracy"] if args.select_metric == "accuracy" else m["pairwise"]["overall_accuracy"]
        if best is None or key > best[0]:
            best = (key, m, rows)
            state = model.state_dict()
            if args.mode == "lora":
                state = {k: v for k, v in state.items() if "lora_" in k}
            torch.save({"model": state, "fusion": fusion.state_dict(),
                        "fusion_mode": args.fusion, "clip_name": args.clip_name,
                        "mode": args.mode, "tau": float(current_tau(log_tau)),
                        "args": vars(args), "metrics": m}, os.path.join(run_dir, "best.pt"))
            save_predictions(rows, m["predictions"], os.path.join(run_dir, "predictions.csv"),
                             tau=float(current_tau(log_tau)))
            with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump({k: v for k, v in m.items() if k != "predictions"}, f, ensure_ascii=False, indent=2)
            safe_plot(plot_confusion, np.array(m["confusion_matrix"]),
                      os.path.join(run_dir, "confusion_matrix.png"))
            safe_plot(plot_confusion, np.array(m["confusion_matrix_cv"]),
                      os.path.join(run_dir, "confusion_matrix_cv.png"))
            safe_plot(plot_pairwise, m["pairwise"]["matrix"], m["pairwise"]["counts"],
                      os.path.join(run_dir, "pairwise_consistency.png"))
            safe_plot(plot_scores, rows, os.path.join(run_dir, "score_by_level.png"))
            log(f"[save] new best {args.select_metric}={key:.4f}")

    if best is None:
        raise SystemExit("no best model")
    log(f"[done] best {args.select_metric}={best[0]:.4f} -> {run_dir}")


if __name__ == "__main__":
    main()
