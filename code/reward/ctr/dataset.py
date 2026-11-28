"""从 pairs CSV + 预计算特征构造 within-ad pairwise 训练集。

过滤规则（与文档一致）：
  - 两侧 aweme 都有可用图片特征
  - show_a / show_b >= MIN_SHOW
  - 相对 CTR 差 >= MIN_REL_DIFF（避免噪声对）
标签：label = 1 表示 a 的 CTR 更高（b 为对照）。
"""

import csv
import hashlib
import os
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset

MAX_IMAGES = 8
MIN_SHOW = int(os.environ.get("CTR_MIN_SHOW", "50"))
# 相对 CTR 差门槛：默认 0.2；plan-only 实验可用 CTR_MIN_REL_DIFF=0.1 放宽以增加 pair 数
MIN_REL_DIFF = float(os.environ.get("CTR_MIN_REL_DIFF", "0.2"))
MIN_FREQ = 5
FEED_QUERY_TOKEN = "[FEED]"

CAT_FIELDS = [
    ("l1_vertical_tag", 16), ("l2_vertical_tag", 16), ("l3_vertical_tag", 8), ("l4_vertical_tag", 8),
    ("country", 8), ("adgroup_text_language", 8), ("adgroup_optimize_goal", 8),
    ("inventory_type", 8), ("ad_type", 4), ("is_smb_advertiser", 2),
]
NUM_DIM = 2  # n_img_norm, age_norm
STRUCT_DIM = sum(d for _, d in CAT_FIELDS) + NUM_DIM
IMG_STATS_DIM = 14  # E3：低层图像统计（多图均值 7 + 首图 7）
OCR_STATS_DIM = 16  # E2：图内文字 OCR 统计（多图均值 8 + 首图 8）
TEXT_LAYOUT_DIM = 10  # E2-lite：图内文字区域布局（多图均值 5 + 首图 5）
OCR_SEQ_EMB_DIM = 768   # E9：每张图的 OCR 文本向量（CLIP 文本塔，按图片顺序）
OCR_SEQ_STATS_DIM = 12  # E9：每张图的 OCR 统计（按图片顺序）


def struct_dim(use_image_stats=False, use_ocr_stats=False, use_text_layout=False):
    return (STRUCT_DIM + (IMG_STATS_DIM if use_image_stats else 0)
            + (OCR_STATS_DIM if use_ocr_stats else 0)
            + (TEXT_LAYOUT_DIM if use_text_layout else 0))

COL = {
    "l1_vertical_tag": "l1_vertical_tag_{}", "l2_vertical_tag": "l2_vertical_tag_{}",
    "l3_vertical_tag": "l3_vertical_tag_{}", "l4_vertical_tag": "l4_vertical_tag_{}",
    "country": "country_{}", "adgroup_text_language": "adgroup_text_language_{}",
    "adgroup_optimize_goal": "adgroup_optimize_goal_{}", "inventory_type": "inventory_type_{}",
    "ad_type": "ad_type", "is_smb_advertiser": "is_smb_advertiser_{}",
}


def _date_ord(s):
    s = str(s).strip()
    if len(s) != 8 or not s.isdigit():
        return None
    from datetime import date
    return date(int(s[:4]), int(s[4:6]), int(s[6:])).toordinal()


def load_rows(pairs_csv):
    with open(pairs_csv, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_vocab(rows):
    vocab = {}
    for name, _ in CAT_FIELDS:
        col_tpl = COL[name]
        counter = Counter()
        for r in rows:
            for side in ("a", "b"):
                col = col_tpl.format(side) if "{}" in col_tpl else col_tpl
                counter[(r.get(col) or "__MISSING__").strip()] += 1
        items = [k for k, c in counter.most_common() if c >= MIN_FREQ]
        vocab[name] = {k: i + 1 for i, k in enumerate(items)}  # 0 = UNK
    return vocab


def _hash_bucket(key, buckets=100):
    """稳定分桶：同一 key 在任何进程/机器上落到同一桶。"""
    return int(hashlib.md5(str(key).encode()).hexdigest()[:8], 16) % buckets


class PairDataset(Dataset):
    def __init__(self, rows, vision_emb, text_emb, vocab, split_date=None, keep_side="all",
                 split_mode="time", train_ratio=0.8, image_stats=None, ocr_stats=None,
                 text_layout=None, strict_dates=False, ocr_seq_emb=None, ocr_seq_stats=None):
        self.samples = []
        # split_date 是 yyyymmdd，需要和 date.toordinal() 统一量纲
        split_ord = _date_ord(str(split_date)) if split_date is not None else None
        for r in rows:
            try:
                show_a, show_b = float(r["show_a"]), float(r["show_b"])
                ctr_a, ctr_b = float(r["ctr_a"]), float(r["ctr_b"])
            except (TypeError, ValueError, KeyError):
                continue
            if show_a < MIN_SHOW or show_b < MIN_SHOW or ctr_a == ctr_b:
                continue
            if abs(ctr_a - ctr_b) / max(ctr_a, ctr_b) < MIN_REL_DIFF:
                continue
            a, b = str(r["aweme_a"]).strip(), str(r["aweme_b"]).strip()
            if a not in vision_emb or b not in vision_emb:
                continue
            if split_mode == "time":
                if split_ord is not None:
                    if strict_dates:
                        # 严格口径：两侧日期必须都在同一侧；跨切分点的 pair 直接丢弃（embargo）
                        da, db = _date_ord(r.get("date_a")), _date_ord(r.get("date_b"))
                        if da is None or db is None:
                            continue
                        if keep_side == "train" and (da >= split_ord or db >= split_ord):
                            continue
                        if keep_side == "val" and (da < split_ord or db < split_ord):
                            continue
                    else:
                        d = max(_date_ord(r["date_a"]) or 0, _date_ord(r["date_b"]) or 0)
                        if keep_side == "train" and d >= split_ord:
                            continue
                        if keep_side == "val" and d < split_ord:
                            continue
            else:
                # random: 按 pair 稳定分桶；campaign: 按 campaign 分组稳定分桶（同 campaign 不跨集）
                key = r.get("campaign_id") if split_mode == "campaign" else f"{r.get('aweme_a')}-{r.get('aweme_b')}"
                is_train = _hash_bucket(key) < int(train_ratio * 100)
                if keep_side == "train" and not is_train:
                    continue
                if keep_side == "val" and is_train:
                    continue
            self.samples.append((r, 1.0 if ctr_a > ctr_b else 0.0))
        if not self.samples:
            return
        self.vision_emb = vision_emb
        self.text_emb = text_emb
        self.vocab = vocab
        self.image_stats = image_stats
        self.ocr_stats = ocr_stats
        self.text_layout = text_layout
        self.ocr_seq_emb = ocr_seq_emb
        self.ocr_seq_stats = ocr_seq_stats
        if ocr_seq_emb is not None:
            self.ocr_dim = OCR_SEQ_EMB_DIM + OCR_SEQ_STATS_DIM
        else:
            self.ocr_dim = 0

    def __len__(self):
        return len(self.samples)

    def _side(self, r, side):
        aweme = str(r[f"aweme_{side}"]).strip()
        v = np.asarray(self.vision_emb[aweme], dtype=np.float32)[:MAX_IMAGES]
        mask = np.zeros(MAX_IMAGES, dtype=bool)
        mask[: len(v)] = True
        vision = np.zeros((MAX_IMAGES, v.shape[1]), dtype=np.float32)
        vision[: len(v)] = v

        title = (r.get(f"title_{side}") or "").strip() or FEED_QUERY_TOKEN
        query = (r.get(f"query_{side}") or "").strip() or FEED_QUERY_TOKEN
        t = np.asarray(self.text_emb.get(title, self.text_emb[FEED_QUERY_TOKEN]), dtype=np.float32)
        q = np.asarray(self.text_emb.get(query, self.text_emb[FEED_QUERY_TOKEN]), dtype=np.float32)

        vec = []
        for name, dim in CAT_FIELDS:
            col_tpl = COL[name]
            col = col_tpl.format(side) if "{}" in col_tpl else col_tpl
            key = (r.get(col) or "__MISSING__").strip()
            idx = self.vocab[name].get(key, 0)
            one = np.zeros(dim, dtype=np.float32)
            one[idx % dim] = 1.0  # hash 到 dim 维（词表通常小于 dim，等价 one-hot）
            vec.append(one)
        n_img = min(len(v), MAX_IMAGES) / MAX_IMAGES
        d0, d1 = _date_ord(r.get(f"date_{side}")), _date_ord(r.get(f"creative_create_date_{side}"))
        age = max(0, (d0 - d1)) if d0 and d1 else 0
        age_norm = min(1.0, np.log1p(age) / np.log1p(90))
        vec.append(np.array([n_img, age_norm], dtype=np.float32))
        if self.image_stats is not None:
            st = self.image_stats.get(aweme)
            vec.append(np.asarray(st, dtype=np.float32) if st is not None
                       else np.zeros(IMG_STATS_DIM, dtype=np.float32))
        if self.ocr_stats is not None:
            oc = self.ocr_stats.get(aweme)
            vec.append(np.asarray(oc, dtype=np.float32) if oc is not None
                       else np.zeros(OCR_STATS_DIM, dtype=np.float32))
        if self.text_layout is not None:
            tl = self.text_layout.get(aweme)
            vec.append(np.asarray(tl, dtype=np.float32) if tl is not None
                       else np.zeros(TEXT_LAYOUT_DIM, dtype=np.float32))

        # E9：每张图的 OCR 特征，保持轮播内顺序（idx 0 为封面）
        if self.ocr_dim:
            ocr = np.zeros((MAX_IMAGES, self.ocr_dim), dtype=np.float32)
            ocr_mask = np.zeros(MAX_IMAGES, dtype=bool)
            emb = self.ocr_seq_emb.get(aweme)
            if emb is not None:
                n = min(len(emb), MAX_IMAGES)
                ocr[:n, :OCR_SEQ_EMB_DIM] = np.asarray(emb[:n], dtype=np.float32)
                st = self.ocr_seq_stats.get(aweme) if self.ocr_seq_stats is not None else None
                if st is not None:
                    k = min(n, len(st))
                    ocr[:k, OCR_SEQ_EMB_DIM:] = np.asarray(st[:k], dtype=np.float32)
                ocr_mask[:n] = True
        else:
            ocr = np.zeros((MAX_IMAGES, 0), dtype=np.float32)
            ocr_mask = np.zeros(MAX_IMAGES, dtype=bool)
        return vision, mask, t, q, np.concatenate(vec), ocr, ocr_mask

    def __getitem__(self, i):
        r, label = self.samples[i]
        camp = _hash_bucket(r.get("campaign_id"), buckets=1 << 30)
        return (*self._side(r, "a"), *self._side(r, "b"), np.float32(label), np.int64(camp))


def collate(batch):
    va, ma, ta, qa, sa, oa, oma, vb, mb, tb, qb, sb, ob, omb, y, camp = zip(*batch)
    return (
        torch.from_numpy(np.stack(va)), torch.from_numpy(np.stack(ma)),
        torch.from_numpy(np.stack(ta)), torch.from_numpy(np.stack(qa)), torch.from_numpy(np.stack(sa)),
        torch.from_numpy(np.stack(oa)), torch.from_numpy(np.stack(oma)),
        torch.from_numpy(np.stack(vb)), torch.from_numpy(np.stack(mb)),
        torch.from_numpy(np.stack(tb)), torch.from_numpy(np.stack(qb)), torch.from_numpy(np.stack(sb)),
        torch.from_numpy(np.stack(ob)), torch.from_numpy(np.stack(omb)),
        torch.from_numpy(np.stack(y)), torch.from_numpy(np.stack(camp)),
    )
