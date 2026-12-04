"""图内文字 OCR：按轮播内图片顺序逐张识别，产出顺序敏感的特征。

和 E2-lite（prepare_text_layout.py，只统计"文字区域"）不同，这里真的识别文字内容。

stage extract（CPU 多进程，正式任务里跑）：
  python3 reward/ctr/prepare_ocr_gpu.py extract \
      --images-dir tmp/cache/data/images \
      --out-jsonl tmp/benchmark/carousel_reward/20261001_20261030_feed/ocr/ocr_lines.jsonl \
      --workers 20 --threads 1

  每张图一行 JSON：
    {"aweme": "7690...", "idx": 0, "w": 448, "h": 448, "n": 2, "conf": 0.91,
     "text": "50% OFF Free shipping",
     "lines": [{"t": "50% OFF", "c": 0.95, "box": [[x,y],[x,y],[x,y],[x,y]]}]}
  idx 就是图片在轮播里的位置（0 起），和 vision_emb_l14.npz 的图片顺序一致。

stage features（GPU，CLIP 文本塔）：
  python3 reward/ctr/prepare_ocr_gpu.py features \
      --ocr-jsonl .../ocr/ocr_lines.jsonl --out-dir .../20261001_20261030_feed/ocr

  产物：
    ocr_image_stats.npz  aweme -> (n_img, 12) float32   每图 OCR 统计（顺序 = idx）
    ocr_emb_l14.npz      aweme -> (n_img, 768) float16  每图 OCR 文本的 CLIP-L/14 文本向量
  长度为 0 / 缺失的图片位置补零，训练侧用 mask 标记。
"""

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

MAX_IMAGES = 8
OCR_EMB_DIM = 768
OCR_STATS_DIM = 12

_CUR_W = 1.0
_CUR_H = 1.0

_CURRENCY_RE = re.compile(
    r"[¥$€£₹₺₽₩]|\b(?:usd|rmb|cny|inr|brl|try|jpy|krw|idr|thb|vnd|php|myr|sgd|aed|sar|mxn|cop|ars|clp|pen)\b",
    re.I)
_DEAL_RE = re.compile(
    r"(?:\b(?:off|sale|discount|deal|save|free|shipping|coupon|limited|clearance|new arrival)\b"
    r"|折|优惠|特价|限时|免运费|券|赠|促销)", re.I)


def _image_paths(img_dir, aweme):
    d = os.path.join(img_dir, str(aweme))
    if not os.path.isdir(d):
        return []
    return sorted((os.path.join(d, f) for f in os.listdir(d) if f.endswith(".jpg")),
                  key=lambda x: int(os.path.basename(x).split(".")[0]))[:MAX_IMAGES]


def _order_lines(res):
    """按阅读顺序排：先按行（y 聚类），行内按 x。"""
    items = []
    for box, text, score in res:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append({"t": text, "c": float(score),
                      "box": [[float(p[0]), float(p[1])] for p in box],
                      "cx": float(sum(xs) / 4), "cy": float(sum(ys) / 4),
                      "y1": float(min(ys)), "x1": float(min(xs))})
    if not items:
        return []
    row_h = max(8.0, float(np.median([max(p[1] for p in it["box"]) - it["y1"] for it in items])))
    items.sort(key=lambda it: (round(it["cy"] / row_h), it["cx"]))
    return items


def _ocr_one(args):
    aweme, idx, path = args
    try:
        from PIL import Image
        global _ENGINE
        if _ENGINE is None:
            from rapidocr_onnxruntime import RapidOCR
            _ENGINE = RapidOCR(intra_op_num_threads=_THREADS, inter_op_num_threads=1, use_cls=False)
        im = Image.open(path)
        w, h = im.size
        res, _ = _ENGINE(path)
        lines = _order_lines(res or [])
        text = " ".join(x["t"] for x in lines).strip()
        rec = {"aweme": str(aweme), "idx": int(idx), "w": int(w), "h": int(h),
               "n": len(lines),
               "conf": float(np.mean([x["c"] for x in lines])) if lines else 0.0,
               "text": text, "lines": [{k: x[k] for k in ("t", "c", "box")} for x in lines]}
        return rec
    except Exception as e:  # 单张失败不影响整体，记为无文字
        return {"aweme": str(aweme), "idx": int(idx), "w": 1, "h": 1, "n": 0,
                "conf": 0.0, "text": "", "lines": [], "error": repr(e)[:200]}


_ENGINE = None
_THREADS = 1


def _init_worker(threads):
    global _THREADS
    _THREADS = threads


def _awemes_from_csv(path, limit_pairs=0):
    import csv
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if limit_pairs and i >= limit_pairs:
                break
            out.append(str(r["aweme_a"]).strip())
            out.append(str(r["aweme_b"]).strip())
    return list(dict.fromkeys(out))


def cmd_extract(args):
    ids = sorted(os.listdir(args.images_dir))
    if args.pairs_csv:  # 只 OCR 训练数据里用得到的 carousel
        keep = set(_awemes_from_csv(args.pairs_csv, args.limit_pairs))
        ids = [a for a in ids if a in keep]
    if args.limit_aweme:
        ids = ids[: args.limit_aweme]
    jobs = []
    for aweme in ids:
        for idx, path in enumerate(_image_paths(args.images_dir, aweme)):
            jobs.append((aweme, idx, path))
    print(f"[ocr] {len(ids)} carousels, {len(jobs)} images", flush=True)

    done = set()
    if os.path.exists(args.out_jsonl):
        with open(args.out_jsonl) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["aweme"], r["idx"]))
                except Exception:
                    continue
        print(f"[ocr] resume: {len(done)} images already done", flush=True)
    todo = [j for j in jobs if (str(j[0]), int(j[1])) not in done]
    print(f"[ocr] todo: {len(todo)} images, workers={args.workers} threads={args.threads}", flush=True)
    if not todo:
        return

    import multiprocessing as mp
    t0 = time.time()
    n_done = 0
    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    with open(args.out_jsonl, "a") as fout, mp.Pool(args.workers, initializer=_init_worker,
                                                     initargs=(args.threads,)) as pool:
        for rec in pool.imap_unordered(_ocr_one, todo, chunksize=8):
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_done += 1
            if n_done % 2000 == 0:
                fout.flush()
                rate = n_done / max(1e-9, time.time() - t0)
                print(f"[ocr] {n_done}/{len(todo)} {rate:.1f} img/s eta={(len(todo)-n_done)/max(rate,1e-9)/60:.1f} min",
                      flush=True)
    print(f"[ocr] done {n_done} in {time.time()-t0:.1f}s", flush=True)


def _stats(rec):
    h = max(1.0, float(rec.get("h") or 1))
    w = max(1.0, float(rec.get("w") or 1))
    lines = rec.get("lines") or []
    out = np.zeros(OCR_STATS_DIM, dtype=np.float32)
    if not lines:
        return out
    areas, hs, ws, x1s, y1s = [], [], [], [], []
    n_chars = n_digits = 0
    for ln in lines:
        xs = [p[0] for p in ln["box"]]
        ys = [p[1] for p in ln["box"]]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        areas.append(max(0.0, (x2 - x1)) * max(0.0, (y2 - y1)))
        hs.append((y2 - y1) / h)
        ws.append((x2 - x1) / w)
        x1s.append(x1)
        y1s.append(y1)
        t = ln.get("t") or ""
        n_chars += len(t)
        n_digits += sum(ch.isdigit() for ch in t)
    text = rec.get("text") or ""
    out[0] = min(1.0, len(lines) / 8.0)
    out[1] = min(1.0, sum(areas) / (w * h))
    out[2] = min(1.0, max(hs))
    out[3] = min(1.0, n_chars / 100.0)
    out[4] = n_digits / max(1, n_chars)
    out[5] = 1.0 if ("%" in text or "％" in text or re.search(r"\bpercent\b", text, re.I)) else 0.0
    out[6] = 1.0 if _CURRENCY_RE.search(text) else 0.0
    out[7] = 1.0 if _DEAL_RE.search(text) else 0.0
    out[8] = float(np.mean([ln.get("c", 0.0) for ln in lines]))
    out[9] = min(1.0, max(ws))
    out[10] = min(1.0, min(y1s) / h)          # 最靠上的文字位置（图内版式）
    out[11] = min(1.0, np.mean(x1s) / w)      # 文字整体偏左/偏右
    return out


def _load_jsonl(path):
    recs = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            recs[(str(r["aweme"]), int(r["idx"]))] = r
    return recs


def cmd_features(args):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    recs = _load_jsonl(args.ocr_jsonl)
    print(f"[feat] {len(recs)} image OCR records", flush=True)
    awemes = sorted({k[0] for k in recs})
    print(f"[feat] {len(awemes)} carousels", flush=True)

    stats_out, texts, keys = {}, [], []
    for aweme in awemes:
        idxs = sorted(i for (a, i) in recs if a == aweme)
        n = idxs[-1] + 1
        if args.images_dir:  # 以磁盘上的真实图片数为准，没 OCR 到的位置补零
            n = max(n, len(_image_paths(args.images_dir, aweme)))
        st = np.zeros((n, OCR_STATS_DIM), dtype=np.float32)
        for i in idxs:
            st[i] = _stats(recs[(aweme, i)])
        stats_out[aweme] = st
        for i in range(n):
            r = recs.get((aweme, i), {})
            texts.append((r.get("text") or "").strip())
            keys.append((aweme, i))

    model_name = args.model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = CLIPModel.from_pretrained(model_name).eval()
    p = CLIPProcessor.from_pretrained(model_name)
    if device == "cuda":
        m = m.to(device).half()

    embs = np.zeros((len(texts), OCR_EMB_DIM), dtype=np.float16)
    todo = [(i, t) for i, t in enumerate(texts) if t]  # 无文字的图片保持零向量
    t0 = time.time()
    B = args.batch
    with torch.no_grad():
        for s in range(0, len(todo), B):
            chunk = todo[s:s + B]
            batch = [t for _, t in chunk]
            inputs = p(text=batch, return_tensors="pt", padding=True, truncation=True, max_length=64)
            if device == "cuda":
                inputs = {k: v.to(device) for k, v in inputs.items()}
            feats = m.get_text_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            arr = feats.float().cpu().numpy().astype(np.float16)
            for (i, _), f in zip(chunk, arr):
                embs[i] = f
            if s and s % (B * 20) == 0:
                rate = (s + len(chunk)) / (time.time() - t0)
                print(f"[feat] {s+len(chunk)}/{len(todo)} {rate:.0f} text/s", flush=True)
    n_empty = sum(1 for t in texts if not t)
    print(f"[feat] encoded {len(todo)} texts, {n_empty} empty ({n_empty/max(1,len(texts)):.1%})", flush=True)

    emb_out = {}
    pos = 0
    for aweme in awemes:
        n = stats_out[aweme].shape[0]
        emb_out[aweme] = embs[pos:pos + n]
        pos += n

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(os.path.join(args.out_dir, "ocr_image_stats.npz"), **stats_out)
    np.savez(os.path.join(args.out_dir, "ocr_emb_l14.npz"), **emb_out)
    print(f"[feat] saved {len(stats_out)} carousels -> {args.out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)

    e = sub.add_parser("extract")
    e.add_argument("--images-dir", required=True)
    e.add_argument("--out-jsonl", required=True)
    e.add_argument("--workers", type=int, default=20)
    e.add_argument("--threads", type=int, default=1)
    e.add_argument("--limit-aweme", type=int, default=0)
    e.add_argument("--pairs-csv", default="", help="只 OCR 这个 CSV 里出现的 aweme")
    e.add_argument("--limit-pairs", type=int, default=0, help="配合 --pairs-csv，只取前 N 行")

    f = sub.add_parser("features")
    f.add_argument("--ocr-jsonl", required=True)
    f.add_argument("--out-dir", required=True)
    f.add_argument("--model", default="openai/clip-vit-large-patch14")
    f.add_argument("--batch", type=int, default=256)
    f.add_argument("--images-dir", default="", help="可选：用它补齐每集图片数，未 OCR 到的位置补零")

    args = ap.parse_args()
    if args.stage == "extract":
        cmd_extract(args)
    else:
        cmd_features(args)


if __name__ == "__main__":
    main()
