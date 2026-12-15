#!/usr/bin/env python3
"""CLIP-only relevance baseline on the 1,000-carousel validation set.

Data
----
  val queries : tmp/benchmark/20261001_20261030_feed/feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/
                carousel_query_gen_res.json   (1,000 carousels x 20 queries)
  GT scores   : .../carousel_query_gen_scores.json
  carousels   : .../carousel_info/carousels.json
  image emb   : .../embedding/vision_emb_l14.npz  (CLIP ViT-L/14, 768-d)
  text emb    : .../embedding/text_emb_l14.npz   (optional cache)

Model
-----
  Frozen CLIP ViT-L/14.  Query -> text tower; carousel -> precomputed image
  tower features.  Pair score = max cosine over the carousel images (also
  reports mean / top-3 for reference).  No training.

Metrics
-------
  1. 4-class accuracy + per-class recall/precision/F1 + confusion matrix.
  2. Within-carousel ranking consistency: for every two queries with
     different GT levels, check whether the predicted score order matches
     the GT order.  Reported overall, per level pair (4x4 matrix), and by
     label gap (1/2/3 levels).
  3. A 4x4 pairwise-consistency matrix so you can see whether larger label
     gaps are easier.

Thresholds
----------
  Cosine scores are not calibrated to the 0.8/0.5/0.1 GT bands.  We fit three
  global thresholds by maximizing 4-class accuracy, using 5-fold
  cross-validation by carousel; the reported metrics are out-of-fold.  The
  thresholds fitted on all data are also saved for future use.

Outputs (default: tmp/output/<date>_<time>_relevance_clip_baseline/)
---------------------------------------------------
  predictions.csv
  metrics.json
  confusion_matrix.png
  pairwise_consistency.png
  score_by_level.png
  query_text_emb_l14.npz  (cache)

Usage
-----
  python3 code/reward/relevance/eval/clip_baseline_eval.py
  python3 code/reward/relevance/eval/clip_baseline_eval.py --limit 100  # smoke test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter, defaultdict

# The CLIP-L/14 snapshot lives in the shared HF cache on this machine.  Set
# before importing transformers so from_pretrained can find it offline.
os.environ.setdefault("HF_HOME", "/mnt/bn/genai-global-apply-ml/zhijie/hf_cache")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

LEVELS = ["不相关", "低相关", "中相关", "高相关"]  # ordered 0..3
PLOT_LEVELS = ["irrelevant", "low", "medium", "high"]  # English labels for plots
LABEL_TO_ID = {name: i for i, name in enumerate(LEVELS)}
FALLBACK_SCORE = {"不相关": 0.0, "低相关": 0.3, "中相关": 0.65, "高相关": 0.9}
ID_TO_LABEL = {i: name for i, name in enumerate(LEVELS)}

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))
BASE = os.path.join(REPO_ROOT, "tmp/benchmark/20261001_20261030_feed")
DEFAULT_VAL = os.path.join(BASE, "feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/carousel_query_gen_res.json")
DEFAULT_SCORES = os.path.join(BASE, "feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/carousel_query_gen_scores.json")
DEFAULT_CARS = os.path.join(BASE, "base_data/carousels.json")
DEFAULT_VISION = os.path.join(BASE, "feature/20261104_image_embedding_clip-L14/vision_emb_l14.npz")
DEFAULT_TEXT = os.path.join(BASE, "feature/20261104_image_embedding_clip-L14/text_emb_l14.npz")
DEFAULT_OUT = os.path.join(
    REPO_ROOT, "tmp/output",
    time.strftime("%Y%m%d_%H%M%S", time.gmtime()) + "_relevance_clip_baseline")
CLIP_NAME = "openai/clip-vit-large-patch14"


def load_pairs(val_path, scores_path, cars_path, limit=0):
    val = json.load(open(val_path, encoding="utf-8"))
    gt_scores = json.load(open(scores_path, encoding="utf-8"))
    cars = json.load(open(cars_path, encoding="utf-8"))
    pairs = []
    for cid, buckets in val.items():
        car = cars.get(cid, {})
        n_img = int(car.get("n_images") or len(car.get("image_urls") or []))
        for label, queries in buckets.items():
            if label not in LABEL_TO_ID:
                continue
            for q in queries:
                gt = gt_scores.get(cid, {}).get(q, {})
                pairs.append({
                    "carousel_id": cid,
                    "query": q,
                    "gt_label": label,
                    "gt_level": LABEL_TO_ID[label],
                    "gt_score": float(gt.get("score", FALLBACK_SCORE[label])),
                    "n_images": n_img,
                })
                if limit and len(pairs) >= limit:
                    return pairs, val, cars
    return pairs, val, cars


def encode_queries(queries, cache_path, text_npz_path, batch_size=128):
    """Return {query: float32 768-d unit vector}; cache new encodings."""
    cache = {}
    if os.path.exists(cache_path):
        with np.load(cache_path, allow_pickle=False) as z:
            cache = {k: z[k].astype(np.float32) for k in z.files}
        print(f"[text] cache {len(cache)} queries from {cache_path}")
    # the CTR text cache only covers 4.5k strings; use it when available
    if text_npz_path and os.path.exists(text_npz_path):
        with np.load(text_npz_path, allow_pickle=False) as z:
            for k in z.files:
                if k not in cache:
                    cache[k] = z[k].astype(np.float32)
    missing = sorted({q for q in queries if q not in cache})
    print(f"[text] unique={len(set(queries))} cached={len(set(queries)) - len(missing)} missing={len(missing)}")
    if not missing:
        return cache

    import torch
    from transformers import CLIPModel, CLIPProcessor

    torch.set_num_threads(min(16, os.cpu_count() or 8))
    t0 = time.time()
    model = CLIPModel.from_pretrained(CLIP_NAME, local_files_only=True).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_NAME, local_files_only=True)
    print(f"[text] loaded {CLIP_NAME} in {time.time() - t0:.1f}s")

    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(missing), batch_size):
            batch = missing[i:i + batch_size]
            inputs = proc(text=batch, return_tensors="pt", padding=True,
                          truncation=True, max_length=64)
            feats = model.get_text_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            feats = feats.float().cpu().numpy()
            for q, f in zip(batch, feats):
                cache[q] = f.astype(np.float32)
            if (i // batch_size) % 20 == 0:
                done = min(i + batch_size, len(missing))
                print(f"[text] {done}/{len(missing)} in {time.time() - t0:.0f}s", flush=True)
    print(f"[text] encoded {len(missing)} queries in {time.time() - t0:.1f}s")
    np.savez_compressed(cache_path, **{k: v.astype(np.float16) for k, v in cache.items()})
    print(f"[text] wrote {cache_path}")
    return cache


def score_pairs(pairs, vision, text_cache):
    rows = []
    missing_cars = set()
    for p in pairs:
        cid = p["carousel_id"]
        if cid not in vision:
            missing_cars.add(cid)
            continue
        v = np.asarray(vision[cid], dtype=np.float32)
        if v.ndim == 1:
            v = v[None, :]
        q = text_cache[p["query"]]
        cos = v @ q
        cos = np.sort(cos)[::-1]
        max_cos = float(cos[0])
        mean_cos = float(cos.mean())
        top3 = float(cos[:min(3, len(cos))].mean())
        p = dict(p)
        p["max_cos"] = max_cos
        p["mean_cos"] = mean_cos
        p["top3_cos"] = top3
        p["score01"] = (max_cos + 1.0) / 2.0
        rows.append(p)
    return rows, missing_cars


def assign_levels(scores, thresholds):
    t3, t2, t1 = thresholds  # low, medium, high
    return np.where(scores >= t1, 3, np.where(scores >= t2, 2,
                    np.where(scores >= t3, 1, 0))).astype(np.int64)


def fit_thresholds(scores, labels, n_quantiles=19):
    """Grid-search three ordered thresholds maximizing 4-class accuracy."""
    qs = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, n_quantiles)))
    best = None
    for i in range(len(qs)):
        for j in range(i + 1, len(qs)):
            for k in range(j + 1, len(qs)):
                t3, t2, t1 = qs[i], qs[j], qs[k]
                pred = assign_levels(scores, (t3, t2, t1))
                acc = float((pred == labels).mean())
                if best is None or acc > best[0]:
                    best = (acc, (t3, t2, t1))
    return best[1], best[0]


def predict_oof(rows, n_folds=5, seed=42):
    """5-fold CV by carousel; thresholds fitted on 4 folds, applied to 1."""
    labels = np.array([r["gt_level"] for r in rows], dtype=np.int64)
    scores = np.array([r["max_cos"] for r in rows], dtype=np.float64)
    cids = np.array([r["carousel_id"] for r in rows])
    unique_cids = np.array(sorted(set(cids.tolist())))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_cids)
    fold_of = {cid: i % n_folds for i, cid in enumerate(unique_cids)}
    folds = np.array([fold_of[c] for c in cids])
    oof = np.full(len(rows), -1, dtype=np.int64)
    fold_thresholds = []
    for f in range(n_folds):
        train = folds != f
        test = folds == f
        thr, acc = fit_thresholds(scores[train], labels[train])
        oof[test] = assign_levels(scores[test], thr)
        fold_thresholds.append({"fold": f, "thresholds": [float(x) for x in thr],
                                "train_accuracy": float(acc)})
        print(f"[cv] fold {f}: thr={tuple(round(x, 4) for x in thr)} train_acc={acc:.4f}")
    global_thr, global_acc = fit_thresholds(scores, labels)
    return oof, labels, scores, global_thr, global_acc, fold_thresholds


def confusion(labels, preds):
    cm = np.zeros((4, 4), dtype=np.int64)
    for y, p in zip(labels, preds):
        cm[int(y), int(p)] += 1
    return cm


def pairwise_stats(rows):
    """Within-carousel cross-level ranking consistency."""
    by_car = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_car[r["carousel_id"]][r["gt_level"]].append(float(r["max_cos"]))
    wins = np.zeros((4, 4), dtype=np.float64)
    ties = np.zeros((4, 4), dtype=np.float64)
    total = np.zeros((4, 4), dtype=np.int64)
    for cid, buckets in by_car.items():
        for a in range(4):          # higher GT level
            for b in range(a):      # lower GT level
                sa = np.array(buckets.get(a, []), dtype=np.float64)
                sb = np.array(buckets.get(b, []), dtype=np.float64)
                if len(sa) == 0 or len(sb) == 0:
                    continue
                gt = sa[:, None] > sb[None, :]
                eq = np.isclose(sa[:, None], sb[None, :], rtol=0, atol=1e-9)
                wins[a, b] += float(gt.sum())
                ties[a, b] += float(eq.sum())
                total[a, b] += int(sa.size * sb.size)
    matrix = np.full((4, 4), np.nan)
    counts = total.copy()
    for a in range(4):
        matrix[a, a] = 1.0
        for b in range(a):
            if total[a, b]:
                matrix[a, b] = matrix[b, a] = (wins[a, b] + 0.5 * ties[a, b]) / total[a, b]
                counts[b, a] = total[a, b]
    correct = float(wins.sum() + 0.5 * ties.sum())
    n = float(total.sum())
    overall = correct / n if n else 0.0
    by_pair = {}
    for a in range(4):
        for b in range(a):
            if total[a, b]:
                by_pair[f"{LEVELS[a]}>{LEVELS[b]}"] = {
                    "accuracy": float((wins[a, b] + 0.5 * ties[a, b]) / total[a, b]),
                    "n": int(total[a, b]),
                    "ties": int(ties[a, b]),
                }
    by_gap = {}
    for gap in (1, 2, 3):
        w = sum(wins[a, b] for a in range(4) for b in range(a) if a - b == gap)
        t = sum(ties[a, b] for a in range(4) for b in range(a) if a - b == gap)
        n_gap = sum(total[a, b] for a in range(4) for b in range(a) if a - b == gap)
        by_gap[gap] = {"accuracy": float((w + 0.5 * t) / n_gap) if n_gap else 0.0,
                       "n": int(n_gap), "ties": int(t)}
    return overall, matrix, counts, by_pair, by_gap


def plot_confusion(cm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    row = cm.sum(axis=1, keepdims=True)
    norm = cm / np.maximum(row, 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=220)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(PLOT_LEVELS, fontsize=10); ax.set_yticklabels(PLOT_LEVELS, fontsize=10)
    ax.set_xlabel("Predicted level", fontsize=11); ax.set_ylabel("GT level", fontsize=11)
    ax.set_title("CLIP-only baseline: confusion matrix (OOF)", fontsize=12, pad=10)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.1%}", ha="center", va="center",
                    fontsize=9, color="white" if norm[i, j] > 0.55 else "#1F2937")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, facecolor="white", bbox_inches="tight"); plt.close(fig)


def plot_pairwise(matrix, counts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    # show only the lower triangle: cell (row, col) = P(score_row > score_col)
    # for GT row > col.  The upper triangle is the same pair mirrored.
    masked = np.full((4, 4), np.nan)
    for a in range(4):
        for b in range(a):
            masked[a, b] = matrix[a, b]
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=220)
    im = ax.imshow(masked, cmap="RdYlGn", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(PLOT_LEVELS, fontsize=10); ax.set_yticklabels(PLOT_LEVELS, fontsize=10)
    ax.set_xlabel("GT level", fontsize=11); ax.set_ylabel("GT level", fontsize=11)
    ax.set_title("Within-carousel ranking consistency (higher is better)", fontsize=12, pad=10)
    for i in range(4):
        for j in range(i):
            ax.text(j, i, f"{matrix[i, j]:.3f}\n(n={counts[i, j]})",
                    ha="center", va="center", fontsize=8,
                    color="white" if matrix[i, j] < 0.7 else "#1F2937")
    ax.set_xlabel("GT level (lower)", fontsize=11)
    ax.set_ylabel("GT level (higher)", fontsize=11)
    ax.text(0.5, -0.18, "cell = P(score_row > score_col), ties = 0.5",
            transform=ax.transAxes, ha="center", fontsize=8, color="#666666")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, facecolor="white"); plt.close(fig)


def plot_scores(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    data = [[r["max_cos"] for r in rows if r["gt_level"] == i] for i in range(4)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=220)
    bp = ax.boxplot(data, labels=PLOT_LEVELS, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], ["#E8A6B8", "#F3C08A", "#8FD0A8", "#9DB8E8"]):
        patch.set_facecolor(color); patch.set_alpha(0.85)
    ax.set_ylabel("max CLIP cosine", fontsize=10)
    ax.set_title("Score distribution by GT level", fontsize=12)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(path, facecolor="white"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val-json", default=DEFAULT_VAL)
    ap.add_argument("--scores-json", default=DEFAULT_SCORES)
    ap.add_argument("--carousels-json", default=DEFAULT_CARS)
    ap.add_argument("--vision-emb", default=DEFAULT_VISION)
    ap.add_argument("--text-emb", default=DEFAULT_TEXT)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pairs, val, cars = load_pairs(args.val_json, args.scores_json,
                                  args.carousels_json, limit=args.limit)
    print(f"[data] pairs={len(pairs)} carousels={len({p['carousel_id'] for p in pairs})}")
    if args.limit:
        pairs = pairs[:args.limit]

    with np.load(args.vision_emb, allow_pickle=False) as z:
        vision = {k: z[k] for k in z.files}
    print(f"[data] vision embeddings={len(vision)}")

    queries = [p["query"] for p in pairs]
    text_cache = encode_queries(queries,
                                os.path.join(args.out_dir, "query_text_emb_l14.npz"),
                                args.text_emb)

    rows, missing_cars = score_pairs(pairs, vision, text_cache)
    print(f"[score] scored={len(rows)} missing_carousel={len(missing_cars)}")
    if missing_cars:
        print(f"[score] missing ids: {sorted(missing_cars)[:5]} ...")

    oof, labels, scores, global_thr, global_acc, fold_thr = predict_oof(rows)
    cm = confusion(labels, oof)
    acc = float((labels == oof).mean())
    per_class = {}
    for i, name in enumerate(LEVELS):
        tp = int(cm[i, i]); fn = int(cm[i].sum() - tp); fp = int(cm[:, i].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[name] = {"precision": prec, "recall": rec, "f1": f1,
                            "support": int(cm[i].sum())}
    macro_f1 = float(np.mean([v["f1"] for v in per_class.values()]))

    overall_pair, pair_mat, pair_counts, by_pair, by_gap = pairwise_stats(rows)

    # score stats per GT level
    score_stats = {}
    for i, name in enumerate(LEVELS):
        s = scores[labels == i]
        score_stats[name] = {
            "mean": float(s.mean()), "median": float(np.median(s)),
            "p10": float(np.quantile(s, 0.10)), "p90": float(np.quantile(s, 0.90)),
            "min": float(s.min()), "max": float(s.max()),
        }

    metrics = {
        "model": "CLIP ViT-L/14, frozen; score = max cosine over carousel images",
        "data": {
            "val_json": os.path.abspath(args.val_json),
            "pairs": len(rows),
            "carousels": len({r["carousel_id"] for r in rows}),
            "missing_carousel_embeddings": sorted(missing_cars),
            "gt_level_counts": {name: int((labels == i).sum()) for i, name in enumerate(LEVELS)},
        },
        "thresholds": {
            "order": ["low", "medium", "high"],
            "global": [float(x) for x in global_thr],
            "global_train_accuracy": float(global_acc),
            "cv_folds": fold_thr,
        },
        "level_accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_row_normalized": (cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)).tolist(),
        "pairwise_ranking": {
            "overall_accuracy": overall_pair,
            "by_level_pair": by_pair,
            "by_gap": by_gap,
            "matrix": pair_mat.tolist(),
            "counts": pair_counts.tolist(),
            "tie_rule": "ties count as 0.5",
        },
        "score_stats_by_gt_level": score_stats,
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # predictions.csv (OOF thresholds)
    pred_path = os.path.join(args.out_dir, "predictions.csv")
    with open(pred_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "carousel_id", "query", "gt_label", "gt_level", "gt_score",
            "pred_score_cos", "pred_score_01", "pred_label", "pred_level",
            "n_images", "max_cos", "mean_cos", "top3_cos"])
        writer.writeheader()
        for r, p in zip(rows, oof):
            writer.writerow({
                "carousel_id": r["carousel_id"], "query": r["query"],
                "gt_label": r["gt_label"], "gt_level": r["gt_level"],
                "gt_score": r["gt_score"], "pred_score_cos": r["max_cos"],
                "pred_score_01": r["score01"], "pred_label": ID_TO_LABEL[int(p)],
                "pred_level": int(p), "n_images": r["n_images"],
                "max_cos": r["max_cos"], "mean_cos": r["mean_cos"],
                "top3_cos": r["top3_cos"],
            })

    plot_confusion(cm, os.path.join(args.out_dir, "confusion_matrix.png"))
    plot_pairwise(pair_mat, pair_counts, os.path.join(args.out_dir, "pairwise_consistency.png"))
    plot_scores(rows, os.path.join(args.out_dir, "score_by_level.png"))

    print(json.dumps({
        "pairs": len(rows),
        "carousels": len({r["carousel_id"] for r in rows}),
        "level_accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "pairwise_overall": round(overall_pair, 4),
        "thresholds_global": [round(float(x), 4) for x in global_thr],
        "confusion_matrix": cm.tolist(),
        "by_gap": {k: round(v["accuracy"], 4) for k, v in by_gap.items()},
        "by_level_pair": {k: round(v["accuracy"], 4) for k, v in by_pair.items()},
        "out_dir": os.path.abspath(args.out_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
