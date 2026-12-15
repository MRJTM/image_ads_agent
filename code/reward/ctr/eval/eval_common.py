"""在同一个验证集上比较多个 run 的 checkpoint（消除"验证集不同"的混淆）。

  python3 code/reward/ctr/eval/eval_common.py --split-date 20261027 --strict-dates \
      --runs big5_v1_pool big6_ocr_pool --bootstrap 200

输出每个 run 的 AUC + 按 campaign 聚类的 95% CI；同时输出相对第一个 run 的
**配对 ΔAUC**（同一批 pair 上重采样同一批 campaign），比"看两个 CI 是否重叠"灵敏得多。
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT as _REPO_ROOT  # noqa: E402
from code.reward.ctr.data.dataset import OCR_SEQ_EMB_DIM, OCR_SEQ_STATS_DIM, PairDataset, collate, load_rows  # noqa: E402
from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1  # noqa: E402
from code.reward.ctr.train.train_ctr_rm_v1 import _auc  # noqa: E402

REPO_ROOT = str(_REPO_ROOT)
RUNS = os.path.join(REPO_ROOT, "tmp/output")


def resolve_run(name):
    """tmp/output 下的目录名是「日期_时间戳_任务名」，这里支持只用任务名（取最新一次）。"""
    p = name if os.path.isdir(name) else os.path.join(RUNS, name)
    if os.path.isdir(p):
        return p
    cands = sorted(p for p in glob.glob(os.path.join(RUNS, f"*_{name}"))
                   if "_eval_" not in os.path.basename(p)
                   and os.path.exists(os.path.join(p, "settings.json")))
    return cands[-1] if cands else None
FEED = os.path.join(REPO_ROOT, "tmp/benchmark/20261001_20261030_feed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-csv", default=os.path.join(FEED, "base_data/feed_pairs_all_v2_with_img_url.csv"))
    ap.add_argument("--split-date", type=int, default=20261027)
    ap.add_argument("--runs", nargs="+", default=["big4_v1_pool", "big4_v1_transformer", "big4_old_transformer"])
    ap.add_argument("--max-eval", type=int, default=0, help="0 = 用全部验证对")
    ap.add_argument("--strict-dates", action="store_true", help="严格日期切分（两侧都在同一侧）")
    ap.add_argument("--bootstrap", type=int, default=200, help="按 campaign 聚类的 bootstrap 次数")
    ap.add_argument("--ocr-emb", default=os.path.join(FEED, "feature/20261106_ocr_rapidocr-1.4.4", "ocr_emb_l14.npz"))
    ap.add_argument("--ocr-stats", default=os.path.join(FEED, "feature/20261106_ocr_rapidocr-1.4.4", "ocr_image_stats.npz"))
    args = ap.parse_args()

    with np.load(os.path.join(FEED, "feature/20261104_image_embedding_clip-L14", "vision_emb_l14.npz")) as z:
        vis = {k: z[k] for k in z.files}
    with np.load(os.path.join(FEED, "feature/20261104_image_embedding_clip-L14", "text_emb_l14.npz")) as z:
        txt = {k: z[k] for k in z.files}
    rows = load_rows(args.pairs_csv)

    ocr_emb = ocr_stats = None
    resolved = {n: resolve_run(n) for n in args.runs}
    use_ocr_any = any(resolved[n] and os.path.exists(os.path.join(resolved[n], "settings.json"))
                      and json.load(open(os.path.join(resolved[n], "settings.json"))).get("use_ocr")
                      for n in args.runs)
    if use_ocr_any:
        with np.load(args.ocr_emb, allow_pickle=False) as z:
            ocr_emb = {k: z[k] for k in z.files}
        with np.load(args.ocr_stats, allow_pickle=False) as z:
            ocr_stats = {k: z[k] for k in z.files}

    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    log(f"loaded features: vision={len(vis)} text={len(txt)} rows={len(rows)} ocr={0 if ocr_emb is None else len(ocr_emb)}")

    results = {}
    camps_ref = None
    y_ref = None
    for name in args.runs:
        run_dir = resolved.get(name)
        if run_dir is None:
            log(f"{name}: tmp/output 下找不到，跳过")
            continue
        ck_path = os.path.join(run_dir, "best.pt")
        if not os.path.exists(ck_path):
            ck_path = os.path.join(run_dir, "ckpt.pt")
        sp = os.path.join(run_dir, "settings.json")
        if not (os.path.exists(ck_path) and os.path.exists(sp)):
            log(f"{name}: 缺 ckpt/settings，跳过")
            continue
        s = json.load(open(sp))
        use_ocr = bool(s.get("use_ocr", False))
        ck = torch.load(ck_path, map_location="cpu")
        vocab = ck["vocab"]
        ds = PairDataset(rows, vis, txt, vocab, args.split_date, "val",
                         image_stats=None, ocr_stats=None, text_layout=None,
                         strict_dates=args.strict_dates,
                         ocr_seq_emb=ocr_emb if use_ocr else None,
                         ocr_seq_stats=ocr_stats if use_ocr else None)
        log(f"{name}: val pairs={len(ds)} ({os.path.basename(run_dir)})")
        n_eval = len(ds) if args.max_eval <= 0 else min(args.max_eval, len(ds))
        loader = DataLoader(Subset(ds, range(n_eval)), batch_size=256, collate_fn=collate)
        model = CTRRewardModelV1(struct_dim=ck["struct_dim"], vision_dim=768, text_dim=768,
                               vision_arch=s.get("vision_arch", "pool"),
                               fusion=s.get("fusion", "concat"),
                               adapter=bool(s.get("adapter", False)),
                               use_ocr=use_ocr,
                               ocr_in_dim=OCR_SEQ_EMB_DIM + OCR_SEQ_STATS_DIM,
                               ocr_arch=s.get("ocr_arch", "pool_pos"))
        model.load_state_dict(ck["model"])
        model.eval()
        scores, labels = [], []
        with torch.no_grad():
            for b in loader:
                va, ma, ta, qa, sa, oa, oma, vb, mb, tb, qb, sb, ob, omb, y, camp = b
                oa_s = model.score(va, ma, ta, qa, sa, oa, oma)
                ob_s = model.score(vb, mb, tb, qb, sb, ob, omb)
                scores.append((oa_s - ob_s).numpy()); labels.append(y.numpy())
        s_arr = np.concatenate(scores); y_arr = np.concatenate(labels)
        auc = _auc(y_arr, s_arr)
        camps = np.array([ds.samples[i][0]["campaign_id"] for i in range(n_eval)])
        results[name] = {"scores": s_arr, "labels": y_arr, "camps": camps, "auc": auc}
        if camps_ref is None:
            camps_ref, y_ref = camps, y_arr

    if not results:
        return
    uniq = np.unique(camps_ref)
    rng = np.random.default_rng(42)
    boot_idx = []
    for _ in range(args.bootstrap):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(camps_ref == c)[0] for c in pick])
        if len(np.unique(y_ref[idx])) < 2:
            continue
        boot_idx.append(idx)

    for name, r in results.items():
        boots = [_auc(r["labels"][i], r["scores"][i]) for i in boot_idx]
        lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan")))
        log(f"{name:28s} AUC={r['auc']:.4f}  95%CI=[{lo:.4f}, {hi:.4f}]  (n={len(r['labels'])}, campaigns={len(uniq)})")

    # 配对 ΔAUC：同一批 pair 上重采样同一批 campaign，直接比 AUC 差
    base_name = args.runs[0] if args.runs[0] in results else next(iter(results))
    base = results[base_name]
    for name, r in results.items():
        if name == base_name:
            continue
        if len(r["scores"]) != len(base["scores"]) or not np.array_equal(r["labels"], base["labels"]):
            log(f"{name}: 与 {base_name} 验证集不一致，跳过配对比较")
            continue
        deltas = [_auc(r["labels"][i], r["scores"][i]) - _auc(base["labels"][i], base["scores"][i])
                  for i in boot_idx]
        d = r["auc"] - base["auc"]
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        p = float(np.mean(np.array(deltas) <= 0))
        log(f"ΔAUC({name} - {base_name}) = {d:+.4f}  95%CI=[{lo:+.4f}, {hi:+.4f}]  P(Δ<=0)={p:.3f}")


    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(RUNS, f"{stamp}_eval_{args.runs[0]}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "eval_settings.json"), "w") as f:
        json.dump({"runs": args.runs, "split_date": args.split_date, "strict_dates": args.strict_dates,
                   "max_eval": args.max_eval, "bootstrap": args.bootstrap,
                   "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False, indent=2)
    print(f"[eval] results -> {out_dir}")


if __name__ == "__main__":
    main()
