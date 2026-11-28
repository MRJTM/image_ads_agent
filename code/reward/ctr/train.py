"""CTR reward model 训练入口。

  python3 reward/ctr/train.py --run-name smoke --limit-pairs 60 --epochs 2 --eval-every 20
  python3 reward/ctr/train.py --run-name full_v1 --epochs 8 --batch 256

产物（webs/data-vis 实验页读取）：runs/<run-name>/{settings.json, metrics.jsonl, ckpt.pt}
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import (OCR_SEQ_EMB_DIM, OCR_SEQ_STATS_DIM, PairDataset, build_vocab,
                     collate, load_rows, struct_dim)
from model import CTRRewardModel, pairwise_loss

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_PAIRS = os.path.join(REPO_ROOT, "data/carousel_reward/20261001_20261030_feed/feed_pairs_sampled_v2.csv")
DEFAULT_CACHE = os.path.join(REPO_ROOT, "tmp/cache/data")
RUNS_DIR = os.path.join(REPO_ROOT, "outputs")


def load_cache(cache_dir, vision_file="vision_emb.npz", text_file="text_emb.npz"):
    with np.load(os.path.join(cache_dir, vision_file), allow_pickle=False) as z:
        vision = {k: z[k] for k in z.files}
    with np.load(os.path.join(cache_dir, text_file), allow_pickle=False) as z:
        text = {k: z[k] for k in z.files}
    return vision, text


def _auc(labels, scores):
    """秩统计 AUC（不依赖 sklearn）：AUC = (正样本秩和 - n_pos(n_pos+1)/2) / (n_pos*n_neg)。"""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int((labels > 0.5).sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    # 处理并列分数：取平均秩
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    rank_sum_pos = ranks[labels > 0.5].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def apply_ablate(batch, mode):
    """消融：把指定输入分支置零（保持其余分支与模型结构不变）。"""
    if mode == "none":
        return batch
    va, ma, ta, qa, sa, oa, oma, vb, mb, tb, qb, sb, ob, omb, y, camp = batch
    if mode == "vision":
        va = torch.zeros_like(va); vb = torch.zeros_like(vb)
    elif mode == "text":
        ta = torch.zeros_like(ta); qa = torch.zeros_like(qa)
        tb = torch.zeros_like(tb); qb = torch.zeros_like(qb)
    elif mode == "struct":
        sa = torch.zeros_like(sa); sb = torch.zeros_like(sb)
    elif mode == "ocr":
        oa = torch.zeros_like(oa); ob = torch.zeros_like(ob)
        oma = torch.zeros_like(oma); omb = torch.zeros_like(omb)
    return (va, ma, ta, qa, sa, oa, oma, vb, mb, tb, qb, sb, ob, omb, y, camp)


def listwise_loss(s_a, s_b, y, camp, temp=1.0):
    """E8：把同一 campaign 在 batch 内的所有候选放在一起做 softmax，正样本是该对里 CTR 更高的一侧。"""
    terms = []
    for c in camp.unique():
        m = camp == c
        if int(m.sum()) < 2:
            continue
        sa, sb, yy = s_a[m], s_b[m], y[m]
        n = sa.numel()
        scores = torch.cat([sa, sb]) / temp
        idx_a = torch.arange(n, device=s_a.device)
        idx_b = idx_a + n
        idx = torch.where(yy > 0.5, idx_a, idx_b)
        logp = torch.log_softmax(scores, dim=0)
        terms.append(-logp[idx].mean())
    if not terms:
        return torch.nn.functional.binary_cross_entropy_with_logits(s_a - s_b, y)
    return torch.stack(terms).mean()


@torch.no_grad()
def evaluate(model, loader, device, ablate="none"):
    model.eval()
    scores, labels = [], []
    total_loss, n = 0.0, 0
    for batch in loader:
        batch = apply_ablate(tuple(t.to(device) for t in batch), ablate)
        va, ma, ta, qa, sa, oa, oma, vb, mb, tb, qb, sb, ob, omb, y, camp = batch
        out_a = model.score(va, ma, ta, qa, sa, oa, oma)
        out_b = model.score(vb, mb, tb, qb, sb, ob, omb)
        total_loss += float(torch.nn.functional.binary_cross_entropy_with_logits(out_a - out_b, y)) * len(y)
        n += len(y)
        scores.append((out_a - out_b).cpu().numpy())
        labels.append(y.cpu().numpy())
    model.train()
    if n == 0:
        return None, None, None
    s = np.concatenate(scores)
    l = np.concatenate(labels)
    auc = _auc(l, s)
    acc = float(((s > 0) == (l > 0.5)).mean())
    return total_loss / n, auc, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="smoke")
    ap.add_argument("--pairs-csv", default=DEFAULT_PAIRS)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--vision-emb", default="vision_emb.npz", help="视觉特征缓存文件名")
    ap.add_argument("--text-emb", default="text_emb.npz", help="文本特征缓存文件名")
    ap.add_argument("--vision-dim", type=int, default=512, help="视觉特征维度（CLIP-B/32=512，CLIP-L/14=768）")
    ap.add_argument("--text-dim", type=int, default=512, help="文本特征维度")
    ap.add_argument("--image-stats", action="store_true", help="E3：把低层图像统计（14 维）拼入结构特征")
    ap.add_argument("--ocr-stats", action="store_true", help="E2：把图内文字 OCR 统计（16 维）拼入结构特征")
    ap.add_argument("--text-layout", action="store_true", help="E2-lite：把图内文字区域布局（10 维）拼入结构特征")
    ap.add_argument("--split-date", type=int, default=20261024, help="yyyymmdd，该日及之后作为 holdout（默认最后 7 天）")
    ap.add_argument("--strict-dates", action="store_true",
                    help="严格日期切分：两侧日期都在同一侧，跨切分点的 pair 丢弃（embargo）")
    ap.add_argument("--split-mode", choices=["time", "random", "campaign"], default="time",
                    help="切分方式：time=按日期；random=按 pair 随机；campaign=按广告分组（同 campaign 不跨集）")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=200, help="每 N 步评估一次")
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--max-eval", type=int, default=0, help="评估最多用多少对；0 = 全量验证集")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-threads", type=int, default=16)
    ap.add_argument("--ablate", choices=["none", "vision", "struct", "text", "ocr"], default="none",
                    help="消融实验：把指定输入分支置零")
    ap.add_argument("--vision-arch", choices=["pool", "pool_pos", "transformer"], default="pool",
                    help="E4/E5：pool=基线；pool_pos=位置+首图头；transformer=图集内 self-attention")
    ap.add_argument("--fusion", choices=["concat", "crossattn"], default="concat",
                    help="E7：concat=基线；crossattn=文本 query 对图像 token 的 cross-attention")
    ap.add_argument("--adapter", action="store_true", help="E6-lite：融合向量上的瓶颈 adapter")
    ap.add_argument("--use-ocr", action="store_true", help="E9：加入按图片顺序的 OCR 文本分支")
    ap.add_argument("--ocr-seq-emb", default=os.path.join(REPO_ROOT, "data/carousel_reward/20261001_20261030_feed/ocr/ocr_emb_l14.npz"),
                    help="ocr_emb_l14.npz（每图 OCR 文本向量）")
    ap.add_argument("--ocr-seq-stats", default=os.path.join(REPO_ROOT, "data/carousel_reward/20261001_20261030_feed/ocr/ocr_image_stats.npz"),
                    help="ocr_image_stats.npz（每图 OCR 统计）")
    ap.add_argument("--ocr-arch", choices=["pool", "pool_pos", "transformer"], default="pool_pos",
                    help="OCR 序列编码器：pool_pos=位置嵌入+首图头（默认），pool=不看顺序，transformer=图间互看")
    ap.add_argument("--loss", choices=["pairwise", "listwise"], default="pairwise",
                    help="E8：pairwise=成对 BCE；listwise=同 campaign 组内 softmax")
    args = ap.parse_args()

    torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RUNS_DIR, f"{stamp}_{args.run_name}")
    os.makedirs(run_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.jsonl")

    rows = load_rows(args.pairs_csv)
    if args.limit_pairs:
        rows = rows[: args.limit_pairs]
    vision, text = load_cache(args.cache_dir, args.vision_emb, args.text_emb)
    stats = None
    if args.image_stats:
        with np.load(os.path.join(args.cache_dir, "image_stats.npz"), allow_pickle=False) as z:
            stats = {k: z[k] for k in z.files}
        print(f"[e3] image_stats entries: {len(stats)}")
    ocr = None
    if args.ocr_stats:
        with np.load(os.path.join(args.cache_dir, "ocr_stats.npz"), allow_pickle=False) as z:
            ocr = {k: z[k] for k in z.files}
        print(f"[e2] ocr_stats entries: {len(ocr)}")
    tl = None
    if args.text_layout:
        with np.load(os.path.join(args.cache_dir, "text_layout.npz"), allow_pickle=False) as z:
            tl = {k: z[k] for k in z.files}
        print(f"[e2l] text_layout entries: {len(tl)}")
    ocr_seq_emb = ocr_seq_stats = None
    if args.use_ocr:
        with np.load(args.ocr_seq_emb, allow_pickle=False) as z:
            ocr_seq_emb = {k: z[k] for k in z.files}
        with np.load(args.ocr_seq_stats, allow_pickle=False) as z:
            ocr_seq_stats = {k: z[k] for k in z.files}
        print(f"[e9] ocr emb={len(ocr_seq_emb)} stats={len(ocr_seq_stats)} arch={args.ocr_arch}")
    sd = struct_dim(args.image_stats, args.ocr_stats, args.text_layout)
    vocab = build_vocab(rows)

    train_ds = PairDataset(rows, vision, text, vocab, args.split_date, "train", args.split_mode,
                           image_stats=stats, ocr_stats=ocr, text_layout=tl,
                           strict_dates=args.strict_dates,
                           ocr_seq_emb=ocr_seq_emb, ocr_seq_stats=ocr_seq_stats)
    val_ds = PairDataset(rows, vision, text, vocab, args.split_date, "val", args.split_mode,
                         image_stats=stats, ocr_stats=ocr, text_layout=tl,
                         strict_dates=args.strict_dates,
                         ocr_seq_emb=ocr_seq_emb, ocr_seq_stats=ocr_seq_stats)
    if args.limit_pairs and len(val_ds) == 0:  # 冒烟：没有 holdout 时切 20% 当验证
        n = len(train_ds)
        idx = list(range(n))
        val_ds = Subset(train_ds, idx[int(n * 0.8):])
        train_ds = Subset(train_ds, idx[: int(n * 0.8)])
    print(f"[data] train={len(train_ds)} val={len(val_ds)} struct_dim={sd}")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=0)
    n_tr_eval = len(train_ds) if args.max_eval <= 0 else min(args.max_eval, len(train_ds))
    n_va_eval = len(val_ds) if args.max_eval <= 0 else min(args.max_eval, len(val_ds))
    eval_train_loader = DataLoader(Subset(train_ds, range(n_tr_eval)), batch_size=args.batch, collate_fn=collate)
    eval_val_loader = DataLoader(Subset(val_ds, range(n_va_eval)), batch_size=args.batch, collate_fn=collate) if len(val_ds) else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CTRRewardModel(struct_dim=sd, vision_dim=args.vision_dim, text_dim=args.text_dim,
                           vision_arch=args.vision_arch, fusion=args.fusion,
                           adapter=args.adapter, use_ocr=args.use_ocr,
                           ocr_in_dim=OCR_SEQ_EMB_DIM + OCR_SEQ_STATS_DIM,
                           ocr_arch=args.ocr_arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"[device] {device}")

    settings = {
        "run_name": args.run_name, "run_dir": os.path.basename(run_dir), "pairs_csv": os.path.relpath(args.pairs_csv, REPO_ROOT),
        "train_pairs": len(train_ds), "val_pairs": len(val_ds), "split_date": args.split_date,
        "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
        "weight_decay": args.weight_decay, "eval_every": args.eval_every,
        "loss": "pairwise BCE(sigmoid(s_a - s_b)) + L2", "optimizer": "Adam",
        "struct_dim": sd,
        "image_stats": args.image_stats,
        "ocr_stats": args.ocr_stats, "text_layout": args.text_layout,
        "use_ocr": args.use_ocr, "ocr_arch": args.ocr_arch,
        "ocr_emb_file": os.path.basename(args.ocr_seq_emb) if args.use_ocr else None,
        "ocr_stats_file": os.path.basename(args.ocr_seq_stats) if args.use_ocr else None,
        "vision_encoder": os.environ.get("CTR_CLIP_MODEL", "openai/clip-vit-base-patch32"),
        "vision_pool": "attention", "vision_dim": args.vision_dim, "text_dim": args.text_dim, "frozen_encoders": True,
        "vision_emb_file": args.vision_emb,
        "ablate": args.ablate, "vision_arch": args.vision_arch, "fusion": args.fusion,
        "adapter": args.adapter, "loss_type": args.loss,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(run_dir, "settings.json"), "w") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)
    print("[settings]", json.dumps(settings, ensure_ascii=False))

    global_step = 0
    best_val = -1.0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        for batch in train_loader:
            batch = apply_ablate(tuple(t.to(device) for t in batch), args.ablate)
            va, ma, ta, qa, sa, oa, oma, vb, mb, tb, qb, sb, ob, omb, y, camp = batch
            out_a = model.score(va, ma, ta, qa, sa, oa, oma)
            out_b = model.score(vb, mb, tb, qb, sb, ob, omb)
            if args.loss == "listwise":
                loss = listwise_loss(out_a, out_b, y, camp) + 1e-4 * sum(
                    p.pow(2).sum() for p in model.mlp.parameters())
            else:
                loss = pairwise_loss(out_a, out_b, y, model=model)
            opt.zero_grad()
            loss.backward()
            opt.step()
            global_step += 1

            if global_step % args.eval_every == 0 or global_step == 1:
                tr_loss, tr_auc, tr_acc = evaluate(model, eval_train_loader, device, args.ablate)
                val_loss, val_auc, val_acc = evaluate(model, eval_val_loader, device, args.ablate) if eval_val_loader else (None, None, None)
                rec = {
                    "step": global_step, "epoch": epoch, "loss": round(float(loss), 5),
                    "lr": opt.param_groups[0]["lr"],
                    "train_loss": round(tr_loss, 5) if tr_loss is not None else None,
                    "train_auc": round(tr_auc, 4) if tr_auc is not None else None,
                    "train_acc": round(tr_acc, 4) if tr_acc is not None else None,
                    "val_loss": round(val_loss, 5) if val_loss is not None else None,
                    "val_auc": round(val_auc, 4) if val_auc is not None else None,
                    "val_acc": round(val_acc, 4) if val_acc is not None else None,
                    "elapsed_s": round(time.time() - t0, 1),
                }
                with open(metrics_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[eval] {rec}")
                if val_auc is not None and val_auc > best_val:
                    best_val = val_auc
                    torch.save({"model": model.state_dict(), "vocab": vocab, "struct_dim": sd},
                               os.path.join(run_dir, "best.pt"))

    torch.save({"model": model.state_dict(), "vocab": vocab, "struct_dim": sd},
               os.path.join(run_dir, "ckpt.pt"))
    if best_val > 0:
        # 保证 best.pt 存在（本轮没有新 best 时沿用已有）
        pass
    with open(os.path.join(run_dir, "done.json"), "w") as f:
        json.dump({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": global_step,
                   "best_val_auc": best_val}, f)
    print(f"[done] steps={global_step} best_val_auc={best_val}")


if __name__ == "__main__":
    main()
