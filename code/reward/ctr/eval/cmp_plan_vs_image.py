"""在同一批 pair 上对比「图像版 CTR RM」和「plan 版 CTR RM」，消除验证集差异。

- 只保留：pair 两侧都有 vision_emb_l14 和 plan_emb 的样本（交集），时间切分 20261024 + strict
- 每个 run 按 settings.json 自动选特征源（vision_dim==512 → plan_emb，否则 vision_emb_l14）
- 输出 AUC + 按 campaign 聚类的 95% CI，以及与第一个 run 的配对 ΔAUC

  python3 code/reward/ctr/eval/cmp_plan_vs_image.py --runs <a> <b> <c>
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
CTR = os.path.join(os.path.dirname(HERE), "ctr")
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
from code.reward.ctr.data.dataset import PairDataset, collate  # noqa: E402
from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1  # noqa: E402
from code.reward.ctr.train.train_ctr_rm_v1 import _auc  # noqa: E402

REPO = str(REPO_ROOT)
FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
CACHE = os.path.join(REPO, "tmp/cache/data")
RUNS = os.path.join(REPO, "tmp/output")
SRC_DIRS = (CACHE, FEED, os.path.join(FEED, "feature/20261104_image_embedding_clip-L14"))


def feat_path(name, vdim, settings):
    """按 settings.vision_emb_file 定位该 run 的视觉侧特征文件（缺省回落到历史约定）。"""
    vf = str((settings or {}).get("vision_emb_file") or "")
    if vf.endswith(".npz"):
        for base in SRC_DIRS:
            p = os.path.join(base, vf)
            if os.path.exists(p):
                return p
    if "plan" in name:
        return os.path.join(FEED, "feature/20261125_plan_emb_b32/plan_emb.npz")
    return (os.path.join(CACHE, "vision_emb.npz") if vdim == 512
            else os.path.join(FEED, "feature/20261104_image_embedding_clip-L14", "vision_emb_l14.npz"))


def resolve(name):
    p = name if os.path.isdir(name) else os.path.join(RUNS, name)
    if os.path.isdir(p):
        return p
    cands = sorted(g for g in glob.glob(os.path.join(RUNS, f"*_{name}"))
                   if os.path.exists(os.path.join(g, "settings.json")) and "_eval_" not in g)
    return cands[-1] if cands else None


def load_npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def auc_ci(scores, labels, camps, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    base = _auc(torch.tensor(scores), torch.tensor(labels))
    uniq = np.unique(camps)
    by = {c: np.where(camps == c)[0] for c in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[c] for c in pick])
        vals.append(_auc(torch.tensor(np.asarray(scores)[idx]), torch.tensor(np.asarray(labels)[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return base, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split-date", type=int, default=20261024)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--non-strict", action="store_true", help="对照组：用训练时的非严格时间切分（含跨边界 pair）")
    args = ap.parse_args()

    CACHE = os.path.join(REPO, "tmp/cache/data")
    src = {
        "v512": load_npz(os.path.join(CACHE, "vision_emb.npz")),      # CLIP-B/32 图像塔
        "t512": load_npz(os.path.join(CACHE, "text_emb.npz")),        # CLIP-B/32 文本塔
        "p512": load_npz(os.path.join(FEED, "feature/20261125_plan_emb_b32/plan_emb.npz")),         # plan 文本塔（B/32）
        "v768": load_npz(os.path.join(FEED, "feature/20261104_image_embedding_clip-L14", "vision_emb_l14.npz")),
        "t768": load_npz(os.path.join(FEED, "feature/20261104_image_embedding_clip-L14", "text_emb_l14.npz")),
    }
    import csv
    allrows = list(csv.DictReader(open(os.path.join(FEED, "feed_pairs_all_v2_with_img_url.csv"))))

    def dims_of(d):
        ck = torch.load(os.path.join(d, "ckpt.pt") if os.path.exists(os.path.join(d, "ckpt.pt"))
                        else os.path.join(d, "best.pt"), map_location="cpu")
        sd = ck["model"]
        key = next((k for k in ("title_proj.weight",) if k in sd), None)
        tdim = sd[key].shape[1] if key else 768
        vk = next((k for k in sd if k.startswith("vision_enc.pool.score.0.weight")), None)
        vdim = sd[vk].shape[1] if vk else tdim
        return ck, vdim, tdim, sd

    # 交集：所有 run 需要的特征都有
    need = set()
    loaded = {}
    for name in args.runs:
        d = resolve(name)
        if d is None:
            continue
        ck, vdim, tdim, sd = dims_of(d)
        s0 = json.load(open(os.path.join(d, "settings.json")))
        loaded[name] = (d, ck, vdim, tdim, sd, s0)
        # 只按“视觉侧特征源”求交集；文本缺失在 PairDataset 里是零填充，不参与过滤
        need.add("p512" if ("plan" in name) else ("v512" if vdim == 512 else "v768"))
    rows = [r for r in allrows
            if all(r[c] in src[k] for k in need for c in ("aweme_a", "aweme_b"))]
    print(f"common pairs: {len(rows)} (need={sorted(need)})", flush=True)

    base_scores = None
    print(f"{'run':44s} {'AUC':>7s} {'95%CI':>17s} {'ΔAUC vs first':>14s}")
    for i, name in enumerate(args.runs):
        if name not in loaded:
            print(f"{name}: not found"); continue
        d, ck, vdim, tdim, sd, s = loaded[name]
        if vdim == 512:
            feats = src["p512"] if "plan" in name else src["v512"]
        else:
            feats = src["v768"]
        txt = src["t512"] if tdim == 512 else src["t768"]
        ds = PairDataset(rows, feats, txt, ck["vocab"], args.split_date, "val",
                         strict_dates=not args.non_strict)
        model = CTRRewardModelV1(struct_dim=ck["struct_dim"], vision_dim=vdim, text_dim=tdim,
                               vision_arch=s.get("vision_arch", "pool"), fusion=s.get("fusion", "concat"),
                               adapter=bool(s.get("adapter", False)))
        sd = {k.replace("vision_pool.", "vision_enc.pool.") if k.startswith("vision_pool.") else k: v
              for k, v in ck["model"].items()}
        model.load_state_dict(sd, strict=False)
        model.eval()

        # 与训练同口径：pair 级打分差 (a - b) 作分数，label = a 的 CTR 更高
        scores, labels, camps = [], [], []
        with torch.no_grad():
            for b in DataLoader(ds, batch_size=256, collate_fn=collate):
                va, ma, ta, qa, sa, _oa, _oma, vb, mb, tb, qb, sb, _ob, _omb, y, camp = b
                scores += [(model.score(va, ma, ta, qa, sa) - model.score(vb, mb, tb, qb, sb)).view(-1)]
                labels += [y]
                camps += [camp]
        scores = torch.cat(scores).numpy(); labels = torch.cat(labels).numpy(); camps = torch.cat(camps).numpy()
        a, lo, hi = auc_ci(scores, labels, camps, args.bootstrap)
        delta = ""
        if i == 0:
            base_scores = scores
        else:
            diff = a - _auc(torch.tensor(base_scores), torch.tensor(labels))
            delta = f"{diff:+.4f}"
        print(f"{os.path.basename(d)[:44]:44s} {a:7.4f} [{lo:.4f},{hi:.4f}] {delta:>14s}", flush=True)


if __name__ == "__main__":
    main()