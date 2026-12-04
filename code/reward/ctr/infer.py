"""CTR reward model 推理：给一个 carousel（+ query/title/结构化上下文）打一个分。

  # 单条打分
  python3 reward/ctr/infer.py --run full_v1 --aweme 7690605390081346836 \
      --title "Unbeatable pricing" --query "" --l1 Commerce --country GB --inventory-type 11233001

  # 对比两条（输出 P(A 优于 B)）
  python3 reward/ctr/infer.py --run full_v1 --pair-csv-row 0

分数是相对的（同一广告内比较才有意义），不是 pCTR。
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

# `dataset` / `model` 是 code/reward/ctr 下的本地模块，必须解析到本目录。
# 训练进程会把 code/rl 放到 sys.path 前面，而 code/rl/dataset.py 同名，
# 一旦被它抢到就会 ImportError: cannot import name 'CAT_FIELDS'（整步 reward 归零）。
_CTR_DIR = os.path.dirname(os.path.abspath(__file__))
if _CTR_DIR not in sys.path:
    sys.path.insert(0, _CTR_DIR)
_cached_ds = sys.modules.get("dataset")
if _cached_ds is not None and os.path.dirname(getattr(_cached_ds, "__file__", "") or "") != _CTR_DIR:
    del sys.modules["dataset"]

from dataset import CAT_FIELDS, FEED_QUERY_TOKEN, MAX_IMAGES, NUM_DIM, STRUCT_DIM, load_rows  # noqa: E402
from model import CTRRewardModel  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_PAIRS = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed/feed_pairs_sampled_v2.csv")
DEFAULT_CACHE = os.path.join(REPO_ROOT, "tmp/cache/data")
RUNS_DIR = os.path.join(REPO_ROOT, "outputs")

FIELD_TO_COL = {
    "l1_vertical_tag": "l1_vertical_tag", "l2_vertical_tag": "l2_vertical_tag",
    "l3_vertical_tag": "l3_vertical_tag", "l4_vertical_tag": "l4_vertical_tag",
    "country": "deliver_country_code", "adgroup_text_language": "adgroup_text_language",
    "adgroup_optimize_goal": "adgroup_optimize_goal", "inventory_type": "inventory_type",
    "ad_type": "ad_type", "is_smb_advertiser": "is_smb_advertiser",
}


def resolve_run(name):
    p = name if os.path.isdir(name) else os.path.join(RUNS_DIR, name)
    if os.path.isdir(p):
        return p
    cands = sorted(p for p in glob.glob(os.path.join(RUNS_DIR, f"*_{name}"))
                   if "_eval_" not in os.path.basename(p))
    return cands[-1] if cands else os.path.join(RUNS_DIR, name)


def load_run(run_name, cache_dir=DEFAULT_CACHE):
    ckpt = torch.load(os.path.join(resolve_run(run_name), "ckpt.pt"), map_location="cpu")
    model = CTRRewardModel(struct_dim=ckpt["struct_dim"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    with np.load(os.path.join(cache_dir, "vision_emb.npz"), allow_pickle=False) as z:
        vision = {k: z[k] for k in z.files}
    with np.load(os.path.join(cache_dir, "text_emb.npz"), allow_pickle=False) as z:
        text = {k: z[k] for k in z.files}
    return model, vision, text, ckpt["vocab"]


def _struct_vec(vocab, attrs):
    vec = []
    for name, dim in CAT_FIELDS:
        key = str(attrs.get(FIELD_TO_COL[name], "__MISSING__") or "__MISSING__").strip()
        one = np.zeros(dim, dtype=np.float32)
        one[vocab[name].get(key, 0) % dim] = 1.0
        vec.append(one)
    n_img = min(int(attrs.get("n_img", 0)), MAX_IMAGES) / MAX_IMAGES
    age_norm = min(1.0, np.log1p(max(0, int(attrs.get("age", 0)))) / np.log1p(90))
    vec.append(np.array([n_img, age_norm], dtype=np.float32))
    return np.concatenate(vec)


def score_one(model, vision, text, vocab, aweme, title="", query="", attrs=None):
    aweme = str(aweme)
    if aweme not in vision:
        raise KeyError(f"aweme {aweme} 没有图片特征（先跑 prepare_data.py）")
    v = np.asarray(vision[aweme], dtype=np.float32)[:MAX_IMAGES]
    mask = np.zeros(MAX_IMAGES, dtype=bool)
    mask[: len(v)] = True
    vis = np.zeros((MAX_IMAGES, v.shape[1]), dtype=np.float32)
    vis[: len(v)] = v
    t = text.get((title or "").strip() or FEED_QUERY_TOKEN, text[FEED_QUERY_TOKEN])
    q = text.get((query or "").strip() or FEED_QUERY_TOKEN, text[FEED_QUERY_TOKEN])
    attrs = dict(attrs or {})
    attrs.setdefault("n_img", len(v))
    st = _struct_vec(vocab, attrs)
    with torch.no_grad():
        s = model.score(
            torch.from_numpy(vis[None]), torch.from_numpy(mask[None]),
            torch.from_numpy(np.asarray(t, dtype=np.float32)[None]),
            torch.from_numpy(np.asarray(q, dtype=np.float32)[None]),
            torch.from_numpy(st[None]),
        )
    return float(s[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="runs/<run> 目录名")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--pairs-csv", default=DEFAULT_PAIRS)
    ap.add_argument("--aweme", help="单条打分：aweme id")
    ap.add_argument("--title", default="")
    ap.add_argument("--query", default="")
    for name, col in FIELD_TO_COL.items():
        ap.add_argument("--" + name.replace("_", "-"), dest=name, default=None)
    ap.add_argument("--n-img", dest="n_img", type=int, default=0)
    ap.add_argument("--age", type=int, default=0)
    ap.add_argument("--pair-csv-row", type=int, default=None, help="对比 CSV 第 N 行的一对")
    args = ap.parse_args()

    model, vision, text, vocab = load_run(args.run, args.cache_dir)

    if args.pair_csv_row is not None:
        rows = load_rows(args.pairs_csv)
        r = rows[args.pair_csv_row]
        scores = {}
        for side in ("a", "b"):
            attrs = {FIELD_TO_COL[n]: r.get(f"{FIELD_TO_COL[n]}_{side}") for n, _ in CAT_FIELDS}
            attrs["n_img"] = 0
            scores[side] = score_one(model, vision, text, vocab, r[f"aweme_{side}"],
                                     r.get(f"title_{side}", ""), r.get(f"query_{side}", ""), attrs)
        p = 1 / (1 + np.exp(-(scores["a"] - scores["b"])))
        print(json.dumps({
            "aweme_a": r["aweme_a"], "aweme_b": r["aweme_b"],
            "score_a": round(scores["a"], 4), "score_b": round(scores["b"], 4),
            "P(a 优于 b)": round(float(p), 4),
            "真实 ctr_a": r.get("ctr_a"), "真实 ctr_b": r.get("ctr_b"),
            "label": int(float(r["ctr_a"]) > float(r["ctr_b"])),
        }, ensure_ascii=False, indent=2))
        return

    if not args.aweme:
        ap.error("需要 --aweme 或 --pair-csv-row")
    attrs = {n: getattr(args, n) for n, _ in CAT_FIELDS}
    attrs["n_img"] = args.n_img
    attrs["age"] = args.age
    s = score_one(model, vision, text, vocab, args.aweme, args.title, args.query, attrs)
    print(json.dumps({"aweme": args.aweme, "score": round(s, 4)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
