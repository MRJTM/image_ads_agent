"""CTR reward model 推理：给一个 carousel（+ query/title/结构化上下文）打一个分。

  # 单条打分
  python3 code/reward/ctr/inference/infer.py --run full_v1 --aweme 7690605390081346836 \
      --title "Unbeatable pricing" --query "" --l1 Commerce --country GB --inventory-type 11233001

  # 对比两条（输出 P(A 优于 B)）
  python3 code/reward/ctr/inference/infer.py --run full_v1 --pair-csv-row 0

  # 768 维 / 带 plan 分支（use_ocr）的模型：结构自动从 ckpt 的 config 恢复，只需给对特征文件
  python3 code/reward/ctr/inference/infer.py --run <run> --cache-dir <dir> --vision-emb vision_emb_l14.npz \
      --text-emb text_emb_l14.npz --ocr-seq-emb plan_emb_E0_en.npz --aweme <id>

分数是相对的（同一广告内比较才有意义），不是 pCTR；不能跨 campaign 比较原始差。

train/serve 一致性（item 49 Step 1，review §4）：
  [x] 结构超参来自 ckpt["config"]（model_from_ckpt），不来自默认值
  [x] struct 走 dataset.build_struct_vec，与训练同一实现（字段名、取模、n_img、age、扩展特征）
  [x] pairs CSV 的列名走 dataset.COL：country_a/b、ad_type（旧实现取 deliver_country_code / ad_type_a，永远缺失）
  [x] n_img 默认取视觉特征张数，age 由 date / creative_create_date 算（旧实现固定 0）
  [x] title/query 的 [FEED] 回退与训练一致
  [x] use_ocr（plan / OCR 序列分支）的模型必须传 --ocr-seq-emb，否则报错（旧实现静默只用图像）
  [x] 分数口径 sigmoid(s_a - s_b)，不额外 softmax/归一
  [x] dtype：模型 fp32；npz 里的 fp16 特征在这里 cast 成 fp32（与训练一致）
  [x] batch 组成不影响输出（无 BN）；按 aweme 去重后一次前向
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

# `dataset` / `model` 是 code/reward/ctr 下的本地模块，必须解析到本目录。
# 训练进程会把 code/agent 放到 sys.path 前面，而 code/agent/data/dataset.py 同名，
# 一旦被它抢到就会 ImportError: cannot import name 'CAT_FIELDS'（整步 reward 归零）。
_CTR_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_cached_ds = sys.modules.get("dataset")
if _cached_ds is not None and os.path.dirname(getattr(_cached_ds, "__file__", "") or "") != _CTR_DIR:
    del sys.modules["dataset"]

from code.paths import REPO_ROOT as _REPO_ROOT  # noqa: E402
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from code.reward.ctr.data.dataset import (
    CAT_FIELDS, FEED_QUERY_TOKEN, MAX_IMAGES, NUM_DIM, STRUCT_DIM, age_days, build_seq, build_struct_vec, load_rows, norm_feature_flags, pair_side_attrs,
)
from code.reward.ctr.model.ctr_rm_v1 import model_from_ckpt  # noqa: E402

REPO_ROOT = str(_REPO_ROOT)
DEFAULT_PAIRS = os.path.join(REPO_ROOT, "tmp/benchmark/20261001_20261030_feed/base_data/feed_pairs_sampled_v2.csv")
DEFAULT_CACHE = os.path.join(REPO_ROOT, "tmp/cache/data")
RUNS_DIR = os.path.join(REPO_ROOT, "tmp/output")

# 旧别名表（保留给外部调用方，如 ctr_v3/v3common.py 用它当 attrs 的键）。
# 注意：这里的值**不是** pairs CSV 的列名——CSV 列名只有一个来源 dataset.COL（country_a/b、ad_type）。
# _struct_vec 现在先按规范字段名（CAT_FIELDS 的 name，也是本 CLI 的参数名）取值，取不到才退回这里的别名。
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


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_run(run_name, cache_dir=DEFAULT_CACHE, vision_file="vision_emb.npz", text_file="text_emb.npz",
             ocr_seq_emb=None, ocr_seq_stats=None):
    """加载 run 的模型与特征表，返回打分上下文 dict（传给 score_one / score_units）。

    P0-1：模型结构来自 ckpt["config"]（vision_dim / text_dim / vision_arch / fusion / adapter / use_ocr /
    ocr_* / struct_dim / feature_flags / use_missing），没有 config 的旧 ckpt 由 model_from_ckpt 告警后退回默认值。
    vision_file / text_file 是 cache_dir 下的文件名；ocr_seq_emb 是 use_ocr 模型的 per-image 序列特征 npz
    （E9 的 OCR 文本向量，或 I1 的 plan_emb），不传则 use_ocr 模型打分时直接报错。
    """
    ckpt = torch.load(os.path.join(resolve_run(run_name), "ckpt.pt"), map_location="cpu")
    model, _ = model_from_ckpt(ckpt)
    model.load_state_dict(ckpt["model"])
    model.eval()

    def feat(p):                       # 序列特征 npz：绝对路径 / 当前目录可直接打开就用它，否则按 cache-dir 下的文件名
        if not p:
            return None
        return p if (os.path.isabs(p) or os.path.exists(p)) else os.path.join(cache_dir, p)

    seq_emb, seq_stats = feat(ocr_seq_emb), feat(ocr_seq_stats)
    return {
        "model": model, "ckpt": ckpt, "vocab": ckpt["vocab"],
        "vision": load_npz(os.path.join(cache_dir, vision_file)),
        "text": load_npz(os.path.join(cache_dir, text_file)),
        "flags": norm_feature_flags((ckpt.get("config") or {}).get("feature_flags")),
        "seq_emb": load_npz(seq_emb) if seq_emb else None,
        "seq_stats": load_npz(seq_stats) if seq_stats else None,
    }


def _struct_vec(vocab, attrs, feature_flags=None):
    """attrs → struct 向量（dataset.build_struct_vec 的薄封装）。

    attrs 的键：规范字段名（country / ad_type ...，推荐）；兼容旧别名（FIELD_TO_COL：deliver_country_code ...）。
    n_img / age 可选（0 = 未知；score_units 会用视觉特征张数补 n_img）。
    feature_flags 打开的扩展特征（image_stats / ocr_stats / text_layout）从 attrs[同名键] 取数组，缺则补零。
    """
    flags = norm_feature_flags(feature_flags)
    cat = {}
    for name, _ in CAT_FIELDS:
        v = attrs.get(name)
        if v is None and FIELD_TO_COL.get(name) != name:
            v = attrs.get(FIELD_TO_COL[name])
        cat[name] = v
    return build_struct_vec(
        vocab, cat, n_img=int(attrs.get("n_img", 0) or 0), age=int(attrs.get("age", 0) or 0),
        feature_flags=flags, features={f: attrs.get(f) for f in flags if flags[f]})


def _side_inputs(ctx, aweme, title, query, attrs):
    """一条 carousel 的模型输入，构造函数与训练侧 PairDataset._side 完全相同。"""
    vision, text, model = ctx["vision"], ctx["text"], ctx["model"]
    aweme = str(aweme)
    if aweme not in vision:
        raise KeyError(f"aweme {aweme} 没有图片特征（先跑 prepare_data.py）")
    v = np.asarray(vision[aweme], dtype=np.float32)[:MAX_IMAGES]
    mask = np.zeros(MAX_IMAGES, dtype=bool)
    mask[: len(v)] = True
    vis = np.zeros((MAX_IMAGES, v.shape[1]), dtype=np.float32)
    vis[: len(v)] = v
    t = np.asarray(text.get((title or "").strip() or FEED_QUERY_TOKEN, text[FEED_QUERY_TOKEN]), dtype=np.float32)
    q = np.asarray(text.get((query or "").strip() or FEED_QUERY_TOKEN, text[FEED_QUERY_TOKEN]), dtype=np.float32)
    attrs = dict(attrs or {})
    if not attrs.get("n_img"):
        attrs["n_img"] = len(v)          # 训练口径 n_img = 图片张数（旧实现固定 0）
    st = _struct_vec(ctx["vocab"], attrs, ctx["flags"])
    ocr = ocr_mask = None
    if getattr(model, "use_ocr", False):
        # 旧路径（没有 [MISSING]）下不给 plan 会"静默只用图像"，与训练不等价 → 直接报错；
        # use_missing 模型没有 plan 时按"plan 缺失"走 [MISSING]_plan（ocr=None）。
        if ctx["seq_emb"] is None:
            if not getattr(model, "use_missing", False):
                raise KeyError("use_ocr 模型必须提供 per-image 序列特征（--ocr-seq-emb：I1 的 plan_emb / E9 的 OCR）；"
                               "不传会与训练不等价")
        else:
            seq, m = build_seq(ctx["seq_emb"], ctx["seq_stats"], aweme, model.ocr_in_dim)
            if m.any() or getattr(model, "use_missing", False):
                # use_missing 模型即使该 aweme 没有 plan 也返回全 False 的 mask（而不是 None），
                # 这样同一个 batch 里"有 plan / 没 plan"的 unit 可以混在一起前向，缺的走 [MISSING]_plan。
                ocr, ocr_mask = seq, m
            else:
                raise KeyError(f"aweme {aweme} 没有 per-image 序列特征（plan/OCR），该模型没有 [MISSING]_plan，无法打分")
    return vis, mask, t, q, st, ocr, ocr_mask


def _t(x, dtype=None):
    return torch.as_tensor(np.asarray(x), dtype=dtype if dtype is not None else torch.float32)


def _hashable(v):
    """attrs 取值 → 可哈希键（numpy 数组按 shape/dtype/bytes；list/tuple 递归）。"""
    if isinstance(v, np.ndarray):
        return ("nd", v.dtype.str, v.shape, v.tobytes())
    if isinstance(v, (list, tuple)):
        return tuple(_hashable(x) for x in v)
    return v


def _meta_key(title, query, attrs):
    """去重键里的"元信息"部分：同一 aweme 只有 title/query/attrs 全相同才复用分数。"""
    return (str(title or "").strip(), str(query or "").strip(),
            tuple(sorted(((k, _hashable(v)) for k, v in (attrs or {}).items()), key=lambda kv: kv[0])))


@torch.no_grad()
def score_units(ctx, awemes, titles=None, queries=None, attrs=None, bs=256):
    """一批 carousel 打分：相同 (aweme, title, query, attrs) 只前向一次，结果按原顺序返回。

    与训练的 unit 级口径一致（同一 aweme 不重复算）；但同一 aweme 若带不同 title/struct，
    会分别打分（不会静默复用第一次的分数）。titles / queries / attrs 与 awemes 等长。
    """
    aws = [str(a) for a in awemes]
    n = len(aws)
    titles = titles or [""] * n
    queries = queries or [""] * n
    attrs = attrs or [None] * n
    keys = [(aws[i], _meta_key(titles[i], queries[i], attrs[i])) for i in range(n)]
    uniq = list(dict.fromkeys(keys))
    first = {}
    for i, k in enumerate(keys):
        first.setdefault(k, i)
    feats = [_side_inputs(ctx, k[0], titles[first[k]], queries[first[k]], attrs[first[k]]) for k in uniq]
    model = ctx["model"]
    out = []
    for i in range(0, len(uniq), bs):
        cols = list(zip(*feats[i:i + bs]))
        vis, mask, t, q, st, ocr, ocr_mask = [np.stack(c) if c[0] is not None else None for c in cols]
        kw = {}
        if getattr(model, "use_ocr", False) and ocr is not None:
            kw = dict(ocr=_t(ocr), ocr_mask=_t(ocr_mask, torch.bool))
        out.extend(model.score(_t(vis), _t(mask, torch.bool), _t(t), _t(q), _t(st), **kw).float().cpu().numpy().tolist())
    by = dict(zip(uniq, out))
    return [by[k] for k in keys]


def score_one(ctx, aweme, title="", query="", attrs=None):
    """单条打分（score_units 的特例）。"""
    return score_units(ctx, [aweme], [title], [query], [attrs])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="runs/<run> 目录名")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--pairs-csv", default=DEFAULT_PAIRS)
    ap.add_argument("--vision-emb", default="vision_emb.npz", help="cache-dir 下的视觉特征 npz 文件名（如 vision_emb_l14.npz）")
    ap.add_argument("--text-emb", default="text_emb.npz", help="cache-dir 下的文本特征 npz 文件名（如 text_emb_l14.npz）")
    ap.add_argument("--ocr-seq-emb", default=None, help="use_ocr 模型的 per-image 序列特征 npz（E9 OCR 文本向量 / I1 plan_emb）")
    ap.add_argument("--ocr-seq-stats", default=None, help="E9 的 per-image OCR 统计 npz（模型 ocr_in_dim=780 时需要）")
    ap.add_argument("--aweme", help="单条打分：aweme id")
    ap.add_argument("--title", default="")
    ap.add_argument("--query", default="")
    for name, col in FIELD_TO_COL.items():
        ap.add_argument("--" + name.replace("_", "-"), dest=name, default=None)
    ap.add_argument("--n-img", dest="n_img", type=int, default=0, help="图片张数；0 = 按视觉特征的张数")
    ap.add_argument("--age", type=int, default=0, help="素材年龄（天）；0 = 未知")
    ap.add_argument("--pair-csv-row", type=int, default=None, help="对比 CSV 第 N 行的一对")
    args = ap.parse_args()

    ctx = load_run(args.run, args.cache_dir, args.vision_emb, args.text_emb, args.ocr_seq_emb, args.ocr_seq_stats)

    if args.pair_csv_row is not None:
        rows = load_rows(args.pairs_csv)
        r = rows[args.pair_csv_row]
        aws, attrs = [], []
        for side in ("a", "b"):
            a = pair_side_attrs(r, side)       # 列名走 dataset.COL：country_a/b、ad_type
            a["age"] = age_days(r.get(f"date_{side}"), r.get(f"creative_create_date_{side}"))
            vv = ctx["vision"].get(str(r[f"aweme_{side}"]))
            if vv is not None:                 # 与 _side_inputs 的默认值一致：n_img = 视觉特征张数
                a["n_img"] = min(len(vv), MAX_IMAGES)
            aws.append(r[f"aweme_{side}"])
            attrs.append(a)
        sa, sb = score_units(ctx, aws, [r.get("title_a", ""), r.get("title_b", "")],
                             [r.get("query_a", ""), r.get("query_b", "")], attrs)
        p = 1 / (1 + np.exp(-(sa - sb)))
        print(json.dumps({
            "campaign_id": r.get("campaign_id"),
            "aweme_a": r["aweme_a"], "aweme_b": r["aweme_b"],
            "score_a": round(sa, 4), "score_b": round(sb, 4),
            "P(a 优于 b)": round(float(p), 4),
            "真实 ctr_a": r.get("ctr_a"), "真实 ctr_b": r.get("ctr_b"),
            "label": int(float(r["ctr_a"]) > float(r["ctr_b"])),
            "struct_a": {"country": attrs[0].get("country"), "ad_type": attrs[0].get("ad_type"),
                         "n_img": int(attrs[0].get("n_img", 0)), "age": int(attrs[0].get("age", 0))},
            "struct_b": {"country": attrs[1].get("country"), "ad_type": attrs[1].get("ad_type"),
                         "n_img": int(attrs[1].get("n_img", 0)), "age": int(attrs[1].get("age", 0))},
        }, ensure_ascii=False, indent=2))
        return

    if not args.aweme:
        ap.error("需要 --aweme 或 --pair-csv-row")
    attrs = {n: getattr(args, n) for n, _ in CAT_FIELDS}
    attrs["n_img"] = args.n_img
    attrs["age"] = args.age
    s = score_one(ctx, args.aweme, args.title, args.query, attrs)
    print(json.dumps({"aweme": args.aweme, "score": round(s, 4)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
