#!/usr/bin/env python3
"""用可切换的文本 encoder 重新编码 plan 特征（E0–E6），供 plan-level CTR RM 的 encoder 对比实验。

与 prepare_plan_feats.py 的关系：
  - --mode chunk（默认）：完全复用 chunks_of（query + plan 句子 + 每图 prompt，最多 8 段），
    只把「每段的编码器」换成 --encoder 指定的模型。
  - --mode whole：同样的 chunk 用换行拼成一段（N=1），检验「整段长文本编码」。
  - --drop-plan：编码前把 plan 字段置空（盲区检验），常配合 --cids-file 只编 holdout。

实现：
  1. 记录先读一次缓存到 tmp/plan_ctr/plan_feats_shards/_records.jsonl（27k 个 json 在 FUSE 上读一次 ~50s）。
  2. 以「文本」为键做全局去重的增量 store：tmp/plan_ctr/plan_feats_shards/<encoder>_L<max_len>/text_%05d.npz，
     每片含 texts + emb。同一 encoder 的 chunk / noplan / whole 共用一个 store，
     例如 noplan 的 query/prompt 段在 chunk 全量里已经编过，直接命中。断点续跑 = 重跑同一命令。
  3. 最后按记录组装成 {carousel_id: (N, D) float16, L2 归一化}，不覆盖现有 plan_emb.npz。

产物：
  tmp/benchmark/carousel_reward/20261001_20261030_feed/plan_emb_<id>.npz          # chunk
  tmp/benchmark/carousel_reward/20261001_20261030_feed/plan_emb_<id>_whole.npz    # whole（E6）
  tmp/benchmark/carousel_reward/20261001_20261030_feed/plan_emb_<id>_noplan.npz   # 盲区（plan 置空）

用法：
  .venv/bin/python code/reward/ctr_plan/prepare_plan_feats_multi.py --encoder E0 --limit 200   # smoke
  setsid nohup .venv/bin/python code/reward/ctr_plan/prepare_plan_feats_multi.py --encoder E4 \
      > tmp/logs/enc_E4.log 2>&1 < /dev/null &
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
FEED = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
PLAN_DIR = os.path.join(FEED, "plan_infer")
SHARD_ROOT = os.path.join(REPO_ROOT, "tmp/plan_ctr/plan_feats_shards")
REC_CACHE = os.path.join(SHARD_ROOT, "_records.jsonl")
MAX_CHUNKS = 8

sys.path.insert(0, HERE)
from prepare_plan_feats import chunks_of  # noqa: E402


def out_path(encoder: str, mode: str, drop_plan: bool, tag: str = "") -> str:
    suffix = ("_noplan" if drop_plan else "") + ("_whole" if mode == "whole" else "") + tag
    return os.path.join(FEED, f"plan_emb_{encoder.upper()}{suffix}.npz")


def texts_of(rec: Dict, mode: str) -> List[str]:
    ch = chunks_of(rec)
    if not ch:
        return []
    if mode == "whole":
        return ["\n".join(ch)]
    return ch[:MAX_CHUNKS]


def load_records(refresh: bool = False, plan_dir: str = None) -> List[tuple]:
    """[(cid, rec)]，按 cid 排序；缓存缺失或 plan_infer 文件数变化时重建。

    plan_dir != 默认目录时用独立缓存（如 plan_infer_en 的英文版本）。
    """
    plan_dir = plan_dir or PLAN_DIR
    rec_cache = REC_CACHE if os.path.abspath(plan_dir) == os.path.abspath(PLAN_DIR) else \
        os.path.join(SHARD_ROOT, f"_records_{os.path.basename(os.path.normpath(plan_dir))}.jsonl")
    files = sorted(glob.glob(os.path.join(plan_dir, "*.json")))
    if not refresh and os.path.exists(rec_cache):
        recs = [json.loads(l) for l in open(rec_cache)]
        if len(recs) >= len(files) - 100:   # 读失败的少量文件不在缓存里
            return sorted(((r["cid"], r["rec"]) for r in recs), key=lambda x: x[0])
    from concurrent.futures import ThreadPoolExecutor

    def rd(f):
        try:
            return os.path.basename(f)[:-5], json.load(open(f))
        except Exception:
            return os.path.basename(f)[:-5], None

    with ThreadPoolExecutor(32) as ex:
        got = [(c, r) for c, r in ex.map(rd, files) if r is not None]
    os.makedirs(SHARD_ROOT, exist_ok=True)
    with open(rec_cache + ".tmp", "w") as fo:
        for c, r in got:
            fo.write(json.dumps({"cid": c, "rec": {k: r.get(k) for k in ("query", "plan", "imgs")}},
                                ensure_ascii=False) + "\n")
    os.replace(rec_cache + ".tmp", rec_cache)
    return sorted(((c, {k: r.get(k) for k in ("query", "plan", "imgs")}) for c, r in got), key=lambda x: x[0])


class TextStore:
    """text -> emb 的增量 store（分片 npz，原子写）。"""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.emb: Dict[str, np.ndarray] = {}
        self.n_shard = 0
        for p in sorted(glob.glob(os.path.join(root, "text_*.npz"))):
            with np.load(p, allow_pickle=False) as z:
                tx = json.loads(bytes(z["texts"]).decode("utf-8"))
                e = z["emb"]
            for t, v in zip(tx, e):
                self.emb[t] = v
            self.n_shard += 1

    def add(self, texts: List[str], emb: np.ndarray):
        p = os.path.join(self.root, "text_%05d.npz" % self.n_shard)
        blob = np.frombuffer(json.dumps(texts, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
        np.savez(p + ".tmp.npz", texts=blob, emb=emb.astype(np.float16))
        os.replace(p + ".tmp.npz", p)
        self.n_shard += 1
        for t, v in zip(texts, emb.astype(np.float16)):
            self.emb[t] = v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="E0", help="E0..E8（见 encoders.REGISTRY）")
    ap.add_argument("--base-encoder", default=None, help="E6 的 backbone（默认 E4）")
    ap.add_argument("--mode", choices=["chunk", "whole"], default="chunk")
    ap.add_argument("--max-len", type=int, default=0, help="覆盖 encoder 默认 max_len（0=用 registry）")
    ap.add_argument("--drop-plan", action="store_true", help="编码前把 plan 字段置空（盲区检验）")
    ap.add_argument("--cids-file", default="", help="只编码这些 carousel（每行一个 id）")
    ap.add_argument("--out", default="")
    ap.add_argument("--plan-dir", default="", help="记录来源目录（默认 plan_infer；英文版用 plan_infer_en）")
    ap.add_argument("--suffix", default="", help="输出文件名后缀，如 _en -> plan_emb_E0_en.npz")
    ap.add_argument("--limit", type=int, default=0, help="只编码前 N 条（smoke 测速，结果写 tmp/logs）")
    ap.add_argument("--batch-texts", type=int, default=64, help="每次前向的文本数上限")
    ap.add_argument("--token-budget", type=int, default=8192, help="每次前向 max_len×条数 上限（控内存）")
    ap.add_argument("--save-every", type=int, default=2000, help="每编多少条唯一文本落一片")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--device", default="cpu", help="cpu / cuda（GPU worker 上用 CUDA_VISIBLE_DEVICES 选卡）")
    args = ap.parse_args()

    t_start = time.time()
    from encoders import resolve_spec
    spec = resolve_spec(args.encoder, args.base_encoder)
    if args.max_len:
        spec["max_len"] = args.max_len
    backbone = (args.base_encoder or "E4").upper() if args.encoder.upper() == "E6" else args.encoder.upper()

    recs = load_records(plan_dir=args.plan_dir or None)
    if args.cids_file:
        keep = {l.strip() for l in open(args.cids_file) if l.strip()}
        recs = [(c, r) for c, r in recs if c in keep]
    if args.limit:
        recs = recs[: args.limit]
    items = []
    for cid, rec in recs:
        if args.drop_plan:
            rec = dict(rec, plan="")
        tx = texts_of(rec, args.mode)
        if tx:
            items.append((cid, tx))

    if args.limit:
        out = args.out or os.path.join(REPO_ROOT, "tmp/logs", os.path.basename(
            out_path(args.encoder, args.mode, args.drop_plan, f"_smoke{args.limit}")))
        store_root = os.path.join(SHARD_ROOT, f"smoke_{backbone}_L{spec['max_len']}_{args.dtype}")
    else:
        out = args.out or out_path(args.encoder, args.mode, args.drop_plan, args.suffix)
        # whole 模式单独一个 store：可与同 backbone 的 chunk 任务在不同卡上并发写，互不冲突
        store_root = os.path.join(SHARD_ROOT, f"{backbone}_L{spec['max_len']}_{args.dtype}"
                                  + ("_whole" if args.mode == "whole" else "")
                                  + (f"_src{os.path.basename(os.path.normpath(args.plan_dir))}"
                                     if args.plan_dir else ""))
    store = TextStore(store_root)
    uniq = sorted({t for _, tx in items for t in tx})
    todo = [t for t in uniq if t not in store.emb]
    n_txt = sum(len(tx) for _, tx in items)
    print(f"[{os.path.basename(out)}] recs={len(items)} texts={n_txt} uniq={len(uniq)} "
          f"cached={len(uniq) - len(todo)} todo={len(todo)} backbone={backbone} "
          f"max_len={spec['max_len']} mode={args.mode} drop_plan={args.drop_plan} store={store_root}",
          flush=True)

    if todo:
        from encoders import build_encoder
        t0 = time.time()
        enc = build_encoder(backbone, None, dtype=args.dtype, batch_size=args.batch_texts,
                            threads=args.threads, device=args.device)
        enc.max_len = int(spec["max_len"])
        print(f"encoder loaded dim={enc.dim} device={args.device} threads={args.threads} load={time.time() - t0:.1f}s",
              flush=True)
        # 打乱后分片：每片长度分布与整体接近，ETA 才准；片内 encode() 再按长度排序
        rng = np.random.default_rng(0)
        todo = [todo[i] for i in rng.permutation(len(todo))]
        t_enc, done = 0.0, 0
        for s in range(0, len(todo), args.save_every):
            part = todo[s:s + args.save_every]
            t0 = time.time()
            emb = enc.encode(part, token_budget=args.token_budget)
            dt = time.time() - t0
            t_enc += dt
            store.add(part, emb)
            done += len(part)
            rate = done / max(t_enc, 1e-6)
            print(f"  shard {store.n_shard - 1}: +{len(part)} in {dt:.1f}s  done={done}/{len(todo)} "
                  f"rate={rate:.2f} txt/s eta={(len(todo) - done) / rate / 60:.1f}min", flush=True)
        print(f"ENCODE_DONE texts={len(todo)} enc_s={t_enc:.1f} rate={len(todo) / max(t_enc, 1e-6):.2f} txt/s",
              flush=True)

    merged = {cid: np.stack([store.emb[t] for t in tx]).astype(np.float16) for cid, tx in items}
    if not merged:
        print("没有任何编码结果", file=sys.stderr)
        return 4
    tmp = out[:-4] + ".tmp.npz"
    np.savez(tmp, **merged)
    os.replace(tmp, out)
    sizes = [v.shape[0] for v in merged.values()]
    first = merged[next(iter(merged))]
    norms = np.linalg.norm(first.astype(np.float32), axis=1)
    meta = {"encoder": args.encoder.upper(), "backbone": backbone, "label": spec["label"],
            "path": spec["path"], "mode": args.mode, "drop_plan": bool(args.drop_plan),
            "plan_dir": os.path.relpath(os.path.abspath(args.plan_dir), REPO_ROOT) if args.plan_dir else "plan_infer",
            "max_len": spec["max_len"], "dtype": args.dtype, "device": args.device, "n": len(merged), "dim": int(first.shape[1]),
            "chunks_mean": float(np.mean(sizes)), "total_s": round(time.time() - t_start, 1),
            "store": os.path.relpath(store_root, REPO_ROOT),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(out[:-4] + ".meta.json", "w"), ensure_ascii=False, indent=2)
    print(f"WROTE {out} n={len(merged)} chunks_mean={np.mean(sizes):.2f} max={max(sizes)} "
          f"dim={first.shape[1]} norm0={norms.round(3).tolist()} total={(time.time() - t_start) / 60:.1f}min",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
