"""CTR reward model 数据准备：aweme_id -> 图片 URL -> 本地图片 -> CLIP 视觉/文本特征。

分四步，全部可断点续跑（已存在的产物会跳过）：
  A. aweme_urls.json   : 从 pairs csv 收集 aweme id，RPC 取图集 URL
  B. images/{aweme}/{i}.jpg : 多线程下载 + 缩放
  C. vision_emb.npz    : 多进程 CLIP 图像编码（冻结）
  D. text_emb.npz      : 标题/query 文本编码（冻结）

用法：
  python3 reward/ctr/prepare_data.py --limit-pairs 60 --workers 8     # 冒烟
  python3 reward/ctr/prepare_data.py --workers 32                     # 全量
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO_ROOT, "code/data_process"))

DEFAULT_PAIRS = os.path.join(
    REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed/feed_pairs_sampled_v2.csv"
)
DEFAULT_OUT = os.path.join(REPO_ROOT, "tmp/cache/data")
FEED_QUERY_TOKEN = "[FEED]"  # feed 流量没有 query，用缺省 token
MAX_IMAGES = 8
IMAGE_SIZE = 448
DOWNLOAD_WORKERS = 16
ENCODE_BATCH = 32


# ---------------------------------------------------------------- A. URLs
def collect_aweme_ids(pairs_csv, limit_pairs=0):
    ids = []
    with open(pairs_csv, newline="", encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if limit_pairs and i >= limit_pairs:
                break
            for k in ("aweme_a", "aweme_b"):
                v = row.get(k)
                if v:
                    try:
                        ids.append(int(v))
                    except ValueError:
                        pass
    return list(dict.fromkeys(ids))


def fetch_urls(aweme_ids, out_path, chunk_size=50, workers=8):
    """多线程 RPC：每线程处理一批 aweme（GetItem -> ImageUri -> 签名 URL）。

    euler / lego 客户端是共享连接池，实测 8 线程可跑到约 95 id/s。
    """
    import fetch_image_urls as F

    if os.path.exists(out_path):
        with open(out_path) as f:
            cached = json.load(f)
    else:
        cached = {}
    todo = [i for i in aweme_ids if str(i) not in cached]
    print(f"[A] total {len(aweme_ids)} aweme ids, cached {len(cached)}, todo {len(todo)}")
    chunks = [todo[i:i + chunk_size] for i in range(0, len(todo), chunk_size)]

    def work(chunk):
        chunk = [int(i) for i in chunk]
        items = F.get_items_by_ids(chunk)
        uris_by_id = {i: F.get_image_uris_by_item_id(i, items) for i in chunk}
        all_uris = [u for us in uris_by_id.values() for u in us]
        url_map = F.mget_image_urls_by_uris(all_uris)
        return {str(i): [url_map[u] for u in uris_by_id[i] if u in url_map][:MAX_IMAGES] for i in chunk}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for n, part in enumerate(ex.map(work, chunks)):
            cached.update(part)
            if n % 20 == 0:
                with open(out_path + ".tmp", "w") as f:
                    json.dump(cached, f)
                os.replace(out_path + ".tmp", out_path)
                print(f"[A] {min((n + 1) * chunk_size, len(todo))}/{len(todo)} aweme processed")
    with open(out_path, "w") as f:
        json.dump(cached, f)
    valid = sum(1 for v in cached.values() if v)
    print(f"[A] done: {len(cached)} aweme, {valid} with urls")
    return cached


# ---------------------------------------------------------------- B. images
# ByteDance CDN hosts intermittently reset TLS from worker pods; a short timeout
# plus more retries and a per-thread keep-alive session raises the success rate
# a lot. Defaults preserve the old behaviour.
DOWNLOAD_TIMEOUT = float(os.environ.get("DOWNLOAD_TIMEOUT", "20"))
DOWNLOAD_RETRIES = int(os.environ.get("DOWNLOAD_RETRIES", "3"))
_TL = threading.local()


def _session():
    s = getattr(_TL, "s", None)
    if s is None:
        s = requests.Session()
        _TL.s = s
    return s


def _download_one(args):
    aweme_id, idx, url, img_dir = args
    path = os.path.join(img_dir, str(aweme_id), f"{idx}.jpg")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path, True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(DOWNLOAD_RETRIES):
        try:
            r = _session().get(url, timeout=DOWNLOAD_TIMEOUT)
            if r.status_code != 200 or not r.content:
                raise RuntimeError(f"status {r.status_code}")
            import io
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            w, h = im.size
            scale = IMAGE_SIZE / max(w, h)
            if scale < 1:
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
            tmp = path + ".part"
            im.save(tmp, "JPEG", quality=92)
            os.replace(tmp, path)
            return path, True
        except Exception:
            if attempt + 1 >= DOWNLOAD_RETRIES:
                return path, False
            time.sleep(min(2.0, 0.3 * (attempt + 1)))
    return path, False


def download_images(urls_map, img_dir, workers=DOWNLOAD_WORKERS):
    tasks = []
    for aweme_id, urls in urls_map.items():
        for idx, url in enumerate(urls[:MAX_IMAGES]):
            tasks.append((aweme_id, idx, url, img_dir))
    print(f"[B] downloading {len(tasks)} images with {workers} threads")
    ok = 0
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_download_one, t) for t in tasks]
        for n, fut in enumerate(as_completed(futs)):
            _, good = fut.result()
            with lock:
                ok += int(good)
            if n and n % 2000 == 0:
                print(f"[B] {n}/{len(tasks)} done, ok={ok}")
    print(f"[B] finished: {ok}/{len(tasks)} images ok")
    return ok


# ---------------------------------------------------------------- C/D. embeddings
_MODEL = None


def _get_clip(device=None):
    global _MODEL
    if _MODEL is None:
        import torch

        name = os.environ.get("CTR_CLIP_MODEL", "openai/clip-vit-base-patch32")
        if "siglip" in name.lower():
            from transformers import SiglipModel as _M, SiglipProcessor as _P
        else:
            from transformers import CLIPModel as _M, CLIPProcessor as _P
        m = _M.from_pretrained(name).eval()
        p = _P.from_pretrained(name)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(1)
        else:
            m = m.to(device).half()
        _MODEL = (m, p, device)
    return _MODEL


def _encode_image_paths(paths):
    import torch

    m, p, device = _get_clip()
    out = []
    for i in range(0, len(paths), ENCODE_BATCH):
        batch = paths[i:i + ENCODE_BATCH]
        imgs = []
        for path in batch:
            try:
                imgs.append(Image.open(path).convert("RGB"))
            except Exception:
                imgs.append(None)
        real = [im for im in imgs if im is not None]
        if not real:
            out.extend([None] * len(batch))
            continue
        inputs = p(images=real, return_tensors="pt")
        if device != "cpu":
            inputs = {k: v.to(device) for k, v in inputs.items()}
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].half()
        with torch.no_grad():
            feats = m.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        feats = feats.float().cpu().numpy().astype(np.float16)
        it = iter(feats)
        out.extend([next(it) if im is not None else None for im in imgs])
    return out


def _aweme_image_paths(aweme_id, img_dir):
    d = os.path.join(img_dir, str(aweme_id))
    if not os.path.isdir(d):
        return []
    return sorted(
        (os.path.join(d, f) for f in os.listdir(d) if f.endswith(".jpg")),
        key=lambda x: int(os.path.basename(x).split(".")[0]),
    )[:MAX_IMAGES]


def _worker_encode(aweme_ids, img_dir):
    """子进程：编码一批 aweme 的所有图片，返回 {id: array}。"""
    res = {}
    for aweme_id in aweme_ids:
        paths = _aweme_image_paths(aweme_id, img_dir)
        if not paths:
            continue
        feats = [f for f in _encode_image_paths(paths) if f is not None]
        if feats:
            res[str(aweme_id)] = np.stack(feats)
    return res


def encode_vision_gpu(urls_map, img_dir, out_path, batch_images=256):
    """单进程 GPU 编码：把所有图片摊平后大 batch 前向，再按 aweme 聚合。"""
    import torch

    have = {}
    if os.path.exists(out_path):
        with np.load(out_path, allow_pickle=False) as z:
            have = {k: z[k] for k in z.files}
        print(f"[C] cached embeddings: {len(have)}")
    todo = [k for k in urls_map if k not in have]
    if not todo:
        print("[C] nothing to encode")
        return have
    print(f"[C] GPU encoding {len(todo)} aweme (batch={batch_images})", flush=True)

    flat, owner = [], []
    for aweme_id in todo:
        for idx, path in enumerate(_aweme_image_paths(aweme_id, img_dir)):
            flat.append(path)
            owner.append((str(aweme_id), idx))
    print(f"[C] {len(flat)} images to encode", flush=True)

    m, p, device = _get_clip()
    buf = {}
    t0 = time.time()

    def _load(path):
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            return None

    # 图片在 NAS 上，单线程读图会把 GPU 饿死：用线程池预取整批
    load_pool = ThreadPoolExecutor(max_workers=32)
    for start in range(0, len(flat), batch_images):
        batch = flat[start:start + batch_images]
        loaded = list(load_pool.map(_load, batch))
        imgs, keep = [], []
        for j, im in enumerate(loaded):
            if im is not None:
                imgs.append(im)
                keep.append(start + j)
        if not imgs:
            continue
        inputs = p(images=imgs, return_tensors="pt")
        inputs = {k: (v.to(device).half() if v.dtype.is_floating_point else v.to(device)) for k, v in inputs.items()}
        with torch.no_grad():
            feats = m.get_image_features(**inputs)
            feats = (feats / feats.norm(dim=-1, keepdim=True)).float().cpu().numpy().astype(np.float16)
        for k, vec in zip(keep, feats):
            buf.setdefault(owner[k][0], []).append((owner[k][1], vec))
        if start and start % (batch_images * 4) == 0:
            rate = (start + len(batch)) / max(1e-6, time.time() - t0)
            print(f"[C] {start + len(batch)}/{len(flat)} images, {rate:.0f} img/s", flush=True)
    load_pool.shutdown(wait=False)
    for aweme_id, items in buf.items():
        items.sort(key=lambda x: x[0])
        have[aweme_id] = np.stack([v for _, v in items])
    np.savez(out_path, **have)
    print(f"[C] done: {len(have)} aweme embeddings in {time.time() - t0:.1f}s", flush=True)
    return have


def encode_vision(urls_map, img_dir, out_path, workers=32):
    import torch

    if torch.cuda.is_available():
        return encode_vision_gpu(urls_map, img_dir, out_path)
    have = {}
    if os.path.exists(out_path):
        with np.load(out_path, allow_pickle=False) as z:
            have = {k: z[k] for k in z.files}
        print(f"[C] cached embeddings: {len(have)}")
    todo = [k for k in urls_map if k not in have]
    if not todo:
        print("[C] nothing to encode")
        return have
    print(f"[C] encoding {len(todo)} aweme with {workers} processes")
    chunks = [todo[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]
    t0 = time.time()
    with mp.Pool(len(chunks)) as pool:
        parts = pool.starmap(_worker_encode, [(c, img_dir) for c in chunks])
    for part in parts:
        have.update(part)
    np.savez(out_path, **have)
    print(f"[C] done: {len(have)} aweme embeddings in {time.time() - t0:.1f}s")
    return have


def _worker_text(texts):
    import torch

    m, p, device = _get_clip()
    out = {}
    for i in range(0, len(texts), ENCODE_BATCH):
        batch = texts[i:i + ENCODE_BATCH]
        name = os.environ.get("CTR_CLIP_MODEL", "")
        if "siglip" in name.lower():
            inputs = p(text=batch, return_tensors="pt", padding="max_length", truncation=True, max_length=64)
        else:
            inputs = p(text=batch, return_tensors="pt", padding=True, truncation=True, max_length=64)
        if device != "cpu":
            inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = m.get_text_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        for t, f in zip(batch, feats.float().cpu().numpy().astype(np.float16)):
            out[t] = f
    return out


def encode_text(texts, out_path, workers=16):
    import torch

    have = {}
    if os.path.exists(out_path):
        with np.load(out_path, allow_pickle=False) as z:
            have = {k: z[k] for k in z.files}
    todo = [t for t in dict.fromkeys(texts) if t not in have]
    if not todo:
        print("[D] text embeddings up to date")
        return have
    print(f"[D] encoding {len(todo)} unique texts")
    if torch.cuda.is_available():
        have.update(_worker_text(todo))
    else:
        chunks = [todo[i::workers] for i in range(workers)]
        chunks = [c for c in chunks if c]
        with mp.Pool(len(chunks)) as pool:
            parts = pool.starmap(_worker_text, [(c,) for c in chunks])
        for part in parts:
            have.update(part)
    np.savez(out_path, **have)
    print(f"[D] done: {len(have)} text embeddings")
    return have


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-csv", default=DEFAULT_PAIRS)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--limit-pairs", type=int, default=0, help=">0 时只处理前 N 对（冒烟用）")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--skip-images", action="store_true")
    ap.add_argument("--skip-encode", action="store_true")
    ap.add_argument("--skip-fetch", action="store_true", help="完全跳过 RPC 抓取，只用已有 aweme_urls.json")
    ap.add_argument("--only-missing", action="store_true",
                    help="只处理还没有视觉特征的 aweme（避免给已编码的 carousel 重复补图）")
    ap.add_argument("--vision-emb-name", default="vision_emb", help="视觉特征缓存文件名（不含 .npz），换编码器时用新名字")
    ap.add_argument("--text-emb-name", default="text_emb", help="文本特征缓存文件名（不含 .npz）")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    aweme_ids = collect_aweme_ids(args.pairs_csv, args.limit_pairs)
    print(f"[0] unique aweme ids: {len(aweme_ids)}")

    url_path = os.path.join(args.out_dir, "aweme_urls.json")
    urls_map = None
    if args.skip_fetch and os.path.exists(url_path):
        with open(url_path) as f:
            urls_map = json.load(f)
        miss = [i for i in aweme_ids if str(i) not in urls_map]
        print(f"[A] skip fetch: cached {len(urls_map)}, missing {len(miss)}")
    elif os.path.exists(url_path):
        with open(url_path) as f:
            cached = json.load(f)
        if all(str(i) in cached for i in aweme_ids):
            urls_map = cached
            print(f"[A] all {len(aweme_ids)} aweme urls cached, skip RPC")
    if urls_map is None:
        urls_map = fetch_urls(aweme_ids, url_path)
    if args.only_missing:
        emb_path = os.path.join(args.out_dir, f"{args.vision_emb_name}.npz")
        have = set()
        if os.path.exists(emb_path):
            with np.load(emb_path, allow_pickle=False) as z:
                have = set(z.files)
        before = len(urls_map)
        urls_map = {k: v for k, v in urls_map.items() if k not in have}
        print(f"[A] only-missing: {before} -> {len(urls_map)} aweme need images/features")

    if not args.skip_images:
        download_images(urls_map, img_dir,
                        workers=min(int(os.environ.get("DOWNLOAD_WORKERS", "32")), args.workers))
    if not args.skip_encode:
        encode_vision(urls_map, img_dir, os.path.join(args.out_dir, f"{args.vision_emb_name}.npz"), args.workers)
        texts = [FEED_QUERY_TOKEN]
        with open(args.pairs_csv, newline="", encoding="utf-8-sig") as f:
            for i, row in enumerate(csv.DictReader(f)):
                if args.limit_pairs and i >= args.limit_pairs:
                    break
                for k in ("title_a", "title_b", "query_a", "query_b"):
                    t = (row.get(k) or "").strip()
                    texts.append(t if t else FEED_QUERY_TOKEN)
        encode_text(texts, os.path.join(args.out_dir, f"{args.text_emb_name}.npz"))


if __name__ == "__main__":
    main()
