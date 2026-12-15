#!/usr/bin/env python3
"""反推 carousel 的 plan / prompt（为 plan-level CTR reward model 造训练数据）。

输入：真实投放过的 carousel（图片 URL 序列）+ 该广告落地页的 url_parse 结果。
做法：把 carousel 的 N 张图 + 落地页解析（商品信息 / 参考图）+ 一个"假定的 query" 一起喂给
     ModelHub 的 gemini-3.8-flash，让它反推出 agent 当时可能产出的 plan 与逐图 prompt。
输出：<data_root>/plan_infer/<carousel_id>.json
     {"carousel_id", "query", "plan", "imgs": {"imgK": {"prompt", "ref"}},
      "page": {...parse 快照...}, "label": {"ctr", "show", "click"}, "gen": {"model","seconds"}}

用法：
  python3 code/reward/ctr/misc/revgen.py --limit 5 --workers 4
  python3 code/reward/ctr/misc/revgen.py --limit 2000 --workers 24 --resume
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import random
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[4]) not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[4]))
from code.paths import REPO_ROOT  # noqa: E402
REPO_ROOT = str(REPO_ROOT)
FEED = os.path.join(REPO_ROOT, "tmp/benchmark/20261001_20261030_feed")
PAIRS_CSV = os.path.join(FEED, "base_data/feed_pairs_all_v2_with_img_url.csv")
URL_PARSE = os.path.join(FEED, "feature/20261105_url_parse_deepseek-v4.1-flash+gemini-3.6-flash/url_parse_res.json")
OUT_DIR = os.path.join(FEED, "feature/20261124_plan_infer_gemini-3.8-flash")
IMG_CACHE = "/tmp/ctrplan_img"

MODELHUB_BASE = os.environ.get("MODELHUB_BASE",
                               "https://gpt-i18n.byteintl.net/gpt/openapi/online/v2/crawl")
MODELHUB_MODEL = os.environ.get("MODELHUB_MODEL", "gemini-3.8-flash")
MODELHUB_AK = os.environ.get("MODELHUB_AK", "")
MODELHUB_QPS = float(os.environ.get("MODELHUB_QPS", "2.2"))
MODELHUB_RETRIES = int(os.environ.get("MODELHUB_RETRIES", "8"))
_QPS_LOCK = threading.Lock()
_QPS_NEXT = [0.0]
# revgen 与 url_parse LLM 共用出口：图片下载单独限并发，别把带宽打满拖慢 LLM。
IMG_DL_CONCURRENCY = int(os.environ.get("IMG_DL_CONCURRENCY", "8"))
_IMG_DL_SEM = threading.Semaphore(max(1, IMG_DL_CONCURRENCY))


def _rate_wait():
    """Global token bucket across revgen workers (one AK, ~2.5 QPS ceiling)."""
    if MODELHUB_QPS <= 0:
        return
    with _QPS_LOCK:
        now = time.time()
        slot = max(now, _QPS_NEXT[0])
        _QPS_NEXT[0] = slot + 1.0 / MODELHUB_QPS
    delay = slot - time.time()
    if delay > 0:
        time.sleep(delay)

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

SYSTEM = """You are reverse-engineering the planning step of an image-carousel ad generation agent.

The agent normally receives (a) a user search query and (b) a parsed landing page (product info + reference images),
then decides how many carousel images to make, what each image shows, and writes an English prompt per image.

You are given the carousel that was ACTUALLY served (its images, in display order) plus the same parsed landing page.
Recover the plan and the per-image prompts that would produce this carousel.

Return STRICT JSON only (no markdown fence):
{"query": "...", "plan": "...", "imgs": {"img1": {"prompt": "...", "ref": ["R0"]}, ...}}

Rules:
- "query": a short realistic TikTok search query a shopper would type to find this product (lowercase, 2-5 words, English).
- "plan": English, 2-3 sentences, describing the carousel as a whole: how many images, the order, what each one emphasises (selling point / scene / close-up), consistent with the images you were shown. Write it in English only; never output Chinese characters anywhere.
- "imgs": exactly one entry per input image, keys img1..imgN in the same order as the images given.
  - "prompt": English, one paragraph, vertical 9:16 commercial photo prompt describing subject, scene, style, any overlay text you can read.
  - "ref": list of reference-image ids the image would use, from the R ids actually listed under "REFERENCE IMAGES AVAILABLE" (e.g. ["R0"]); use [] if none fits. If that section says NONE, ref must be [] for every image - never invent an R id.
- Never invent product facts that contradict the landing page parse.
- Every string value in the JSON must be English (no CJK characters).
"""


def norm_url(u: str) -> str:
    from urllib.parse import urlsplit
    s = urlsplit(u or "")
    return s.netloc.lower() + s.path.rstrip("/")


def load_carousels() -> Dict[str, Dict[str, Any]]:
    """从 pairs CSV 聚出 carousel 级表（首次运行会缓存到 /tmp）。"""
    cache = "/tmp/ctrplan_carousels.json"
    if os.path.exists(cache):
        return json.load(open(cache))
    out: Dict[str, Dict[str, Any]] = {}
    with open(PAIRS_CSV, newline="") as f:
        for row in csv.DictReader(f):
            for side in ("a", "b"):
                cid = row[f"aweme_{side}"]
                if cid in out:
                    continue
                raw = row[f"image_urls_{side}"]
                try:
                    imgs = json.loads(raw) if raw else []
                except Exception:
                    imgs = [u for u in raw.split(",") if u]
                out[cid] = {
                    "carousel_id": cid,
                    "external_url": row[f"external_url_{side}"],
                    "title": row[f"title_{side}"],
                    "ctr": float(row[f"ctr_{side}"] or 0),
                    "show": float(row[f"show_{side}"] or 0),
                    "click": float(row[f"click_{side}"] or 0),
                    "images": imgs,
                    "l1": row[f"l1_vertical_tag_{side}"],
                    "l2": row[f"l2_vertical_tag_{side}"],
                    "advertiser": row[f"advertiser_name_{side}"],
                    "language": row[f"adgroup_text_language_{side}"],
                }
    json.dump(out, open(cache, "w"))
    return out


_NORM_IDX: Dict[int, Dict[str, Any]] = {}
_NORM_IDX_LOCK = threading.Lock()


def _norm_index(parse: Dict[str, Any]) -> Dict[str, Any]:
    """归一化 URL -> 解析结果的一次性索引。

    全量 78,947 个 carousel 都走 load_page，而 external_url 基本都带 tracking 参数、
    精确匹配必然 miss；原来的线性回退每条要扫 15,912 个 key 并逐个 norm_url，
    GIL 下 40 线程等同于串行几十分钟。索引语义与线性扫描一致（保留首个命中）。
    """
    key = id(parse)
    idx = _NORM_IDX.get(key)
    if idx is not None:
        return idx
    with _NORM_IDX_LOCK:
        idx = _NORM_IDX.get(key)
        if idx is None:
            idx = {}
            for k, v in parse["results"].items():
                # 保留全部候选，供 lookup_page 标记歧义（query 语义碰撞）
                idx.setdefault(norm_url(k), []).append(v)
            _NORM_IDX[key] = idx
    return idx


def lookup_page(parse: Dict[str, Any], url: str):
    """返回 (page, match_meta)。match_meta 说明精确/回退命中与 host+path 歧义。"""
    rec = parse["results"].get(url)
    if rec:
        return rec, {"method": "exact", "ambiguous": False, "n_candidates": 1}
    # 落地页带 tracking 参数时按归一化 URL 回退匹配；同 host+path 多候选时取首个并标记歧义
    cands = _norm_index(parse).get(norm_url(url)) or []
    if cands:
        return cands[0], {"method": "host_path", "ambiguous": len(cands) > 1,
                          "n_candidates": len(cands)}
    return None, {"method": "miss", "ambiguous": False, "n_candidates": 0}


def load_page(parse: Dict[str, Any], url: str) -> Optional[Dict[str, Any]]:
    return lookup_page(parse, url)[0]


def fetch_image(url: str, path: str) -> bool:
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        return True
    try:
        with _IMG_DL_SEM:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30, context=CTX) as r:
                data = r.read()
        if len(data) < 512:
            return False
        open(path, "wb").write(data)
        return True
    except Exception:
        return False


def build_payload(car: Dict[str, Any], page: Dict[str, Any], img_paths: List[str]) -> Dict[str, Any]:
    prod = page.get("product") or {}
    info = {
        "landing_final_url": page.get("final_url"),
        "page_type": page.get("page_type"),
        "product_name": prod.get("name"),
        "brand": prod.get("brand"),
        "category_path": prod.get("category_path"),
        "industry": prod.get("industry"),
        "description": prod.get("description"),
        "selling_points": (prod.get("selling_points") or [])[:6],
        "price": prod.get("price"),
        "creative_title": car.get("title"),
    }
    # 20261205 P0 修复：url_parse 输出的是 page["images"]，不是 reference_images（旧代码恒为空，
    # 还在 refs 为空时注入了 "R0 = main product image"，导致模型凭空引用 R0）。
    refs = (page.get("images") or [])[:6]
    ref_lines = [f'R{i} = {r.get("caption") or r.get("role") or "landing page image"}'
                 for i, r in enumerate(refs)]
    ref_block = ("\n".join(ref_lines) if ref_lines else
                 "NONE - no reference images were parsed for this landing page. "
                 "Do NOT invent R ids; every img must use ref: [].")
    text = (
        "LANDING PAGE PARSE:\n" + json.dumps(info, ensure_ascii=False, indent=1) + "\n\n"
        "REFERENCE IMAGES AVAILABLE (ids you may cite in ref):\n" + ref_block + "\n\n"
        f"ACTUAL CAROUSEL: {len(img_paths)} images, shown below in display order.\n"
        "Produce the JSON now."
    )
    content: List[Dict[str, Any]] = [{"type": "text", "text": text}]
    for p in img_paths:
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        ext = "jpeg" if p.lower().endswith((".jpg", ".jpeg")) else "png"
        content.append({"type": "image_url", "image_url": {"url": b64, "mime_type": f"image/{ext}"}})
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": content},
        ],
        "max_tokens": 3000,
        "temperature": 0.4,
    }


def call_model(payload: Dict[str, Any], timeout: int = 180) -> Dict[str, Any]:
    url = f"{MODELHUB_BASE}/openai/deployments/{MODELHUB_MODEL}/chat/completions"
    data = json.dumps(payload).encode()
    last = None
    for attempt in range(MODELHUB_RETRIES):
        _rate_wait()
        req = urllib.request.Request(
            url, data=data, method="POST",
            headers={"Content-Type": "application/json", "api-key": MODELHUB_AK},
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                body = json.loads(r.read().decode())
            choices = body.get("choices") or []
            if not choices:
                last = f"no choices: {json.dumps(body, ensure_ascii=False)[:300]}"
                time.sleep(min(60, 2 ** attempt))
                continue
            txt = choices[0]["message"].get("content") or ""
            if not txt.strip():
                last = f"empty content finish={choices[0].get('finish_reason')}"
                time.sleep(min(30, 2 * (attempt + 1)))
                continue
            return {"text": txt, "seconds": round(time.time() - t0, 1), "usage": body.get("usage")}
        except urllib.error.HTTPError as e:
            raw = ""
            try:
                raw = e.read().decode()[:300]
            except Exception:
                pass
            last = f"HTTP {e.code}: {raw}"
            # 403/429/-2001 are auth/quota/rate-limit responses: retry with backoff,
            # never let them pass as success.
            if e.code in (403, 408, 425, 429, 500, 502, 503, 504) or "-2001" in raw:
                time.sleep(min(90, 2 ** attempt))
                continue
            raise RuntimeError(last)
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(min(30, 2 * (attempt + 1)))
    raise RuntimeError(f"api failed after {MODELHUB_RETRIES} attempts: {last}")


def parse_json_block(txt: str) -> Optional[Dict[str, Any]]:
    txt = txt.strip()
    if txt.startswith("```"):
        txt = txt.split("```")[1]
        txt = txt[txt.find("{"):]
    i, j = txt.find("{"), txt.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(txt[i:j + 1])
    except Exception:
        return None


def process_one(car: Dict[str, Any], parse: Dict[str, Any]) -> Dict[str, Any]:
    cid = car["carousel_id"]
    out_path = os.path.join(OUT_DIR, f"{cid}.json")
    page, page_match = lookup_page(parse, car.get("external_url") or "")
    if page is None:
        return {"carousel_id": cid, "status": "no_page"}
    d = os.path.join(IMG_CACHE, cid)
    os.makedirs(d, exist_ok=True)
    paths = []
    for i, u in enumerate(car["images"][:6]):
        p = os.path.join(d, f"img{i+1}.jpg")
        if fetch_image(u, p):
            paths.append(p)
    if not paths:
        return {"carousel_id": cid, "status": "no_image"}

    try:
        res = call_model(build_payload(car, page, paths))
    except Exception as e:
        return {"carousel_id": cid, "status": "api_error", "error": f"{type(e).__name__}: {e}"[:200]}

    obj = parse_json_block(res["text"])
    if not obj or not isinstance(obj.get("imgs"), dict):
        return {"carousel_id": cid, "status": "bad_json", "raw": res["text"][:300]}

    prod = page.get("product") or {}
    page_refs = (page.get("images") or [])[:6]
    rec = {
        "carousel_id": cid,
        "query": str(obj.get("query") or "").strip(),
        "plan": str(obj.get("plan") or "").strip(),
        "imgs": obj["imgs"],
        "n_carousel_imgs": len(paths),
        "n_images_true": len(car["images"]),
        "truncated": len(car["images"]) > 6,
        "refs_available": bool(page_refs),
        "page": {
            "final_url": page.get("final_url"),
            "page_type": page.get("page_type"),
            "ref_quality": page.get("ref_quality"),
            "product": {k: prod.get(k) for k in ("name", "brand", "category_path", "industry",
                                                 "description", "selling_points", "price")},
            "n_refs": len(page_refs),
            "refs_available": bool(page_refs),
            "match": page_match,
        },
        # 注意：label 是 CSV 首行 pair 观测，不是 carousel 聚合，也不是训练标签；
        # 训练一律用 labels_v2_pairs.y_ctr20。
        "label": {"ctr": car["ctr"], "show": car["show"], "click": car["click"]},
        "label_source": "first_pair_observation; NOT a training label; use labels_v2_pairs.y_ctr20",
        "carousel_meta": {"title": car.get("title"), "l1": car.get("l1"), "l2": car.get("l2"),
                          "advertiser": car.get("advertiser"), "language": car.get("language")},
        "gen": {"model": MODELHUB_MODEL, "seconds": res["seconds"], "usage": res.get("usage"),
                "temperature": 0.4, "reproducible": False},
        "status": "ok",
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = out_path + ".tmp"
    json.dump(rec, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, out_path)
    return {"carousel_id": cid, "status": "ok", "seconds": res["seconds"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="跳过已有产物")
    ap.add_argument("--min-imgs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--only-cids", default=None, help="逗号分隔的 carousel id 白名单（调试用）")
    args = ap.parse_args()

    if not MODELHUB_AK:
        print("ERROR: 需要环境变量 MODELHUB_AK", file=sys.stderr)
        return 2

    cars = load_carousels()
    parse = json.load(open(URL_PARSE))

    todo = [c for c in cars.values() if len(c["images"]) >= args.min_imgs]
    if args.only_cids:
        keep = set(args.only_cids.split(","))
        todo = [c for c in todo if c["carousel_id"] in keep]
    else:
        random.Random(args.seed).shuffle(todo)
    if args.resume:
        todo = [c for c in todo if not os.path.exists(os.path.join(OUT_DIR, f"{c['carousel_id']}.json"))]
    todo = todo[: args.limit]

    print(f"待处理 {len(todo)} 个 carousel，workers={args.workers}，模型={MODELHUB_MODEL}")
    stats: Dict[str, int] = {}
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    progress_path = os.path.join(OUT_DIR, "_progress.json")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, c, parse): c["carousel_id"] for c in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as e:
                r = {"status": "crash", "error": str(e)[:120]}
            stats[r["status"]] = stats.get(r["status"], 0) + 1
            if n % 20 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  [{n}/{len(todo)}] {el:.0f}s  {stats}  ({el / n:.1f}s/条)")
                try:
                    tmp = progress_path + ".tmp"
                    json.dump({"done": n, "total": len(todo), "stats": stats,
                               "elapsed_s": round(el, 1),
                               "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                              open(tmp, "w"), ensure_ascii=False)
                    os.replace(tmp, progress_path)
                except OSError:
                    pass
    print("完成：", stats, f"总耗时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())