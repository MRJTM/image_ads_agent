#!/usr/bin/env python3
"""反推 carousel 的 plan / prompt（为 plan-level CTR reward model 造训练数据）。

输入：真实投放过的 carousel（图片 URL 序列）+ 该广告落地页的 url_parse 结果。
做法：把 carousel 的 N 张图 + 落地页解析（商品信息 / 参考图）+ 一个"假定的 query" 一起喂给
     ModelHub 的 gemini-3.8-flash，让它反推出 agent 当时可能产出的 plan 与逐图 prompt。
输出：<data_root>/plan_infer/<carousel_id>.json
     {"carousel_id", "query", "plan", "imgs": {"imgK": {"prompt", "ref"}},
      "page": {...parse 快照...}, "label": {"ctr", "show", "click"}, "gen": {"model","seconds"}}

用法：
  python3 code/reward/ctr_plan/revgen.py --limit 5 --workers 4
  python3 code/reward/ctr_plan/revgen.py --limit 2000 --workers 24 --resume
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
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
FEED = os.path.join(REPO_ROOT, "data/carousel_reward/20261001_20261030_feed")
PAIRS_CSV = os.path.join(FEED, "feed_pairs_all_v2_with_img_url.csv")
URL_PARSE = os.path.join(FEED, "url_parse/url_parse_res.json")
OUT_DIR = os.path.join(FEED, "plan_infer")
IMG_CACHE = "/tmp/ctrplan_img"

MODELHUB_BASE = "https://gpt-i18n.byteintl.net/gpt/openapi/online/v2/crawl"
MODELHUB_MODEL = "gemini-3.8-flash"
MODELHUB_AK = os.environ.get("MODELHUB_AK", "")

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
- "query": a short realistic TikTok search query a shopper would type to find this product (lowercase, 2-5 words).
- "plan": Chinese, 2-3 sentences, describing the carousel as a whole: how many images, the order, what each one emphasises (卖点/场景/特写), consistent with the images you were shown.
- "imgs": exactly one entry per input image, keys img1..imgN in the same order as the images given.
  - "prompt": English, one paragraph, vertical 9:16 commercial photo prompt describing subject, scene, style, any overlay text you can read.
  - "ref": list of reference-image ids the image would use, from the provided R ids (e.g. ["R0"]); use [] if none fits.
- Never invent product facts that contradict the landing page parse.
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


def load_page(parse: Dict[str, Any], url: str) -> Optional[Dict[str, Any]]:
    rec = parse["results"].get(url)
    if rec:
        return rec
    # 落地页带 tracking 参数时按归一化 URL 回退匹配
    target = norm_url(url)
    for k, v in parse["results"].items():
        if norm_url(k) == target:
            return v
    return None


def fetch_image(url: str, path: str) -> bool:
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        return True
    try:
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
    refs = page.get("reference_images") or []
    ref_lines = [f'R{i} = {r.get("caption") or r.get("role") or "product image"}' for i, r in enumerate(refs[:6])]
    text = (
        "LANDING PAGE PARSE:\n" + json.dumps(info, ensure_ascii=False, indent=1) + "\n\n"
        "REFERENCE IMAGES AVAILABLE (ids you may cite in ref):\n" + ("\n".join(ref_lines) or "R0 = main product image") + "\n\n"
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
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", "api-key": MODELHUB_AK},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        body = json.loads(r.read().decode())
    txt = body["choices"][0]["message"].get("content") or ""
    return {"text": txt, "seconds": round(time.time() - t0, 1), "usage": body.get("usage")}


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
    page = load_page(parse, car.get("external_url") or "")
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
    rec = {
        "carousel_id": cid,
        "query": str(obj.get("query") or "").strip(),
        "plan": str(obj.get("plan") or "").strip(),
        "imgs": obj["imgs"],
        "n_carousel_imgs": len(paths),
        "page": {
            "final_url": page.get("final_url"),
            "page_type": page.get("page_type"),
            "ref_quality": page.get("ref_quality"),
            "product": {k: prod.get(k) for k in ("name", "brand", "category_path", "industry",
                                                 "description", "selling_points", "price")},
            "n_refs": len(page.get("reference_images") or []),
        },
        "label": {"ctr": car["ctr"], "show": car["show"], "click": car["click"]},
        "carousel_meta": {"title": car.get("title"), "l1": car.get("l1"), "l2": car.get("l2"),
                          "advertiser": car.get("advertiser"), "language": car.get("language")},
        "gen": {"model": MODELHUB_MODEL, "seconds": res["seconds"], "usage": res.get("usage")},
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
    print("完成：", stats, f"总耗时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())