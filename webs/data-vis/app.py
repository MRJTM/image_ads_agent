"""图文广告数据可视化服务(webs/data-vis)。

    python3 webs/data-vis/app.py [--port 9001]

接口:
  GET /            可视化页面(static/index.html)
  GET /api/data    合并 tmp/benchmark 下全部 csv,返回 {rows: [...]}
  GET /img?u=<url> 图片代理:服务端下载签名 CDN 图并落盘缓存,
                   供无法直连 tiktokcdn 的办公网浏览器使用
  GET /landing_shot?u=<url> 落地页截图(由 shoot_landings.py 预生成)
  GET /api/url_parse      URL 解析结果(分页/过滤)
  GET /url_parse_shot?u=<url> 解析阶段保存的落地页 fold 截图
  GET /page_img?u=<url>   解析结果里的商品/服务图代理 + 缓存
  GET /api/agent_runs     初步生成效果: agent_baseline run 列表 + 完成度
  GET /api/agent_baseline?run=&keyword=  初步生成效果: 行数据(plan/imgs/rewards)
  GET /agent_img?run=&cid=&file=  agent_baseline 生成图/参考图代理
"""

import argparse
import collections
import csv
import glob
import hashlib
import ipaddress
import json
import os
import re
import socket
import threading
import time
import uuid
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

import numpy as np
import requests
from flask import Flask, Response, abort, jsonify, redirect, request, send_from_directory

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(REPO_ROOT, "tmp", "benchmark")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tmp", "web_cache", "img_cache")
# 落地页截图缓存,由 shoot_landings.py 预生成
LANDING_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tmp", "web_cache", "landing_cache")
# URL 解析产物(code/data_process/parse_landing_pages.py)
URL_PARSE_JSON = os.path.join(REPO_ROOT, "tmp/benchmark/20261001_20261030_feed/feature/20261105_url_parse_deepseek-v4.1-flash+gemini-3.6-flash/url_parse_res.json")
URL_PARSE_CACHE = os.path.join(REPO_ROOT, "tmp/benchmark/20261001_20261030_feed/feature/20261105_url_parse_deepseek-v4.1-flash+gemini-3.6-flash/url_parse_cache")
CAROUSELS_JSON = os.path.join(REPO_ROOT, "tmp/benchmark/20261001_20261030_feed/base_data/carousels.json")
# 由 build_url_carousels.py 预生成的 url -> carousel 映射(覆盖 carousels.json 漏掉的 URL)
URL_CAROUSELS_JSON = os.path.join(os.path.dirname(CACHE_DIR), "url_carousels.json")
PAGE_IMG_CACHE = os.path.join(os.path.dirname(CACHE_DIR), "url_parse_img")
MAX_PAGE_IMG_BYTES = 20 * 1024 * 1024

# 单图生成对比：100 个 URL 的生成 case + 各模型输出
IMAGE_GEN_BASE = os.path.join(REPO_ROOT, "tmp/output/20261111_045200_image_gen_baseline_flux-gemini")
GEN_CASES_JSON = os.path.join(IMAGE_GEN_BASE, "cases.json")
GEN_OUTPUTS = os.path.join(IMAGE_GEN_BASE, "outputs")
GEN_IMAGES = os.path.join(IMAGE_GEN_BASE, "images")
GEN_MODELS = [
    {"key": "original", "name": "原始 carousel（第一张）", "slug": "carousel_0"},
    {"key": "gpt_image_2_6_sunburst", "name": "GPT-Image 2.6 Sunburst", "slug": "gpt_image_2_6_sunburst"},
    {"key": "nano_banana_2_1", "name": "Gemini Nano Banana 2.1", "slug": "nano_banana_2_1"},
    {"key": "minimax_h3_image", "name": "MiniMax H3-Image（1K）", "slug": "minimax_h3_image"},
    {"key": "qwen_image_2_1", "name": "Qwen-Image 2.1", "slug": "qwen_image_2_1"},
    {"key": "qwen_image_edit_2511", "name": "Qwen-Image-Edit-2511", "slug": "qwen_image_edit_2511"},
    {"key": "flux_3_klein", "name": "FLUX 3 Image Klein", "slug": "flux_3_klein"},
    {"key": "flux_2_dev", "name": "FLUX.2 [dev]", "slug": "flux_2_dev"},
]
GEN_MODEL_SLUGS = {m["slug"] for m in GEN_MODELS if m["key"] != "original"}
GEN_FILE_WHITELIST = {"carousel_0.jpg", "ref_0.jpg", "ref_1.jpg"}

# 初步生成效果：agent_baseline/<run>/<cid>.json + <run>/<cid>/imgN.png
AGENT_BASELINE_DIR = os.path.join(IMAGE_GEN_BASE, "agent_baseline")
AGENT_IMG_RE = re.compile(r"^(img[1-9][0-9]*|ref_[0-9]+)\.(png|jpe?g|webp)$", re.I)

# Rollout group 可视化：tmp/output/rl/<run>/viz/{viz_manifest.json,index.html}
# 由 code/rl/viz/build_viz.py 生成，页面为标准静态文件，data-vis 只负责托管。
ROLLOUT_VIZ_ROOT = os.path.join(REPO_ROOT, "tmp/output", "rl")
ROLLOUT_RUN_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

# 训练实时指标：tmp/output/rl/<run>/{step_metrics.jsonl | steps/*/step_metrics.jsonl | rank*/step_metrics.jsonl}
# 可用 OUTPUTS_ROOT 环境变量指向别的 run 目录，便于以后切换。
TRAIN_ROOT = os.environ.get("OUTPUTS_ROOT") or ROLLOUT_VIZ_ROOT
# 大文件只读尾部，避免把页面拖垮
TRAIN_TAIL_MIN_BYTES = 50 * 1024 * 1024
TRAIN_TAIL_CHUNK = 4 * 1024 * 1024
TRAIN_STALE_SECONDS = 10 * 60
_train_file_cache = {}

# Badcase reward model results (code/reward/badcase/run_eval.py)
BAD_CASE_DIR = os.path.join(IMAGE_GEN_BASE, "badcase_eval")
BAD_CASE_BACKENDS = ("qwen", "qwen27b", "deepseek", "gemini")
BAD_CASE_LABELS = {"qwen": "Qwen3-VL-8B", "qwen27b": "Qwen3.8-27B", "deepseek": "DeepSeek", "gemini": "Gemini"}
# Result files per backend, oldest -> newest (later source overrides earlier per key).
# Runs write either "<backend>.json(l)" or a per-shard directory, so both layouts must be read.
BAD_CASE_SOURCES = {
    "qwen": ("qwen.json", "qwen.jsonl", "qwen1280/shard*/qwen.jsonl", "shard*/qwen.jsonl"),
    "qwen27b": ("qwen27b.json", "qwen27b.jsonl", "qwen27b_full.jsonl", "flux2_qwen27b.jsonl"),
    "deepseek": ("deepseek.jsonl", "deepseek.json"),
    "gemini": ("gemini.jsonl", "gemini.json"),
}

# 只代理图片 CDN 白名单域名,防 SSRF
ALLOWED_HOST_SUFFIXES = (
    ".tiktokcdn.com", ".tiktokcdn-us.com", ".tiktokcdn-eu.com",
    ".tiktokcdn-in.com", ".ibyteimg.com", ".byteimg.com", ".akamaized.net",
)

app = Flask(__name__, static_folder=None)


EXPERIMENTS_DIR = os.path.join(REPO_ROOT, "tmp/output")
PAIRS_CSV = os.path.join(REPO_ROOT, "tmp/benchmark/20261001_20261030_feed/base_data/feed_pairs_sampled_v2.csv")
AWEME_URLS = os.path.join(REPO_ROOT, "tmp", "cache", "data", "aweme_urls.json")
PAIR_IMG_DIR = os.path.join(REPO_ROOT, "tmp", "cache", "data", "images")
_pairs_cache = {}
_local_ids_cache = None


LOCAL_IDS_FILE = os.path.join(REPO_ROOT, "tmp/web_cache/local_ids.json")
_aweme_urls_cache = None


def aweme_urls_map():
    global _aweme_urls_cache
    if _aweme_urls_cache is None:
        with open(AWEME_URLS, encoding="utf-8") as f:
            _aweme_urls_cache = json.load(f)
    return _aweme_urls_cache


def local_image_ids():
    """本地已下载图片的 aweme 集合：优先读持久化索引，缺失时扫描目录并落盘。"""
    global _local_ids_cache
    if _local_ids_cache is not None:
        return _local_ids_cache
    if os.path.exists(LOCAL_IDS_FILE):
        try:
            with open(LOCAL_IDS_FILE) as f:
                _local_ids_cache = set(json.load(f))
            return _local_ids_cache
        except (OSError, ValueError):
            pass
    ids = set()
    if os.path.isdir(PAIR_IMG_DIR):
        for name in os.listdir(PAIR_IMG_DIR):
            d = os.path.join(PAIR_IMG_DIR, name)
            try:
                if any(f.endswith(".jpg") for f in os.listdir(d)):
                    ids.add(name)
            except OSError:
                continue
    _local_ids_cache = ids
    try:
        with open(LOCAL_IDS_FILE + ".tmp", "w") as f:
            json.dump(sorted(ids), f)
        os.replace(LOCAL_IDS_FILE + ".tmp", LOCAL_IDS_FILE)
    except OSError:
        pass
    return ids


def load_pairs_sample(n=200, seed=42):
    """从 pairs CSV 里挑出两侧都有【本地缓存图片】的行，确定性采样 n 条。

    只看 aweme_urls 不够：签名 URL 会过期，页面会显示不出来；
    以 data_cache/images 下真实存在的图片为准。
    """
    key = (n, seed)
    if key in _pairs_cache:
        return _pairs_cache[key]
    urls = aweme_urls_map()
    local = local_image_ids()
    rows, total_valid = [], 0
    with open(PAIRS_CSV, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            a, b = (r.get("aweme_a") or "").strip(), (r.get("aweme_b") or "").strip()
            ua, ub = urls.get(a) or [], urls.get(b) or []
            if not ua or not ub or a not in local or b not in local:
                continue
            total_valid += 1
            rows.append({
                "campaign_id": r.get("campaign_id"),
                "ad_type": r.get("ad_type"),
                "aweme_a": a, "aweme_b": b,
                "urls_a": ua[:8], "urls_b": ub[:8],
                "show_a": _f(r.get("show_a")), "show_b": _f(r.get("show_b")),
                "click_a": _f(r.get("click_a")), "click_b": _f(r.get("click_b")),
                "ctr_a": _f(r.get("ctr_a")), "ctr_b": _f(r.get("ctr_b")),
                "date_a": r.get("date_a"), "date_b": r.get("date_b"),
                "title_a": r.get("title_a"), "title_b": r.get("title_b"),
                "l1": r.get("l1_vertical_tag_a"), "l2": r.get("l2_vertical_tag_a"),
                "l3": r.get("l3_vertical_tag_a"), "l4": r.get("l4_vertical_tag_a"),
                "l1_b": r.get("l1_vertical_tag_b"), "l2_b": r.get("l2_vertical_tag_b"),
                "country": r.get("country_a"), "country_b": r.get("country_b"),
                "lang": r.get("adgroup_text_language_a"),
                "external_url_a": r.get("external_url_a"), "external_url_b": r.get("external_url_b"),
                "advertiser_name": r.get("advertiser_name_a"),
                "advertiser_brand": r.get("advertiser_brand_name_a"),
                "is_smb": r.get("is_smb_advertiser_a"),
            })
    import random
    rng = random.Random(seed)
    sample = rows if len(rows) <= n else rng.sample(rows, n)
    out = {"total_valid": total_valid, "n": len(sample), "seed": seed, "rows": sample}
    _pairs_cache[key] = out
    return out


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_rows():
    rows = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.csv"))):
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                try:
                    row["image_urls"] = json.loads(row.get("image_urls") or "[]")
                except (TypeError, ValueError):
                    row["image_urls"] = []
                row["_source_file"] = os.path.basename(path)
                rows.append(row)
    return rows


_url_parse_rows = None
_url_parse_stats = None


def _clean_warning(w):
    return str(w)[:200]


# 与 code/data_process/parse_landing_pages.py normalize_url 保持一致,
# 用来把 carousels.json 的 external_url 对齐到 url_parse_res.json 的 key。
_URL_DROP_PARAMS = {
    "ttclid", "gclid", "fbclid", "msclkid", "__clickid__", "_fbp", "_ga",
    "campaign", "campaign_name", "ad_group", "ad_group_name", "ad", "ad_name",
    "creative", "creative_name", "network_click_id", "pixel", "ref",
    "tt_medium", "tt_content", "tt_term", "tt_source", "tt_campaign",
}


def normalize_url(u):
    u = (u or "").strip()
    if not u:
        return ""
    try:
        p = urlsplit(u)
    except ValueError:
        return u
    q = []
    for k, v in parse_qsl(p.query, keep_blank_values=False):
        kl = k.lower()
        if kl in _URL_DROP_PARAMS or kl.startswith("utm_"):
            continue
        if v.upper().startswith("__") and v.upper().endswith("__"):
            continue
        q.append((k, v))
    return urlunsplit((p.scheme or "https", p.netloc.lower(), p.path, urlencode(q), ""))


_carousels_by_url = None


def load_carousels_by_url():
    """external_url(规范化) -> 该落地页对应的 carousel 列表。"""
    global _carousels_by_url
    if _carousels_by_url is not None:
        return _carousels_by_url
    with open(CAROUSELS_JSON, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for cid, c in raw.items():
        url = normalize_url(c.get("external_url") or "")
        imgs = [u for u in (c.get("image_urls") or []) if u]
        if not url or not imgs:
            continue
        metrics = c.get("metrics") or {}
        out.setdefault(url, []).append({
            "carousel_id": cid,
            "title": c.get("title") or None,
            "images": imgs[:8],
            "n_images": len(imgs),
            "show": metrics.get("show_total"),
            "ctr": metrics.get("ctr"),
            "advertiser_name": c.get("advertiser_name") or None,
            "category": " > ".join(x for x in (
                c.get("l1_vertical_tag"), c.get("l2_vertical_tag"),
                c.get("l3_vertical_tag"), c.get("l4_vertical_tag")) if x) or None,
        })
    _carousels_by_url = out
    return out


def pick_carousel(url, by_url):
    """一个 URL 可能对应多个 carousel,取曝光量最高的一个作为代表。"""
    cars = by_url.get(url) or []
    if not cars:
        return None
    best = max(cars, key=lambda c: ((c.get("show") or 0), c["n_images"]))
    item = dict(best)
    item["n_carousels"] = len(cars)
    return item


_url_carousels_map = None


def load_url_carousels_map():
    """读取 build_url_carousels.py 的预计算映射;不存在时返回 None,回落到 carousels.json。"""
    global _url_carousels_map
    if _url_carousels_map is not None:
        return _url_carousels_map or None
    try:
        with open(URL_CAROUSELS_JSON, encoding="utf-8") as f:
            _url_carousels_map = (json.load(f).get("urls") or {})
    except (OSError, ValueError):
        _url_carousels_map = {}
    return _url_carousels_map or None


def load_url_parse():
    """载入 url_parse_res.json,压成前端可直接渲染的行并建立检索串。"""
    global _url_parse_rows, _url_parse_stats
    if _url_parse_rows is not None:
        return _url_parse_rows, _url_parse_stats
    with open(URL_PARSE_JSON, encoding="utf-8") as f:
        data = json.load(f)
    precomputed = load_url_carousels_map()
    carousels_by_url = None if precomputed is not None else load_carousels_by_url()
    rows = []
    for url, r in (data.get("results") or {}).items():
        prod = r.get("product") or {}
        price = prod.get("price") or {}
        product = {
            "name": prod.get("name"),
            "brand": prod.get("brand"),
            "category_path": prod.get("category_path") or [],
            "industry": prod.get("industry"),
            "description": (prod.get("description") or "")[:800] or None,
            "selling_points": (prod.get("selling_points") or [])[:8],
            "attributes": dict(list((prod.get("attributes") or {}).items())[:12]),
            "price": {
                "amount": price.get("amount"),
                "currency": price.get("currency"),
                "original_price": price.get("original_price"),
                "discount": price.get("discount"),
            },
            "availability": prod.get("availability"),
        }
        images = [{
            "url": im.get("url"),
            "caption": im.get("caption"),
            "ocr_text": im.get("ocr_text"),
            "role": im.get("role"),
            "alt": im.get("alt"),
        } for im in (r.get("images") or []) if im.get("url")]
        warnings = [_clean_warning(w) for w in (r.get("warnings") or [])]
        render_ok = not any(
            w.startswith(("RuntimeError", "TimeoutError", "Error", "not_processed"))
            for w in warnings)
        row = {
            "url": url,
            "final_url": r.get("final_url"),
            "quality": r.get("ref_quality"),
            "page_type": r.get("page_type"),
            "render_ok": render_ok,
            "warning": None if render_ok else (warnings[0] if warnings else "render_failed"),
            "fetched_at": r.get("fetched_at"),
            "product": product,
            "images": images,
            "carousel": (precomputed.get(url) if precomputed is not None
                         else pick_carousel(url, carousels_by_url)),
        }
        car = row["carousel"]
        blob = " ".join([
            url, r.get("final_url") or "", product["name"] or "", product["brand"] or "",
            product["industry"] or "", product["description"] or "",
            " ".join(product["category_path"]), " ".join(product["selling_points"]),
            " ".join(f"{k} {v}" for k, v in product["attributes"].items()),
            " ".join((im.get("alt") or "") + " " + (im.get("caption") or "") + " " +
                     (im.get("ocr_text") or "") for im in images),
            (car.get("title") or "") if car else "",
        ]).lower()
        row["_blob"] = blob
        rows.append(row)
    stats = dict((data.get("meta") or {}).get("stats") or {})
    stats["render_failed"] = sum(1 for x in rows if not x["render_ok"])
    stats["with_carousel"] = sum(1 for x in rows if x["carousel"])
    stats["total"] = len(rows)
    _url_parse_rows, _url_parse_stats = rows, stats
    return rows, stats


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/api/data")
def api_data():
    return jsonify({"rows": load_rows()})


@app.get("/img")
def img_proxy():
    # Flask 已对 query 做过一次解码,这里不再二次 unquote,避免破坏签名参数
    url = request.args.get("u", "")
    host = url.split("/")[2] if "://" in url else ""
    if not host.endswith(ALLOWED_HOST_SUFFIXES):
        abort(403)
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, hashlib.sha1(url.encode()).hexdigest())
    if not os.path.exists(cache_path) or os.path.getsize(cache_path) == 0:
        try:
            resp = requests.get(url, timeout=(5, 30), stream=True)
        except requests.RequestException as e:
            app.logger.error("img download failed: %s, %s", url, e)
            abort(502)
        if resp.status_code != 200:
            app.logger.error("img download status %s: %s", resp.status_code, url)
            abort(resp.status_code)
        tmp_path = cache_path + ".part"
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(65536):
                f.write(chunk)
        os.replace(tmp_path, cache_path)
    with open(cache_path, "rb") as f:
        return Response(f.read(), mimetype="image/jpeg")


def _read_metrics(run_dir):
    path = os.path.join(run_dir, "metrics.jsonl")
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


@app.get("/api/pairs")
def api_pairs():
    n = min(max(int(request.args.get("n", 200)), 1), 1000)
    seed = int(request.args.get("seed", 42))
    return jsonify(load_pairs_sample(n, seed))


@app.get("/pair_img")
def pair_img():
    """优先读本地缓存;带 u 时以图片 URL 为准定位本地文件(不同数据源图片顺序可能不同)。"""
    aweme = request.args.get("aweme", "")
    idx = request.args.get("i", "0")
    u = request.args.get("u", "")
    if not aweme.isdigit():
        abort(400)
    if u:
        # 不同数据源可能给同一张图不同 CDN 主机(p16/p19),以 path 为准
        target = urlsplit(u).path
        for j, x in enumerate(aweme_urls_map().get(aweme) or []):
            if urlsplit(x).path == target:
                idx = str(j)
                break
        else:
            return redirect(f"/img?u={u}")
    if not idx.isdigit():
        abort(400)
    path = os.path.join(PAIR_IMG_DIR, aweme, f"{idx}.jpg")
    if os.path.exists(path):
        return send_from_directory(os.path.dirname(path), os.path.basename(path), mimetype="image/jpeg")
    return redirect(f"/img?u={u}")


@app.get("/landing_shot")
def landing_shot():
    """返回 shoot_landings.py 预生成的落地页截图;未生成时 404 由前端占位。"""
    url = request.args.get("u", "")
    if not url:
        abort(404)
    name = hashlib.sha1(url.encode()).hexdigest() + ".jpg"
    path = os.path.join(LANDING_CACHE, name)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        abort(404)
    resp = send_from_directory(LANDING_CACHE, name, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


@app.get("/api/url_parse")
def api_url_parse():
    rows, stats = load_url_parse()
    q = (request.args.get("q") or "").strip().lower()
    quality = (request.args.get("quality") or "").strip()
    ptype = (request.args.get("ptype") or "").strip()
    try:
        page = int(request.args.get("page", 1))
    except ValueError:
        page = 1
    try:
        size = int(request.args.get("page_size", 20))
    except ValueError:
        size = 20
    size = min(max(size, 5), 100)
    out = rows
    if q:
        out = [r for r in out if q in r["_blob"]]
    if quality in ("strong", "weak"):
        out = [r for r in out if r["quality"] == quality]
    if ptype in ("product", "other"):
        out = [r for r in out if r["page_type"] == ptype]
    total = len(out)
    pages = max(1, (total + size - 1) // size)
    page = min(max(page, 1), pages)
    start = (page - 1) * size
    page_rows = [{k: v for k, v in r.items() if k != "_blob"} for r in out[start:start + size]]
    return jsonify({"total": total, "page": page, "pages": pages, "page_size": size,
                    "stats": stats, "rows": page_rows})


# ---------------- 相关性测试结果 ----------------
CAROUSEL_QUERY_DIR = os.path.join(REPO_ROOT, "tmp/benchmark/20261001_20261030_feed/feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash")
VAL_QUERIES_JSON = os.path.join(CAROUSEL_QUERY_DIR, "carousel_query_gen_val1000.json")
VAL_SCORES_JSON = os.path.join(CAROUSEL_QUERY_DIR, "carousel_query_gen_val1000_scores.json")
REL_MODELS = [
    ("clip", "CLIP 零样本", os.path.join(REPO_ROOT, "tmp/output/20261106_072411_relevance_clip_baseline/predictions.csv")),
    ("base", "相关性模型 base", os.path.join(REPO_ROOT, "tmp/output/20261109_075605_relevance_clip_v12/runs/best_full/predictions.csv")),
]
LEVEL_ORDER = ["高相关", "中相关", "低相关", "不相关"]
_rel_rows = None
_rel_summary = {}
_carousel_by_id = None


def carousels_by_id():
    global _carousel_by_id
    if _carousel_by_id is None:
        with open(CAROUSELS_JSON, encoding="utf-8") as f:
            _carousel_by_id = json.load(f)
    return _carousel_by_id


def _fnum(x):
    try:
        return round(float(x), 4)
    except (TypeError, ValueError):
        return None


def _load_pred_csv(path):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            raw = r.get("pred_score_01", r.get("pred_score"))
            out[(r.get("carousel_id"), r.get("query"))] = {
                "label": r.get("pred_label"), "score": _fnum(raw)}
    return out


def load_relevance_rows():
    """验证集 1,000 个 carousel：商品解析 + 页面图 + carousel 图 + 20 条 query 与各模型预测。"""
    global _rel_rows
    if _rel_rows is not None:
        return _rel_rows
    with open(VAL_QUERIES_JSON, encoding="utf-8") as f:
        val = json.load(f)
    scores = {}
    if os.path.exists(VAL_SCORES_JSON):
        with open(VAL_SCORES_JSON, encoding="utf-8") as f:
            scores = json.load(f)
    preds = {key: _load_pred_csv(path) for key, _, path in REL_MODELS if os.path.exists(path)}
    parse_rows, _ = load_url_parse()
    parse_by_url = {r["url"]: r for r in parse_rows}
    with open(URL_PARSE_JSON, encoding="utf-8") as f:
        url_map = (json.load(f).get("url_map") or {})
    cars = carousels_by_id()

    rows = []
    for cid, levels in val.items():
        car = cars.get(cid) or {}
        url = car.get("external_url") or ""
        key = url_map.get(url) or url
        prow = parse_by_url.get(key)
        qs = []
        for lv in LEVEL_ORDER:
            for q in (levels.get(lv) or []):
                sc = (scores.get(cid) or {}).get(q) or {}
                item = {"q": q, "label": sc.get("label") or lv, "score": _fnum(sc.get("score")),
                        "level": lv, "models": {}}
                for mkey, _, _ in REL_MODELS:
                    pr = preds.get(mkey, {}).get((cid, q))
                    item["models"][mkey] = pr or {"label": None, "score": None}
                qs.append(item)
        rows.append({
            "carousel_id": cid,
            "url": url,
            "parse_url": key,
            "final_url": (prow or {}).get("final_url"),
            "product": (prow or {}).get("product") or {},
            "images": (prow or {}).get("images") or [],
            "carousel": {
                "carousel_id": cid,
                "title": car.get("title"),
                "images": car.get("image_urls") or [],
                "n_images": car.get("n_images"),
                "show": (car.get("metrics") or {}).get("show_total"),
                "ctr": (car.get("metrics") or {}).get("ctr"),
            },
            "queries": qs,
            "_blob": " ".join([cid, url, (car.get("title") or ""),
                               ((prow or {}).get("product") or {}).get("name") or ""]
                              + [q["q"] for q in qs]).lower(),
        })
    # 各模型在这批数据上的整体准确率（预测档 vs 生成档）
    summary = {}
    for mkey, mname, _ in REL_MODELS:
        tot = cor = 0
        for r in rows:
            for q in r["queries"]:
                lab = (q["models"].get(mkey) or {}).get("label")
                if lab:
                    tot += 1
                    cor += (lab == q["level"])
        summary[mkey] = {"name": mname, "acc": (round(cor / tot, 4) if tot else None), "n": tot}
    _rel_summary.clear(); _rel_summary.update(summary)
    _rel_rows = rows
    return _rel_rows


@app.get("/api/relevance")
def api_relevance():
    rows = load_relevance_rows()
    q = (request.args.get("q") or "").strip().lower()
    try:
        page = int(request.args.get("page", 1))
    except ValueError:
        page = 1
    try:
        size = int(request.args.get("page_size", 10))
    except ValueError:
        size = 10
    size = min(max(size, 1), 50)
    out = [r for r in rows if q in r["_blob"]] if q else rows
    total = len(out)
    pages = max(1, (total + size - 1) // size)
    page = min(max(page, 1), pages)
    start = (page - 1) * size
    page_rows = [{k: v for k, v in r.items() if k != "_blob"} for r in out[start:start + size]]
    return jsonify({"total": total, "page": page, "pages": pages, "page_size": size,
                    "models": [{"key": k, "name": n} for k, n, _ in REL_MODELS],
                    "summary": _rel_summary,
                    "rows": page_rows})


@app.get("/url_parse_shot")
def url_parse_shot():
    """URL 解析阶段保存的 page fold 截图。"""
    url = request.args.get("u", "")
    if not url:
        abort(404)
    key = hashlib.sha1(url.encode()).hexdigest()
    path = os.path.join(URL_PARSE_CACHE, key, "fold.jpg")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        abort(404)
    resp = send_from_directory(os.path.dirname(path), "fold.jpg", mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "public, max-age=604800"
    return resp


NAT64_NET = ipaddress.ip_network("64:ff9b::/96")


def _ip_is_public(ip):
    # DNS64 环境会把公网 IPv4 映射成 64:ff9b::/96,ipaddress 视其为 reserved
    if ip.version == 6 and ip in NAT64_NET:
        return _ip_is_public(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified)


def _is_public_host(host):
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError, ValueError):
        return False
    if not infos:
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0].split("%")[0])
        except ValueError:
            return False
        if not _ip_is_public(ip):
            return False
    return True


def _download_page_image(url):
    """下载解析结果里的商品图;逐跳校验目标地址,避免 SSRF。"""
    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }
    cur = url
    resp = None
    for _ in range(5):
        p = urlsplit(cur)
        if p.scheme not in ("http", "https") or not p.hostname or not _is_public_host(p.hostname):
            abort(403)
        headers["Referer"] = f"{p.scheme}://{p.netloc}/"
        try:
            resp = requests.get(cur, headers=headers, stream=True, timeout=(5, 25),
                                allow_redirects=False)
        except requests.RequestException:
            abort(502)
        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("Location"):
            cur = urljoin(cur, resp.headers["Location"])
            resp.close()
            resp = None
            continue
        break
    if resp is None:
        abort(508)
    if resp.status_code != 200:
        resp.close()
        abort(502)
    ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
    if not ctype.startswith("image/"):
        resp.close()
        abort(415)
    buf = bytearray()
    for chunk in resp.iter_content(65536):
        buf.extend(chunk)
        if len(buf) > MAX_PAGE_IMG_BYTES:
            resp.close()
            abort(413)
    return bytes(buf), ctype


@app.get("/page_img")
def page_img():
    """URL 解析结果中的商品/服务图片代理 + 本地缓存(办公网无法直连这些域名)。"""
    url = request.args.get("u", "")
    if not url:
        abort(400)
    os.makedirs(PAGE_IMG_CACHE, exist_ok=True)
    key = hashlib.sha1(url.encode()).hexdigest()
    data_path = os.path.join(PAGE_IMG_CACHE, key + ".img")
    meta_path = os.path.join(PAGE_IMG_CACHE, key + ".json")
    if os.path.exists(data_path) and os.path.getsize(data_path) > 0:
        try:
            with open(meta_path, encoding="utf-8") as f:
                ctype = json.load(f).get("content_type") or "image/jpeg"
        except (OSError, ValueError):
            ctype = "image/jpeg"
    else:
        body, ctype = _download_page_image(url)
        tmp = f"{data_path}.{uuid.uuid4().hex}.part"
        with open(tmp, "wb") as f:
            f.write(body)
        os.replace(tmp, data_path)
        with open(meta_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"content_type": ctype, "url": url}, f)
        os.replace(meta_path + ".tmp", meta_path)
    with open(data_path, "rb") as f:
        body = f.read()
    resp = Response(body, mimetype=ctype)
    resp.headers["Cache-Control"] = "public, max-age=604800"
    return resp


def _badcase_items(backend):
    """Merge every result file of one backend into one item list.

    Runs land in different layouts ("<backend>.json(l)" for a single process,
    "<run>/shard*/qwen.jsonl" for sharded/local-model runs), and a jsonl is
    append-only across retries. Later sources and later lines therefore win for
    the same (carousel_id, gen_model) key -- that keeps retried scores, and drops
    the stale rows a superseded run left behind.
    """
    merged = {}
    for pattern in BAD_CASE_SOURCES.get(backend, ("%s.jsonl" % backend,)):
        for path in sorted(glob.glob(os.path.join(BAD_CASE_DIR, pattern))):
            rows = []
            try:
                if path.endswith(".json"):
                    with open(path, encoding="utf-8") as f:
                        rows = json.load(f).get("items") or []
                else:
                    with open(path, encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                rows.append(json.loads(line))
                            except ValueError:
                                continue
            except (OSError, ValueError):
                continue
            for it in rows:
                cid = str(it.get("carousel_id") or "")
                gm = it.get("gen_model") or ""
                if cid and gm:
                    merged[(cid, gm)] = it
    return list(merged.values())


def load_badcase_map():
    """carousel_id -> gen_model -> backend -> {badcase_list, score, reason, ...}."""
    out = {}
    for backend in BAD_CASE_BACKENDS:
        for it in _badcase_items(backend):
            cid = str(it.get("carousel_id") or "")
            gm = it.get("gen_model") or ""
            if not cid or not gm:
                continue
            out.setdefault(cid, {}).setdefault(gm, {})[backend] = {
                "badcase_list": it.get("badcase_list") or [],
                "badcase_codes": it.get("badcase_codes") or [],
                "score": it.get("score"),
                "reason": it.get("reason") or "",
                "extreme": bool(it.get("extreme")),
                "error": it.get("error"),
            }
    return out


def load_badcase_summary():
    p = os.path.join(BAD_CASE_DIR, "summary.json")
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


@app.get("/api/gen_compare")
def api_gen_compare():
    """单图生成对比：cases.json + 各模型已生成的图片 + badcase 评估。"""
    if not os.path.exists(GEN_CASES_JSON):
        return jsonify({
            "models": GEN_MODELS, "rows": [], "stats": {},
            "badcase_summary": load_badcase_summary(),
        })
    with open(GEN_CASES_JSON, encoding="utf-8") as f:
        cases = json.load(f)
    badcase_map = load_badcase_map()
    rows = []
    ready = {m["key"]: 0 for m in GEN_MODELS}
    for url, c in cases.items():
        cid = c.get("carousel_id") or ""
        if not cid:
            continue
        imgs = {}
        for m in GEN_MODELS:
            if m["key"] == "original":
                continue
            p = os.path.join(GEN_OUTPUTS, cid, m["slug"] + ".png")
            imgs[m["key"]] = f"/gen_img?cid={cid}&slug={m['slug']}" if os.path.exists(p) else None
            if os.path.exists(p):
                ready[m["key"]] += 1
        first = os.path.join(GEN_IMAGES, cid, "carousel_0.jpg")
        original = (f"/gen_img?cid={cid}&file=carousel_0.jpg" if os.path.exists(first)
                    else (f"/pair_img?aweme={cid}&i=0&u=" + quote(c.get("carousel_first_image") or "", safe="")
                          if c.get("carousel_first_image") else None))
        if original:
            ready["original"] += 1
        refs = []
        for j, r in enumerate(c.get("reference_images") or []):
            f = os.path.join(GEN_IMAGES, cid, f"ref_{j}.jpg")
            if os.path.exists(f):
                refs.append({"src": f"/gen_img?cid={cid}&file=ref_{j}.jpg",
                             "role": r.get("role"), "caption": r.get("caption")})
            elif r.get("url"):
                refs.append({"src": f"/page_img?u=" + quote(r["url"], safe=""),
                             "role": r.get("role"), "caption": r.get("caption")})
        rows.append({
            "url": url,
            "page_url": c.get("final_url") or c.get("original_url") or url,
            "final_url": c.get("final_url"),
            "parse_url": url,
            "carousel_id": cid,
            "l2": c.get("l2"),
            "l3": c.get("l3"),
            "l4": c.get("l4"),
            "title": c.get("title"),
            "query": c.get("query"),
            "query_label": c.get("query_label"),
            "prompt": c.get("prompt"),
            "overlay_text": c.get("overlay_text"),
            "product": c.get("product") or {},
            "reference_images": refs,
            "original": original,
            "images": imgs,
            "evals": badcase_map.get(cid, {}),
        })
    stats = {"total": len(rows), "ready": ready}
    return jsonify({
        "models": GEN_MODELS,
        "rows": rows,
        "stats": stats,
        "badcase_summary": load_badcase_summary(),
    })


@app.get("/gen_img")
def gen_img():
    """单图生成对比的本地图片：cases 的原始图/参考图 + 各模型输出。"""
    cid = (request.args.get("cid") or "").strip()
    if not cid.isdigit():
        abort(404)
    slug = (request.args.get("slug") or "").strip()
    fname = (request.args.get("file") or "").strip()
    if slug:
        if slug not in GEN_MODEL_SLUGS:
            abort(404)
        path = os.path.join(GEN_OUTPUTS, cid, slug + ".png")
    elif fname:
        if fname not in GEN_FILE_WHITELIST:
            abort(404)
        path = os.path.join(GEN_IMAGES, cid, fname)
    else:
        abort(404)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        abort(404)
    # MiniMax H3-Image returns JPEG bytes; keep the .png slug for the grid but
    # serve the correct MIME type so browsers decode it reliably.
    mimetype = "image/jpeg" if slug == "minimax_h3_image" else None
    resp = send_from_directory(os.path.dirname(path), os.path.basename(path), mimetype=mimetype)
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


# ---------------- 初步生成效果（agent_baseline） ----------------
_agent_cases_cache = None


def agent_cases_by_cid():
    """cases.json 的 carousel_id -> (url, case)，给 agent_baseline 行补左列解析数据。"""
    global _agent_cases_cache
    if _agent_cases_cache is not None:
        return _agent_cases_cache
    out = {}
    try:
        with open(GEN_CASES_JSON, encoding="utf-8") as f:
            cases = json.load(f)
    except (OSError, ValueError):
        cases = {}
    if isinstance(cases, dict):
        for url, c in cases.items():
            if not isinstance(c, dict):
                continue
            cid = str(c.get("carousel_id") or "")
            if cid:
                out[cid] = (url, c)
    _agent_cases_cache = out
    return out


def _agent_case_total():
    # 契约固定 100 个 case；cases.json 缺失时也按 100 展示完成度。
    return len(agent_cases_by_cid()) or 100


def list_agent_runs():
    """agent_baseline 下每个 run 的完成数/总数；按目录 mtime 从新到旧。"""
    runs = []
    if not os.path.isdir(AGENT_BASELINE_DIR):
        return runs
    total = _agent_case_total()
    try:
        names = os.listdir(AGENT_BASELINE_DIR)
    except OSError:
        return runs
    for name in names:
        run_dir = os.path.join(AGENT_BASELINE_DIR, name)
        if name.startswith(".") or not os.path.isdir(run_dir):
            continue
        done, status_counts = 0, {}
        planner_model, gen_model = None, None
        for path in glob.glob(os.path.join(run_dir, "*.json")):
            cid = os.path.basename(path)[:-5]
            if not cid.isdigit():
                continue
            done += 1
            status = None
            data = {}
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f) or {}
            except (OSError, ValueError, AttributeError):
                data = {}
            try:
                status = data.get("status") if isinstance(data, dict) else None
            except AttributeError:
                status = None
            # 记录该 run 用的规划器模型 / 生成模型（前端要显示"哪个模型跑出来的"）
            if isinstance(data, dict):
                if planner_model is None:
                    p = data.get("planner")
                    if isinstance(p, dict) and p.get("model"):
                        planner_model = str(p["model"])
                if gen_model is None and data.get("gen_model"):
                    gen_model = str(data["gen_model"])
            # 老/坏产物可能把 status 写成数字甚至对象；统一转成字符串，
            # 否则 status_counts 混用 key 类型会让 jsonify 排序时 500。
            if not isinstance(status, str) or not status:
                status = "unknown" if status is None else str(status)
            status_counts[status] = status_counts.get(status, 0) + 1
        try:
            mtime = os.path.getmtime(run_dir)
        except OSError:
            mtime = 0
        runs.append({"run": name, "done": done, "total": total,
                     "status_counts": status_counts, "mtime": mtime,
                     "planner_model": planner_model, "gen_model": gen_model})
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs


def _list_dir(path, cache):
    """单次请求内缓存目录列表：bytenas FUSE 上逐个 stat 很贵。"""
    if path not in cache:
        try:
            cache[path] = set(os.listdir(path))
        except OSError:
            cache[path] = set()
    return cache[path]


def _agent_ref_url(run, cid, ref_id, ref_paths, case, dir_cache):
    """参考图 id(R<i>) -> 图片代理 URL；优先本地 ref_i.jpg，其次页面图 URL。"""
    m = re.search(r"([0-9]+)", str(ref_id))
    idx = int(m.group(1)) if m else 0
    refs = (case or {}).get("reference_images") or []
    if not isinstance(refs, list):
        refs = []
    info = refs[idx] if 0 <= idx < len(refs) and isinstance(refs[idx], dict) else {}
    names = []
    if isinstance(ref_paths, list) and idx < len(ref_paths):
        base = os.path.basename(str(ref_paths[idx] or ""))
        if AGENT_IMG_RE.match(base):
            names.append(base)
    names.append("ref_%d.jpg" % idx)
    run_cid_dir = os.path.join(AGENT_BASELINE_DIR, run, cid)
    gen_cid_dir = os.path.join(GEN_IMAGES, cid)
    run_files = _list_dir(run_cid_dir, dir_cache)
    gen_files = _list_dir(gen_cid_dir, dir_cache)
    src = None
    for base in dict.fromkeys(names):
        if base in run_files:
            path = os.path.join(run_cid_dir, base)
        elif base in gen_files:
            path = os.path.join(gen_cid_dir, base)
        else:
            continue
        try:
            if os.path.getsize(path) > 0:
                src = "/agent_img?" + urlencode({
                    "run": run, "cid": cid, "file": base})
                break
        except OSError:
            continue
    if src is None and info.get("url"):
        src = "/page_img?u=" + quote(info["url"], safe="")
    return {"id": ref_id, "idx": idx, "src": src,
            "role": info.get("role"), "caption": info.get("caption")}


def _agent_image_url(run, cid, key, raw_path, dir_cache):
    """生成图 -> /agent_img 代理 URL；只接受 run/<cid>/ 下的白名单文件名。"""
    names = []
    if raw_path:
        base = os.path.basename(str(raw_path))
        if AGENT_IMG_RE.match(base):
            names.append(base)
    if re.match(r"^img[1-9][0-9]*$", key or ""):
        names.extend(key + ext for ext in (".png", ".jpg", ".jpeg", ".webp"))
    cid_dir = os.path.join(AGENT_BASELINE_DIR, run, cid)
    files = _list_dir(cid_dir, dir_cache)
    for base in dict.fromkeys(names):
        if base not in files:
            continue
        try:
            if os.path.getsize(os.path.join(cid_dir, base)) > 0:
                return "/agent_img?" + urlencode({"run": run, "cid": cid, "file": base})
        except OSError:
            continue
    if raw_path and str(raw_path).startswith(("http://", "https://")):
        return "/page_img?u=" + quote(str(raw_path), safe="")
    return None


def _agent_img_items(run, cid, raw, case, dir_cache):
    """兼容 dict(img1/img2) 与 list 两种 imgs 结构；缺字段一律给空值。"""
    if isinstance(raw, dict):
        def sort_key(kv):
            m = re.search(r"([0-9]+)", str(kv[0]))
            return (int(m.group(1)) if m else 10 ** 6, str(kv[0]))
        items = [(k, v) for k, v in sorted(raw.items(), key=sort_key)]
    elif isinstance(raw, list):
        items = [("img%d" % (i + 1), v) for i, v in enumerate(raw)]
    else:
        items = []
    out = []
    for key, item in items:
        item = item if isinstance(item, dict) else {}
        ref_ids = item.get("ref") or []
        if isinstance(ref_ids, str) or not isinstance(ref_ids, list):
            ref_ids = [ref_ids]
        ref_ids = [str(x) for x in ref_ids]
        ref_paths = item.get("ref_paths") or []
        if isinstance(ref_paths, str):
            ref_paths = [ref_paths]
        if not ref_ids and ref_paths:
            # 老产物可能只落 ref_paths；从 ref_2.jpg 反推 R2。
            ref_ids = []
            for p in ref_paths:
                m = re.search(r"ref_([0-9]+)", os.path.basename(str(p)))
                if m:
                    ref_ids.append("R" + m.group(1))
        refs = [_agent_ref_url(run, cid, rid, ref_paths, case, dir_cache)
                for rid in ref_ids]
        prompt = item.get("prompt")
        if not isinstance(prompt, str):
            prompt = "" if prompt is None else str(prompt)
        out.append({
            "key": str(key),
            "prompt": prompt,
            "ref": ref_ids,
            "ref_paths": [os.path.basename(str(p)) for p in ref_paths if p],
            "refs": refs,
            "image": _agent_image_url(run, cid, str(key), item.get("image"), dir_cache),
            "ok": item.get("ok"),
            "error": item.get("error"),
        })
    return out


def _agent_rewards(raw):
    raw = raw if isinstance(raw, dict) else {}
    ctr = raw.get("ctr")
    if isinstance(ctr, (int, float)):
        ctr = {"score": ctr}
    ctr = ctr if isinstance(ctr, dict) else {}
    rel = raw.get("relevance")
    if isinstance(rel, (int, float)):
        rel = {"score": rel}
    rel = rel if isinstance(rel, dict) else {}
    bc = raw.get("badcase")
    if isinstance(bc, (int, float)):
        bc = {"score": bc}
    bc = bc if isinstance(bc, dict) else {}
    per_image = bc.get("per_image")
    if not isinstance(per_image, dict):
        per_image = {}
    codes = bc.get("codes") or []
    if isinstance(codes, str) or not isinstance(codes, list):
        codes = [codes] if codes else []
    return {
        "ctr": {"score": ctr.get("score"), "note": ctr.get("note")},
        "relevance": {"score": rel.get("score"), "label": rel.get("label")},
        "badcase": {
            "score": bc.get("score"),
            "codes": codes,
            "per_image": per_image,
            "reason": bc.get("reason") or "",
            "error": bc.get("error"),
        },
    }


def _agent_product(data_product, case_product):
    """product 必须是 dict，且列表字段归一化，避免前端 join 崩。"""
    p = data_product if isinstance(data_product, dict) and data_product else case_product
    p = p if isinstance(p, dict) else {}
    out = dict(p)
    for key in ("category_path", "selling_points"):
        v = out.get(key)
        if not isinstance(v, list):
            out[key] = [str(v)] if v else []
    for key in ("price", "attributes"):
        if not isinstance(out.get(key), dict):
            out[key] = {}
    return out


def _agent_row(run, path, case_url, case, dir_cache=None):
    """单个 <cid>.json -> 前端行；坏 JSON / 缺字段也返回可渲染的行。"""
    dir_cache = {} if dir_cache is None else dir_cache
    cid = os.path.basename(path)[:-5]
    data, load_error = {}, None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError) as e:
        load_error = str(e)[:200]
    cid = str(data.get("carousel_id") or cid)
    case = case if isinstance(case, dict) else {}
    case_refs = case.get("reference_images")
    if not isinstance(case_refs, list):
        case_refs = []
    gen_cid_dir = os.path.join(GEN_IMAGES, cid)
    gen_files = _list_dir(gen_cid_dir, dir_cache)
    refs = []
    for j, r in enumerate(case_refs):
        if not isinstance(r, dict):
            r = {}
        src = None
        base = "ref_%d.jpg" % j
        if base in gen_files:
            src = "/agent_img?" + urlencode({"run": run, "cid": cid, "file": base})
        elif r.get("url"):
            src = "/page_img?u=" + quote(r["url"], safe="")
        refs.append({"src": src, "role": r.get("role"), "caption": r.get("caption")})

    def _text(v):
        return v if isinstance(v, str) else ("" if v is None else str(v))

    final_url = _text(data.get("final_url") or case.get("final_url")) or None
    page_url = _text(data.get("page_url")) or final_url or _text(case_url) or None
    query = _text(data.get("query") or case.get("query"))
    query_label = _text(data.get("query_label") or case.get("query_label")) or None
    title = _text(case.get("title")) or None
    product = _agent_product(data.get("product"), case.get("product"))
    imgs = _agent_img_items(run, cid, data.get("imgs"), case, dir_cache)
    status = _text(data.get("status")) or ("failed" if load_error else None)
    row = {
        "carousel_id": cid,
        "page_url": page_url,
        "final_url": final_url,
        "parse_url": _text(case_url) or final_url,
        "query": query,
        "query_label": query_label,
        "title": title,
        "product": product,
        "reference_images": refs,
        "plan": _text(data.get("plan")),
        "gen_model": _text(data.get("gen_model")) or None,
        "imgs": imgs,
        "rewards": _agent_rewards(data.get("rewards")),
        "status": status,
        "load_error": load_error,
    }
    row["_blob"] = " ".join([
        cid, page_url or "", final_url or "", query, query_label or "",
        title or "", _text(product.get("name")), _text(product.get("brand")),
        " ".join(_text(x) for x in product.get("category_path") or []),
        row["plan"], status or "",
        " ".join(_text(im.get("prompt")) for im in imgs),
        " ".join(" ".join(_text(x) for x in im.get("ref") or []) for im in imgs),
    ]).lower()
    return row


RUN_HIDDEN_RE = re.compile(r"(^|[_\-])(smoke|mock|test|tmp|debug)", re.I)


def agent_runs_visible(include_hidden=False):
    """前端默认只展示"正式完整"的 run：过滤 smoke/mock/test 等临时跑，
    以及完成度不足 90% 的半成品；?all=1 可看全部。"""
    runs = list_agent_runs()
    if include_hidden:
        return runs
    kept = []
    for r in runs:
        if RUN_HIDDEN_RE.search(r["run"]):
            continue
        if r["total"] and r["done"] < 0.9 * r["total"]:
            continue
        kept.append(r)
    return kept


@app.get("/api/agent_runs")
def api_agent_runs():
    runs = agent_runs_visible(request.args.get("all") == "1")
    return jsonify({"runs": runs, "latest": runs[0]["run"] if runs else None,
                    "total": _agent_case_total()})


@app.get("/api/agent_baseline")
def api_agent_baseline():
    """初步生成效果：单 run（?run=）或多 run 并排对比（?runs=a,b,c，按传入顺序展示）。"""
    runs = agent_runs_visible(request.args.get("all") == "1")
    by_name = {r["run"]: r for r in runs}
    available = [r["run"] for r in runs]

    raw = (request.args.get("runs") or "").strip() or (request.args.get("run") or "").strip()
    selected = []
    for name in [x.strip() for x in raw.split(",") if x.strip()]:
        if name in by_name and name not in selected:
            selected.append(name)
    if not selected:
        # 默认把全部正式 run 一起展示（同一页面并排对比）
        selected = selected or available

    keyword = (request.args.get("keyword") or "").strip().lower()
    cases = agent_cases_by_cid()
    order = {cid: i for i, cid in enumerate(cases)}
    dir_cache = {}

    # run -> {cid: row}
    cells, per_run = {}, {}
    for run in selected:
        run_dir = os.path.join(AGENT_BASELINE_DIR, run)
        bucket = {}
        for path in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
            fcid = os.path.basename(path)[:-5]
            if not fcid.isdigit():
                continue
            case_url, case = cases.get(fcid, (None, {}))
            bucket[fcid] = _agent_row(run, path, case_url, case, dir_cache)
        cells[run] = bucket
        meta = by_name.get(run, {})
        per_run[run] = {"done": meta.get("done", 0), "total": meta.get("total", 0),
                        "status_counts": meta.get("status_counts") or {}}

    cids, seen = [], set()
    for run in selected:
        for cid in cells[run]:
            if cid not in seen:
                seen.add(cid)
                cids.append(cid)
    cids.sort(key=lambda c: (order.get(c, 10 ** 6), c))

    rows = []
    for cid in cids:
        base = next((cells[r][cid] for r in selected if cid in cells[r]), None)
        if base is None:
            continue
        if keyword:
            blob = " ".join(cells[r][cid].get("_blob", "") for r in selected if cid in cells[r])
            if keyword not in blob:
                continue
        row = {k: base[k] for k in ("carousel_id", "page_url", "final_url", "parse_url", "query",
                                    "query_label", "title", "product", "reference_images")}
        row["cells"] = {r: {k: v for k, v in cells[r][cid].items() if k != "_blob"}
                        for r in selected if cid in cells[r]}
        rows.append(row)

    first = by_name.get(selected[0], {}) if selected else {}
    return jsonify({
        "run": selected[0] if selected else None,
        "runs": runs,
        "selected": selected,
        "rows": rows,
        "total": _agent_case_total(),
        "done": first.get("done", 0),
        "status_counts": first.get("status_counts") or {},
        "per_run": per_run,
        "keyword": keyword,
    })



@app.get("/agent_img")
def agent_img():
    """agent_baseline 的生成图/参考图代理，绝不直接暴露共享盘路径。"""
    run = (request.args.get("run") or "").strip()
    cid = (request.args.get("cid") or "").strip()
    fname = (request.args.get("file") or "").strip()
    if not run or not cid.isdigit() or not AGENT_IMG_RE.match(fname):
        abort(404)
    base_dir = os.path.realpath(AGENT_BASELINE_DIR)
    run_dir = os.path.realpath(os.path.join(base_dir, run))
    if not run_dir.startswith(base_dir + os.sep):
        abort(404)
    candidates = [os.path.join(run_dir, cid, fname)]
    if fname.startswith("ref_"):
        candidates.append(os.path.join(GEN_IMAGES, cid, fname))
    for path in candidates:
        try:
            if os.path.exists(path) and os.path.getsize(path) > 0:
                ext = os.path.splitext(path)[1].lower()
                mimetype = {".png": "image/png", ".webp": "image/webp",
                            ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(ext)
                resp = send_from_directory(os.path.dirname(path),
                                           os.path.basename(path), mimetype=mimetype)
                resp.headers["Cache-Control"] = "public, max-age=3600"
                return resp
        except OSError:
            continue
    abort(404)


@app.get("/experiments")
def experiments_page():
    return send_from_directory(STATIC_DIR, "experiments.html")


@app.get("/api/experiments")
def api_experiments():
    runs = []
    if os.path.isdir(EXPERIMENTS_DIR):
        for name in sorted(os.listdir(EXPERIMENTS_DIR)):
            run_dir = os.path.join(EXPERIMENTS_DIR, name)
            if not os.path.isdir(run_dir):
                continue
            settings = {}
            sp = os.path.join(run_dir, "settings.json")
            if not os.path.exists(sp):
                continue  # 只列真正的训练实验（arnold_* 是入口日志目录）
            with open(sp) as f:
                settings = json.load(f)
            done = None
            dp = os.path.join(run_dir, "done.json")
            if os.path.exists(dp):
                with open(dp) as f:
                    done = json.load(f)
            metrics = _read_metrics(run_dir)
            runs.append({
                "name": name,
                "done": done,
                "settings": settings,
                "points": len(metrics),
                "last": metrics[-1] if metrics else None,
                "mtime": os.path.getmtime(run_dir),
            })
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return jsonify({"runs": runs})


@app.get("/api/experiments/<name>")
def api_experiment_detail(name):
    run_dir = os.path.join(EXPERIMENTS_DIR, name)
    if not os.path.isdir(run_dir) or "/" in name or name.startswith("."):
        abort(404)
    settings, done = {}, None
    sp = os.path.join(run_dir, "settings.json")
    if os.path.exists(sp):
        with open(sp) as f:
            settings = json.load(f)
    dp = os.path.join(run_dir, "done.json")
    if os.path.exists(dp):
        with open(dp) as f:
            done = json.load(f)
    return jsonify({"name": name, "settings": settings, "done": done, "metrics": _read_metrics(run_dir)})


def _rollout_viz_runs():
    runs = {}
    if not os.path.isdir(ROLLOUT_VIZ_ROOT):
        return runs
    for name in sorted(os.listdir(ROLLOUT_VIZ_ROOT), reverse=True):
        if not ROLLOUT_RUN_RE.match(name):
            continue
        viz_dir = os.path.join(ROLLOUT_VIZ_ROOT, name, "viz")
        manifest_path = os.path.join(viz_dir, "viz_manifest.json")
        if not (os.path.isfile(manifest_path) and os.path.isfile(os.path.join(viz_dir, "index.html"))):
            continue
        try:
            with open(manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, ValueError):
            continue
        runs[name] = {"viz_dir": viz_dir, "manifest": manifest}
    return runs


@app.get("/api/rollout_viz_runs")
def api_rollout_viz_runs():
    items = []
    for name, item in _rollout_viz_runs().items():
        m = item["manifest"]
        items.append({
            "run": name,
            "step_count": m.get("step_count"),
            "cases_count": m.get("cases_count"),
            "group_size": m.get("group_size"),
            "group_count": len(m.get("groups") or []),
            "imgs_per_plan": m.get("imgs_per_plan"),
            "generated_at": m.get("generated_at"),
        })
    return jsonify({"runs": items})


@app.get("/rollout_viz")
def rollout_viz_latest():
    runs = _rollout_viz_runs()
    run = request.args.get("run") or next(iter(runs), "")
    if run not in runs:
        abort(404)
    return redirect(f"/rollout_viz/{run}/index.html")


@app.get("/rollout_viz/<run>/")
def rollout_viz_index(run):
    if run not in _rollout_viz_runs():
        abort(404)
    return redirect(f"/rollout_viz/{run}/index.html")


@app.get("/rollout_viz/<run>/<path:rel>")
def rollout_viz_page(run, rel):
    item = _rollout_viz_runs().get(run)
    if not item:
        abort(404)
    root = os.path.realpath(item["viz_dir"])
    path = os.path.realpath(os.path.join(root, rel))
    if not path.startswith(root + os.sep) or not os.path.isfile(path):
        abort(404)
    return send_from_directory(root, os.path.relpath(path, root))


# ---------------------------------------------------------------------------
# 训练实时指标（/train）
# 约定：tmp/output/rl/<run>/ 下只要有 step_metrics.jsonl 就当成一个 run，支持
#   <run>/step_metrics.jsonl              单文件多行
#   <run>/steps/step_XXX/step_metrics.jsonl  每步一个文件（可能再套 rank*/）
#   <run>/rank*/step_metrics.jsonl        多节点每 rank 一个文件
# 不同 run 的字段不完全一致，接口原样返回解析后的记录，前端做字段别名兜底。
# ---------------------------------------------------------------------------

def _pick_num(rec, keys):
    if not isinstance(rec, dict):
        return None
    for k in keys:
        v = rec.get(k)
        if isinstance(v, (int, float)):
            return v
    return None


def _rank_of(dirname):
    m = re.search(r"(\d+)", dirname or "")
    return int(m.group(1)) if m else 0


def _step_of(dirname):
    m = re.search(r"(\d+)", dirname or "")
    return int(m.group(1)) if m else None


def _read_jsonl_tail(path, limit):
    """读取 JSONL 解析成数组；>50MB 只读尾部 limit 行。"""
    try:
        size = os.path.getsize(path)
    except OSError:
        return []
    recs = []
    if size > TRAIN_TAIL_MIN_BYTES:
        with open(path, "rb") as f:
            chunk = min(size, max(TRAIN_TAIL_CHUNK, limit * 8192))
            f.seek(size - chunk)
            text = f.read().decode("utf-8", "replace")
        lines = text.splitlines()
        if chunk < size:
            lines = lines[1:]  # 丢掉可能被截断的首行
        for line in lines[-limit:]:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                recs.append(rec)
    else:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    recs.append(rec)
        recs = recs[-limit:]
    return recs


def _read_jsonl_cached(path, limit):
    """按 (mtime,size,cap) 缓存解析结果，10s 轮询时未变化的文件不重复读。
    cap 取 max(limit,2000)，让 /api/train/runs 与 /api/train/metrics 共用同一份缓存。"""
    try:
        st = os.stat(path)
    except OSError:
        return []
    cap = max(limit, 2000)
    sig = (st.st_mtime_ns, st.st_size, cap)
    ent = _train_file_cache.get(path)
    if ent and ent[0] == sig:
        return ent[1][-limit:]
    recs = _read_jsonl_tail(path, cap)
    if len(_train_file_cache) > 4096:
        _train_file_cache.clear()
    _train_file_cache[path] = (sig, recs)
    return recs[-limit:]


def _iter_metric_files(run_dir, limit=None):
    """yield (rank, fallback_step, path)，覆盖单文件/每步一文件/多 rank 三种布局。"""
    flat = os.path.join(run_dir, "step_metrics.jsonl")
    if os.path.isfile(flat):
        yield 0, None, flat

    steps_dir = os.path.join(run_dir, "steps")
    if os.path.isdir(steps_dir):
        try:
            names = sorted(os.listdir(steps_dir))
        except OSError:
            names = []
        if limit:
            names = names[-limit:]
        for sd in names:
            sdp = os.path.join(steps_dir, sd)
            if not os.path.isdir(sdp):
                continue
            fb = _step_of(sd)
            f = os.path.join(sdp, "step_metrics.jsonl")
            if os.path.isfile(f):
                yield 0, fb, f
            try:
                subs = sorted(os.listdir(sdp))
            except OSError:
                subs = []
            for sub in subs:
                if not sub.startswith("rank"):
                    continue
                rp = os.path.join(sdp, sub, "step_metrics.jsonl")
                if os.path.isfile(rp):
                    yield _rank_of(sub), fb, rp

    try:
        names = sorted(os.listdir(run_dir))
    except OSError:
        names = []
    for rd in names:
        if not rd.startswith("rank"):
            continue
        rp = os.path.join(run_dir, rd, "step_metrics.jsonl")
        if os.path.isfile(rp):
            yield _rank_of(rd), None, rp

    # 阶段目录布局：<run>/<TAG>/step_metrics.jsonl（如 overlap1_steps300）、或 <run>/<TAG>/rank*/…
    for rd in names:
        if rd == "steps" or rd.startswith("rank"):
            continue
        sub = os.path.join(run_dir, rd)
        if not os.path.isdir(sub):
            continue
        f = os.path.join(sub, "step_metrics.jsonl")
        if os.path.isfile(f):
            yield 0, None, f
        try:
            subs = sorted(os.listdir(sub))
        except OSError:
            subs = []
        for s in subs:
            if not s.startswith("rank"):
                continue
            rp = os.path.join(sub, s, "step_metrics.jsonl")
            if os.path.isfile(rp):
                yield _rank_of(s), None, rp


def _iter_progress_files(run_dir, limit=None):
    """兜底布局：<run>/train_progress.jsonl 或 <run>/rank*/train_progress.jsonl。"""
    flat = os.path.join(run_dir, "train_progress.jsonl")
    if os.path.isfile(flat):
        yield 0, None, flat
    try:
        names = sorted(os.listdir(run_dir))
    except OSError:
        names = []
    for rd in names:
        if not rd.startswith("rank"):
            continue
        rp = os.path.join(run_dir, rd, "train_progress.jsonl")
        if os.path.isfile(rp):
            yield _rank_of(rd), None, rp


def _metric_files(run_dir, limit=None):
    """优先 step_metrics，完全没有时才退回 train_progress。"""
    files = list(_iter_metric_files(run_dir, limit))
    if files:
        return files
    return list(_iter_progress_files(run_dir, limit))


def _load_run_records(run_dir, limit):
    """合并一个 run 下所有 rank/step 的记录，按 (rank, step) 去重后取每 rank 末 limit 步。"""
    best = {}
    for rank, fallback_step, path in _metric_files(run_dir, limit):
        for rec in _read_jsonl_cached(path, limit):
            r = dict(rec)
            r["_rank"] = rank
            # steps/step_XXX 布局下文件名才是真实步号（部分 trainer 每步都写 step=0）
            if fallback_step is not None:
                r["step"] = fallback_step
            key = (rank, r.get("step"))
            prev = best.get(key)
            if prev is None or len(r) >= len(prev):
                best[key] = r
    by_rank = {}
    for rec in best.values():
        by_rank.setdefault(rec["_rank"], []).append(rec)
    out = []
    for rank in sorted(by_rank):
        recs = by_rank[rank]
        recs.sort(key=lambda d: d.get("step") if isinstance(d.get("step"), (int, float)) else -1)
        out.extend(recs[-limit:])
    return out


def _train_runs_meta():
    root = TRAIN_ROOT
    result = {"root": root, "stale_seconds": TRAIN_STALE_SECONDS, "runs": []}
    if not os.path.isdir(root):
        return result
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return result
    now = time.time()
    for name in names:
        run_dir = os.path.join(root, name)
        if not os.path.isdir(run_dir):
            continue
        files = _metric_files(run_dir, limit=2000)
        if not files:
            # staging/启动中：只有 probe.log 的在线任务也要出现在页面上
            probe = os.path.join(run_dir, "probe.log")
            if os.path.isfile(probe):
                try:
                    pmtime = os.path.getmtime(probe)
                except OSError:
                    pmtime = 0
                page = now - pmtime if pmtime else None
                result["runs"].append({
                    "run": name,
                    "mtime": pmtime,
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(pmtime)) if pmtime else "",
                    "age_seconds": round(page, 1) if page is not None else None,
                    "status": "staging" if (page is not None and page <= TRAIN_STALE_SECONDS) else "stopped",
                    "ranks": [0], "rank_count": 1, "steps": 0,
                    "latest_step": None, "latest_reward": None, "latest_parse_fail": None,
                    "staging": True,
                })
            continue
        try:
            mtime = max(os.path.getmtime(p) for _, _, p in files)
        except OSError:
            mtime = 0
        recs = _load_run_records(run_dir, 2000)
        ranks = sorted({r["_rank"] for r in recs})
        steps = {r.get("step") for r in recs if isinstance(r.get("step"), (int, float))}
        last = None
        for r in recs:
            if last is None:
                last = r
                continue
            a, b = r.get("step"), last.get("step")
            if isinstance(a, (int, float)) and (not isinstance(b, (int, float)) or a >= b):
                last = r
        age = now - mtime if mtime else None
        result["runs"].append({
            "run": name,
            "mtime": mtime,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime)) if mtime else "",
            "age_seconds": round(age, 1) if age is not None else None,
            "status": "running" if (age is not None and age <= TRAIN_STALE_SECONDS) else "stopped",
            "ranks": ranks or [0],
            "rank_count": len(ranks) or 1,
            "steps": len(steps),
            "latest_step": last.get("step") if last else None,
            "latest_reward": _pick_num(last, ("mean_reward", "reward_mean", "reward")),
            "latest_parse_fail": _pick_num(last, ("parse_fail_rate", "parse_fail")),
        })
    result["runs"].sort(key=lambda x: x["mtime"], reverse=True)
    return result


@app.get("/train")
def train_page():
    return send_from_directory(STATIC_DIR, "train.html")


@app.get("/api/train/runs")
def api_train_runs():
    return jsonify(_train_runs_meta())


@app.get("/api/train/metrics")
def api_train_metrics():
    run = (request.args.get("run") or "").strip()
    if not run or not ROLLOUT_RUN_RE.match(run):
        abort(400)
    root = os.path.realpath(TRAIN_ROOT)
    run_dir = os.path.realpath(os.path.join(TRAIN_ROOT, run))
    if run_dir == root or not run_dir.startswith(root + os.sep) or not os.path.isdir(run_dir):
        abort(404)
    try:
        limit = int(request.args.get("limit", 500))
    except (TypeError, ValueError):
        limit = 500
    limit = min(max(limit, 1), 5000)
    recs = _load_run_records(run_dir, limit)
    rank_arg = request.args.get("rank", "all")
    if rank_arg not in (None, "", "all"):
        try:
            rank_i = int(rank_arg)
        except (TypeError, ValueError):
            rank_i = None
        if rank_i is not None:
            recs = [r for r in recs if r.get("_rank") == rank_i]
    return jsonify({
        "run": run,
        "root": TRAIN_ROOT,
        "limit": limit,
        "count": len(recs),
        "records": recs,
    })


# ---------------------------------------------------------------------------
# Image CTR 训练数据（dataset 页新增 tab）
#
# 数据只读：本段只读 tmp/benchmark/20260809_20261129_feed 与
# tmp/output/20261207_081607_attr_encode，不写任何 benchmark 文件。
# 78,947 行 tags.jsonl 在进程内算一次；签名（mtime+size）变化后重算。
# ---------------------------------------------------------------------------

FEED83 = os.path.join(REPO_ROOT, "tmp/benchmark/20260809_20261129_feed")
IMG_CTR_FEATURE = os.path.join(FEED83, "feature")
IMG_CTR_TAGS = os.path.join(
    IMG_CTR_FEATURE, "20261206_attr_tags_v12_gemini-3.8-flash/tags.jsonl")
IMG_CTR_ENCODE = os.path.join(REPO_ROOT, "tmp/output/20261207_081607_attr_encode")
IMG_CTR_FEATURES_NPZ = os.path.join(IMG_CTR_ENCODE, "features.npz")
IMG_CTR_PAIR_INDEX = os.path.join(IMG_CTR_ENCODE, "pair_index.npz")
IMG_CTR_VISION = os.path.join(
    IMG_CTR_FEATURE, "20261205_image_embedding_clip-L14/vision_emb_l14.npz")
IMG_CTR_OCR_EMB = os.path.join(
    IMG_CTR_FEATURE, "20261205_ocr_rapidocr/ocr_emb_l14.npz")
IMG_CTR_OCR_STATS = os.path.join(
    IMG_CTR_FEATURE, "20261205_ocr_rapidocr/ocr_image_stats.npz")
IMG_CTR_OCR_FEATURES = os.path.join(
    IMG_CTR_FEATURE, "20261205_ocr_rapidocr/ocr_features.jsonl")
IMG_CTR_OCR_LINES = os.path.join(
    IMG_CTR_FEATURE, "20261205_ocr_rapidocr/ocr_lines.jsonl")
IMG_CTR_OCR_META = os.path.join(
    IMG_CTR_FEATURE, "20261205_ocr_rapidocr/meta.json")
IMG_CTR_PLAN_EMB = os.path.join(
    IMG_CTR_FEATURE, "20261205_plan_emb_e0-en_b32/plan_emb_E0_en.npz")
IMG_CTR_TEXT_EMB = os.path.join(
    IMG_CTR_FEATURE, "20261205_text_embedding_b32/text_emb_b32.npz")
IMG_CTR_PLAN_DIR = os.path.join(
    IMG_CTR_FEATURE, "20261204_plan_infer_gemini-3.8-flash")
IMG_CTR_URL_PARSE = os.path.join(
    IMG_CTR_FEATURE, "20261204_url_parse_gemini-3.8-flash/url_parse_res.json")
IMG_CTR_IMAGE_URLS = os.path.join(FEED83, "base_data/carousel_image_urls.json")
IMG_CTR_UNITS = os.path.join(FEED83, "base_data/labels_v2_units.csv")
IMG_CTR_LABELS_PAIRS = os.path.join(FEED83, "base_data/labels_v2_pairs.csv")
IMG_CTR_PAIR_CSVS = (
    (os.path.join(FEED83, "train_val_test/20261205_image_ctr_reward/train_pairs.csv"), "train"),
    (os.path.join(FEED83, "train_val_test/20261205_image_ctr_reward/test_pairs.csv"), "test"),
)
IMG_CTR_NOTE = ("训练输入 = carousel 图 + plan；url_parse 只用于反推 plan（按上界读），"
                "不作为训练输入。")

# 23 个归因标签：key, section, group, 物理意义, 抽取方式。物理意义来自
# _scripts/prompt_v1.py 的枚举定义与 HARD RULES/AGGREGATION/ANCHORS。
IMG_CTR_LABELS = [
    ("I01_subject", "image", "I", "封面主体类型：纯商品 / 手持 / 穿戴 / 人脸特写 / 全身远景 / 纯场景 / 纯文字图，只判封面",
     "Gemini 3.8 flash 视觉审计（carousel 1–4 图，closed enum + conf）"),
    ("I02_product_shot", "image", "I", "商品呈现方式：正面 packshot / 角度 / 使用中 / 场景中 / 材质微距 / 组合陈列 / 无商品",
     "同上；封面判定"),
    ("I04_scene", "image", "I", "全 carousel 多数场景：棚拍纯色 / 家居 / 户外 / 货架 / 办公 / 节日礼赠 / 运动 / 其他",
     "同上；按可读图多数投票，平票取封面"),
    ("I05_density", "image", "I", "全 carousel 最高视觉信息密度：极少（≤2 元素）/ 中（3–5）/ 密集（6–9）/ 杂乱（>9 或文字盖 >50%）",
     "同上；取可读图最高密度"),
    ("I06_text_role", "image", "I", "图内文字功能（多选 + 主角色）：价格折扣 / 促销 / 参数表 / 功效 / 成分 / 用法 / 品牌口号 / 口碑 / 教程 / 情绪梗；另有 no_text / text_no_role",
     "同上；可读图并集，primary 取封面"),
    ("I07_brand", "image", "I", "封面品牌露出：unknown / 无 / 纯 logo / logo+品牌名 / 包装主导",
     "同上；只报可见 logo/wordmark，不推断品牌身份"),
    ("I08_price_visual", "image", "I", "封面价格视觉：unknown / 无 / 纯数字 / 折扣标 / 价格+折扣 / 优惠券 / 划线对比",
     "同上；只看图内可见价格信号"),
    ("I09_palette", "image", "I", "封面配色：unknown / 白极简 / 暖 / 冷 / 高饱和撞色 / 暗奢 / 多彩",
     "同上；封面判定"),
    ("I10_quality", "image", "I", "封面制作质量：unknown / 差（压缩/破版）/ UGC（随手拍）/ 专业（棚拍修图）/ 高端（定制 art direction）",
     "同上；按 ANCHORS 判定"),
    ("I11_focal", "image", "I", "封面主体占画幅：unknown / 清晰 30–60% / 过小（<15%）/ 过大（>70% 或裁切）/ 无清晰主体",
     "同上；封面判定"),
    ("P01_selling_point", "plan", "P", "plan 声明的卖点类型（多选 + 主卖点）：价格 / 折扣 / 功效 / 参数 / 材质工艺 / 设计外观 / 口碑 / 便利 / 保障 / 新颖",
     "Gemini 3.8 flash 只读 plan 文本；closed enum，多选按重要性排序"),
    ("P02_selling_point_count", "plan", "P", "P01 派生卖点数量 0–5（postprocess 用 len(P01.v) 覆盖模型自报值）",
     "确定性派生；只做 audit/analysis_only，不进主特征"),
    ("P03_cta", "plan", "P", "plan 的 CTA：unknown / 立即购买 / 了解更多 / 限时 / 优惠券 / 进店 / 无 CTA",
     "Gemini 3.8 flash 阅读 plan 文本"),
    ("P04_audience", "plan", "P", "plan 目标人群：unknown / 泛人群 / 女性 / 男性 / 母婴 / 学生 / 银发 / 专业 / 宠物主；not_stated = plan 未提",
     "同上；not_stated 与 unknown 分开编码"),
    ("P05_tone", "plan", "P", "plan 语气：unknown / 促销 / 信息 / 情感 / 幽默 / 权威 / 紧迫",
     "同上；权威=专家/临床，紧迫=稀缺/截止"),
    ("P06_specificity", "plan", "P", "plan 具体程度：unknown / 只有口号 / 一个数字 / 2–3 个参数 / 参数清单",
     "同上"),
    ("D01_selling_point", "match", "D", "卖点在图上的可见度：可见且主视觉 / 可见次要 / 不可见 / plan 无卖点；附 matched_points",
     "Gemini 3.8 flash 同时看 carousel 图 + plan；每条附 evidence（≤40 字符）"),
    ("D02_price", "match", "D", "图 vs plan 价格一致性：都无 / 一致 / 冲突 / 仅图 / 仅 plan（unknown 走全零+mask）",
     "同上；只比较图内可见价格信号与 plan 文本价格陈述"),
    ("D03_brand", "match", "D", "图 vs plan 品牌一致性：两侧无品牌 / 一致 / 不一致；附 image_string / plan_string（不做翻译或推断）",
     "同上；NFKC→小写→去空格/连字符后比较"),
    ("D04_category", "match", "D", "图 vs plan 品类一致性：unknown / 一致 / 不一致 / 图不确定（analysis_only，不进主模型）",
     "同上；品类只从 plan 用词推断，不引入外部知识"),
    ("D05_style", "match", "D", "多图风格一致性：unknown / 统一 / 微变 / 混合 / 混乱 / 单图 NA（N=1 时 mask=0）",
     "同上；需 ≥2 图"),
    ("D06_redundancy", "match", "D", "多图信息冗余：unknown / 低 / 中 / 高 / 单图 NA（N=1 时 mask=0）",
     "同上；需 ≥2 图"),
    ("D07_coverage", "match", "D", "plan 卖点在图上覆盖率：visible=1 / partial=0.5 / absent=0，按 P01.v 平均（analysis_only）",
     "同上；逐卖点判定后取平均"),
]

_IMG_CTR_SECTION = {"I": "image", "P": "plan", "D": "match"}
_IMG_CTR_MASK_ORDER = [
    "I01_subject", "I02_product_shot", "I04_scene", "I05_density", "I06_text_role",
    "I07_brand", "I08_price_visual", "I09_palette", "I10_quality", "I11_focal",
    "P01_selling_point", "P03_cta", "P04_audience", "P05_tone", "P06_specificity",
    "D01_selling_point", "D02_price", "D03_brand", "D05_style", "D06_redundancy",
    "D04_category", "D07_coverage", "P02_selling_point_count",
]
_OCR_STAT_NAMES = [
    "n_lines/8", "text_area_ratio", "max_line_h", "n_chars/100", "digit_ratio",
    "has_percent", "has_currency", "has_deal_word", "mean_conf", "max_line_w",
    "top_y", "mean_x",
]

_img_ctr_cache = None
_img_ctr_sig = None
_img_ctr_lock = threading.Lock()


def _img_ctr_label_usable(key, obj):
    """标签是否“可用”（非 unknown / not_stated / NA / text_no_role）。
    口径与 VALIDATION.md 的可用% 一致；failed 行由调用方整体排除。"""
    obj = obj if isinstance(obj, dict) else {}
    v = obj.get("v")
    if key == "I06_text_role":
        return not obj.get("unknown") and not obj.get("text_no_role")
    if key == "P01_selling_point":
        return bool(v) and not obj.get("not_stated") and not obj.get("unknown")
    if key == "P02_selling_point_count":
        return not obj.get("not_stated") and not obj.get("unknown")
    if key == "P04_audience":
        return v not in (None, "unknown") and not obj.get("not_stated")
    if key in ("D05_style", "D06_redundancy"):
        return v not in (None, "unknown") and not obj.get("not_applicable")
    if key == "D07_coverage":
        return not obj.get("not_applicable")
    return v is not None and v != "unknown"


_IMG_CTR_STATUS_TOKENS = frozenset(
    ("unknown", "not_stated", "NA", "null", "no_text", "text_no_role"))


def _img_ctr_value_token(key, obj):
    """把一条标签归一成一个可计数的真实取值 token。
    状态位优先（NA > unknown > not_stated > no_text > text_no_role），多值
    标签（I06/P01）取 primary；其余取 v 本身。null/NA 不并进“其他”。"""
    obj = obj if isinstance(obj, dict) else {}
    if obj.get("not_applicable"):
        return "NA"
    if obj.get("unknown"):
        return "unknown"
    if obj.get("not_stated"):
        return "not_stated"
    if obj.get("no_text"):
        return "no_text"
    if obj.get("text_no_role"):
        return "text_no_role"
    v = obj.get("v")
    if v is None:
        return "null"
    if isinstance(v, list):
        pr = obj.get("primary")
        if pr:
            return str(pr)
        return ", ".join(str(x) for x in v) if v else "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if v == int(v):
            return "%d" % int(v)
        return ("%.2f" % v).rstrip("0").rstrip(".")
    return str(v)


def _img_ctr_quantiles(vals, ps=(0.1, 0.5, 0.9)):
    """最近秩分位数（原值列表，返回与 ps 对齐的列表）。"""
    if not vals:
        return [None] * len(ps)
    v = sorted(vals)
    n = len(v)
    return [v[max(0, min(n - 1, int(round(p * (n - 1)))))] for p in ps]


def _img_ctr_emb_sample(path, sample):
    """embedding npz 抽样：维度、‖v‖ min/p50/max 与首条前 4 维（float32 计算）。"""
    out = {"keys": 0, "sampled": 0, "dim": None,
           "norm_min": None, "norm_p50": None, "norm_max": None, "first4": None}
    try:
        z = np.load(path, allow_pickle=True)
    except (OSError, ValueError):
        return out
    out["keys"] = len(z.files)
    norms = []
    for k in z.files[:sample]:
        try:
            a = np.asarray(z[k])
        except (KeyError, OSError, ValueError):
            continue
        vec = (a.astype(np.float32) if a.ndim == 1 else a[0].astype(np.float32))
        if out["first4"] is None:
            out["first4"] = [round(float(x), 4) for x in vec[:4]]
            out["dim"] = int(vec.shape[0])
        norms.append(float(np.linalg.norm(vec)))
    if norms:
        out["sampled"] = len(norms)
        out["norm_min"] = min(norms)
        out["norm_p50"] = _img_ctr_quantiles(norms, (0.5,))[0]
        out["norm_max"] = max(norms)
    return out


def _img_ctr_sig_tuple():
    paths = [
        IMG_CTR_TAGS, IMG_CTR_FEATURES_NPZ, IMG_CTR_PAIR_INDEX,
        IMG_CTR_VISION, IMG_CTR_OCR_EMB, IMG_CTR_OCR_STATS, IMG_CTR_OCR_LINES,
        IMG_CTR_PLAN_EMB, IMG_CTR_TEXT_EMB, IMG_CTR_URL_PARSE,
        IMG_CTR_IMAGE_URLS, IMG_CTR_UNITS, IMG_CTR_LABELS_PAIRS,
        IMG_CTR_PLAN_DIR,
        IMG_CTR_PAIR_CSVS[0][0], IMG_CTR_PAIR_CSVS[1][0],
    ]
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append((p, st.st_mtime_ns, st.st_size))
        except OSError:
            out.append((p, None, None))
    return tuple(out)


def _rel(p):
    try:
        return os.path.relpath(p, REPO_ROOT)
    except ValueError:
        return p


def _group_dims(names, values):
    """dim_names + 一行向量 -> [{name, dims, vals}]，按 ':' 前缀分块。"""
    out = []
    cur = None
    for nm, val in zip(names, values):
        key = str(nm).split(":", 1)[0]
        if cur is None or cur["name"] != key:
            cur = {"name": key, "dims": [], "vals": []}
            out.append(cur)
        cur["dims"].append(str(nm).split(":", 1)[1] if ":" in str(nm) else str(nm))
        try:
            cur["vals"].append(round(float(val), 4))
        except (TypeError, ValueError):
            cur["vals"].append(None)
    return out


def _load_npz_keys(path):
    try:
        return set(np.load(path, allow_pickle=True).files)
    except (OSError, ValueError):
        return set()


def _pair_show_click(lines, cols, pair_idx):
    """labels_v2_pairs 的行号 == pair_idx，直接按行取 show/click。"""
    if pair_idx is None or pair_idx < 0 or pair_idx + 1 >= len(lines):
        return {}
    try:
        row = next(csv.reader([lines[pair_idx + 1].decode("utf-8-sig")]))
    except StopIteration:
        return {}
    d = dict(zip(cols, row))
    return {"show_a": _f(d.get("show_a")), "show_b": _f(d.get("show_b")),
            "click_a": _f(d.get("click_a")), "click_b": _f(d.get("click_b"))}


def _build_img_ctr():
    t0 = time.time()
    # 1) pair 归属：train/test pair 表里出现过的 aweme
    pair_members = set()
    for path, _split in IMG_CTR_PAIR_CSVS:
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    pair_members.add(r.get("aweme_a") or "")
                    pair_members.add(r.get("aweme_b") or "")
        except OSError:
            continue
    pair_members.discard("")

    # 2) 编码产物（mask / X / 维度名）
    feats = np.load(IMG_CTR_FEATURES_NPZ, allow_pickle=True)
    aweme_arr = [str(x) for x in feats["aweme"]]
    idx_of = {a: i for i, a in enumerate(aweme_arr)}
    X_all = feats["X"]
    X_aux_all = feats["X_aux"]
    MASK_all = feats["mask"]
    dim_names = [str(x) for x in feats["dim_names"]]
    aux_names = [str(x) for x in feats["aux_names"]]
    mask_names = [str(x) for x in feats["mask_names"]]

    # 3) 特征 key 集合（真实文件）
    vis_keys = _load_npz_keys(IMG_CTR_VISION)
    ocr_keys = _load_npz_keys(IMG_CTR_OCR_EMB)
    plan_emb_keys = _load_npz_keys(IMG_CTR_PLAN_EMB)
    text_keys = _load_npz_keys(IMG_CTR_TEXT_EMB)

    # 4) 原图 URL 索引
    try:
        with open(IMG_CTR_IMAGE_URLS, encoding="utf-8") as f:
            image_urls = json.load(f)
    except (OSError, ValueError):
        image_urls = {}

    # 5) 扫 tags.jsonl：逐标签可用数 + 候选 case 打分
    label_ok = {lab[0]: 0 for lab in IMG_CTR_LABELS}
    label_dist_raw = {lab[0]: collections.Counter() for lab in IMG_CTR_LABELS}
    group_cells = {"I": [0, 0], "P": [0, 0], "D": [0, 0]}
    key_hits = {"vision": 0, "ocr": 0, "plan_emb": 0}
    total_rows = usable_rows = failed_rows = truncated_rows = n1_rows = 0
    candidates = []
    tag_awemes = []
    section_of = {lab[0]: _IMG_CTR_SECTION[lab[2]] for lab in IMG_CTR_LABELS}
    with open(IMG_CTR_TAGS, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            total_rows += 1
            aw = str(r.get("aweme") or "")
            tag_awemes.append(aw)
            if aw in vis_keys:
                key_hits["vision"] += 1
            if aw in ocr_keys:
                key_hits["ocr"] += 1
            if aw in plan_emb_keys:
                key_hits["plan_emb"] += 1
            if r.get("truncated"):
                truncated_rows += 1
            if int(r.get("n_imgs") or 0) == 1:
                n1_rows += 1
            if r.get("parse_status") == "failed":
                failed_rows += 1
                continue
            usable_rows += 1
            tgs = r.get("tags") or {}
            cnt = 0
            for lab, _sec, grp, _m, _me in IMG_CTR_LABELS:
                obj = (tgs.get(section_of[lab]) or {}).get(lab)
                ok = _img_ctr_label_usable(lab, obj)
                label_ok[lab] += int(ok)
                group_cells[grp][0] += int(ok)
                group_cells[grp][1] += 1
                label_dist_raw[lab][_img_ctr_value_token(lab, obj)] += 1
                cnt += int(ok)
            # case 条件
            if r.get("truncated") or int(r.get("n_imgs") or 0) < 2:
                continue
            if aw not in pair_members:
                continue
            plan_obj = tgs.get("plan") or {}
            p01 = plan_obj.get("P01_selling_point") or {}
            p04 = plan_obj.get("P04_audience") or {}
            if not _img_ctr_label_usable("P01_selling_point", p01):
                continue
            if not _img_ctr_label_usable("P04_audience", p04):
                continue
            emb = int(aw in vis_keys) + int(aw in ocr_keys) + int(aw in plan_emb_keys)
            candidates.append((cnt, emb, int(r.get("n_imgs") or 0), aw,
                               str(r.get("campaign_id") or "")))

    candidates.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
    chosen = []
    seen_camps = set()
    for cand in candidates:
        if cand[4] and cand[4] in seen_camps:
            continue
        chosen.append(cand[3])
        seen_camps.add(cand[4])
        if len(chosen) == 2:
            break
    if len(chosen) < 2:
        for cand in candidates:
            if cand[3] not in chosen:
                chosen.append(cand[3])
            if len(chosen) == 2:
                break

    # 6) 第二遍只取选中 case 的 tags 行（substring 预筛，避免全量 json）
    want = set(chosen)
    chosen_rows = {}
    if want:
        needles = ['"aweme": "%s"' % a for a in want]
        with open(IMG_CTR_TAGS, encoding="utf-8") as f:
            for line in f:
                if any(n in line for n in needles):
                    r = json.loads(line)
                    if str(r.get("aweme")) in want:
                        chosen_rows[str(r["aweme"])] = r
                    if len(chosen_rows) == len(want):
                        break

    # 7) 为选中 aweme 挑一条真实 pair：优先 is_ctr20=1、对手有图、CTR 差距大
    pair_cands = {aw: [] for aw in chosen}
    for path, split in IMG_CTR_PAIR_CSVS:
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    for side in ("a", "b"):
                        aw = r.get("aweme_" + side) or ""
                        if aw in pair_cands:
                            pair_cands[aw].append((split, dict(r)))
        except OSError:
            continue

    try:
        raw = open(IMG_CTR_LABELS_PAIRS, "rb").read().split(b"\n")
        pair_cols = next(csv.reader([raw[0].decode("utf-8-sig")]))
    except (OSError, StopIteration):
        raw, pair_cols = [], []

    pair_choice = {}
    for aw in chosen:
        best = None
        for split, pr in pair_cands.get(aw, []):
            try:
                pidx = int(pr.get("pair_idx") or -1)
            except (TypeError, ValueError):
                pidx = -1
            sc = _pair_show_click(raw, pair_cols, pidx) if raw else {}
            show_a, show_b = sc.get("show_a"), sc.get("show_b")
            click_a, click_b = sc.get("click_a"), sc.get("click_b")
            ctr_a = (click_a / show_a) if (show_a and click_a is not None and show_a > 0) else None
            ctr_b = (click_b / show_b) if (show_b and click_b is not None and show_b > 0) else None
            opp = pr.get("aweme_b") if pr.get("aweme_a") == aw else pr.get("aweme_a")
            both_show = bool(show_a and show_b)
            opp_urls = len(image_urls.get(opp) or [])
            gap = abs(ctr_a - ctr_b) if (ctr_a is not None and ctr_b is not None) else -1
            score = (1 if pr.get("is_ctr20") == "1" else 0, 1 if opp_urls else 0,
                     1 if both_show else 0, gap, -pidx)
            if best is None or score > best[0]:
                best = (score, split, pr, sc, opp, opp_urls, ctr_a, ctr_b)
        if best:
            pair_choice[aw] = best

    # 8) OCR 原始行：全量扫一遍，同时取每图行数分布与 2 条真实文本示例，
    #    并缓存选中 case 的封面行（idx=0 优先）
    ocr_lines = {}
    ocr_line_counts = []
    ocr_text_examples = []
    try:
        with open(IMG_CTR_OCR_LINES, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                try:
                    ocr_line_counts.append(int(r.get("n") or 0))
                except (TypeError, ValueError):
                    ocr_line_counts.append(0)
                if len(ocr_text_examples) < 2:
                    t = (r.get("text") or "").strip()
                    if t:
                        ocr_text_examples.append(t[:60] + ("…" if len(t) > 60 else ""))
                aw = str(r.get("aweme"))
                if aw in want and (aw not in ocr_lines or int(r.get("idx") or 0) == 0):
                    ocr_lines[aw] = r
    except OSError:
        pass

    # 9) 汇总覆盖率上下文：title embedding（按 unit 文本）与 url_parse（按 unit URL）
    title_cov = {"hit": 0, "den": 0}
    url_cov = {"hit": 0, "den": 0, "pages": 0}
    url_stats = {"pages": 0, "with_name": 0, "with_price": 0, "examples": []}
    try:
        titles, urls = set(), set()
        with open(IMG_CTR_UNITS, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                titles.add((r.get("title") or "").strip() or "[FEED]")
                u = normalize_url(r.get("external_url") or "")
                if u:
                    urls.add(u)
        title_cov = {"hit": len(titles & text_keys), "den": len(titles)}
        url_cov["den"] = len(urls)
        try:
            with open(IMG_CTR_URL_PARSE, encoding="utf-8") as f:
                up = json.load(f)
            up_results = up.get("results") or {}
            up_keys = set(up_results.keys())
            url_cov["pages"] = len(up_keys)
            url_cov["hit"] = len(urls & up_keys)
            # 真实商品名/价格示例（with_name / with_price 计数）
            name_only = []
            url_stats["pages"] = len(up_results)
            for _u, rec in up_results.items():
                prod = (rec or {}).get("product") or {}
                nm = (prod.get("name") or "").strip()
                price = prod.get("price") or {}
                amt = price.get("amount")
                if nm:
                    url_stats["with_name"] += 1
                if amt is not None:
                    url_stats["with_price"] += 1
                if (nm and amt is not None and amt
                        and len(url_stats["examples"]) < 2):
                    cur = price.get("currency") or ""
                    url_stats["examples"].append(
                        "%s — %s %s" % (nm[:70], amt, cur))
                elif nm and len(name_only) < 2:
                    name_only.append(nm[:90])
            if len(url_stats["examples"]) < 2:
                url_stats["examples"] += name_only[:2 - len(url_stats["examples"])]
        except (OSError, ValueError):
            pass
    except OSError:
        pass

    ocr_meta = {}
    try:
        with open(IMG_CTR_OCR_META, encoding="utf-8") as f:
            ocr_meta = json.load(f)
    except (OSError, ValueError):
        pass
    ocr_counts = ocr_meta.get("counts") or {}
    ocr_images = ocr_counts.get("images") or 0
    ocr_text_images = ocr_counts.get("images_with_text") or 0

    # 9b) 取值示例 / 取值分布：并入缓存构建，一次算完
    def _fmt_n(n):
        return format(int(n), ",")

    def _f4(x):
        return "—" if x is None else "%.4f" % x

    demo_by_key, dist_by_key = {}, {}
    for lab, _sec, _grp, _m, _me in IMG_CTR_LABELS:
        items = sorted(label_dist_raw[lab].items(), key=lambda kv: (-kv[1], kv[0]))
        distinct = len(items)
        shown = items if distinct <= 12 else items[:8]
        other = sum(c for _k, c in items[8:]) if distinct > 12 else 0
        values = [{"value": k, "count": c,
                   "pct": round(c * 100.0 / usable_rows, 2) if usable_rows else 0.0,
                   "status": k in _IMG_CTR_STATUS_TOKENS}
                  for k, c in shown]
        if distinct > 12:
            values.append({"value": "其他", "count": other,
                           "pct": round(other * 100.0 / usable_rows, 2) if usable_rows else 0.0,
                           "status": False, "other": True})
        dist_by_key[lab] = {"kind": "categorical", "den": usable_rows,
                            "unit": "行", "distinct": distinct,
                            "shown": len(shown), "other": other,
                            "values": values}
        demo_by_key[lab] = ["%s (%s)" % (k, _fmt_n(c)) for k, c in items[:3]]

    # embedding 抽样（‖v‖ 用 float32 实测）
    img_emb = _img_ctr_emb_sample(IMG_CTR_VISION, 1000)
    plan_emb_stat = _img_ctr_emb_sample(IMG_CTR_PLAN_EMB, 500)
    text_emb_stat = _img_ctr_emb_sample(IMG_CTR_TEXT_EMB, 500)
    for key, st, unit_note, path_note in (
            ("image_embedding", img_emb, "图", "float16 · 每图 1 行"),
            ("plan_embedding", plan_emb_stat, "段", "float16 · ≤8 段/plan"),
            ("text_embedding", text_emb_stat, "条", "float16 · 每文本 1 行")):
        if not st["sampled"] or not st["first4"]:
            demo_by_key[key] = ["未取到 embedding 样本"]
            dist_by_key[key] = {"kind": "compact", "den": st["keys"],
                                "unit": unit_note,
                                "rows": [{"k": "npz key 数", "v": _fmt_n(st["keys"])}]}
            continue
        norms = "min %s / p50 %s / max %s" % (
            _f4(st["norm_min"]), _f4(st["norm_p50"]), _f4(st["norm_max"]))
        f4s = "[%s]" % ", ".join("%.4f" % x for x in st["first4"])
        extra_note = ""
        if key == "image_embedding":
            extra_note = "dim=%d · float16 · 每图 1 行" % st["dim"]
        elif key == "plan_embedding":
            extra_note = "dim=%d · float16 · ≤8 段/plan" % st["dim"]
        else:
            extra_note = "dim=%d · float16 · %s 条文本" % (st["dim"], _fmt_n(st["keys"]))
        demo_by_key[key] = [
            extra_note,
            "‖v‖ 抽样 %s: %s" % (_fmt_n(st["sampled"]), norms),
            "v[:4]=%s" % f4s,
        ]
        dist_by_key[key] = {"kind": "compact", "den": st["keys"], "unit": unit_note,
                            "rows": [
                                {"k": "维度", "v": "%dd · %s" % (st["dim"], path_note)},
                                {"k": "‖v‖（抽样 %s 条）" % _fmt_n(st["sampled"]), "v": norms},
                                {"k": "首条 v[:4]", "v": f4s},
                            ]}

    # OCR：每图行数分位数 + 有文字图占比 + 真实文本示例
    ocr_p10, ocr_p50, ocr_p90 = _img_ctr_quantiles(ocr_line_counts)
    ocr_has_pct = (100.0 * ocr_text_images / ocr_images) if ocr_images else 0.0
    ocr_rows = []
    if ocr_p10 is not None:
        ocr_rows.append({"k": "每图 OCR 行数 p10/p50/p90",
                         "v": "%s / %s / %s" % (ocr_p10, ocr_p50, ocr_p90)})
    ocr_rows.append({"k": "有文字图",
                     "v": "%s/%s（%.2f%%）" % (_fmt_n(ocr_text_images),
                                              _fmt_n(ocr_images), ocr_has_pct)})
    ocr_rich = ((ocr_meta.get("ocr_rich_npz") or {}).get("emb") or {})
    if ocr_rich.get("rows"):
        ocr_rows.append({"k": "OCR 文本向量",
                         "v": "768d · 非零行 %s/%s" % (
                             _fmt_n(ocr_rich.get("nonzero_rows") or 0),
                             _fmt_n(ocr_rich.get("rows")))})
    ocr_demo = []
    if ocr_p10 is not None:
        ocr_demo.append("每图 OCR 行数 p10=%s / p50=%s / p90=%s（n=%s 图）" % (
            ocr_p10, ocr_p50, ocr_p90, _fmt_n(len(ocr_line_counts))))
    ocr_demo.append("有文字图 %s/%s（%.2f%%）" % (
        _fmt_n(ocr_text_images), _fmt_n(ocr_images), ocr_has_pct))
    ocr_demo += ["「%s」" % t for t in ocr_text_examples[:2]]
    demo_by_key["ocr"] = ocr_demo
    dist_by_key["ocr"] = {"kind": "compact", "den": len(ocr_line_counts),
                          "unit": "图", "rows": ocr_rows}

    # plan 文本：字符长度分位数（plan 目录在 FUSE 上，单文件 ~80ms，
    # 按 aweme 排序等距抽样 128 个真实 plan）
    plan_lens = []
    plan_examples = []
    if tag_awemes:
        ordered = sorted(tag_awemes)
        n_sample = 128
        step = max(1, len(ordered) // n_sample)
        for aw in ordered[::step][:n_sample]:
            try:
                with open(os.path.join(IMG_CTR_PLAN_DIR, aw + ".json"),
                          encoding="utf-8") as f:
                    pj = json.load(f)
            except (OSError, ValueError):
                continue
            t = pj.get("plan") or ""
            plan_lens.append(len(t))
            if t and len(plan_examples) < 2:
                plan_examples.append(t[:60] + ("…" if len(t) > 60 else ""))
    plan_p10, plan_p50, plan_p90 = _img_ctr_quantiles(plan_lens)
    plan_demo = []
    plan_rows = []
    if plan_p10 is not None:
        plan_demo.append("plan 字符长度 p10=%s / p50=%s / p90=%s（抽样 %s / %s 个）" % (
            plan_p10, plan_p50, plan_p90, _fmt_n(len(plan_lens)), _fmt_n(len(tag_awemes))))
        plan_rows.append({"k": "plan 字符长度 p10/p50/p90",
                          "v": "%s / %s / %s" % (plan_p10, plan_p50, plan_p90)})
        plan_rows.append({"k": "抽样", "v": "%s / %s 个 plan（按 aweme 等距）" % (
            _fmt_n(len(plan_lens)), _fmt_n(len(tag_awemes)))})
    plan_demo += ["「%s」" % t for t in plan_examples[:2]]
    demo_by_key["plan_text"] = plan_demo
    dist_by_key["plan_text"] = {"kind": "compact", "den": len(plan_lens),
                                "unit": "个", "rows": plan_rows}

    # url_parse：真实商品名/价格示例 + 页面级计数
    url_demo = list(url_stats["examples"][:2])
    url_demo.append("页面 %s 页 · 有商品名 %s · 有价格 %s" % (
        _fmt_n(url_stats["pages"]), _fmt_n(url_stats["with_name"]),
        _fmt_n(url_stats["with_price"])))
    demo_by_key["url_parse"] = url_demo
    dist_by_key["url_parse"] = {"kind": "compact", "den": url_stats["pages"],
        "unit": "页", "rows": [
            {"k": "页面数", "v": _fmt_n(url_stats["pages"])},
            {"k": "有商品名", "v": "%s（%.2f%%）" % (
                _fmt_n(url_stats["with_name"]),
                100.0 * url_stats["with_name"] / url_stats["pages"] if url_stats["pages"] else 0.0)},
            {"k": "有价格", "v": "%s（%.2f%%）" % (
                _fmt_n(url_stats["with_price"]),
                100.0 * url_stats["with_price"] / url_stats["pages"] if url_stats["pages"] else 0.0)},
        ]}

    # 10) 特征行 & 分组统计条
    label_dims = {}
    for nm in dim_names:
        lab = nm.split(":", 1)[0]
        label_dims[lab] = label_dims.get(lab, 0) + 1
    for nm in aux_names:
        lab = nm.split(":", 1)[0]
        label_dims[lab] = label_dims.get(lab, 0) + 1

    features = []
    for lab, sec, grp, meaning, method in IMG_CTR_LABELS:
        ok = label_ok[lab]
        features.append({
            "key": lab, "kind": "label", "group": grp, "section": sec,
            "name": lab, "meaning": meaning, "method": method,
            "dims": label_dims.get(lab),
            "coverage": (ok / usable_rows) if usable_rows else None,
            "coverage_num": ok, "coverage_den": usable_rows,
            "path": "%s + %s" % (_rel(IMG_CTR_TAGS), _rel(IMG_CTR_FEATURES_NPZ)),
        })

    def _cov(num, den):
        return (num / den) if den else None

    extra = [
        ("image_embedding", "图像 embedding（CLIP-L/14）", "embedding",
         "冻结视觉表征：每图 768d、L2 归一化；训练侧按集左对齐补零到 8 行 + mask（封面通常为第 0 行）",
         "签名 URL 下载 → RGB、最长边 448px / JPEG q92 → CLIP-L/14 processor（Resize 224 + CenterCrop + 归一化）→ GPU fp16 → L2 → float16",
         _rel(IMG_CTR_VISION), "768d/图",
         _cov(key_hits["vision"], total_rows), key_hits["vision"], total_rows),
        ("ocr", "OCR 文字量特征（RapidOCR）", "ocr",
         "图内文字：每图 3 维 [√文字面积占比, has_text, heavy_text]；carousel 输出 mean+cover=6d；另有 12d 逐图统计与 OCR 文本 CLIP 768d 向量",
         "rapidocr_onnxruntime 1.4.4（PP-OCRv4 det+rec，关闭方向分类，conf<0.6 丢弃）→ 文字框面积/字符数 → has_text(area≥0.005 且 alnum≥4) / heavy_text(area≥0.03) → CLIP-L/14 文本塔编码 OCR 文本",
         "%s / ocr_lines.jsonl / ocr_image_stats.npz / ocr_emb_l14.npz" % _rel(IMG_CTR_OCR_FEATURES),
         "3d/图 + 6d/carousel + 12d/图 + 768d/图",
         _cov(key_hits["ocr"], total_rows), key_hits["ocr"], total_rows),
        ("plan_text", "plan 文本（plan_infer）", "plan",
         "反推的广告 plan（英文段落）+ 逐图生成 prompt；是 P 类标签与 D 类双侧比较的唯一文本来源",
         "gemini-3.8-flash 看 carousel 图 + url_parse 落地页事实 + 假定 query → 反推 plan 与 imgs.*.prompt；temperature=0.4、不可复现，_pp_rev=2",
         _rel(IMG_CTR_PLAN_DIR) + "/<aweme>.json",
         "文本",
         _cov(key_hits["plan_emb"], total_rows), key_hits["plan_emb"], total_rows),
        ("plan_embedding", "plan embedding（CLIP-B/32 512d）", "embedding",
         "plan 的文本序列向量：query 1 段 + plan 按句 + 每图 prompt，最多 8 段；每段 512d、L2 归一化，训练侧用变长 mask",
         "chunks_of 切段（≤8）→ openai/clip-vit-base-patch32 文本塔 padding/truncation max_len=64 → L2 → float16（CPU）",
         _rel(IMG_CTR_PLAN_EMB), "512d × ≤8 段",
         _cov(len(plan_emb_keys & set(aweme_arr)), len(aweme_arr)), len(plan_emb_keys & set(aweme_arr)), len(aweme_arr)),
        ("text_embedding", "title / query 文本 embedding（CLIP-B/32 512d）", "embedding",
         "标题文本向量（key=原始文本字符串，空串记 [FEED]）；83d query 全为空，只覆盖 title",
         "openai/clip-vit-base-patch32 文本塔：pooler_output @ text_projection → 512d、L2、float16；同一字符串只存一份",
         _rel(IMG_CTR_TEXT_EMB), "512d/文本",
         _cov(title_cov["hit"], title_cov["den"]), title_cov["hit"], title_cov["den"]),
        ("url_parse", "url_parse 落地页解析（仅反推 plan）", "urlparse",
         "落地页商品名/品牌/类目/价格/卖点与图片 caption/OCR；只给 plan 反推提供事实上界，不作为训练输入",
         "Playwright + Chromium 渲染 → gemini-3.8-flash 结构化抽取；逐 URL 缓存；strong 3,135 / with_name 14,522 / with_price 2,859",
         _rel(IMG_CTR_URL_PARSE), "结构化 JSON",
         _cov(url_cov["hit"], url_cov["den"]), url_cov["hit"], url_cov["den"]),
    ]
    for key, name, kind, meaning, method, path, dims, cov, num, den in extra:
        features.append({
            "key": key, "kind": kind, "group": kind, "section": "feature",
            "name": name, "meaning": meaning, "method": method, "dims": dims,
            "coverage": cov, "coverage_num": num, "coverage_den": den, "path": path,
        })

    # 取值示例 / 取值分布并入每一行特征（分类标签 23 行 + 非分类 6 行）
    for f in features:
        f["demo"] = demo_by_key.get(f["key"], [])
        f["distribution"] = dist_by_key.get(f["key"])

    groups = [
        {"key": "I", "name": "归因 I（图侧 10 标签）", "coverage": _cov(*group_cells["I"]),
         "num": group_cells["I"][0], "den": group_cells["I"][1],
         "desc": "carousel 图 → 10 个视觉归因标签（cell 级可用率）"},
        {"key": "P", "name": "归因 P（plan 侧 6 标签）", "coverage": _cov(*group_cells["P"]),
         "num": group_cells["P"][0], "den": group_cells["P"][1],
         "desc": "plan 文本 → 6 个 plan 归因标签（cell 级可用率）"},
        {"key": "D", "name": "归因 D（双侧 7 标签）", "coverage": _cov(*group_cells["D"]),
         "num": group_cells["D"][0], "den": group_cells["D"][1],
         "desc": "image × plan 一致性（cell 级可用率；D05/D06 单图 NA）"},
        {"key": "image_embedding", "name": "图像 embedding", "coverage": _cov(key_hits["vision"], total_rows),
         "num": key_hits["vision"], "den": total_rows, "desc": "tags aweme 在 vision npz 中的 key 覆盖（aweme 级）"},
        {"key": "ocr", "name": "OCR", "coverage": _cov(key_hits["ocr"], total_rows),
         "num": key_hits["ocr"], "den": total_rows, "desc": "tags aweme 在 OCR npz 中的 key 覆盖（aweme 级）"},
        {"key": "plan_embedding", "name": "plan 文本 / embedding", "coverage": _cov(key_hits["plan_emb"], total_rows),
         "num": key_hits["plan_emb"], "den": total_rows, "desc": "plan_infer / plan_emb key 覆盖（aweme 级）"},
        {"key": "text_embedding", "name": "title 文本 embedding", "coverage": _cov(title_cov["hit"], title_cov["den"]),
         "num": title_cov["hit"], "den": title_cov["den"], "desc": "unit 标题文本在 text_emb_b32 的 key 覆盖（文本级）"},
        {"key": "url_parse", "name": "url_parse（仅反推 plan）", "coverage": _cov(url_cov["hit"], url_cov["den"]),
         "num": url_cov["hit"], "den": url_cov["den"],
         "desc": "unit external_url 归一化后命中 url_parse 的比例（URL 级；共 %d 页）" % url_cov["pages"]},
    ]

    # 11) 组装两个 case
    cases = []
    for aw in chosen:
        row = chosen_rows.get(aw)
        if not row:
            continue
        fi = idx_of.get(aw)
        tgs = row.get("tags") or {}
        evidence = row.get("evidence") or {}
        labels_out = []
        for lab, sec, grp, meaning, method in IMG_CTR_LABELS:
            obj = (tgs.get(sec) or {}).get(lab) or {}
            labels_out.append({
                "key": lab, "section": sec, "group": grp, "meaning": meaning,
                "v": obj.get("v"), "primary": obj.get("primary"), "conf": obj.get("conf"),
                "unknown": bool(obj.get("unknown")),
                "not_stated": bool(obj.get("not_stated")),
                "not_applicable": bool(obj.get("not_applicable")),
                "no_text": bool(obj.get("no_text")),
                "text_no_role": bool(obj.get("text_no_role")),
                "matched_points": obj.get("matched_points"),
                "image_string": obj.get("image_string"),
                "plan_string": obj.get("plan_string"),
                "K": obj.get("K"),
                "usable": _img_ctr_label_usable(lab, obj),
                "evidence": evidence.get(lab.split("_")[0]) if sec == "match" else None,
                "dims": label_dims.get(lab),
            })

        plan_obj, plan_err = {}, None
        try:
            with open(os.path.join(IMG_CTR_PLAN_DIR, aw + ".json"), encoding="utf-8") as f:
                plan_obj = json.load(f)
        except (OSError, ValueError) as e:
            plan_err = str(e)[:160]
        imgs_prompts = []
        raw_imgs = plan_obj.get("imgs") if isinstance(plan_obj, dict) else None
        if isinstance(raw_imgs, dict):
            def _ik(kv):
                m = re.search(r"([0-9]+)", str(kv[0]))
                return int(m.group(1)) if m else 10 ** 6
            for k, v in sorted(raw_imgs.items(), key=_ik):
                if isinstance(v, dict):
                    imgs_prompts.append({"key": str(k), "prompt": v.get("prompt") or ""})

        masks = []
        blocks = aux_blocks = []
        if fi is not None:
            masks = [{"name": mask_names[i], "v": int(MASK_all[fi, i])}
                     for i in range(len(mask_names))]
            blocks = _group_dims(dim_names, X_all[fi])
            aux_blocks = _group_dims(aux_names, X_aux_all[fi])

        emb = {"vision": None, "plan": None, "ocr_stats": None, "ocr_emb": None}
        try:
            v = np.load(IMG_CTR_VISION, allow_pickle=True)[aw]
            v0 = v[0].astype(np.float32)
            emb["vision"] = {"shape": list(v.shape), "dim": int(v.shape[1]),
                             "dtype": str(v.dtype), "unit_norm_ok": abs(float(np.linalg.norm(v0)) - 1) < 1e-2,
                             "norm0": round(float(np.linalg.norm(v0)), 4),
                             "sample": [round(float(x), 4) for x in v0[:8]]}
        except (KeyError, OSError, ValueError):
            pass
        try:
            p = np.load(IMG_CTR_PLAN_EMB, allow_pickle=True)[aw]
            p0 = p[0].astype(np.float32)
            emb["plan"] = {"shape": list(p.shape), "dim": int(p.shape[1]),
                           "dtype": str(p.dtype), "norm0": round(float(np.linalg.norm(p0)), 4),
                           "sample": [round(float(x), 4) for x in p0[:8]]}
        except (KeyError, OSError, ValueError):
            pass
        try:
            s = np.load(IMG_CTR_OCR_STATS, allow_pickle=True)[aw].astype(np.float32)
            emb["ocr_stats"] = {"shape": list(s.shape),
                                "names": _OCR_STAT_NAMES,
                                "mean": [round(float(x), 4) for x in s.mean(0)],
                                "cover": [round(float(x), 4) for x in s[0]]}
        except (KeyError, OSError, ValueError):
            pass
        try:
            o = np.load(IMG_CTR_OCR_EMB, allow_pickle=True)[aw]
            emb["ocr_emb"] = {"shape": list(o.shape), "dim": int(o.shape[1]),
                              "nonzero_rows": int((np.abs(o.astype(np.float32)).sum(1) > 0).sum())}
        except (KeyError, OSError, ValueError):
            pass

        ocr_first = None
        ol = ocr_lines.get(aw)
        if ol:
            ocr_first = {"idx": ol.get("idx"), "n": ol.get("n"), "conf": ol.get("conf"),
                         "text": (ol.get("text") or "")[:400],
                         "lines": [{"t": x.get("t"), "c": x.get("c")}
                                   for x in (ol.get("lines") or [])[:6]]}

        pair = None
        best = pair_choice.get(aw)
        if best:
            _score, split, pr, sc, opp, opp_urls, ctr_a, ctr_b = best
            side = "a" if pr.get("aweme_a") == aw else "b"
            pair = {
                "split": split, "pair_idx": pr.get("pair_idx"),
                "campaign_id": pr.get("campaign_id"),
                "date_a": pr.get("date_a"), "date_b": pr.get("date_b"),
                "aweme_a": pr.get("aweme_a"), "aweme_b": pr.get("aweme_b"),
                "side_of_case": side, "opponent": opp,
                "opponent_urls": (image_urls.get(opp) or [])[:8],
                "show_a": sc.get("show_a"), "show_b": sc.get("show_b"),
                "click_a": sc.get("click_a"), "click_b": sc.get("click_b"),
                "ctr_a": ctr_a, "ctr_b": ctr_b,
                "is_ctr20": pr.get("is_ctr20"), "y_ctr20": pr.get("y_ctr20"),
                "bt_n": pr.get("bt_n"), "period": pr.get("period"),
            }

        cases.append({
            "aweme": aw,
            "campaign_id": row.get("campaign_id"),
            "n_imgs": row.get("n_imgs"),
            "n_images_true": row.get("n_images_true"),
            "truncated": bool(row.get("truncated")),
            "parse_status": row.get("parse_status"),
            "image_urls": (image_urls.get(aw) or [])[:8],
            "plan": {
                "text": plan_obj.get("plan") if isinstance(plan_obj, dict) else None,
                "query": plan_obj.get("query") if isinstance(plan_obj, dict) else None,
                "model": ((plan_obj.get("gen") or {}).get("model") if isinstance(plan_obj, dict) else None),
                "n_images_true": plan_obj.get("n_images_true") if isinstance(plan_obj, dict) else None,
                "truncated": bool(plan_obj.get("truncated")) if isinstance(plan_obj, dict) else None,
                "imgs": imgs_prompts,
                "error": plan_err,
            },
            "labels": labels_out,
            "mask": masks,
            "blocks": blocks,
            "aux_blocks": aux_blocks,
            "per_image": row.get("per_image") or [],
            "emb": emb,
            "ocr_first": ocr_first,
            "pair": pair,
        })

    stats = {
        "rows": total_rows,
        "usable": usable_rows,
        "failed": failed_rows,
        "truncated": truncated_rows,
        "truncated_pct": _cov(truncated_rows, total_rows),
        "n1": n1_rows,
        "n1_pct": _cov(n1_rows, total_rows),
        "labels": len(IMG_CTR_LABELS),
        "main_dims": int(X_all.shape[1]),
        "aux_dims": int(X_aux_all.shape[1]),
        "mask_dims": len(mask_names),
        "url_parse_pages": url_cov["pages"],
        "ocr_images": ocr_images,
        "ocr_text_images": ocr_text_images,
        "ocr_has_text_pct": _cov(ocr_text_images, ocr_images),
        "pairs_train": None,
        "pairs_test": None,
        "build_seconds": round(time.time() - t0, 2),
        "tags_path": _rel(IMG_CTR_TAGS),
        "encode_path": _rel(IMG_CTR_ENCODE),
    }
    try:
        for path, split in IMG_CTR_PAIR_CSVS:
            with open(path, "rb") as f:
                stats["pairs_" + split] = max(0, f.read().count(b"\n") - 1)
    except OSError:
        pass

    return {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": IMG_CTR_NOTE,
        "stats": stats,
        "groups": groups,
        "features": features,
        "cases": cases,
        "selection": {
            "criteria": [
                "truncated=false", "n_imgs>=2", "plan 非空（P01 有卖点且 not_stated=false）",
                "P04_audience 为真实人群（非 unknown / not_stated）",
                "在 train_pairs 或 test_pairs 中有 pair 记录",
                "按 23 标签可用数 → embedding 覆盖 → 图数 排序取前 2（campaign 不重复）",
            ],
            "candidates": len(candidates),
            "chosen": chosen,
        },
    }


def img_ctr_data():
    global _img_ctr_cache, _img_ctr_sig
    sig = _img_ctr_sig_tuple()
    if _img_ctr_cache is not None and sig == _img_ctr_sig:
        return _img_ctr_cache
    with _img_ctr_lock:
        sig = _img_ctr_sig_tuple()
        if _img_ctr_cache is not None and sig == _img_ctr_sig:
            return _img_ctr_cache
        data = _build_img_ctr()
        _img_ctr_cache, _img_ctr_sig = data, sig
        return data


@app.get("/api/img_ctr/summary")
def api_img_ctr_summary():
    d = img_ctr_data()
    return jsonify({k: d[k] for k in
                    ("generated", "note", "stats", "groups", "features", "selection")})


@app.get("/api/img_ctr/cases")
def api_img_ctr_cases():
    d = img_ctr_data()
    return jsonify({"generated": d["generated"], "note": d["note"],
                    "cases": d["cases"], "selection": d["selection"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9001)
    args = parser.parse_args()
    # threaded: /img 代理并发下载;数据仅 200 行,全量内存渲染
    # 绑定 :: 双栈:mlx export 网关走 IPv6 访问
    app.run(host="::", port=args.port, threaded=True)
