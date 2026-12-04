"""图文广告数据可视化服务(webs/data-vis)。

    python3 webs/data-vis/app.py [--port 9001]

接口:
  GET /            可视化页面(static/index.html)
  GET /api/data    合并 tmp/benchmark/carousel_reward 下全部 csv,返回 {rows: [...]}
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
import csv
import glob
import hashlib
import ipaddress
import json
import os
import re
import socket
import time
import uuid
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

import requests
from flask import Flask, Response, abort, jsonify, redirect, request, send_from_directory

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(REPO_ROOT, "tmp", "benchmark", "carousel_reward")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tmp", "web_cache", "img_cache")
# 落地页截图缓存,由 shoot_landings.py 预生成
LANDING_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tmp", "web_cache", "landing_cache")
# URL 解析产物(code/data_process/parse_landing_pages.py)
URL_PARSE_JSON = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed/url_parse/url_parse_res.json")
URL_PARSE_CACHE = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed/url_parse/url_parse_cache")
CAROUSELS_JSON = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_info/carousels.json")
# 由 build_url_carousels.py 预生成的 url -> carousel 映射(覆盖 carousels.json 漏掉的 URL)
URL_CAROUSELS_JSON = os.path.join(os.path.dirname(CACHE_DIR), "url_carousels.json")
PAGE_IMG_CACHE = os.path.join(os.path.dirname(CACHE_DIR), "url_parse_img")
MAX_PAGE_IMG_BYTES = 20 * 1024 * 1024

# 单图生成对比：100 个 URL 的生成 case + 各模型输出
IMAGE_GEN_BASE = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed/image_gen_baseline")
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

# Rollout group 可视化：outputs/rl/<run>/viz/{viz_manifest.json,index.html}
# 由 code/rl/viz/build_viz.py 生成，页面为标准静态文件，data-vis 只负责托管。
ROLLOUT_VIZ_ROOT = os.path.join(REPO_ROOT, "outputs", "rl")
ROLLOUT_RUN_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

# 训练实时指标：outputs/rl/<run>/{step_metrics.jsonl | steps/*/step_metrics.jsonl | rank*/step_metrics.jsonl}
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


EXPERIMENTS_DIR = os.path.join(REPO_ROOT, "outputs")
PAIRS_CSV = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed/feed_pairs_sampled_v2.csv")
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
CAROUSEL_QUERY_DIR = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_query")
VAL_QUERIES_JSON = os.path.join(CAROUSEL_QUERY_DIR, "carousel_query_gen_val1000.json")
VAL_SCORES_JSON = os.path.join(CAROUSEL_QUERY_DIR, "carousel_query_gen_val1000_scores.json")
REL_MODELS = [
    ("clip", "CLIP 零样本", os.path.join(REPO_ROOT, "outputs/20261106_072411_relevance_clip_baseline/predictions.csv")),
    ("base", "相关性模型 base", os.path.join(REPO_ROOT, "outputs/20261109_075605_relevance_clip_v12/runs/best_full/predictions.csv")),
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
# 约定：outputs/rl/<run>/ 下只要有 step_metrics.jsonl 就当成一个 run，支持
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9001)
    args = parser.parse_args()
    # threaded: /img 代理并发下载;数据仅 200 行,全量内存渲染
    # 绑定 :: 双栈:mlx export 网关走 IPv6 访问
    app.run(host="::", port=args.port, threaded=True)
