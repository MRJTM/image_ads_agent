"""构建 url -> 代表 carousel 的映射(供 url_parse 页面展示 carousel 图片)。

    python3 webs/data-vis/build_url_carousels.py

为什么不直接用 carousels.json 的 external_url:
  - carousels.json 从 feed_pairs_all_v2_with_img_url.csv(191,310 行)聚合,
    每个 carousel 只保留一个 external_url;
  - url_parse_res.json 的 URL 来自 feed_pairs_all_v2.csv(207,782 行),
    因此约 900 个 URL 无法通过 carousel.external_url 反查。
这里直接用 pairs 表建立 (external_url, aweme) 关系,再关联:
  - carousels.json 的标题/类目/图片(若有)
  - aweme_urls.json 的图片(兜底)
  - pairs 表的 show/click(按 URL+aweme 汇总,代表该 URL 下的投放量)

输出: tmp/web_cache/url_carousels.json
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
FEED_DIR = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
DEFAULT_PAIRS = os.path.join(FEED_DIR, "feed_pairs_all_v2.csv")
CAROUSELS_JSON = os.path.join(FEED_DIR, "carousel_info", "carousels.json")
CAROUSEL_URLS_VALID = os.path.join(FEED_DIR, "carousel_info", "carousel_image_urls.json.valid.json")
AWEME_URLS = os.path.join(REPO_ROOT, "tmp/cache/data/aweme_urls.json")
PAIR_IMG_DIR = os.path.join(REPO_ROOT, "tmp/cache/data/images")
DEFAULT_OUT = os.path.join(REPO_ROOT, "tmp/web_cache/url_carousels.json")

DROP_PARAMS = {
    "ttclid", "gclid", "fbclid", "msclkid", "__clickid__", "_fbp", "_ga",
    "campaign", "campaign_name", "ad_group", "ad_group_name", "ad", "ad_name",
    "creative", "creative_name", "network_click_id", "pixel", "ref",
    "tt_medium", "tt_content", "tt_term", "tt_source", "tt_campaign",
}


def normalize_url(u):
    """与 code/data_process/parse_landing_pages.py 保持一致。"""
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
        if kl in DROP_PARAMS or kl.startswith("utm_"):
            continue
        if v.upper().startswith("__") and v.upper().endswith("__"):
            continue
        q.append((k, v))
    return urlunsplit((p.scheme or "https", p.netloc.lower(), p.path, urlencode(q), ""))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs-csv", default=DEFAULT_PAIRS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--max-images", type=int, default=8)
    args = ap.parse_args()

    with open(CAROUSELS_JSON, encoding="utf-8") as f:
        carousels = json.load(f)
    with open(AWEME_URLS, encoding="utf-8") as f:
        aweme_urls = json.load(f)
    valid_urls = {}
    if os.path.exists(CAROUSEL_URLS_VALID):
        with open(CAROUSEL_URLS_VALID, encoding="utf-8") as f:
            valid_urls = json.load(f)

    # 本地图片缓存:很多 CDN 签名 URL 已 domain forbidden,本地 jpg 是唯一可靠图源
    local_counts = {}

    def local_count(aweme):
        if aweme in local_counts:
            return local_counts[aweme]
        n = 0
        d = os.path.join(PAIR_IMG_DIR, aweme)
        if os.path.isdir(d):
            try:
                n = sum(1 for f in os.listdir(d) if f.endswith(".jpg"))
            except OSError:
                n = 0
        local_counts[aweme] = n
        return n

    # (url, aweme) -> 汇总指标
    agg = {}
    rows = 0
    csv.field_size_limit(10 ** 9)
    with open(args.pairs_csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows += 1
            for side in ("a", "b"):
                url = normalize_url(row.get(f"external_url_{side}") or "")
                aweme = (row.get(f"aweme_{side}") or "").strip()
                if not url or not aweme:
                    continue
                key = (url, aweme)
                d = agg.get(key)
                if d is None:
                    d = agg[key] = {
                        "aweme": aweme,
                        "show": 0.0,
                        "click": 0.0,
                        "title": (row.get(f"title_{side}") or "").strip() or None,
                        "advertiser_name": (row.get(f"advertiser_name_{side}") or "").strip() or None,
                        "advertiser_brand": (row.get(f"advertiser_brand_name_{side}") or "").strip() or None,
                        "category": " > ".join(x for x in (
                            (row.get(f"l1_vertical_tag_{side}") or "").strip(),
                            (row.get(f"l2_vertical_tag_{side}") or "").strip(),
                            (row.get(f"l3_vertical_tag_{side}") or "").strip(),
                            (row.get(f"l4_vertical_tag_{side}") or "").strip()) if x) or None,
                        "date_min": row.get(f"date_{side}"),
                        "date_max": row.get(f"date_{side}"),
                    }
                d["show"] += fnum(row.get(f"show_{side}"))
                d["click"] += fnum(row.get(f"click_{side}"))
                dt = row.get(f"date_{side}") or ""
                if dt:
                    if not d["date_min"] or dt < d["date_min"]:
                        d["date_min"] = dt
                    if not d["date_max"] or dt > d["date_max"]:
                        d["date_max"] = dt

    by_url = defaultdict(list)
    for (url, _aweme), d in agg.items():
        by_url[url].append(d)

    out = {}
    n_no_images = 0
    source_counts = defaultdict(int)
    for url, cars in by_url.items():
        for d in cars:
            car = carousels.get(d["aweme"]) or {}
            cdn_imgs = [u for u in (car.get("image_urls") or []) if u]
            source = "carousel" if cdn_imgs else "aweme_urls"
            if not cdn_imgs:
                cdn_imgs = [u for u in (valid_urls.get(d["aweme"]) or []) if u]
                source = "valid" if cdn_imgs else "aweme_urls"
            if not cdn_imgs:
                cdn_imgs = [u for u in (aweme_urls.get(d["aweme"]) or []) if u]
            n_local = local_count(d["aweme"])
            if n_local:
                # 有本地缓存时按 aweme_urls 的顺序取前 n_local 张,与磁盘文件一一对应
                base = [u for u in (aweme_urls.get(d["aweme"]) or []) if u] or cdn_imgs
                imgs = base[:n_local]
                source = "local"
            else:
                imgs = cdn_imgs
            d["images"] = imgs
            d["car"] = car
            d["source"] = source if imgs else None
            d["n_images"] = len(imgs)
        # 优先选本地有图、且在该 URL 下曝光最高的 carousel
        with_imgs = [d for d in cars if d["images"]]
        if not with_imgs:
            n_no_images += 1
            continue
        with_imgs.sort(key=lambda d: (d["source"] == "local", d["show"], d["n_images"]),
                       reverse=True)
        top = with_imgs[0]
        car = top["car"]
        metrics = car.get("metrics") or {}
        show = top["show"] if top["show"] > 0 else (metrics.get("show_total") or 0)
        click = top["click"]
        ctr = (click / show) if show > 0 else metrics.get("ctr")
        source_counts[top["source"]] += 1
        out[url] = {
            "carousel_id": top["aweme"],
            "title": car.get("title") or top["title"],
            "images": top["images"][:args.max_images],
            "n_images": top["n_images"],
            "show": show or None,
            "ctr": ctr,
            "advertiser_name": car.get("advertiser_name") or top["advertiser_name"],
            "category": " > ".join(x for x in (
                car.get("l1_vertical_tag"), car.get("l2_vertical_tag"),
                car.get("l3_vertical_tag"), car.get("l4_vertical_tag")) if x) or top["category"],
            "date_min": top["date_min"],
            "date_max": top["date_max"],
            "n_carousels": len(cars),
            "image_source": top["source"],
            # 只有本地缓存图片可稳定访问;远端签名 URL 多为 domain forbidden
            "images_available": top["source"] == "local",
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pairs_csv": os.path.relpath(args.pairs_csv, REPO_ROOT),
            "pairs_rows": rows,
            "urls": len(out),
            "urls_without_images": n_no_images,
            "image_source": dict(source_counts),
        },
        "urls": out,
    }
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp, args.out)
    print(f"pairs rows={rows} urls={len(out)} no_images={n_no_images} -> {args.out}")
    print(f"  image source: {dict(source_counts)}")


if __name__ == "__main__":
    main()
