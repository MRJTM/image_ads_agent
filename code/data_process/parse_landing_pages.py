#!/usr/bin/env python3
"""解析广告落地页(external_url),产出「商品事实 + 参考图片」JSON。

参考 2026-11-05《URL解析方案》,分三阶段、可断点续跑:

  1. render : URL 清洗/规范化 -> Playwright 渲染(桌面 UA、拦 media、滚动、点 consent)
              -> 规则层抽取(JSON-LD / OG-meta / DOM 启发式) -> 落盘 rule.json + 截图
  2. llm    : 规则层结果 + 清洗后正文交给文本大模型做统一抽取(默认 deepseek-v4.1-flash),
              选中图片交给视觉模型生成描述/OCR(默认 gemini-3.6-flash),
              合并后落盘 meta.json;弱页面可选截图 + VLM 兜底
  3. aggregate : 汇总为单个 url_parse_res.json

输出 JSON 结构:
  {
    "meta": {...},
    "url_map": {原始 external_url: 规范化 url},
    "results": {规范化 url: {url, final_url, ref_quality, product, images, page_text, evidence, ...}}
  }

用法:
  python3 code/data_process/parse_landing_pages.py \
      --pairs-csv tmp/benchmark/carousel_reward/20261001_20261030_feed/feed_pairs_all_v2.csv \
      --out-json  tmp/benchmark/carousel_reward/20261001_20261030_feed/url_parse/url_parse_res.json \
      --cache-dir tmp/benchmark/carousel_reward/20261001_20261030_feed/url_parse/url_parse_cache

  # 调试:只处理 20 个 URL
  python3 code/data_process/parse_landing_pages.py ... --limit 20

环境变量:
  TOAPIS_API_KEY  必填(文本/视觉模型)
  TOAPIS_API_BASE  可选,默认 https://toapis.cn/v1
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import requests
from PIL import Image

# ---------------------------------------------------------------- config
TOAPIS_BASE = os.environ.get("TOAPIS_API_BASE", "https://toapis.cn/v1")
TOAPIS_KEY = os.environ.get("TOAPIS_API_KEY", "")
EXTRACT_MODEL = "deepseek-v4.1-flash"
VISION_MODEL = "gemini-3.6-flash"

# ModelHub direct backend (owner requirement 2026-12-03: url_parse also uses
# gemini-3.8-flash). When MODELHUB_AK is set the default backend is modelhub,
# so the model ids above are ignored and every chat() call goes to MODELHUB_MODEL.
MODELHUB_BASE = os.environ.get("MODELHUB_BASE",
                               "https://gpt-i18n.byteintl.net/gpt/openapi/online/v2/crawl")
MODELHUB_MODEL = os.environ.get("MODELHUB_MODEL", "gemini-3.8-flash")
MODELHUB_AK = os.environ.get("MODELHUB_AK", "")
LLM_BACKEND = (os.environ.get("PARSER_LLM_BACKEND")
               or ("modelhub" if MODELHUB_AK else "toapis")).lower()
MODELHUB_QPS = float(os.environ.get("MODELHUB_QPS", "2.2"))
_MH_CTX = ssl.create_default_context()
_MH_CTX.check_hostname = False
_MH_CTX.verify_mode = ssl.CERT_NONE
if LLM_BACKEND == "modelhub":
    EXTRACT_MODEL = MODELHUB_MODEL
    VISION_MODEL = MODELHUB_MODEL

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
VIEWPORT = {"width": 1280, "height": 800}
CONSENT_RE = r"^(accept( all)?( cookies)?|i agree|agree|allow all|got it|ok(ay)?|同意|接受|全部接受)$"

MAX_IMAGES = 8
CAPTION_BATCH = 4
TEXT_TRUNC = 8000
RENDER_TIMEOUT = 35000
RENDER_ATTEMPTS = 2
DOMAIN_QPS = 1.0

DROP_PARAMS = {
    "ttclid", "gclid", "fbclid", "msclkid", "__clickid__", "_fbp", "_ga",
    "campaign", "campaign_name", "ad_group", "ad_group_name", "ad", "ad_name",
    "creative", "creative_name", "network_click_id", "pixel", "ref",
    "tt_medium", "tt_content", "tt_term", "tt_source", "tt_campaign",
}
DROP_PREFIXES = ("utm_",)

BAD_IMG_RE = re.compile(
    r"(logo|icon|sprite|favicon|avatar|badge|payment|visa|mastercard|amex|paypal|"
    r"klarna|afterpay|apple-?pay|google-?pay|placeholder|loading|spinner|pixel|"
    r"tracking|blank|transparent|spacer|1x1|star|rating|social|facebook|instagram|"
    r"twitter|tiktok|youtube|pinterest|whatsapp|prime|banner-?ad)", re.I)
GOOD_IMG_RE = re.compile(r"(product|gallery|media|image|photo|zoom|hero|main|detail|pdp)", re.I)
BAD_CONTEXT_RE = re.compile(
    r"(similar|compare|sponsored|recommend|also[-_ ]?(bought|viewed|like)|upsell|"
    r"cross[-_ ]?sell|recently[-_ ]?viewed|you[-_ ]?may|customer[-_ ]?also)", re.I)


# ---------------------------------------------------------------- URL utils
def normalize_url(u: str) -> str:
    """去掉跟踪参数/宏,保留 campaign_id 等业务参数。"""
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
        if kl in DROP_PARAMS or kl.startswith(DROP_PREFIXES):
            continue
        if v.upper().startswith("__") and v.upper().endswith("__"):
            continue
        q.append((k, v))
    return urlunsplit((p.scheme or "https", p.netloc.lower(), p.path, urlencode(q), ""))


def url_key(u: str) -> str:
    return hashlib.sha1(u.encode()).hexdigest()


SKIP_LLM_DOMAINS = (
    "linktr.ee", "wa.me", "api.whatsapp.com", "lihi1.me", "lihi2.me", "bit.ly",
    "tinyurl.com", "t.co", "forms.gle", "onelink.me", "sng.link", "shorturl.at",
    "linkin.bio", "beacons.ai", "bio.link", "tap.bio", "snapchat.com",
)


def is_skip_llm_url(u: str) -> bool:
    host = domain_of(u)
    return any(host == d or host.endswith("." + d) for d in SKIP_LLM_DOMAINS)


def domain_of(u: str) -> str:
    try:
        return urlsplit(u).netloc.lower()
    except ValueError:
        return ""


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- input
def collect_urls(pairs_csv: str, limit: int = 0):
    """返回 (url_map: raw->norm, ordered norm list, fallback contexts)。"""
    url_map = {}
    order = []
    seen = set()
    ctx = defaultdict(lambda: {"titles": Counter(), "advertisers": Counter(),
                               "brands": Counter(), "categories": Counter()})
    with open(pairs_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for side in ("a", "b"):
                raw = (row.get(f"external_url_{side}") or "").strip()
                if not raw:
                    continue
                norm = normalize_url(raw)
                if not norm:
                    continue
                url_map[raw] = norm
                if norm not in seen:
                    seen.add(norm)
                    order.append(norm)
                c = ctx[norm]
                for k in (f"title_{side}",):
                    v = (row.get(k) or "").strip()
                    if v:
                        c["titles"][v[:300]] += 1
                for k in (f"advertiser_name_{side}",):
                    v = (row.get(k) or "").strip()
                    if v and v != "__NULL__":
                        c["advertisers"][v[:200]] += 1
                v = (row.get(f"advertiser_brand_name_{side}") or "").strip()
                if v and v != "__NULL__":
                    c["brands"][v[:200]] += 1
                cat = " > ".join(x for x in (
                    (row.get(f"l1_vertical_tag_{side}") or "").strip(),
                    (row.get(f"l2_vertical_tag_{side}") or "").strip(),
                    (row.get(f"l3_vertical_tag_{side}") or "").strip(),
                ) if x)
                if cat:
                    c["categories"][cat[:300]] += 1
    if limit:
        order = order[:limit]
    contexts = {}
    for norm in order:
        c = ctx[norm]
        contexts[norm] = {
            "titles": [x for x, _ in c["titles"].most_common(3)],
            "advertisers": [x for x, _ in c["advertisers"].most_common(3)],
            "brands": [x for x, _ in c["brands"].most_common(3)],
            "categories": [x for x, _ in c["categories"].most_common(2)],
        }
    return url_map, order, contexts


# ---------------------------------------------------------------- in-page extraction
EXTRACT_JS = r"""
() => {
  const abs = u => { try { return new URL(u, document.baseURI).href; } catch(e) { return null; } };
  const clean = t => (t || '').replace(/\s+/g, ' ').trim();
  const meta = {};
  document.querySelectorAll('meta').forEach(m => {
    const k = m.getAttribute('property') || m.getAttribute('name') || m.getAttribute('itemprop');
    if (k && m.content) meta[k] = m.content.slice(0, 3000);
  });
  const jsonld = [...document.querySelectorAll('script[type="application/ld+json"]')]
    .map(s => s.textContent || '').filter(Boolean).slice(0, 30);
  const breadcrumbs = [];
  document.querySelectorAll('nav[aria-label*="readcrumb" i] a, [class*="breadcrumb" i] a, [class*="breadcrumb" i] li, [data-test*="breadcrumb" i] a, [itemprop="itemListElement"] a, nav ol li a')
    .forEach(e => { const t = clean(e.innerText); if (t && t.length < 120 && !breadcrumbs.includes(t)) breadcrumbs.push(t); });
  if (!breadcrumbs.length) {
    for (const nav of document.querySelectorAll('nav')) {
      const txt = clean(nav.innerText);
      if (!/[\/>»]/.test(txt)) continue;
      const links = [...nav.querySelectorAll('a')].map(a => clean(a.innerText)).filter(Boolean);
      if (links.length >= 2 && links.length <= 8 && links.every(t => t.length < 40)) {
        breadcrumbs.push(...links); break;
      }
    }
  }
  const h1 = [...document.querySelectorAll('h1')].map(e => clean(e.innerText)).filter(Boolean).slice(0, 5);
  const h2 = [...document.querySelectorAll('h2')].map(e => clean(e.innerText)).filter(Boolean).slice(0, 20);
  const bullets = [];
  document.querySelectorAll('ul li, ol li').forEach(e => {
    if (e.closest('nav,header,footer')) return;
    const t = clean(e.innerText);
    if (t.length >= 8 && t.length <= 300 && !bullets.includes(t)) bullets.push(t);
  });
  const tables = [...document.querySelectorAll('table')].slice(0, 6)
    .map(t => clean(t.innerText).slice(0, 3000)).filter(Boolean);
  const dls = [...document.querySelectorAll('dl')].slice(0, 6)
    .map(d => clean(d.innerText).slice(0, 2500)).filter(Boolean);
  const price = [];
  document.querySelectorAll('[itemprop=price], [class*="price" i], [id*="price" i], [data-price]').forEach(e => {
    const t = clean(e.innerText); if (t && t.length <= 140) price.push(t);
  });
  const images = [];
  document.querySelectorAll('img').forEach(im => {
    const raws = [im.currentSrc || im.src, im.getAttribute('src'), im.getAttribute('data-src'),
                  im.getAttribute('data-lazy-src'), im.getAttribute('data-zoom-image'),
                  im.getAttribute('data-large-image'), im.getAttribute('data-old-hires')];
    const srcs = raws.filter(Boolean).map(abs).filter(Boolean);
    if (!srcs.length) return;
    images.push({
      srcs: srcs.slice(0, 4), srcset: im.getAttribute('srcset') || '',
      dynamic: im.getAttribute('data-a-dynamic-image') || '',
      hires: im.getAttribute('data-old-hires') || '',
      alt: (im.alt || '').slice(0, 300), w: im.naturalWidth || im.width || 0,
      h: im.naturalHeight || im.height || 0, cls: String(im.className || '').slice(0, 200),
      id: im.id || '',
      parent: im.parentElement ? (String(im.parentElement.className || '') + ' ' + (im.parentElement.id || '')).slice(0, 200) : '',
      priority: !!im.closest('#landingImage,#imageBlock,#altImages,#main-image-container,#imgTagWrapperId,[itemprop=image],[data-zoom-image],[data-large-image],.product__media,.product-gallery,.product-single__photo,.gallery-main'),
      context: (() => { let out = []; let e = im; for (let i = 0; i < 5 && e; i++, e = e.parentElement) { const s = ((e.id || '') + ' ' + (typeof e.className === 'string' ? e.className : '')).trim(); if (s) out.push(s.slice(0, 100)); } return out.join(' | ').slice(0, 400); })(),
      inNav: !!im.closest('nav,header,footer')
    });
  });
  const sources = [...document.querySelectorAll('picture source')].slice(0, 120)
    .map(s => s.getAttribute('srcset') || '').filter(Boolean);
  const bgs = [];
  document.querySelectorAll('[style*="background" i], [class*="hero" i], [class*="banner" i], [class*="gallery" i], [class*="product" i]')
    .forEach(e => { const s = getComputedStyle(e).backgroundImage; if (s && s.includes('url(')) bgs.push(s.slice(0, 600)); });
  let text = '';
  if (document.body) {
    const c = document.body.cloneNode(true);
    c.querySelectorAll('script,style,noscript,svg,header,footer,aside,form').forEach(e => e.remove());
    text = clean(c.textContent || '').slice(0, 40000);
  }
  return {url: location.href, title: document.title || '', meta, jsonld, h1, h2,
          breadcrumbs, bullets: bullets.slice(0, 120), tables, dls,
          price: price.slice(0, 25), images: images.slice(0, 500),
          sources, bgs: bgs.slice(0, 120), text};
}
"""


# ---------------------------------------------------------------- rule layer
def walk_json(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from walk_json(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_json(v)


def types_of(node):
    t = node.get("@type")
    if isinstance(t, str):
        return [t.lower()]
    if isinstance(t, list):
        return [str(x).lower() for x in t]
    return []


def first_url(v):
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return v.get("url") or v.get("contentUrl") or first_url(v.get("@id"))
    if isinstance(v, list):
        for x in v:
            u = first_url(x)
            if u:
                return u
    return None


def all_urls(v):
    out = []
    if isinstance(v, str):
        out.append(v)
    elif isinstance(v, dict):
        u = v.get("url") or v.get("contentUrl") or v.get("@id")
        if isinstance(u, str):
            out.append(u)
    elif isinstance(v, list):
        for x in v:
            out.extend(all_urls(x))
    return [u for u in out if isinstance(u, str) and u.startswith("http")]


def parse_jsonld(blocks):
    nodes = []
    for raw in blocks:
        try:
            nodes.extend(walk_json(json.loads(raw)))
        except (ValueError, TypeError):
            continue
    return nodes


def rule_from_jsonld(nodes):
    out = {"images": [], "product_found": False}
    products = [n for n in nodes if "product" in types_of(n)]
    breadcrumbs = []
    for n in nodes:
        if "breadcrumblist" in types_of(n):
            for it in n.get("itemListElement") or []:
                if isinstance(it, dict):
                    sub = it.get("item")
                    name = it.get("name") or (sub.get("name") if isinstance(sub, dict) else None)
                    if name:
                        breadcrumbs.append(str(name).strip())
    if breadcrumbs:
        out["category_path"] = [x for x in dict.fromkeys(breadcrumbs) if x]
    products.sort(key=lambda p: (bool(p.get("offers")), bool(p.get("image")), len(str(p.get("name") or ""))), reverse=True)
    for p in products:
        out["product_found"] = True
        if not out.get("name") and p.get("name"):
            out["name"] = str(p["name"]).strip()
        if not out.get("description") and p.get("description"):
            out["description"] = str(p["description"]).strip()
        if not out.get("sku") and (p.get("sku") or p.get("mpn")):
            out["sku"] = str(p.get("sku") or p.get("mpn")).strip()
        if not out.get("model") and p.get("model"):
            out["model"] = str(p["model"]).strip()
        if not out.get("brand") and p.get("brand"):
            b = p["brand"]
            out["brand"] = (b.get("name") if isinstance(b, dict) else str(b)).strip()
        if not out.get("category") and p.get("category"):
            c = p["category"]
            out["category"] = c if isinstance(c, list) else [str(c)]
        if not out.get("origin") and p.get("countryOfOrigin"):
            out["origin"] = str(p["countryOfOrigin"]).strip()
        for key in ("material", "color", "size"):
            v = p.get(key)
            if v and key not in out:
                out[key] = str(v).strip()
        props = p.get("additionalProperty") or []
        if props and "attributes" not in out:
            attrs = {}
            for ap in props:
                if isinstance(ap, dict) and ap.get("name") and ap.get("value") is not None:
                    attrs[str(ap["name"]).strip()[:80]] = str(ap["value"]).strip()[:300]
            if attrs:
                out["attributes"] = attrs
        offers = p.get("offers")
        if isinstance(offers, list):
            offers = offers[0] if offers else None
        if isinstance(offers, dict) and "price" not in out:
            price = offers.get("price") or offers.get("lowPrice") or offers.get("highPrice")
            if price is not None:
                out["price"] = {"amount": price, "currency": offers.get("priceCurrency"),
                                "original_price": None, "discount": None,
                                "availability": offers.get("availability")}
        if not out["images"]:
            out["images"] = all_urls(p.get("image"))
        if out.get("name") and out.get("price") and out["images"]:
            break
    return out


def rule_from_meta(meta, title, h1):
    out = {}
    get = lambda *ks: next((meta[k] for k in ks if meta.get(k)), None)
    out["og_title"] = get("og:title", "twitter:title")
    out["og_description"] = get("og:description", "twitter:description", "description")
    out["og_image"] = get("og:image", "og:image:secure_url", "twitter:image", "twitter:image:src")
    out["site_name"] = get("og:site_name")
    amt = get("product:price:amount", "og:price:amount")
    cur = get("product:price:currency", "og:price:currency")
    if amt:
        out["meta_price"] = {"amount": amt, "currency": cur}
    if not out.get("name"):
        out["name"] = out.get("og_title") or (h1[0] if h1 else None) or title
    return out


def parse_srcset(srcset):
    urls = []
    for part in (srcset or "").split(","):
        part = part.strip()
        if not part:
            continue
        u = part.split()[0]
        if u.startswith("http") or u.startswith("//"):
            urls.append(u)
    return urls


def upgrade_amazon_thumb(u):
    """把 Amazon 40px 缩略图 URL 升级为 1500px 大图。"""
    m = re.match(r"^(.+\.)_([A-Z0-9,_]+)\.(jpg|jpeg|png)$", u)
    if not m:
        return None
    tok = m.group(2)
    size = re.search(r"(?:US|SS|SX|SY|SL)(\d{2,3})", tok)
    if size and int(size.group(1)) <= 120:
        return f"{m.group(1)}_AC_SL1500_.{m.group(3)}"
    return None


def image_base_key(u):
    """同一张商品图的不同尺寸/CDN 变换归一到同一个 key。"""
    try:
        p = urlsplit(u)
    except ValueError:
        return u
    host, path = p.netloc.lower(), p.path
    m = re.search(r"/images/I/([^._/]+)", path)  # Amazon
    if m:
        return f"{host}/amazon/{m.group(1)}"
    m = re.search(r"/(?:transform|asset)/([0-9a-fA-F-]{36})/", path)  # Target 等
    if m:
        return f"{host}/uuid/{m.group(1)}"
    p2 = re.sub(
        r"(?i)(_AC_[A-Z0-9_,.+-]+|_[A-Z]{2}\d+_.*|[-_]\d+x\d+(?=\.[a-z]+$)|"
        r"[-_](?:small|medium|large|thumb|thumbnail)(?=\.[a-z]+$))", "", path)
    return host + p2


def build_image_candidates(dom, rule):
    """合并 JSON-LD / OG / DOM / background 图片,过滤与去重。"""
    base = (dom.get("url") or rule.get("final_url") or rule.get("url") or "")
    is_amazon = "amazon." in urlsplit(base).netloc.lower()
    cands = []
    for u in rule.get("images") or []:
        u = urljoin(base, u)
        cands.append({"url": u, "source": "jsonld", "alt": "", "w": 0, "h": 0, "score_bonus": 30})
    if rule.get("og_image"):
        cands.append({"url": urljoin(base, rule["og_image"]), "source": "og",
                      "alt": rule.get("og_title") or "", "w": 0, "h": 0, "score_bonus": 25})
    name_tokens = set(re.findall(r"[a-z0-9]{3,}", (rule.get("name") or "").lower()))

    for im in dom.get("images") or []:
        urls = list(im.get("srcs") or [])
        urls += parse_srcset(im.get("srcset"))
        if im.get("hires"):
            urls.insert(0, im["hires"])
        if im.get("dynamic"):
            try:
                dyn = json.loads(im["dynamic"])
                if isinstance(dyn, dict):
                    urls += list(dyn.keys())
            except (ValueError, TypeError):
                pass
        for u in dict.fromkeys(urls):
            if not u or not u.startswith("http"):
                continue
            hires = bool(im.get("hires")) and u == im.get("hires")
            cand = {"url": u, "source": "dom", "alt": im.get("alt") or "",
                    "w": 0 if hires else (im.get("w") or 0), "h": 0 if hires else (im.get("h") or 0),
                    "cls": im.get("cls") or "", "id": im.get("id") or "",
                    "parent": im.get("parent") or "", "in_nav": bool(im.get("inNav")),
                    "priority": bool(im.get("priority")), "context": im.get("context") or "",
                    "order": len(cands),
                    "score_bonus": 12 if (im.get("w") or 0) > 0 else 0}
            cands.append(cand)
            if is_amazon and im.get("priority"):
                up = upgrade_amazon_thumb(u)
                if up:
                    cands.append({**cand, "url": up, "w": 0, "h": 0})
    for ss in dom.get("sources") or []:
        for u in parse_srcset(ss):
            cands.append({"url": u, "source": "dom", "alt": "", "w": 0, "h": 0, "score_bonus": 4})
    for bg in dom.get("bgs") or []:
        for m in re.findall(r"url\(['\"]?([^'\")]+)", bg):
            if m.startswith("http"):
                cands.append({"url": m, "source": "bg", "alt": "", "w": 0, "h": 0, "score_bonus": 2})

    # 把 DOM 上同一张图的尺寸/alt/priority 合并到 JSON-LD/OG 候选上
    dom_by_key = {}
    for c in cands:
        if c.get("source") != "dom":
            continue
        k = image_base_key(c["url"])
        prev = dom_by_key.get(k)
        if prev is None or (c.get("w") or 0) * (c.get("h") or 0) > (prev.get("w") or 0) * (prev.get("h") or 0):
            dom_by_key[k] = c
    for c in cands:
        if c.get("source") == "dom":
            continue
        d = dom_by_key.get(image_base_key(c["url"]))
        if d:
            if not c.get("w"):
                c["w"], c["h"] = d.get("w", 0), d.get("h", 0)
            if not c.get("alt"):
                c["alt"] = d.get("alt", "")
            if d.get("priority"):
                c["priority"] = True

    og_key = image_base_key(urljoin(base, rule["og_image"])) if rule.get("og_image") else None

    seen = {}
    for c in cands:
        u = c["url"].strip()
        if not u or u.startswith(("data:", "blob:", "javascript:")):
            continue
        if is_amazon and c.get("source") == "dom" and not c.get("priority"):
            continue
        if u.startswith("//"):
            u = "https:" + u
        u = re.sub(r"(%22|%27|['\"\s]+)$", "", u)
        if not u.startswith("http"):
            continue
        c["url"] = u
        ctx = c.get("context") or ""
        blob = " ".join([u, c.get("alt") or "", c.get("cls") or "", c.get("id") or "",
                         c.get("parent") or "", ctx]).lower()
        if BAD_IMG_RE.search(blob):
            continue
        if urlsplit(u).path.lower().endswith(".svg"):
            continue
        if not c.get("priority") and BAD_CONTEXT_RE.search(ctx):
            continue
        w, h = c.get("w") or 0, c.get("h") or 0
        if w and h:
            if min(w, h) < 300:
                continue
            if not (0.4 <= w / h <= 2.5):
                continue
        if c.get("in_nav") and c["source"] == "dom":
            continue
        # 同一张图的不同尺寸归一到同一个 key
        key = image_base_key(u)
        score = c.get("score_bonus", 0)
        if og_key and key == og_key:
            score += 15
        if c.get("priority"):
            score += 45
        if c.get("order") is not None:
            score += max(0.0, 6.0 - 0.4 * c["order"])
        if re.search(r"(thumbnail|thumb|/small|150x|_250\b|w_250|h_250)", u, re.I):
            score -= 30
        if re.search(r"(large|zoom|original|full|hi-res|-hires|_2000|_1600)", u, re.I):
            score += 10
        if w and h:
            score += min(25, math.log10(max(1, w * h)))
        alt_l = (c.get("alt") or "").lower()
        if name_tokens and any(t in alt_l for t in name_tokens):
            score += 20
        if GOOD_IMG_RE.search(blob):
            score += 8
        c["score"] = score
        if key not in seen or score > seen[key]["score"]:
            seen[key] = c
    out = sorted(seen.values(), key=lambda c: c["score"], reverse=True)
    return out[:MAX_IMAGES * 2]


def _http_image_ok(url):
    for attempt in range(2):
        try:
            r = requests.get(url, timeout=8, stream=True, headers={
                "User-Agent": UA, "Range": "bytes=0-1023", "Accept": "image/*,*/*;q=0.8"})
            ct = (r.headers.get("content-type") or "").lower()
            try:
                next(r.iter_content(256))
            except StopIteration:
                pass
            finally:
                r.close()
            if r.status_code in (200, 206) and ct.startswith("image/"):
                return True, r.url
            if r.status_code in (403, 404, 410):
                return False, url
        except Exception:
            if attempt == 0:
                time.sleep(0.4)
    return False, url


def select_images(dom, rule):
    cands = build_image_candidates(dom, rule)
    to_check = [c for c in cands if not ((c.get("w") or 0) > 0 and (c.get("h") or 0) > 0)]
    results = {}
    if to_check:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for c, (ok, final_u) in zip(to_check, ex.map(lambda x: _http_image_ok(x["url"]), to_check)):
                results[id(c)] = (ok, final_u)
    selected = []
    for c in cands:
        loaded = (c.get("w") or 0) > 0 and (c.get("h") or 0) > 0
        if loaded:
            ok, final_u = True, c["url"]
        else:
            ok, final_u = results.get(id(c), (False, c["url"]))
        if not ok:
            continue
        c = dict(c)
        c["url"] = final_u
        selected.append(c)
        if len(selected) >= MAX_IMAGES:
            break
    out = []
    for i, c in enumerate(selected):
        out.append({
            "role": "main" if i == 0 else "gallery",
            "url": c["url"],
            "position": i,
            "alt": c.get("alt") or None,
            "width": c.get("w") or None,
            "height": c.get("h") or None,
            "caption": None,
            "ocr_text": None,
            "source": c.get("source"),
        })
    return out


def rule_extract(dom, contexts):
    nodes = parse_jsonld(dom.get("jsonld") or [])
    jl = rule_from_jsonld(nodes)
    meta = rule_from_meta(dom.get("meta") or {}, dom.get("title") or "", dom.get("h1") or [])
    name = jl.get("name") or meta.get("name")
    brand = jl.get("brand") or meta.get("site_name")
    crumbs = [c for c in (dom.get("breadcrumbs") or [])
              if c and c.lower() not in ("home", "home page", "首页", "主页")]
    category_path = jl.get("category_path") or jl.get("category") or (crumbs or None)
    price = jl.get("price")
    if not price and meta.get("meta_price"):
        price = {"amount": meta["meta_price"]["amount"], "currency": meta["meta_price"]["currency"],
                 "original_price": None, "discount": None, "availability": None}
    rule = {
        "name": name, "brand": brand, "description": jl.get("description") or meta.get("og_description"),
        "category_path": category_path, "industry": None,
        "selling_points": [], "attributes": jl.get("attributes") or {},
        "price": price, "origin": jl.get("origin"), "model": jl.get("model"),
        "sku": jl.get("sku"), "availability": None,
        "product_found": bool(jl.get("product_found")),
        "og_title": meta.get("og_title"), "og_image": meta.get("og_image"),
        "og_description": meta.get("og_description"), "site_name": meta.get("site_name"),
        "jsonld_image": jl.get("images") or [],
        "breadcrumbs": dom.get("breadcrumbs") or [],
        "fallback_context": contexts,
    }
    if not rule["name"]:
        fb = contexts.get("titles") or []
        rule["name_from_ad"] = fb[0] if fb else None
    return rule


# ---------------------------------------------------------------- llm helpers
_usage_lock = threading.Lock()
_USAGE = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})


def _track_usage(model, usage):
    if not usage:
        return
    with _usage_lock:
        u = _USAGE[model]
        u["calls"] += 1
        u["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        u["completion_tokens"] += int(usage.get("completion_tokens") or 0)


_mh_lock = threading.Lock()
_mh_next_slot = [0.0]


def _modelhub_wait():
    """Global token-bucket: one AK serves ~2.5 QPS; default 2.2 to leave headroom."""
    if MODELHUB_QPS <= 0:
        return
    with _mh_lock:
        now = time.time()
        slot = max(now, _mh_next_slot[0])
        _mh_next_slot[0] = slot + 1.0 / MODELHUB_QPS
    delay = slot - time.time()
    if delay > 0:
        time.sleep(delay)


def _modelhub_messages(messages):
    """Translate OpenAI image_url data URLs to the ModelHub inline-b64 shape."""
    out = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            out.append(m)
            continue
        parts = []
        for c in content:
            if c.get("type") == "image_url":
                url = (c.get("image_url") or {}).get("url") or ""
                if url.startswith("data:"):
                    head, _, b64 = url.partition(",")
                    mime = head.split(";")[0].replace("data:", "") or "image/jpeg"
                    parts.append({"type": "image_url",
                                  "image_url": {"url": b64, "mime_type": mime}})
                else:
                    parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                parts.append(c)
        out.append({"role": m.get("role", "user"), "content": parts})
    return out


def _chat_modelhub(messages, max_tokens, temperature, timeout, retries):
    if not MODELHUB_AK:
        raise RuntimeError("MODELHUB_AK not set for modelhub backend")
    url = f"{MODELHUB_BASE}/openai/deployments/{MODELHUB_MODEL}/chat/completions"
    body = {"messages": _modelhub_messages(messages),
            "temperature": temperature, "max_tokens": max_tokens}
    last = None
    attempts = max(retries, 1) + 4  # 403/429/-2001 need more patience than plain errors
    for attempt in range(attempts):
        _modelhub_wait()
        try:
            req = urllib.request.Request(
                url, data=json.dumps(body).encode(), method="POST",
                headers={"Content-Type": "application/json", "api-key": MODELHUB_AK})
            with urllib.request.urlopen(req, timeout=timeout, context=_MH_CTX) as r:
                data = json.loads(r.read().decode())
            choices = data.get("choices") or []
            if not choices:
                # rate-limit / auth errors sometimes come back as HTTP 200 JSON
                err = json.dumps(data, ensure_ascii=False)[:300]
                last = f"no choices: {err}"
                time.sleep(min(30, 2 * (attempt + 1)))
                continue
            ch = choices[0]
            content = (ch.get("message") or {}).get("content") or ""
            _track_usage(MODELHUB_MODEL, data.get("usage"))
            if not content.strip():
                last = f"empty content (finish={ch.get('finish_reason')})"
                # gemini-3.8-flash spends reasoning tokens from max_tokens; if the
                # budget ran out before any visible text, retry with more room.
                if ch.get("finish_reason") in ("length", "MAX_TOKENS") and body["max_tokens"] < 12000:
                    body["max_tokens"] = min(12000, body["max_tokens"] * 2)
                    continue
                time.sleep(min(10, 1.5 * (attempt + 1)))
                continue
            return content, data.get("usage") or {}, ch.get("finish_reason")
        except urllib.error.HTTPError as e:
            raw = ""
            try:
                raw = e.read().decode()[:300]
            except Exception:
                pass
            last = f"HTTP {e.code}: {raw}"
            if e.code in (403, 408, 425, 429, 500, 502, 503, 504) or "-2001" in raw:
                time.sleep(min(60, 2 ** attempt))
                continue
            raise RuntimeError(f"modelhub chat failed: {last}")
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(min(30, 2 * (attempt + 1)))
    raise RuntimeError(f"modelhub chat failed after {attempts} attempts: {last}")


def chat(model, messages, max_tokens=4000, temperature=0.0, timeout=240, retries=3, extra=None):
    if LLM_BACKEND == "modelhub":
        return _chat_modelhub(messages, max_tokens, temperature, timeout, retries)
    if not TOAPIS_KEY:
        raise RuntimeError("TOAPIS_API_KEY not set")
    last = None
    for attempt in range(retries):
        try:
            body = {"model": model, "messages": messages,
                    "temperature": temperature, "max_tokens": max_tokens}
            if extra:
                body.update(extra)
            r = requests.post(f"{TOAPIS_BASE}/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {TOAPIS_KEY}", "User-Agent": UA},
                              timeout=timeout)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After") or 5))
                continue
            if r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            _track_usage(model, data.get("usage"))
            ch = data["choices"][0]
            msg = ch.get("message") or {}
            return msg.get("content") or "", data.get("usage") or {}, ch.get("finish_reason")
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"chat failed: {last}")


def parse_json_text(text, expect="object"):
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    opener = "{" if expect == "object" else "["
    idx = s.find(opener)
    if idx < 0:
        raise ValueError("no json found")
    obj, _ = json.JSONDecoder().raw_decode(s[idx:])
    return obj


def _is_badge(text):
    s = (text or "").strip()
    return bool(re.fullmatch(r"[A-Z][A-Z &/+\-]{2,20}", s))


def build_page_payload(rule, dom):
    meta = {k: v for k, v in (dom.get("meta") or {}).items()
            if k.startswith(("og:", "product:", "twitter:")) or k in ("description", "title")}
    stop = {"home", "shop", "about", "contact", "login", "sign in", "cart", "search",
            "menu", "account", "help", "faq", "blog", "reviews", "shipping", "returns",
            "privacy", "terms", "cookies", "subscribe", "newsletter"}
    bullets = []
    for b in dom.get("bullets") or []:
        bl = b.lower().strip()
        if bl in stop or len(b) < 8 or len(b) > 260 or _is_badge(b):
            continue
        if b not in bullets:
            bullets.append(b)
        if len(bullets) >= 30:
            break
    return {
        "url": dom.get("url"),
        "title": dom.get("title"),
        "meta": meta,
        "h1": dom.get("h1") or [],
        "breadcrumbs": dom.get("breadcrumbs") or [],
        "bullets": bullets,
        "spec_text": (dom.get("tables") or [])[:4] + (dom.get("dls") or [])[:3],
        "price_snippets": (dom.get("price") or [])[:15],
        "text": (dom.get("text") or "")[:TEXT_TRUNC],
    }


EXTRACT_PROMPT = """You extract structured product facts from a landing page for an advertising system.

Return ONLY a valid JSON object (no markdown, no commentary) with exactly this schema:
{
  "is_product_page": true,
  "product": {
    "name": null,
    "brand": null,
    "category_path": null,
    "industry": null,
    "description": null,
    "selling_points": [],
    "attributes": {},
    "price": {"amount": null, "currency": null, "original_price": null, "discount": null},
    "origin": null,
    "model": null,
    "sku": null,
    "availability": null
  },
  "confidence": 0.0,
  "evidence": {}
}

Rules:
- is_product_page: true only for a single product/service detail page, not a homepage, listing, link hub, event, quiz, or login page.
- Only extract facts explicitly present in PAGE DATA. Never invent. Use null / [] / {} when absent.
- category_path: array of names from broad to narrow (breadcrumbs/JSON-LD).
- price.amount / original_price: numeric only; currency: ISO 4217 code.
- selling_points: up to 6 short phrases copied/condensed from the page.
- attributes: up to 12 key-value specs (color, size, material, capacity, etc.).
- availability: one of in_stock / out_of_stock / preorder / unknown, else null.
- industry: broad vertical (e.g. Apparel, Beauty, Electronics, Home, Sports, Food).
- evidence: map each filled field to one of jsonld / og / dom / llm.
- confidence: 0-1, how well the page supports the extracted facts.

PAGE DATA:
"""


def llm_extract(rule, dom):
    payload = build_page_payload(rule, dom)
    prompt = EXTRACT_PROMPT + json.dumps(payload, ensure_ascii=False)
    last_err = None
    for attempt, max_tokens in enumerate((8000, 12000, 12000)):
        try:
            content, _, finish = chat(EXTRACT_MODEL, [{"role": "user", "content": prompt}],
                                      max_tokens=max_tokens, temperature=0,
                                      extra={"thinking": {"type": "disabled"}})
            if not content.strip():
                last_err = f"empty content (finish={finish})"
                continue
            obj = parse_json_text(content, "object")
            if isinstance(obj, dict) and "product" in obj:
                return obj
            last_err = "missing product key"
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:160]}"
        time.sleep(1.5 * (attempt + 1))
    print(f"[WARN] llm_extract failed for {dom.get('url')}: {last_err}", flush=True)
    return None


def llm_vision_extract(screenshot_path, url):
    if not screenshot_path or not os.path.exists(screenshot_path):
        return None
    try:
        with open(screenshot_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        prompt = EXTRACT_PROMPT.replace(
            "PAGE DATA:", "The PAGE DATA is a screenshot of the landing page. Read visible text and infer product facts from it.")
        content, _, _ = chat(VISION_MODEL, [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]}], max_tokens=2500, temperature=0)
        obj = parse_json_text(content, "object")
        return obj if isinstance(obj, dict) and "product" in obj else None
    except Exception as e:
        print(f"[WARN] vision fallback failed for {url}: {e}", flush=True)
        return None


CAPTION_PROMPT = """You are describing product images. For each image (in the given order) return ONLY a JSON array:
[{"index":0,"caption":"1-2 sentences: what product, color/material/style, scene type (packshot/detail/scene)","ocr_text":"visible text or empty string","role":"main|gallery|detail|scene"}]
Describe only what is visible; do not judge quality. Return one item per image."""


def _image_data_url(url, max_side=512):
    """下载图片并缩放到 <=max_side,返回 data URL。"""
    try:
        p = urlsplit(url)
        r = requests.get(url, timeout=10, headers={
            "User-Agent": UA, "Referer": f"{p.scheme}://{p.netloc}/",
            "Accept": "image/*,*/*;q=0.8"})
        if r.status_code != 200 or not r.content:
            return None
        im = Image.open(io.BytesIO(r.content)).convert("RGB")
        w, h = im.size
        m = max(w, h)
        if m > max_side:
            im = im.resize((max(1, int(w * max_side / m)), max(1, int(h * max_side / m))),
                           Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=75)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def _apply_caption(im, it):
    if not isinstance(it, dict):
        return False
    cap, ocr, role = it.get("caption"), it.get("ocr_text"), it.get("role")
    im["caption"] = str(cap).strip()[:600] if cap else None
    im["ocr_text"] = str(ocr).strip()[:600] if ocr else None
    if role in ("main", "gallery", "detail", "scene"):
        im["role"] = role
    return bool(im["caption"])


def _caption_one(im):
    """单图兜底:先下载转 base64,失败再直接给原 URL。"""
    for use_b64 in (True, False):
        src = _image_data_url(im["url"]) if use_b64 else im["url"]
        if not src:
            continue
        try:
            text, _, _ = chat(VISION_MODEL, [{"role": "user", "content": [
                {"type": "text", "text": "Describe this product image in 1-2 sentences and return JSON "
                                         "{\"caption\":\"...\",\"ocr_text\":\"...\",\"role\":\"main|gallery|detail|scene\"}."},
                {"type": "image_url", "image_url": {"url": src}},
            ]}], max_tokens=400, temperature=0)
            return _apply_caption(im, parse_json_text(text, "object"))
        except Exception:
            continue
    return False


def caption_images(images):
    if not images:
        return
    for start in range(0, len(images), CAPTION_BATCH):
        batch = images[start:start + CAPTION_BATCH]
        with ThreadPoolExecutor(max_workers=len(batch)) as ex:
            data_urls = list(ex.map(_image_data_url, [im["url"] for im in batch]))
        content = [{"type": "text", "text": CAPTION_PROMPT}]
        for j, im in enumerate(batch):
            content.append({"type": "text", "text": f"Image index {j}:"})
            content.append({"type": "image_url", "image_url": {"url": data_urls[j] or im["url"]}})
        arr = None
        for attempt in range(2):
            try:
                text, _, _ = chat(VISION_MODEL, [{"role": "user", "content": content}],
                                  max_tokens=1200, temperature=0)
                arr = parse_json_text(text, "array")
                break
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        by_idx = {}
        if isinstance(arr, list):
            for it in arr:
                if isinstance(it, dict) and isinstance(it.get("index"), int):
                    by_idx[it["index"]] = it
        for j, im in enumerate(batch):
            if j in by_idx and _apply_caption(im, by_idx[j]):
                continue
            _caption_one(im)


def postprocess_images(images):
    """去掉明显是 logo/图标的图,并保证只有第一张是 main。"""
    if not images:
        return images
    kept = []
    for im in images:
        cap = (im.get("caption") or "").lower()
        if re.search(r"\b(logo|brand logo|icon|watermark|placeholder|blank|empty image)\b", cap) and not re.search(
                r"\b(product|packshot|bottle|box|device|garment|apparel|shoe|bag|model|wearing)\b", cap):
            continue
        if re.search(r"solid (black|white|grey|gray) (square|rectangle)", cap):
            continue
        kept.append(im)
    if not kept:
        kept = images[:1]
    main_idx = next((i for i, im in enumerate(kept) if im.get("role") == "main"), None)
    if main_idx:
        kept.insert(0, kept.pop(main_idx))
    for i, im in enumerate(kept):
        im["position"] = i
        if i == 0:
            im["role"] = "main"
        elif im.get("role") == "main":
            im["role"] = "gallery"
    return kept


# ---------------------------------------------------------------- merge / normalize
def _to_float(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(v).replace(",", ""))
    return float(m.group(0)) if m else None


def _as_list(v):
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    if isinstance(v, str):
        parts = re.split(r"\s*(?:>|/|\||→)\s*", v)
        return [p.strip() for p in parts if p.strip()]
    return [str(v)]


def _as_dict(v):
    if isinstance(v, dict):
        return {str(k)[:80]: str(x)[:300] for k, x in v.items() if x is not None and str(x).strip()}
    return {}


def _norm_avail(v):
    if not v:
        return None
    s = str(v).lower()
    if any(x in s for x in ("out of stock", "outofstock", "sold out", "unavailable")):
        return "out_of_stock"
    if any(x in s for x in ("preorder", "pre-order", "coming soon")):
        return "preorder"
    if any(x in s for x in ("in stock", "instock", "available", "add to cart", "buy now")):
        return "in_stock"
    return "unknown"


def merge_result(rule, dom, llm, images, contexts, warnings):
    prod = (llm or {}).get("product") or {}
    is_product = bool((llm or {}).get("is_product_page"))
    conf = (llm or {}).get("confidence")
    ev = (llm or {}).get("evidence") or {}

    def pick(field, *fallbacks):
        v = prod.get(field)
        if v not in (None, "", [], {}):
            ev[field] = ev.get(field) or "llm"
            return v
        for src, val in fallbacks:
            if val not in (None, "", [], {}):
                ev[field] = src
                return val
        return None

    name = pick("name", ("jsonld", rule.get("name")), ("ad_fallback", rule.get("name_from_ad")))
    brand = pick("brand", ("jsonld", rule.get("brand")))
    category_path = _as_list(pick("category_path", ("jsonld", rule.get("category_path"))))
    description = pick("description", ("jsonld", rule.get("description")), ("og", rule.get("og_description")))
    selling = _as_list(prod.get("selling_points"))[:6]
    if selling:
        ev["selling_points"] = ev.get("selling_points") or "llm"
    elif dom.get("bullets"):
        stop = {"home", "shop", "about", "contact", "login", "cart", "search", "menu",
                "account", "help", "blog", "reviews", "shipping", "returns", "privacy",
                "terms", "cookies", "subscribe", "newsletter"}
        for b in dom["bullets"]:
            if 8 <= len(b) <= 200 and b.lower().strip() not in stop and not _is_badge(b) and b not in selling:
                selling.append(b)
            if len(selling) >= 4:
                break
        if selling:
            ev["selling_points"] = "dom"
    attrs = _as_dict(prod.get("attributes")) or _as_dict(rule.get("attributes"))
    if attrs:
        ev["attributes"] = ev.get("attributes") or ("llm" if prod.get("attributes") else "jsonld")
    p = prod.get("price") or {}
    amount = _to_float(p.get("amount"))
    currency = (p.get("currency") or None)
    original = _to_float(p.get("original_price"))
    discount = p.get("discount")
    if amount is None and rule.get("price"):
        rp = rule["price"]
        amount = _to_float(rp.get("amount"))
        currency = currency or rp.get("currency")
        original = original if original is not None else _to_float(rp.get("original_price"))
        discount = discount or rp.get("discount")
        if amount is not None:
            ev["price"] = "jsonld" if rule.get("product_found") else "dom"
    elif amount is not None:
        ev["price"] = ev.get("price") or "llm"
    if currency and isinstance(currency, str):
        currency = currency.strip().upper()[:8]
    availability = _norm_avail(prod.get("availability") or (rule.get("price") or {}).get("availability"))
    origin = pick("origin", ("jsonld", rule.get("origin")))
    model = pick("model", ("jsonld", rule.get("model")))
    sku = pick("sku", ("jsonld", rule.get("sku")))
    industry = prod.get("industry") or rule.get("industry")
    if industry:
        ev["industry"] = ev.get("industry") or "llm"

    product = {
        "name": (str(name).strip()[:500] if name else None),
        "brand": (str(brand).strip()[:200] if brand else None),
        "category_path": category_path,
        "industry": (str(industry).strip()[:100] if industry else None),
        "description": (str(description).strip()[:2000] if description else None),
        "selling_points": selling,
        "attributes": attrs,
        "price": {"amount": amount, "currency": currency, "original_price": original, "discount": discount},
        "origin": (str(origin).strip()[:100] if origin else None),
        "model": (str(model).strip()[:120] if model else None),
        "sku": (str(sku).strip()[:120] if sku else None),
        "availability": availability,
    }

    has_price = amount is not None
    strong = bool(is_product and product["name"] and images and
                  (rule.get("product_found") or has_price or len(selling) >= 2 or
                   (rule.get("og_title") and rule.get("og_image"))))
    if not strong and (llm is None):
        warnings.append("llm_extract_failed")
    missing = [k for k in ("name", "brand", "category_path", "description", "price", "attributes")
               if not product.get(k) or (k == "price" and amount is None)]
    if not images:
        missing.append("images")

    page_text = {
        "title": dom.get("title"),
        "meta_description": (dom.get("meta") or {}).get("description") or rule.get("og_description"),
        "h1": dom.get("h1") or [],
        "breadcrumbs": dom.get("breadcrumbs") or [],
        "bullets": (dom.get("bullets") or [])[:30],
        "spec_table": (dom.get("tables") or [])[:3] + (dom.get("dls") or [])[:2],
    }
    return {
        "url": rule.get("url"),
        "final_url": dom.get("url"),
        "fetched_at": now_iso(),
        "ref_quality": "strong" if strong else "weak",
        "page_type": "product" if is_product else "other",
        "product": product,
        "images": images,
        "page_text": page_text,
        "evidence": ev,
        "missing_fields": missing,
        "warnings": warnings,
        "fallback_context": contexts,
    }


# ---------------------------------------------------------------- stage 1: render
class DomainLimiter:
    def __init__(self, qps=DOMAIN_QPS):
        self.interval = 1.0 / qps
        self.lock = asyncio.Lock()
        self.next = {}

    async def wait(self, domain):
        async with self.lock:
            now = time.monotonic()
            t = max(now, self.next.get(domain, 0.0))
            self.next[domain] = t + self.interval
        if t > now:
            await asyncio.sleep(t - now)


async def dismiss_overlays(page):
    try:
        btns = page.get_by_role("button", name=CONSENT_RE)
        for i in range(min(await btns.count(), 4)):
            b = btns.nth(i)
            if await b.is_visible():
                await b.click(timeout=1200)
                await page.wait_for_timeout(400)
                break
    except Exception:
        pass
    try:
        await page.evaluate("""() => {
          for (const el of document.querySelectorAll('body *')) {
            const s = getComputedStyle(el);
            if (s.position !== 'fixed' && s.position !== 'sticky') continue;
            if ((parseInt(s.zIndex) || 0) < 1000) continue;
            const r = el.getBoundingClientRect();
            if (r.width * r.height < innerWidth * innerHeight * 0.2) continue;
            const t = (el.innerText || '').toLowerCase();
            if (/cookie|consent|privacy|newsletter|subscribe|sign up|discount/.test(t)) el.remove();
          }
        }""")
    except Exception:
        pass


def _save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


async def render_one(browser, url, limiter, cache_dir, contexts, force, retry_failed=False):
    key = url_key(url)
    d = os.path.join(cache_dir, key)
    rule_path = os.path.join(d, "rule.json")
    if os.path.exists(rule_path) and not force:
        if not retry_failed:
            return "skip"
        # 断点续跑修复：失败也落 rule.json(http_ok=False)，旧逻辑会永久 skip。
        # --retry-failed 时只跳过真正成功的缓存。
        try:
            with open(rule_path) as f:
                if (json.load(f).get("rule") or {}).get("http_ok"):
                    return "skip"
        except (OSError, ValueError):
            pass
    os.makedirs(d, exist_ok=True)
    await limiter.wait(domain_of(url))
    last_err = None
    for attempt in range(RENDER_ATTEMPTS):
        ctx = await browser.new_context(viewport=VIEWPORT, user_agent=UA,
                                        locale="en-US", ignore_https_errors=True)
        try:
            async def route(r):
                if r.request.resource_type in ("media", "websocket"):
                    await r.abort()
                else:
                    await r.continue_()
            await ctx.route("**/*", route)
            page = await ctx.new_page()
            page.set_default_timeout(30000)
            await page.goto(url, wait_until="domcontentloaded", timeout=RENDER_TIMEOUT)
            try:
                await page.wait_for_load_state("networkidle", timeout=7000)
            except Exception:
                pass
            try:
                await page.mouse.wheel(0, 600)
                await page.wait_for_timeout(500)
                await page.evaluate("window.scrollTo(0,0)")
            except Exception:
                pass
            await page.wait_for_timeout(800)
            await dismiss_overlays(page)
            await page.wait_for_timeout(300)

            fold = os.path.join(d, "fold.jpg")
            try:
                await page.screenshot(path=fold + ".part", type="jpeg", quality=70, animations="disabled")
                os.replace(fold + ".part", fold)
            except Exception:
                fold = None

            dom = await page.evaluate(EXTRACT_JS)
            blocked_sig = ((dom.get("title") or "") + " " + (dom.get("text") or "")[:2000]).lower()
            if any(k in blocked_sig for k in (
                    "access denied", "access restricted", "robot check", "captcha",
                    "unusual traffic", "are you a robot", "just a moment",
                    "verify you are human", "请求过于频繁", "人机验证")):
                raise RuntimeError("blocked_page")
            full = None
            if len(dom.get("text") or "") < 2000:
                try:
                    h = await page.evaluate("Math.min(document.body.scrollHeight, 8000)")
                    full = os.path.join(d, "full.jpg")
                    await page.screenshot(path=full + ".part", type="jpeg", quality=60,
                                          animations="disabled", full_page=True,
                                          clip={"x": 0, "y": 0, "width": VIEWPORT["width"], "height": int(h or 8000)})
                    os.replace(full + ".part", full)
                except Exception:
                    full = None

            rule = rule_extract(dom, contexts)
            rule.update({"url": url, "final_url": dom.get("url"), "fetched_at": now_iso(),
                         "http_ok": True, "error": None, "screenshot_fold": fold,
                         "screenshot_full": full, "jsonld_count": len(dom.get("jsonld") or [])})
            _save_json(rule_path, {"rule": rule, "dom": dom})
            return "ok"
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:200]}"
            if attempt + 1 < RENDER_ATTEMPTS:
                await asyncio.sleep(1.5 * (attempt + 1))
        finally:
            await ctx.close()

    rule = {"url": url, "final_url": url, "fetched_at": now_iso(), "http_ok": False,
            "error": last_err, "screenshot_fold": os.path.join(d, "fold.jpg"),
            "screenshot_full": None, "fallback_context": contexts, "name": None}
    _save_json(rule_path, {"rule": rule, "dom": {"url": url, "title": "", "meta": {}, "jsonld": [],
                                                 "h1": [], "bullets": [], "tables": [], "dls": [],
                                                 "price": [], "images": [], "sources": [], "bgs": [],
                                                 "text": "", "breadcrumbs": []}})
    return "fail"


def _net_probe_sync(timeout=8):
    """连通性探针：区分「站点自身坏」和「本机出口/代理断」。"""
    import urllib.request
    for u in ("https://www.example.com", "https://www.cloudflare.com"):
        try:
            req = urllib.request.Request(u, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status < 500:
                    return True
        except Exception:
            pass
    return False


async def _net_probe(timeout=8):
    import asyncio
    return await asyncio.get_running_loop().run_in_executor(
        None, lambda: _net_probe_sync(timeout))


async def run_render(urls, cache_dir, contexts, workers, force, retry_failed=False,
                     breaker_window=24):
    from playwright.async_api import async_playwright
    os.makedirs(cache_dir, exist_ok=True)
    limiter = DomainLimiter()
    sem = asyncio.Semaphore(workers)
    done = ok = fail = skipped = 0
    recent = deque(maxlen=breaker_window)
    breaker_fired = False
    t0 = time.time()
    progress_path = os.path.join(cache_dir, "_render_progress.json")
    probe_log = os.path.join(cache_dir, "_net_probe_log.jsonl")

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        async def work(u):
            nonlocal done, ok, fail, skipped, breaker_fired
            async with sem:
                try:
                    r = await asyncio.wait_for(
                        render_one(browser, u, limiter, cache_dir, contexts[u], force,
                                   retry_failed=retry_failed), timeout=120)
                except Exception:
                    r = "fail"
                if r == "ok":
                    ok += 1
                elif r == "fail":
                    fail += 1
                else:
                    skipped += 1
                done += 1
                recent.append(r)
                if (len(recent) == recent.maxlen
                        and "ok" not in recent and "skip" not in recent
                        and not breaker_fired):
                    # 连续一整窗全失败：先探出口。断了就立刻停，别像 12-03 那样空烧 2h。
                    alive = await _net_probe()
                    probe = {"at": now_iso(), "net_alive": alive,
                             "done": done, "ok": ok, "fail": fail,
                             "window": recent.maxlen}
                    try:
                        with open(probe_log, "a", encoding="utf-8") as f:
                            f.write(json.dumps(probe, ensure_ascii=False) + "\n")
                    except OSError:
                        pass
                    try:
                        _save_json(progress_path, {
                            "done": done, "total": len(urls), "ok": ok,
                            "skip": skipped, "fail": fail,
                            "elapsed_s": round(time.time() - t0, 1),
                            "circuit_break": not alive, "net_alive": alive,
                            "probe_at": probe["at"], "updated_at": now_iso()})
                    except Exception:
                        pass
                    msg = (f"[render] CIRCUIT window={recent.maxlen} all-fail "
                           f"done={done} ok={ok} fail={fail} net_alive={alive}")
                    print(msg, flush=True)
                    if not alive:
                        breaker_fired = True
                        raise SystemExit(3)
                    await asyncio.sleep(10)
                    recent.clear()
                if done % 20 == 0 or done == len(urls):
                    print(f"[render] {done}/{len(urls)} ok={ok} skip={skipped} fail={fail} "
                          f"{time.time()-t0:.0f}s", flush=True)
                    try:
                        _save_json(progress_path, {
                            "done": done, "total": len(urls), "ok": ok,
                            "skip": skipped, "fail": fail,
                            "elapsed_s": round(time.time() - t0, 1),
                            "updated_at": now_iso()})
                    except Exception:
                        pass
        await asyncio.gather(*(work(u) for u in urls))
        await browser.close()
    print(f"[render] done ok={ok} skip={skipped} fail={fail} in {time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------- stage 2: llm
def process_one_llm(item, cache_dir, force, do_captions, vision_fallback,
                    retry_failed=False):
    url, contexts = item
    key = url_key(url)
    d = os.path.join(cache_dir, key)
    rule_path = os.path.join(d, "rule.json")
    meta_path = os.path.join(d, "meta.json")
    if os.path.exists(meta_path) and not force:
        if not retry_failed:
            return "skip"
        # 只跳过 LLM 正常抽到的；走兜底/失败的 meta 重跑
        try:
            with open(meta_path) as f:
                w = (json.load(f).get("warnings") or [])
            if not any(str(x).startswith(("llm_extract_failed", "caption_failed"))
                       for x in w):
                return "skip"
        except (OSError, ValueError):
            pass
    if not os.path.exists(rule_path):
        return "missing"
    try:
        with open(rule_path) as f:
            payload = json.load(f)
    except (OSError, ValueError):
        return "missing"
    rule = payload.get("rule") or {}
    dom = payload.get("dom") or {}
    warnings = []
    images = select_images(dom, rule) if rule.get("http_ok") else []

    final_url = rule.get("final_url") or rule.get("url") or url
    llm = None
    if rule.get("http_ok"):
        very_short = len(dom.get("text") or "") < 80 and not rule.get("product_found")
        if is_skip_llm_url(final_url) or very_short:
            warnings.append("llm_skipped")
            llm = {"is_product_page": False, "product": {
                "name": rule.get("name"), "brand": rule.get("brand"),
                "category_path": rule.get("category_path"), "description": rule.get("description"),
                "selling_points": [], "attributes": rule.get("attributes") or {},
                "price": rule.get("price") or {}, "origin": rule.get("origin"),
                "model": rule.get("model"), "sku": rule.get("sku"), "availability": None},
                "confidence": 0.2, "evidence": {}}
        else:
            llm = llm_extract(rule, dom)

    if llm is None and vision_fallback and rule.get("screenshot_fold"):
        v = llm_vision_extract(rule["screenshot_fold"], url)
        if v:
            llm = v
            warnings.append("vision_fallback")
    if llm is None and rule.get("http_ok"):
        warnings.append("llm_extract_failed")
        # 规则层兜底,至少保留页面事实
        llm = {"is_product_page": bool(rule.get("product_found")), "product": {
            "name": rule.get("name"), "brand": rule.get("brand"),
            "category_path": rule.get("category_path"), "description": rule.get("description"),
            "selling_points": [], "attributes": rule.get("attributes") or {},
            "price": rule.get("price") or {}, "origin": rule.get("origin"),
            "model": rule.get("model"), "sku": rule.get("sku"), "availability": None},
            "confidence": 0.3, "evidence": {}}

    prod_name = ((llm or {}).get("product") or {}).get("name") or rule.get("name")
    if do_captions and images and (llm or {}).get("is_product_page") and prod_name:
        try:
            caption_images(images)
        except Exception as e:
            warnings.append(f"caption_failed:{str(e)[:80]}")
    images = postprocess_images(images)

    result = merge_result(rule, dom, llm, images, contexts, warnings)
    if not rule.get("http_ok"):
        result["ref_quality"] = "weak"
        result["warnings"].append(rule.get("error") or "render_failed")
    _save_json(meta_path, result)
    if llm is None and rule.get("http_ok"):
        return "llm_failed"
    return "ok"


def run_llm(urls, contexts, cache_dir, workers, force, do_captions, vision_fallback,
            retry_failed=False, breaker_window=24):
    items = [(u, contexts[u]) for u in urls]
    done = ok = skipped = missing = failed = 0
    recent = deque(maxlen=breaker_window)
    breaker_fired = False
    t0 = time.time()
    progress_path = os.path.join(cache_dir, "_llm_progress.json")
    probe_log = os.path.join(cache_dir, "_net_probe_log.jsonl")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(lambda it: process_one_llm(it, cache_dir, force, do_captions,
                                                   vision_fallback, retry_failed), items):
            done += 1
            if r == "ok":
                ok += 1
            elif r == "skip":
                skipped += 1
            elif r == "llm_failed":
                failed += 1
            else:
                missing += 1
            recent.append(r)
            if (len(recent) == recent.maxlen
                    and "ok" not in recent and "skip" not in recent
                    and "missing" not in recent and not breaker_fired):
                # LLM 连续全失败：探出口，断了立刻停（与 render 同一套熔断）
                alive = _net_probe_sync()
                probe = {"stage": "llm", "at": now_iso(), "net_alive": alive,
                         "done": done, "ok": ok, "failed": failed,
                         "window": recent.maxlen}
                try:
                    with open(probe_log, "a", encoding="utf-8") as f:
                        f.write(json.dumps(probe, ensure_ascii=False) + "\n")
                except OSError:
                    pass
                try:
                    _save_json(progress_path, {
                        "done": done, "total": len(items), "ok": ok,
                        "skip": skipped, "missing": missing, "llm_failed": failed,
                        "elapsed_s": round(time.time() - t0, 1),
                        "circuit_break": not alive, "net_alive": alive,
                        "probe_at": probe["at"], "updated_at": now_iso()})
                except Exception:
                    pass
                print(f"[llm] CIRCUIT window={recent.maxlen} all-fail done={done} "
                      f"ok={ok} failed={failed} net_alive={alive}", flush=True)
                if not alive:
                    breaker_fired = True
                    raise SystemExit(3)
                time.sleep(10)
                recent.clear()
            if done % 20 == 0 or done == len(items):
                print(f"[llm] {done}/{len(items)} ok={ok} skip={skipped} missing={missing} "
                      f"llm_failed={failed} {time.time()-t0:.0f}s", flush=True)
                try:
                    _save_json(progress_path, {
                        "done": done, "total": len(items), "ok": ok,
                        "skip": skipped, "missing": missing, "llm_failed": failed,
                        "elapsed_s": round(time.time() - t0, 1),
                        "updated_at": now_iso()})
                except Exception:
                    pass
    print(f"[llm] done ok={ok} skip={skipped} missing={missing} llm_failed={failed} "
          f"in {time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------- stage 3: aggregate
def aggregate(urls, url_map, contexts, cache_dir, out_json):
    results = {}
    stats = Counter()
    for u in urls:
        key = url_key(u)
        d = os.path.join(cache_dir, key)
        meta_path = os.path.join(d, "meta.json")
        rule_path = os.path.join(d, "rule.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    r = json.load(f)
            except (OSError, ValueError):
                r = None
        elif os.path.exists(rule_path):
            try:
                with open(rule_path) as f:
                    p = json.load(f)
                rule, dom = p.get("rule") or {}, p.get("dom") or {}
            except (OSError, ValueError):
                rule, dom = {}, {}
            r = merge_result(rule, dom, None, [], contexts[u],
                             [rule.get("error") or "not_llm_processed"])
        else:
            r = merge_result({"url": u}, {"url": u}, None, [], contexts[u], ["not_processed"])
        results[u] = r
        stats["total"] += 1
        stats[r.get("ref_quality", "weak")] += 1
        if r.get("page_type") == "product":
            stats["product_pages"] += 1
        if r.get("images"):
            stats["with_images"] += 1
        if r.get("product", {}).get("price", {}).get("amount") is not None:
            stats["with_price"] += 1
        if r.get("product", {}).get("name"):
            stats["with_name"] += 1

    out = {
        "meta": {
            "generated_at": now_iso(),
            "source_csv": os.path.basename(PARSE_ARGS.pairs_csv),
            "extract_model": EXTRACT_MODEL,
            "vision_model": VISION_MODEL,
            "url_expiration_note": "page image URLs are the page's own URLs; availability may change",
            "stats": dict(stats),
            "llm_usage": {k: dict(v) for k, v in _USAGE.items()},
        },
        "url_map": url_map,
        "results": results,
    }
    _save_json(out_json, out)
    print(f"[aggregate] {len(results)} urls -> {out_json} | stats={dict(stats)}", flush=True)
    return out


# ---------------------------------------------------------------- revalidate images
def revalidate_images(out_json, workers=16):
    """对最终结果里的图片 URL 再做一次 HTTP 校验,剔除失效图并更新统计。"""
    with open(out_json) as f:
        data = json.load(f)
    res = data["results"]
    unique = {}
    for r in res.values():
        for im in r.get("images") or []:
            unique.setdefault(im["url"], None)

    def check(url):
        return url, _http_image_ok(url)[0]

    ok = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for u, good in ex.map(check, list(unique)):
            ok[u] = good
    # 失败项再补一轮,降低限流误杀
    retry = [u for u, good in ok.items() if not good]
    if retry:
        time.sleep(2)
        with ThreadPoolExecutor(max_workers=max(4, workers // 2)) as ex:
            for u, good in ex.map(check, retry):
                ok[u] = good

    dropped = 0
    for r in res.values():
        new = []
        for im in r.get("images") or []:
            if ok.get(im["url"], False):
                new.append(im)
            else:
                dropped += 1
        r["images"] = new
        for i, im in enumerate(new):
            im["position"] = i
            if i == 0:
                im["role"] = "main"
            elif im.get("role") == "main":
                im["role"] = "gallery"
        if r.get("ref_quality") == "strong" and not new:
            r["ref_quality"] = "weak"
            r.setdefault("warnings", []).append("images_invalidated")

    stats = Counter()
    for r in res.values():
        stats["total"] += 1
        stats[r.get("ref_quality", "weak")] += 1
        if r.get("page_type") == "product":
            stats["product_pages"] += 1
        if r.get("images"):
            stats["with_images"] += 1
        if (r.get("product") or {}).get("price", {}).get("amount") is not None:
            stats["with_price"] += 1
        if (r.get("product") or {}).get("name"):
            stats["with_name"] += 1
    data["meta"]["stats"] = dict(stats)
    data["meta"]["image_revalidation"] = {
        "checked_unique": len(unique), "dropped": dropped,
        "strong_demoted": sum(1 for r in res.values() if "images_invalidated" in (r.get("warnings") or [])),
    }
    _save_json(out_json, data)
    print(f"[revalidate] {len(unique)} unique urls checked, dropped={dropped}, stats={dict(stats)}",
          flush=True)


# ---------------------------------------------------------------- main
PARSE_ARGS = None


def main():
    global PARSE_ARGS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs-csv", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--stage", choices=["all", "render", "llm", "aggregate", "revalidate"], default="all")
    ap.add_argument("--revalidate-images", action="store_true", help="聚合后再校验一遍图片 URL")
    ap.add_argument("--revalidate-workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个唯一 URL(调试)")
    ap.add_argument("--sample", type=int, default=0, help="随机抽样 N 个 URL(调试)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--url", action="append", help="直接指定 URL(调试,可多次)")
    ap.add_argument("--render-workers", type=int, default=6)
    ap.add_argument("--llm-workers", type=int, default=6)
    ap.add_argument("--force", action="store_true", help="忽略缓存重跑")
    ap.add_argument("--retry-failed", action="store_true",
                    help="重试 rule.json 里 http_ok=false 的 URL（失败也会落盘，默认会被 skip）")
    ap.add_argument("--no-captions", action="store_true", help="跳过图片描述")
    ap.add_argument("--no-vision-fallback", action="store_true", help="关闭截图 VLM 兜底")
    args = ap.parse_args()
    PARSE_ARGS = args
    if LLM_BACKEND == "modelhub":
        print(f"[cfg] LLM backend=modelhub model={MODELHUB_MODEL} qps={MODELHUB_QPS} "
              f"ak_set={bool(MODELHUB_AK)}", flush=True)
    elif not TOAPIS_KEY:
        print("[WARN] TOAPIS_API_KEY not set; LLM stages will fall back to rule-only", flush=True)

    url_map, urls, contexts = collect_urls(args.pairs_csv, args.limit)
    if args.sample:
        random.seed(args.seed)
        urls = random.sample(urls, min(args.sample, len(urls)))
    if args.url:
        urls = [normalize_url(u) for u in args.url]
        # 直接指定 URL 时补最小 context
        for u in urls:
            contexts.setdefault(u, {"titles": [], "advertisers": [], "brands": [], "categories": []})
    print(f"[0] {len(urls)} unique normalized urls ({len(url_map)} raw url mappings)", flush=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    if args.stage in ("all", "render"):
        asyncio.run(run_render(urls, args.cache_dir, contexts, args.render_workers,
                               args.force, retry_failed=args.retry_failed))
    if args.stage in ("all", "llm"):
        run_llm(urls, contexts, args.cache_dir, args.llm_workers, args.force,
                not args.no_captions, not args.no_vision_fallback,
                retry_failed=args.retry_failed)
    if args.stage in ("all", "aggregate"):
        aggregate(urls, url_map, contexts, args.cache_dir, args.out_json)
    if args.stage == "revalidate" or (args.revalidate_images and args.stage in ("all", "aggregate")):
        revalidate_images(args.out_json, args.revalidate_workers)


if __name__ == "__main__":
    main()
