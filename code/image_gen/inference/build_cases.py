#!/usr/bin/env python3
"""Build the 100-case image-generation comparison set.

Input:
  tmp/benchmark/20261001_20261030_feed/base_data/carousels.json
  tmp/benchmark/20261001_20261030_feed/feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/carousel_query_gen_res.json
  tmp/benchmark/20261001_20261030_feed/feature/20261105_url_parse_deepseek-v4.1-flash+gemini-3.6-flash/url_parse_res.json

Output:
  tmp/output/20261111_045200_image_gen_baseline_flux-gemini/
    cases.json              # keyed by normalized URL
    cases_meta.json         # sampling stats / category distribution
    deepseek_cache/*.json   # raw DeepSeek output per carousel
    images/<carousel_id>/   # 2 reference images + first carousel image

The URL mapping is the tricky part: carousels.json stores the raw external_url
(with ttclid / __CAMPAIGN_ID__ macros), while url_parse_res.json has:
  - url_map: original URL -> normalized URL
  - results: normalized URL -> parse result
We normalize with the same rules as webs/data-vis/app.py and try both mappings.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BASE = os.path.join(REPO_ROOT, "tmp/benchmark/20261001_20261030_feed")
OUT_DIR = os.path.join(REPO_ROOT, "tmp/output/20261111_045200_image_gen_baseline_flux-gemini")
CACHE_DIR = os.path.join(OUT_DIR, "deepseek_cache")
IMAGE_DIR = os.path.join(OUT_DIR, "images")

CAROUSELS_JSON = os.path.join(BASE, "base_data/carousels.json")
CAROUSEL_IMAGE_URLS = os.path.join(BASE, "base_data/carousel_image_urls.json")
VAL_JSON = os.path.join(BASE, "feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/carousel_query_gen_res.json")
URL_PARSE_JSON = os.path.join(BASE, "feature/20261105_url_parse_deepseek-v4.1-flash+gemini-3.6-flash/url_parse_res.json")

TOAPIS_BASE = os.environ.get("TOAPIS_BASE", "https://toapis.com/v1")
TOAPIS_KEY = os.environ.get("TOAPIS_API_KEY", "")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4.1-flash")

DROP_PARAMS = {
    "ttclid", "gclid", "fbclid", "msclkid", "__clickid__", "_fbp", "_ga",
    "campaign", "campaign_name", "ad_group", "ad_group_name", "ad", "ad_name",
    "creative", "creative_name", "network_click_id", "pixel", "ref",
    "tt_medium", "tt_content", "tt_term", "tt_source", "tt_campaign",
}


def normalize_url(u: str) -> str:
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


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def candidate_cases() -> list[dict]:
    cars = load_json(CAROUSELS_JSON)
    val = load_json(VAL_JSON)
    up = load_json(URL_PARSE_JSON)
    results = up.get("results") or {}
    url_map = up.get("url_map") or {}
    carousel_img_map = load_json(CAROUSEL_IMAGE_URLS) if os.path.exists(CAROUSEL_IMAGE_URLS) else {}

    out = []
    for cid, buckets in val.items():
        car = cars.get(cid) or {}
        orig = car.get("external_url") or ""
        norm = normalize_url(orig)
        mapped = url_map.get(orig) or url_map.get(norm) or norm
        res = results.get(mapped) or results.get(norm)
        if not res:
            continue
        prod = res.get("product") or {}
        imgs = [im for im in (res.get("images") or []) if im.get("url")]
        # Valid parse: strong, product name, >=2 usable images.
        if res.get("ref_quality") != "strong":
            continue
        if not prod.get("name"):
            continue
        if len(imgs) < 2:
            continue
        high = buckets.get("高相关") or []
        mid = buckets.get("中相关") or []
        if high:
            query, qlabel = high[0], "高相关"
        elif mid:
            query, qlabel = mid[0], "中相关"
        else:
            continue
        car_imgs = [u for u in (car.get("image_urls") or []) if u]
        if not car_imgs:
            car_imgs = [u for u in (carousel_img_map.get(cid) or []) if u]
        if not car_imgs:
            continue
        out.append({
            "carousel_id": cid,
            "original_url": orig,
            "url": mapped,
            "final_url": res.get("final_url"),
            "l1": car.get("l1_vertical_tag"),
            "l2": car.get("l2_vertical_tag") or "UNK",
            "l3": car.get("l3_vertical_tag"),
            "l4": car.get("l4_vertical_tag"),
            "title": car.get("title"),
            "query": query,
            "query_label": qlabel,
            "product": prod,
            "images": imgs,
            "carousel_images": car_imgs,
            "ref_quality": res.get("ref_quality"),
        })
    return out


def allocate(groups: dict[str, list], n: int, cap: int = 25) -> dict[str, int]:
    """Allocate n samples across groups with category diversity.

    Use sqrt(group size) instead of raw size so rare categories are not
    drowned by DTC / Local Services, then apply largest-remainder rounding.
    Every non-empty group gets at least 1, and no group exceeds `cap` or its
    available count.
    """
    import math

    cats = [c for c, items in groups.items() if items]
    alloc = {c: 1 for c in cats}
    remaining = n - len(cats)
    if remaining <= 0:
        return alloc
    weights = {c: math.sqrt(len(groups[c])) for c in cats}
    total_w = sum(weights.values())
    quotas = {c: remaining * weights[c] / total_w for c in cats}
    for c in cats:
        add = int(quotas[c])
        add = min(add, len(groups[c]) - alloc[c], cap - alloc[c])
        if add > 0:
            alloc[c] += add
            remaining -= add
    # Give leftovers to the largest fractional remainder that still has room.
    while remaining > 0:
        cand = [c for c in cats if alloc[c] < len(groups[c]) and alloc[c] < cap]
        if not cand:
            break
        cand.sort(key=lambda c: (-(quotas[c] - int(quotas[c])), -len(groups[c]), c))
        alloc[cand[0]] += 1
        remaining -= 1
    return alloc


def sample_cases(candidates: list[dict], n: int = 100, seed: int = 20261111):
    groups = defaultdict(list)
    for c in candidates:
        groups[c["l2"]].append(c)
    rng = random.Random(seed)
    for items in groups.values():
        rng.shuffle(items)
    alloc = allocate(groups, n)
    # If allocation cannot reach n (e.g., too few valid cases), fill from all.
    chosen = []
    for cat in sorted(alloc):
        chosen.extend(groups[cat][:alloc[cat]])
    if len(chosen) < n:
        used = {c["carousel_id"] for c in chosen}
        pool = [c for c in candidates if c["carousel_id"] not in used]
        rng.shuffle(pool)
        chosen.extend(pool[: n - len(chosen)])
    chosen = chosen[:n]
    chosen.sort(key=lambda c: (c["l2"], c["carousel_id"]))
    return chosen, dict(sorted(alloc.items()))


def _chat(messages: list[dict], retries: int = 3) -> str:
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(
                f"{TOAPIS_BASE}/chat/completions",
                headers={"Authorization": f"Bearer {TOAPIS_KEY}", "Content-Type": "application/json"},
                json={
                    "model": DEEPSEEK_MODEL,
                    "messages": messages,
                    "temperature": 0.2,
                    # DeepSeek-V4.1 spends ~1.5k tokens on reasoning before the
                    # JSON; 1200 truncated the content mid-object.
                    "max_tokens": 4000,
                    "response_format": {"type": "json_object"},
                },
                timeout=120,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"DeepSeek call failed: {last}")


SYSTEM = """You are a senior performance-marketing art director for TikTok ads.
You receive (1) a product/service record parsed from a landing page, (2) a user
search query, and (3) candidate images from the landing page with role, caption,
OCR text and alt text. Do two things:

(a) Choose exactly 2 images that best represent the product/service and are safe
    as visual references. Prefer: clear main product/service subject, role=main
    or gallery, no heavy text overlay, no unrelated people, no before/after
    medical claims. Return their indices in the candidate list.

(b) Write ONE self-contained English prompt for a 9:16 vertical TikTok ad image
    that promotes this product/service for this query. Requirements:
    - preserve product identity and the facts in the record; never invent a
      price, discount, certification, ingredient or claim;
    - show the product/service in a believable commercial scene, mobile-first,
      strong focal point, clean composition, good lighting;
    - if the record describes a service (not a physical product), show the
      service experience/location/people rather than a fake product;
    - include at most one short English text overlay (<= 4 words) and only if
      the product record directly supports it; otherwise use no text at all;
    - no watermarks, no logos that are not in the record, no long paragraphs.
    Return strict JSON only:
    {"ref_image_idxs":[i,j],"prompt":"...","overlay_text":null,
     "negative_prompt":"...","reason":"..."}"""


def build_user_prompt(case: dict) -> str:
    imgs = []
    for i, im in enumerate(case["images"]):
        imgs.append({
            "idx": i,
            "role": im.get("role"),
            "caption": (im.get("caption") or "")[:300],
            "ocr_text": (im.get("ocr_text") or "")[:200],
            "alt": (im.get("alt") or "")[:200],
            "width": im.get("width"),
            "height": im.get("height"),
        })
    payload = {
        "product": case["product"],
        "query": case["query"],
        "query_relevance": case["query_label"],
        "ad_title": case.get("title"),
        "category": " > ".join(x for x in (case.get("l1"), case.get("l2"), case.get("l3"), case.get("l4")) if x),
        "candidate_images": imgs,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def parse_deepseek(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def fallback_result(case: dict) -> dict:
    """Heuristic fallback if DeepSeek fails or returns invalid indices."""
    imgs = case["images"]
    order = sorted(range(len(imgs)), key=lambda i: (
        0 if imgs[i].get("role") == "main" else 1 if imgs[i].get("role") == "gallery" else 2,
        i,
    ))
    idxs = order[:2] if len(order) >= 2 else order + order[:1]
    prod = case["product"]
    name = prod.get("name") or "the product"
    desc = (prod.get("description") or "").strip()
    prompt = (
        "9:16 vertical TikTok ad image, commercial product photography. "
        f"Hero shot of {name}. {desc} "
        "Clean modern background, soft studio lighting, strong focal point, "
        "mobile-first composition, high detail, photorealistic, no text, no watermark."
    )
    return {
        "ref_image_idxs": idxs,
        "prompt": prompt,
        "overlay_text": None,
        "negative_prompt": "blurry, low quality, distorted product, extra limbs, garbled text, watermark, fake logo",
        "reason": "heuristic fallback",
    }


def validate_result(case: dict, raw: dict) -> dict:
    n = len(case["images"])
    idxs = raw.get("ref_image_idxs")
    if not isinstance(idxs, list) or len(idxs) != 2:
        return fallback_result(case)
    try:
        idxs = [int(x) for x in idxs]
    except (TypeError, ValueError):
        return fallback_result(case)
    if len(set(idxs)) != 2 or any(i < 0 or i >= n for i in idxs):
        return fallback_result(case)
    prompt = raw.get("prompt")
    if not isinstance(prompt, str) or len(prompt.strip()) < 20:
        return fallback_result(case)
    prompt = prompt.strip()
    if "9:16" not in prompt and "vertical" not in prompt.lower():
        prompt = "9:16 vertical TikTok ad image. " + prompt
    overlay = raw.get("overlay_text")
    if overlay is not None and (not isinstance(overlay, str) or len(overlay) > 40):
        overlay = None
    return {
        "ref_image_idxs": idxs,
        "prompt": prompt,
        "overlay_text": overlay or None,
        "negative_prompt": raw.get("negative_prompt") or "blurry, low quality, distorted product, extra limbs, garbled text, watermark, fake logo",
        "reason": (raw.get("reason") or "")[:800],
    }


def run_deepseek(case: dict) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": build_user_prompt(case)},
    ]
    cache_path = os.path.join(CACHE_DIR, f"{case['carousel_id']}.json")
    if os.path.exists(cache_path):
        try:
            cached = load_json(cache_path)
            return validate_result(case, cached)
        except (OSError, ValueError):
            pass
    raw_text = _chat(messages)
    raw = parse_deepseek(raw_text)
    result = validate_result(case, raw)
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cache_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)
    os.replace(cache_path + ".tmp", cache_path)
    return result


def _download(url: str, path: str) -> bool:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }
    try:
        r = requests.get(url, headers=headers, timeout=(8, 45), allow_redirects=True)
        if r.status_code != 200 or not r.content:
            return False
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(r.content)
        os.replace(tmp, path)
        return True
    except requests.RequestException:
        return False


def build_case(case: dict, result: dict, do_download: bool = True) -> dict:
    cid = case["carousel_id"]
    cdir = os.path.join(IMAGE_DIR, cid)
    refs = []
    for j, idx in enumerate(result["ref_image_idxs"]):
        im = case["images"][idx]
        local = os.path.join(cdir, f"ref_{j}.jpg")
        ok = _download(im["url"], local) if do_download else False
        refs.append({
            "idx": idx,
            "url": im.get("url"),
            "local_path": os.path.relpath(local, REPO_ROOT) if ok else None,
            "role": im.get("role"),
            "caption": im.get("caption"),
            "ocr_text": im.get("ocr_text"),
            "alt": im.get("alt"),
        })
    first_url = case["carousel_images"][0]
    first_local = os.path.join(cdir, "carousel_0.jpg")
    first_ok = _download(first_url, first_local) if do_download else False
    return {
        "url": case["url"],
        "original_url": case["original_url"],
        "final_url": case.get("final_url"),
        "carousel_id": cid,
        "title": case.get("title"),
        "l1": case.get("l1"),
        "l2": case.get("l2"),
        "l3": case.get("l3"),
        "l4": case.get("l4"),
        "query": case["query"],
        "query_label": case["query_label"],
        "ref_quality": case.get("ref_quality"),
        "product": case["product"],
        "reference_images": refs,
        "carousel_images": case["carousel_images"],
        "carousel_first_image": first_url,
        "carousel_first_local_path": os.path.relpath(first_local, REPO_ROOT) if first_ok else None,
        "prompt": result["prompt"],
        "overlay_text": result.get("overlay_text"),
        "negative_prompt": result.get("negative_prompt"),
        "deepseek_reason": result.get("reason"),
        "deepseek_model": DEEPSEEK_MODEL,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="only process first N (debug)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--seed", type=int, default=20261111)
    args = ap.parse_args()

    if not TOAPIS_KEY:
        sys.exit("TOAPIS_API_KEY is not set")
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)

    candidates = candidate_cases()
    print(f"valid candidates: {len(candidates)}")
    chosen, alloc = sample_cases(candidates, n=args.n, seed=args.seed)
    print("category allocation:", json.dumps(alloc, ensure_ascii=False))
    if args.limit:
        chosen = chosen[: args.limit]
        print(f"limited to {len(chosen)} cases")

    results = {}
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_deepseek, c): c for c in chosen}
        for i, fut in enumerate(as_completed(futs), 1):
            c = futs[fut]
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                errors.append({"carousel_id": c["carousel_id"], "error": repr(e)[:300]})
                r = fallback_result(c)
            results[c["carousel_id"]] = (c, r)
            print(f"[{i}/{len(chosen)}] {c['carousel_id']} {c['l2']} refs={r['ref_image_idxs']}")

    cases = {}
    for cid, (c, r) in results.items():
        item = build_case(c, r, do_download=not args.no_download)
        cases[item["url"]] = item

    out_path = os.path.join(OUT_DIR, "cases.json")
    with open(out_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
    os.replace(out_path + ".tmp", out_path)

    dist = Counter(v["l2"] for v in cases.values())
    meta = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n": len(cases),
        "seed": args.seed,
        "deepseek_model": DEEPSEEK_MODEL,
        "allocation": alloc,
        "actual_l2_distribution": dict(sorted(dist.items())),
        "download_errors": sum(1 for v in cases.values() if not any(r["local_path"] for r in v["reference_images"])),
        "errors": errors,
    }
    with open(os.path.join(OUT_DIR, "cases_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"wrote {out_path} ({len(cases)} cases)")
    print("actual l2 distribution:", dict(sorted(dist.items())))


if __name__ == "__main__":
    main()
