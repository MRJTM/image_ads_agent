#!/usr/bin/env python3
"""Training-set case sampler for GRPO.

Builds ``cases.json``-shaped case dicts from the *training* split:

  carousel_query/carousel_query_gen_train.json   cid -> {relevance: [query, ...]}
  carousel_info/carousel_image_urls.json         cid -> [creative image url, ...]
  carousel_info/carousels.json                   cid -> title / l1..l4 / external_url
  url_parse/url_parse_res.json                   landing page product + ref_quality
  url_parse_images/manifest.json                 landing image local_path + caption

Field names match ``image_gen_baseline/cases.json`` exactly, so
``policy.sample()`` / ``rollout`` / ``score_carousel.score_ctr()`` need no change.

The validation split (``image_gen_baseline/cases.json``, 100 cases) is excluded
explicitly and the builder aborts if the sampled training cases intersect it.

Outputs (cache):
  outputs/rl/_dataset_cache/train_cases.jsonl   one case per line
  outputs/rl/_dataset_cache/train_cases.json    {carousel_id: case} for --cases
  outputs/rl/_dataset_cache/train_meta.json     stats / provenance

Usage:
  python code/rl/dataset.py --stats
  python code/rl/dataset.py --build [--query-group 高相关] [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
DATA_ROOT = os.path.join(REPO_ROOT, "data", "carousel_reward",
                         "20261001_20261030_feed")
TRAIN_QUERY = os.path.join(DATA_ROOT, "carousel_query",
                           "carousel_query_gen_train.json")
CAROUSEL_IMAGES = os.path.join(DATA_ROOT, "carousel_info",
                               "carousel_image_urls.json")
CAROUSELS = os.path.join(DATA_ROOT, "carousel_info", "carousels.json")
URL_PARSE = os.path.join(DATA_ROOT, "url_parse", "url_parse_res.json")
URL_PARSE_MANIFEST = os.path.join(DATA_ROOT, "url_parse_images",
                                  "manifest.json")
VAL_CASES = os.path.join(DATA_ROOT, "image_gen_baseline", "cases.json")
IMG_BASE = os.path.join(DATA_ROOT, "image_gen_baseline")

CACHE_DIR = os.path.join(REPO_ROOT, "outputs", "rl", "_dataset_cache")
CACHE_JSONL = os.path.join(CACHE_DIR, "train_cases.jsonl")
CACHE_JSON = os.path.join(CACHE_DIR, "train_cases.json")
CACHE_META = os.path.join(CACHE_DIR, "train_meta.json")

# Same order as build_cases.py: prefer the highest-relevance group.
QUERY_GROUPS = ["高相关", "中相关", "低相关", "不相关"]
DEFAULT_QUERY_GROUP = "高相关"
MAX_REFS = 3
DEFAULT_SEED = 20261124

# Copied verbatim from code/image_gen/build_cases.py so the landing-page URL
# key matches url_parse_res / the 100-case validation set.
_DROP_PARAMS = {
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
        if kl in _DROP_PARAMS or kl.startswith("utm_"):
            continue
        if v.upper().startswith("__") and v.upper().endswith("__"):
            continue
        q.append((k, v))
    return urlunsplit((p.scheme or "https", p.netloc.lower(), p.path,
                       urlencode(q), ""))


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pick_query(buckets: dict, group: str):
    """First query of ``group`` (fixed per case), falling back down the list."""
    order = [group] + [g for g in QUERY_GROUPS if g != group]
    for g in order:
        queries = buckets.get(g) or []
        if queries:
            q = str(queries[0]).strip()
            if q:
                return q, g
    return None, None


def _build_refs(page: dict):
    refs = []
    for im in page.get("images") or []:
        if not im.get("ok") or not im.get("local_path"):
            continue
        local = im["local_path"]
        if not os.path.exists(os.path.join(REPO_ROOT, local)):
            continue
        refs.append({
            "idx": len(refs),
            "url": im.get("url"),
            "local_path": local,
            "role": im.get("role"),
            "caption": im.get("caption"),
            "ocr_text": im.get("ocr_text"),
            "alt": im.get("alt"),
        })
        if len(refs) >= MAX_REFS:
            break
    return refs


def build_case(cid: str, buckets: dict, car: dict, car_urls: list,
               res: dict, page: dict, query_group: str):
    query, label = pick_query(buckets, query_group)
    if not query:
        return None
    orig = car.get("external_url") or ""
    norm = normalize_url(orig)
    url = norm
    if res:
        url = res.get("url") or norm
    final_url = (res or {}).get("final_url") or (url or None)
    first_local = os.path.join(IMG_BASE, "images", cid, "carousel_0.jpg")
    car_images = [u for u in (car_urls or car.get("image_urls") or []) if u]
    return {
        "url": url,
        "original_url": orig,
        "final_url": final_url,
        "carousel_id": cid,
        "title": car.get("title"),
        "l1": car.get("l1_vertical_tag"),
        "l2": car.get("l2_vertical_tag") or "UNK",
        "l3": car.get("l3_vertical_tag"),
        "l4": car.get("l4_vertical_tag"),
        "query": query,
        "query_label": label,
        "ref_quality": (res or {}).get("ref_quality"),
        "product": (res or {}).get("product") or {},
        "reference_images": _build_refs(page),
        "carousel_images": car_images,
        "carousel_first_image": car_images[0] if car_images else None,
        "carousel_first_local_path": (
            os.path.relpath(first_local, REPO_ROOT)
            if os.path.isfile(first_local) else None),
    }


def _load_sources():
    t0 = time.time()
    train_q = load_json(TRAIN_QUERY)
    car_urls = load_json(CAROUSEL_IMAGES)
    cars = load_json(CAROUSELS)
    up = load_json(URL_PARSE)
    manifest = load_json(URL_PARSE_MANIFEST)
    val = load_json(VAL_CASES)
    print(f"[dataset] loaded sources in {time.time() - t0:.1f}s "
          f"train={len(train_q)} cars={len(cars)} urls={len(car_urls)} "
          f"url_parse={len(up.get('results') or {})} pages={len(manifest.get('pages') or {})} "
          f"val={len(val)}", flush=True)
    return train_q, car_urls, cars, up, manifest, val


def build_cases(query_group: str = DEFAULT_QUERY_GROUP,
                seed: int = DEFAULT_SEED, workers: int = 32,
                progress_every: int = 5000):
    train_q, car_urls, cars, up, manifest, val = _load_sources()
    results = up.get("results") or {}
    url_map = up.get("url_map") or {}
    pages = manifest.get("pages") or {}
    val_ids = {str(c.get("carousel_id")) for c in val.values()
               if isinstance(c, dict) and c.get("carousel_id")}

    cids = sorted(str(c) for c in train_q)
    # Explicit exclusion: never train on a validation cid.
    kept = [c for c in cids if c not in val_ids]
    excluded = len(cids) - len(kept)
    # Order only; query choice is the fixed first item of the group.
    random.Random(seed).shuffle(kept)

    def one(cid: str):
        buckets = train_q.get(cid) or {}
        car = cars.get(cid) or {}
        orig = car.get("external_url") or ""
        norm = normalize_url(orig)
        key = url_map.get(orig) or url_map.get(norm) or norm
        res = results.get(key)
        page = pages.get(key) or {}
        if not res:
            res = None
        return build_case(cid, buckets, car, car_urls.get(cid) or [],
                          res, page, query_group)

    t0 = time.time()
    out = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, case in enumerate(ex.map(one, kept), 1):
            if case is not None:
                out.append(case)
            if progress_every and i % progress_every == 0:
                print(f"[dataset] built {i}/{len(kept)} "
                      f"({time.time() - t0:.1f}s)", flush=True)
    print(f"[dataset] built {len(out)} cases from {len(cids)} train cids "
          f"in {time.time() - t0:.1f}s (excluded {excluded} val cids)",
          flush=True)

    build_ids = {c["carousel_id"] for c in out}
    overlap = build_ids & val_ids
    if overlap:
        raise SystemExit(
            f"[dataset] FATAL train/val carousel_id overlap: {sorted(overlap)[:10]}")
    return out, {
        "query_group": query_group,
        "seed": seed,
        "train_cids": len(cids),
        "val_cids": len(val_ids),
        "val_cids_excluded": excluded,
        "cases": len(out),
        "train_val_overlap": 0,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def stats(cases, meta) -> dict:
    group = Counter(c.get("query_label") for c in cases)
    refs = [len(c.get("reference_images") or []) for c in cases]
    car_urls = sum(1 for c in cases if c.get("carousel_images"))
    return {
        **meta,
        "with_carousel_image_urls": car_urls,
        "with_local_refs_ge1": sum(1 for n in refs if n >= 1),
        "with_local_refs_ge2": sum(1 for n in refs if n >= 2),
        "with_local_refs_ge3": sum(1 for n in refs if n >= 3),
        "no_local_refs": sum(1 for n in refs if n == 0),
        "query_group_dist": dict(group),
    }


def print_stats(st: dict) -> None:
    n = st["cases"] or 1
    print("\n=== train dataset stats ===")
    print(f"train cases (url+query pairs) : {st['cases']}")
    print(f"train cids in source          : {st['train_cids']}")
    print(f"carousel image urls available : {st['with_carousel_image_urls']} "
          f"({100.0 * st['with_carousel_image_urls'] / n:.1f}%)")
    print(f"local refs >=1                : {st['with_local_refs_ge1']} "
          f"({100.0 * st['with_local_refs_ge1'] / n:.1f}%)")
    print(f"local refs >=2                : {st['with_local_refs_ge2']} "
          f"({100.0 * st['with_local_refs_ge2'] / n:.1f}%)")
    print(f"no local refs                 : {st['no_local_refs']} "
          f"({100.0 * st['no_local_refs'] / n:.1f}%)")
    print(f"query group (selected)        : {st['query_group_dist']}")
    print(f"validation cids (blocked)     : {st['val_cids']} "
          f"(dropped from train: {st['val_cids_excluded']})")
    print(f"train/val overlap (asserted)  : {st['train_val_overlap']}")


def write_cache(cases, meta) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = CACHE_JSONL + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")
    os.replace(tmp, CACHE_JSONL)
    # planner.load_cases() reads a JSON dict/list; key by carousel_id so two
    # carousels sharing a landing-page URL never collide.
    tmp = CACHE_JSON + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({c["carousel_id"]: c for c in cases}, f, ensure_ascii=False)
    os.replace(tmp, CACHE_JSON)
    with open(CACHE_META + ".tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(CACHE_META + ".tmp", CACHE_META)
    print(f"[dataset] cache -> {CACHE_JSONL} + {CACHE_JSON}", flush=True)


def read_cache():
    with open(CACHE_JSONL, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    meta = load_json(CACHE_META) if os.path.exists(CACHE_META) else {}
    return cases, meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Build/sample training-set cases")
    ap.add_argument("--build", action="store_true", help="(re)build the cache")
    ap.add_argument("--stats", action="store_true", help="print dataset stats")
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    ap.add_argument("--query-group", default=DEFAULT_QUERY_GROUP,
                    choices=QUERY_GROUPS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    meta = load_json(CACHE_META) if os.path.exists(CACHE_META) else {}
    fresh = (os.path.exists(CACHE_JSONL)
             and meta.get("query_group") == args.query_group
             and int(meta.get("seed", -1)) == args.seed)

    if args.build or args.stats or not fresh:
        if fresh and not args.force:
            cases, meta = read_cache()
            print(f"[dataset] cache hit: {CACHE_JSONL} ({len(cases)} cases)",
                  flush=True)
        else:
            t0 = time.time()
            cases, meta = build_cases(args.query_group, args.seed, args.workers)
            st = stats(cases, meta)
            write_cache(cases, meta | st)
            print(f"[dataset] total build {time.time() - t0:.1f}s", flush=True)
    else:
        cases, meta = read_cache()

    st = stats(cases, meta)
    print_stats(st)
    if not (args.build or args.stats):
        print(f"\ncache: {CACHE_JSONL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())