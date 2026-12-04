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

URL/product-disjoint holdout (P1-1, 2026-12-01):
  The 100 validation cases share landing-page URLs / titles / product names
  with ~3.5k training cases (only carousel_id was disjoint).  ``--build-holdout``
  groups the validation cases by normalised URL + title + product name
  (union-find), keeps one case per group as the holdout val, and writes a NEW
  training file without any case that shares a URL / title / product with the
  validation groups.  The old cache is left untouched.  ``assert_no_leak``
  enforces zero URL and title (and product) overlap and is run on the output;
  ``--check-leak TRAIN VAL`` re-checks any pair of files.

  tmp/benchmark/carousel_reward/20261001_20261030_feed/rl_holdout/
    val_holdout_cases.json        {carousel_id: case}   -> RL_VAL_CASES_FILE
    train_cases_noleak.json       {carousel_id: case}   -> CASES_FILE
    holdout_meta.json             sizes / removals / group ids

Usage:
  python code/rl/dataset.py --stats
  python code/rl/dataset.py --build [--query-group 高相关] [--force]
  python code/rl/dataset.py --build-holdout
  python code/rl/dataset.py --check-leak TRAIN.json VAL.json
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
DATA_ROOT = os.path.join(REPO_ROOT, "tmp", "benchmark", "carousel_reward",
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

HOLDOUT_DIR = os.path.join(DATA_ROOT, "rl_holdout")
HOLDOUT_VAL = os.path.join(HOLDOUT_DIR, "val_holdout_cases.json")
HOLDOUT_TRAIN = os.path.join(HOLDOUT_DIR, "train_cases_noleak.json")
HOLDOUT_META = os.path.join(HOLDOUT_DIR, "holdout_meta.json")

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


# ---------------------------------------------------------------------------
# URL / title / product leak control (P1-1)
# ---------------------------------------------------------------------------

LEAK_KINDS = ("url", "title", "product")


def _norm_text(t) -> str:
    return " ".join(str(t or "").casefold().split())


def leak_keys(case: dict) -> dict:
    """Identity keys of a case: normalised URLs (url/original/final), title,
    product name.  Two cases sharing any key show the policy the same
    landing page / product, so they must not straddle train and val."""
    urls = set()
    for k in ("url", "original_url", "final_url"):
        u = normalize_url(case.get(k) or "")
        if u:
            urls.add(u)
    prod = case.get("product") or {}
    pname = _norm_text(prod.get("name") if isinstance(prod, dict) else "")
    title = _norm_text(case.get("title"))
    return {"url": urls,
            "title": {title} if title else set(),
            "product": {pname} if pname else set()}


def _key_index(cases) -> dict:
    idx = {k: set() for k in LEAK_KINDS}
    for c in cases:
        for k, v in leak_keys(c).items():
            idx[k] |= v
    return idx


def leak_overlap(train_cases, val_cases) -> dict:
    """{kind: n_train_cases_sharing_that_kind_with_val} plus cid overlap."""
    vidx = _key_index(val_cases)
    vcids = {str(c.get("carousel_id")) for c in val_cases}
    out = {k: 0 for k in LEAK_KINDS}
    out["carousel_id"] = 0
    for c in train_cases:
        keys = leak_keys(c)
        for k in LEAK_KINDS:
            if keys[k] & vidx[k]:
                out[k] += 1
        if str(c.get("carousel_id")) in vcids:
            out["carousel_id"] += 1
    return out


def assert_no_leak(train_cases, val_cases,
                   kinds=("carousel_id",) + LEAK_KINDS) -> dict:
    """Abort unless train and val share no carousel_id / URL / title /
    product name.  Returns the (all-zero) overlap dict."""
    train_cases = list(train_cases)
    val_cases = list(val_cases)
    ov = leak_overlap(train_cases, val_cases)
    bad = {k: ov[k] for k in kinds if ov.get(k)}
    if bad:
        raise SystemExit(f"[dataset] FATAL train/val leak "
                         f"(train cases sharing key with val): {bad}")
    return ov


def _rows(data):
    return list(data.values()) if isinstance(data, dict) else list(data)


def group_cases(cases) -> list:
    """Union-find over carousel_id + leak keys; returns a group id per case
    (index into ``cases``), the smallest case index in that group."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb, key=str)] = min(ra, rb, key=str)

    for i, c in enumerate(cases):
        node = ("i", i)
        find(node)
        for k, vals in leak_keys(c).items():
            for v in vals:
                union(node, (k, v))
    roots = [find(("i", i)) for i in range(len(cases))]
    first = {}
    for i, r in enumerate(roots):
        first.setdefault(r, i)
    return [first[r] for r in roots]


def build_holdout(val_src: str = VAL_CASES, train_src: str = CACHE_JSON,
                  out_dir: str = HOLDOUT_DIR) -> dict:
    """One val case per URL/title/product group + leak-free train file."""
    val_all = _rows(load_json(val_src))
    train_all = _rows(load_json(train_src))
    gids = group_cases(val_all)
    holdout, seen = [], set()
    for c, g in zip(val_all, gids):      # file order -> first case per group
        if g not in seen:
            seen.add(g)
            holdout.append(c)
    # Block on ALL validation cases (incl. the group duplicates we dropped).
    vidx = _key_index(val_all)
    vcids = {str(c.get("carousel_id")) for c in val_all}
    removed = Counter()
    kept = []
    for c in train_all:
        keys = leak_keys(c)
        hit = [k for k in LEAK_KINDS if keys[k] & vidx[k]]
        if str(c.get("carousel_id")) in vcids:
            hit.append("carousel_id")
        if hit:
            removed["any"] += 1
            for k in hit:
                removed[k] += 1
        else:
            kept.append(c)
    ov_val = assert_no_leak(kept, val_all)
    ov_hold = assert_no_leak(kept, holdout)
    os.makedirs(out_dir, exist_ok=True)
    paths = {"val": os.path.join(out_dir, os.path.basename(HOLDOUT_VAL)),
             "train": os.path.join(out_dir, os.path.basename(HOLDOUT_TRAIN)),
             "meta": os.path.join(out_dir, os.path.basename(HOLDOUT_META))}
    for key, obj in (("val", holdout), ("train", kept)):
        tmp = paths[key] + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({str(c["carousel_id"]): c for c in obj}, f,
                      ensure_ascii=False)
        os.replace(tmp, paths[key])
    meta = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "val_src": os.path.relpath(val_src, REPO_ROOT),
        "train_src": os.path.relpath(train_src, REPO_ROOT),
        "val_src_cases": len(val_all),
        "val_groups": len(seen),
        "holdout_cases": len(holdout),
        "holdout_cids": [str(c["carousel_id"]) for c in holdout],
        "dropped_val_group_duplicates": [
            str(c["carousel_id"]) for c, g in zip(val_all, gids)
            if str(c["carousel_id"]) not in
            {str(h["carousel_id"]) for h in holdout}],
        "train_src_cases": len(train_all),
        "train_cases": len(kept),
        "train_removed": dict(removed),
        "overlap_after_vs_val_all": ov_val,
        "overlap_after_vs_holdout": ov_hold,
        "key_rule": "normalize_url(url|original_url|final_url); casefold+"
                    "whitespace-collapsed title and product.name",
        "holdout_l1": dict(Counter(c.get("l1") for c in holdout)),
        "train_l1": dict(Counter(c.get("l1") for c in kept)),
    }
    with open(paths["meta"], "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[dataset] holdout {len(holdout)} cases ({len(seen)} groups from "
          f"{len(val_all)}) -> {paths['val']}", flush=True)
    print(f"[dataset] train {len(kept)}/{len(train_all)} kept, removed "
          f"{dict(removed)} -> {paths['train']}", flush=True)
    print(f"[dataset] overlap after (train vs val/holdout): {ov_val} / "
          f"{ov_hold}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Build/sample training-set cases")
    ap.add_argument("--build", action="store_true", help="(re)build the cache")
    ap.add_argument("--stats", action="store_true", help="print dataset stats")
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    ap.add_argument("--query-group", default=DEFAULT_QUERY_GROUP,
                    choices=QUERY_GROUPS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--build-holdout", action="store_true",
                    help="write URL/title/product-disjoint holdout val + "
                         "leak-free train file under tmp/benchmark/.../rl_holdout/")
    ap.add_argument("--holdout-val-src", default=VAL_CASES)
    ap.add_argument("--holdout-train-src", default=CACHE_JSON)
    ap.add_argument("--holdout-out", default=HOLDOUT_DIR)
    ap.add_argument("--check-leak", nargs=2, metavar=("TRAIN", "VAL"),
                    help="assert zero cid/URL/title/product overlap")
    args = ap.parse_args()

    if args.check_leak:
        tr, va = (_rows(load_json(p)) for p in args.check_leak)
        ov = assert_no_leak(tr, va)
        print(f"[dataset] no leak: train={len(tr)} val={len(va)} overlap={ov}")
        return 0
    if args.build_holdout:
        build_holdout(args.holdout_val_src, args.holdout_train_src,
                      args.holdout_out)
        return 0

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