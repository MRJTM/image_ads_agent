#!/usr/bin/env python3
"""Back up all product/page images referenced by url_parse_res.json.

Output:
  tmp/benchmark/carousel_reward/20261001_20261030_feed/url_parse_images/
    files/<xx>/<sha1(image_url)>.<ext>   # deduplicated image blobs
    manifest.json                        # page -> images + local paths + metadata
    downloads.jsonl                      # resumable per-image download log
    README.md

The downloader mimics webs/data-vis/app.py:
  - browser UA
  - Referer = page final_url (many CDNs require it)
  - 3 attempts; fall back to no Referer on 403
  - content-type decides extension
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlsplit

import requests

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(REPO_ROOT, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
URL_PARSE_JSON = os.path.join(BASE, "url_parse/url_parse_res.json")
OUT_DIR = os.path.join(BASE, "url_parse_images")
FILES_DIR = os.path.join(OUT_DIR, "files")
MANIFEST = os.path.join(OUT_DIR, "manifest.json")
STATE = os.path.join(OUT_DIR, "downloads.jsonl")

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
ACCEPT = "image/avif,image/webp,image/apng,image/*,*/*;q=0.8"
EXT_BY_TYPE = {
    "image/jpeg": ".jpg", "image/jpg": ".jpg", "image/png": ".png",
    "image/webp": ".webp", "image/gif": ".gif", "image/avif": ".avif",
    "image/svg+xml": ".svg", "image/bmp": ".bmp",
}
_lock = threading.Lock()
_seen = {}
_seen_lock = threading.Lock()


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def load_state() -> dict:
    """image_url -> {ok, local_path, content_type, bytes, error}"""
    out = {}
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("image_url"):
                    out[r["image_url"]] = r
    return out


def append_state(rec: dict) -> None:
    with _lock:
        with open(STATE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def download_one(image_url: str, referer: str, timeout: int) -> dict:
    """Download one image; returns a state record."""
    key = sha1(image_url)
    stem = os.path.join(FILES_DIR, key[:2], key)
    headers = {"User-Agent": UA, "Accept": ACCEPT}
    if referer:
        headers["Referer"] = referer
    last = None
    for attempt in range(3):
        try:
            h = dict(headers)
            if attempt == 2:
                h.pop("Referer", None)  # some CDNs reject a wrong referer
            r = requests.get(image_url, headers=h, timeout=(8, timeout),
                             allow_redirects=True, stream=True)
            if r.status_code != 200:
                last = f"HTTP {r.status_code}"
                r.close()
                time.sleep(0.5 * (attempt + 1))
                continue
            ctype = (r.headers.get("content-type") or "").split(";")[0].strip().lower()
            ext = EXT_BY_TYPE.get(ctype, ".jpg")
            local = stem + ext
            os.makedirs(os.path.dirname(local), exist_ok=True)
            tmp = local + ".part"
            n = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(65536):
                    if not chunk:
                        continue
                    f.write(chunk)
                    n += len(chunk)
            r.close()
            if n < 200:
                os.remove(tmp)
                last = f"too small ({n} bytes)"
                continue
            os.replace(tmp, local)
            return {
                "image_url": image_url, "ok": True, "local_path": os.path.relpath(local, REPO_ROOT),
                "content_type": ctype or "application/octet-stream", "bytes": n, "error": None,
            }
        except requests.RequestException as e:
            last = repr(e)[:200]
            time.sleep(0.5 * (attempt + 1))
    return {"image_url": image_url, "ok": False, "local_path": None,
            "content_type": None, "bytes": 0, "error": last}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only first N pages (debug)")
    ap.add_argument("--timeout", type=int, default=45)
    args = ap.parse_args()

    os.makedirs(FILES_DIR, exist_ok=True)
    data = json.load(open(URL_PARSE_JSON, encoding="utf-8"))
    results = data.get("results") or {}
    pages = list(results.items())
    if args.limit:
        pages = pages[: args.limit]

    state = load_state()
    tasks = []  # (page_url, referer, image_url)
    seen_urls = set()
    for page_url, r in pages:
        ref = r.get("final_url") or page_url
        for im in (r.get("images") or []):
            u = im.get("url")
            if not u or not u.startswith(("http://", "https://")):
                continue
            if u in seen_urls:
                continue
            seen_urls.add(u)
            tasks.append((page_url, ref, u))

    todo = [t for t in tasks if not (state.get(t[2], {}).get("ok"))]
    print(f"pages={len(pages)} unique_images={len(tasks)} cached_ok={len(tasks)-len(todo)} todo={len(todo)}", flush=True)

    done = 0
    ok = 0
    failed = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, u, ref, args.timeout): (page, ref, u) for page, ref, u in todo}
        for fut in as_completed(futs):
            page, ref, u = futs[fut]
            rec = fut.result()
            append_state(rec)
            state[u] = rec
            done += 1
            if rec["ok"]:
                ok += 1
            else:
                failed += 1
            if done % 200 == 0 or done == len(todo):
                print(f"[{done}/{len(todo)}] ok={ok} failed={failed} elapsed={int(time.time()-t0)}s", flush=True)

    # Build manifest with page -> images mapping.
    pages_out = {}
    total_imgs = 0
    ok_imgs = 0
    for page_url, r in results.items():
        items = []
        for im in (r.get("images") or []):
            u = im.get("url")
            if not u:
                continue
            rec = state.get(u) or {}
            items.append({
                "url": u,
                "local_path": rec.get("local_path"),
                "ok": bool(rec.get("ok")),
                "role": im.get("role"),
                "position": im.get("position"),
                "alt": im.get("alt"),
                "caption": im.get("caption"),
                "ocr_text": im.get("ocr_text"),
                "width": im.get("width"), "height": im.get("height"),
                "source": im.get("source"),
                "content_type": rec.get("content_type"),
                "bytes": rec.get("bytes"),
                "error": rec.get("error"),
            })
            total_imgs += 1
            ok_imgs += 1 if rec.get("ok") else 0
        pages_out[page_url] = {"final_url": r.get("final_url"), "images": items}

    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": os.path.relpath(URL_PARSE_JSON, REPO_ROOT),
        "stats": {
            "pages": len(results),
            "image_refs": total_imgs,
            "unique_images": len(tasks),
            "ok": ok_imgs,
            "failed": total_imgs - ok_imgs,
        },
        "pages": pages_out,
    }
    tmp = MANIFEST + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(tmp, MANIFEST)
    print(f"wrote {MANIFEST}: pages={len(pages_out)} image_refs={total_imgs} ok={ok_imgs} failed={total_imgs-ok_imgs}", flush=True)


if __name__ == "__main__":
    main()
