#!/usr/bin/env python3
"""aweme_item_id -> image URIs -> signed URLs -> HTTP check, for every carousel in feed_pairs_all_v2.csv.

Same outputs/format as the old window's carousel_info/ (produced there by code/data_process/fetch_carousel_image_urls.py):
  carousel_info/carousel_image_urls.json            {id: [url,...]} only carousels whose EVERY image URL is valid
  carousel_info/carousel_image_urls.json.uris.json  {id: [ImageUri,...]} (unsigned, stable; re-sign later)
  carousel_info/carousel_image_urls.json.raw.json   {id: [url,...]} resolved, before HTTP check
  carousel_info/carousel_image_urls.json.valid.json {id: [url,...]} passing HTTP check (200/206 + image/*)
  carousel_info/carousel_image_urls.json.status.json  NEW: {id: status} with status in
        ok | compliance_denied | not_found | no_image_post | rpc_error | url_unresolved | http_invalid
  feed_pairs_all_v2_with_img_url.csv  = feed_pairs_all_v2.csv + image_urls_a/b, only pairs with both sides valid

RPC (Feishu doc 4.1 / skill carousel-item-image-urls):
  ies.item.info GetItem  target sd://ies.item.info?idc=my2&cluster=online (ttheader); content.image_post.Images[].ImageUri
  ad.lego.core MGetImageUrlByUri  idc=my2, UseInternal=False, UriExpirationByHour=24*180
Batch GetItem is rejected as a whole when one id hits the compliance gateway -> per-id fallback; compliance
rejections are never retried. Resume-safe: ids with a terminal status are skipped on rerun; rpc_error ids are retried.

usage: nice -n 19 python3 code/data_process/feed_pull/fetch_urls.py --data-dir tmp/benchmark/carousel_reward/<dir> [--limit-ids N]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fetch_carousel_image_urls as FC  # noqa: E402  (check_url, join_csv; importing has no side effects)
import fetch_image_urls as F  # noqa: E402  (_get_item_client, _get_lego_client, my2 targets)
from overpass_ies_item_info.euler_gen.cpputil.service_rpc_idl.ugc.item_info_service_thrift import IdListRequest  # noqa: E402

# HTTP check: reuse one requests.Session per thread. The old check_url calls requests.get per URL, i.e. a new TLS
# connection + CA-bundle load each time; under nice 19 on a loaded devbox that CPU work dominated (1.8 ids/s).
import requests as _requests  # noqa: E402


class _ThreadSessions:
    _local = threading.local()

    def get(self, *args, **kw):
        sess = getattr(self._local, "s", None)
        if sess is None:
            sess = self._local.s = _requests.Session()
            adapter = _requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
            sess.mount("https://", adapter)
        return sess.get(*args, **kw)


FC.requests = _ThreadSessions()


def _check_url_pooled(url):
    """Same verdict rules as FC.check_url (200/206 + image/*, 403/404/410 permanent, 3 attempts) but a small ranged,
    non-streamed GET so the keep-alive connection returns to the per-thread pool (no TLS/CA reload per URL)."""
    for attempt in range(FC.HTTP_ATTEMPTS):
        try:
            r = FC.requests.get(url, timeout=20, headers={"Range": "bytes=0-255"})
            ct = (r.headers.get("content-type") or "").lower()
            if r.status_code in (200, 206) and ct.startswith("image/"):
                return True, "ok"
            if r.status_code in (403, 404, 410):
                return False, f"http_{r.status_code}"
        except Exception:  # noqa: BLE001
            pass
        if attempt < FC.HTTP_ATTEMPTS - 1:
            time.sleep(0.3 * (attempt + 1))
    return False, "err"


FC.check_url = _check_url_pooled

URL_HOURS = 24 * 180
BATCH = 50
RETRIES = 3
TERMINAL = {"ok", "compliance_denied", "not_found", "no_image_post"}


def _is_compliance(e):
    return "compliance" in str(e).lower()


def get_items(chunk):
    """-> ({id: content_dict}, {id: status}) for a chunk of int ids."""
    items, status = {}, {}

    def once(ids):
        ret = F._get_item_client().GetItem(IdListRequest(Ids=ids))
        if ret.BaseResp.StatusCode != 0:
            raise RuntimeError(f"GetItem StatusCode={ret.BaseResp.StatusCode} {ret.BaseResp.StatusMessage}")
        out = {}
        for it in ret.Items or []:
            if it.Content:
                try:
                    out[it.Id] = json.loads(it.Content)
                except ValueError:
                    pass
        return out

    def try_ids(ids):
        for attempt in range(RETRIES):
            try:
                return once(ids), None
            except Exception as e:  # noqa: BLE001
                if _is_compliance(e):
                    return None, "compliance"
                if attempt == RETRIES - 1:
                    return None, str(e)[:200]
                time.sleep(1.0 * (attempt + 1))

    got, err = try_ids(chunk)
    if got is not None:
        items.update(got)
    elif err == "compliance" and len(chunk) > 1:
        for i in chunk:
            g, e = try_ids([i])
            if g is not None:
                items.update(g)
            else:
                status[i] = "compliance_denied" if e == "compliance" else "rpc_error"
            time.sleep(0.02)
    else:
        for i in chunk:
            status[i] = "compliance_denied" if err == "compliance" else "rpc_error"
    for i in chunk:
        if i in status:
            continue
        if i not in items:
            status[i] = "not_found"
    return items, status


def uris_of(content):
    try:
        ip = json.loads(content.get("image_post") or "{}")
    except (TypeError, ValueError):
        return []
    return [im["ImageUri"] for im in (ip.get("Images") or []) if im.get("ImageUri")]


def mget(uris):
    for attempt in range(RETRIES):
        try:
            code, msg, resp = F._get_lego_client().MGetImageUrlByUri(
                Uris=uris, UseInternal=False, UriExpirationByHour=URL_HOURS, need_resp2json=True)
            if code == 0 and resp:
                m = resp.get("UriToUrlMap") or {}
                return {u: m[u] for u in uris if m.get(u)}
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.0 * (attempt + 1))
    return {}


def save(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--rpc-workers", type=int, default=4)
    ap.add_argument("--http-workers", type=int, default=8)
    ap.add_argument("--limit-ids", type=int, default=0)
    ap.add_argument("--skip-http", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    pairs_csv = os.path.join(a.data_dir, "feed_pairs_all_v2.csv")
    info = os.path.join(a.data_dir, "carousel_info")
    os.makedirs(info, exist_ok=True)
    base = os.path.join(info, "carousel_image_urls.json")
    p_uris, p_raw, p_valid, p_status = (base + s for s in (".uris.json", ".raw.json", ".valid.json", ".status.json"))

    ids, seen = [], set()
    with open(pairs_csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for s in ("aweme_a", "aweme_b"):
                v = r[s].strip()
                if v not in seen:
                    seen.add(v)
                    ids.append(v)
    if a.limit_ids:
        ids = ids[:a.limit_ids]
    uris, raw, status = load(p_uris), load(p_raw), load(p_status)
    todo = [i for i in ids if status.get(i) not in TERMINAL]
    print(f"[A] {len(ids)} carousels, todo {len(todo)} (resume: {len(ids) - len(todo)} done)", flush=True)
    # ids being (re)fetched must also be re-validated: drop their cached HTTP result (CDN 5xx are often transient)
    old_valid = load(p_valid)
    if old_valid:
        for i in todo:
            old_valid.pop(i, None)
        save(p_valid, old_valid)

    lock = threading.Lock()
    timing = collections.Counter()

    def work(chunk):
        ts = time.time()
        items, st = get_items([int(i) for i in chunk])
        t_item = time.time() - ts
        u_by = {}
        for i in chunk:
            ii = int(i)
            if ii in st:
                continue
            us = uris_of(items[ii])
            if not us:
                st[ii] = "no_image_post"
            u_by[i] = us
        ts = time.time()
        allu = list(dict.fromkeys(u for us in u_by.values() for u in us))
        m = mget(allu) if allu else {}
        t_lego = time.time() - ts
        with lock:
            timing["getitem_s"] += t_item
            timing["lego_s"] += t_lego
            for i in chunk:
                ii = int(i)
                if ii in st:
                    status[i] = st[ii]
                    uris[i], raw[i] = [], []
                    continue
                uris[i] = u_by[i]
                raw[i] = [m[u] for u in u_by[i] if u in m]
                status[i] = "ok" if len(raw[i]) == len(u_by[i]) else "url_unresolved"
                # url_unresolved is retried on the next run (not terminal)

    chunks = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    with ThreadPoolExecutor(max_workers=a.rpc_workers) as ex:
        for n, _ in enumerate(ex.map(work, chunks)):
            if n % 20 == 0 or n == len(chunks) - 1:
                with lock:
                    save(p_uris, uris), save(p_raw, raw), save(p_status, status)
                print(f"[A] {min((n + 1) * BATCH, len(todo))}/{len(todo)} "
                      f"{dict(collections.Counter(status.get(i) for i in ids))} {time.time() - t0:.0f}s", flush=True)
    t_rpc = time.time() - t0

    # HTTP validation (reuse the old script's check: 200/206 + image/*, 3 attempts, 403/404/410 permanent)
    t1 = time.time()
    if a.skip_http:
        valid = {i: raw.get(i, []) for i in ids}
    else:
        valid = FC.validate_all({i: raw.get(i, []) for i in ids if status.get(i) == "ok"}, p_valid,
                                workers=a.http_workers)
    t_http = time.time() - t1
    out = {}
    for i in ids:
        if status.get(i) != "ok":
            continue
        if uris.get(i) and len(valid.get(i, [])) == len(uris[i]):
            out[i] = valid[i]
        else:
            status[i] = "http_invalid"
    save(p_status, status)
    save(base, out)
    total, kept = FC.join_csv(pairs_csv, out, os.path.join(a.data_dir, "feed_pairs_all_v2_with_img_url.csv"))
    summ = {"carousels": len(ids), "status": dict(collections.Counter(status.get(i, "missing") for i in ids)),
            "fully_valid_carousels": len(out), "valid_urls": sum(len(v) for v in out.values()),
            "pairs_total": total, "pairs_with_both_images": kept,
            "secs": {"rpc": round(t_rpc, 1), "http": round(t_http, 1), **{k: round(v, 1) for k, v in timing.items()}},
            "url_expiration_hours": URL_HOURS, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save(os.path.join(info, "fetch_summary.json"), summ)
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == "__main__":
    main()
