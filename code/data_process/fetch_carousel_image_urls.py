"""给 feed pairs CSV 中的每个 carousel(aweme id) 取图集图片 URL,产出 JSON 并 join 回 CSV。

链路(与 reward/ctr 现有流程一致):
  1. aweme_id --(ies.item.info GetItem)--> image_post.Images[].ImageUri
  2. ImageUri --(ad.lego.core MGetImageUrlByUri)--> 图片 URL(默认申请 5 年有效期)
  3. 对图片 URL 做 HTTP 有效性校验(200/206 且 content-type=image/*)
  4. 抓取失败/URL 解析失败的 carousel 再整体重取第二次
  5. 有效性口径:一个 carousel 的所有图片 URL 必须全部有效,缺一不可;
     任一图片取不到即整个 carousel 判为无效(整条 carousel 的 CTR 需要完整图片)
  6. 仅保留 a、b 两侧 carousel 都完整有效的 pair

产物:
  - carousel_image_urls.json        : {carousel_id: [image_url, ...]},只含所有图片都有效的 carousel
  - feed_pairs_all_v2_with_img_url.csv : 原 CSV + image_urls_a / image_urls_b

用法:
  python3 code/data_process/fetch_carousel_image_urls.py \
      --pairs-csv tmp/benchmark/carousel_reward/20261001_20261030_feed/feed_pairs_all_v2.csv \
      --out-json  tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_info/carousel_image_urls.json \
      --out-csv   tmp/benchmark/carousel_reward/20261001_20261030_feed/feed_pairs_all_v2_with_img_url.csv
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_image_urls as F  # noqa: E402

URL_EXPIRATION_HOURS = 24 * 365 * 5  # 实测可申请到 5 年;尽量拉长有效期
RPC_WORKERS = 8
HTTP_WORKERS = 16
HTTP_ATTEMPTS = 3
ITEM_BATCH = 50
RPC_RETRIES = 3


# ---------------------------------------------------------------- RPC: id -> urls
def mget_urls(uris):
    """批量 uri -> url,申请长有效期;返回 {uri: url}(仅解析成功的)。"""
    unique_uris = list(dict.fromkeys(u for u in uris if u))
    if not unique_uris:
        return {}
    for attempt in range(RPC_RETRIES):
        try:
            code, msg, resp = F._get_lego_client().MGetImageUrlByUri(
                Uris=unique_uris,
                UseInternal=False,
                UriExpirationByHour=URL_EXPIRATION_HOURS,
                need_resp2json=True,
            )
            if code == 0 and resp:
                uri_to_url = resp.get("UriToUrlMap") or {}
                return {u: uri_to_url[u] for u in unique_uris if uri_to_url.get(u)}
            if attempt == RPC_RETRIES - 1:
                print(f"[WARN] MGetImageUrlByUri code={code} msg={msg}", flush=True)
        except Exception as e:
            if attempt == RPC_RETRIES - 1:
                print(f"[WARN] MGetImageUrlByUri failed ({len(unique_uris)} uris): {e}", flush=True)
            time.sleep(1.0 * (attempt + 1))
    return {}


def fetch_chunk(chunk):
    """处理一批 aweme id;返回 ({id: [url]}, {id: [unresolved_uri]}, {id: [uri]})。"""
    chunk = [int(i) for i in chunk]
    items = F.get_items_by_ids(chunk)
    uris_by_id = {i: F.get_image_uris_by_item_id(i, items) for i in chunk}
    url_map = mget_urls([u for us in uris_by_id.values() for u in us])
    urls, missing, uris_out = {}, {}, {}
    for i in chunk:
        uris = uris_by_id.get(i, [])
        uris_out[str(i)] = uris
        urls[str(i)] = [url_map[u] for u in uris if u in url_map]
        miss = [u for u in uris if u not in url_map]
        if miss:
            missing[str(i)] = miss
    return urls, missing, uris_out


def _save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def fetch_all(ids, save_path, uri_path, workers=RPC_WORKERS):
    """多线程抓取;支持断点续跑(已存在于 save_path 的 id 跳过)。"""
    cached = {}
    if os.path.exists(save_path):
        with open(save_path) as f:
            cached = json.load(f)
        print(f"[A] resume: {len(cached)} ids cached", flush=True)
    uri_cache = {}
    if os.path.exists(uri_path):
        with open(uri_path) as f:
            uri_cache = json.load(f)
        print(f"[A] resume: {len(uri_cache)} ids have uri info", flush=True)
    todo = [i for i in ids if str(i) not in cached]
    print(f"[A] total {len(ids)} ids, todo {len(todo)}", flush=True)
    chunks = [todo[i:i + ITEM_BATCH] for i in range(0, len(todo), ITEM_BATCH)]

    def save():
        _save_json(save_path, cached)
        _save_json(uri_path, uri_cache)

    missing = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for n, (urls, miss, uris) in enumerate(ex.map(fetch_chunk, chunks)):
            cached.update(urls)
            uri_cache.update(uris)
            for k, v in miss.items():
                missing.setdefault(k, []).extend(v)
            if n % 20 == 0:
                save()
                done = min((n + 1) * ITEM_BATCH, len(todo))
                got = sum(1 for i in urls if urls[i])
                print(f"[A] {done}/{len(todo)} ids, last chunk urls: {got}/{len(urls)}", flush=True)
    save()
    print(f"[A] done: {len(cached)} ids cached, {sum(1 for v in cached.values() if v)} with urls", flush=True)
    return cached, missing, uri_cache


def get_uris_chunk(chunk):
    chunk = [int(i) for i in chunk]
    items = F.get_items_by_ids(chunk)
    return {str(i): F.get_image_uris_by_item_id(i, items) for i in chunk}


def fetch_uris_missing(ids, uri_cache, uri_path, workers=RPC_WORKERS):
    """补齐缺失的 uri 信息(用于从旧版 raw.json 续跑),并给空 uri 的 id 再取一次。"""
    never = [int(i) for i in ids if str(i) not in uri_cache]
    empty = [int(i) for i in ids if str(i) in uri_cache and not uri_cache[str(i)]]
    if never:
        print(f"[A1] fetching uri info for {len(never)} ids", flush=True)
    if empty:
        print(f"[A1] retrying GetItem for {len(empty)} ids with empty uri list", flush=True)
    for label, group in (("fill", never), ("retry-empty", empty)):
        if not group:
            continue
        chunks = [group[i:i + ITEM_BATCH] for i in range(0, len(group), ITEM_BATCH)]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for n, part in enumerate(ex.map(get_uris_chunk, chunks)):
                for k, v in part.items():
                    if v:
                        uri_cache[k] = v
                if n % 20 == 0:
                    _save_json(uri_path, uri_cache)
                    print(f"[A1] {label} {min((n + 1) * ITEM_BATCH, len(group))}/{len(group)}", flush=True)
        _save_json(uri_path, uri_cache)
    n_zero = sum(1 for i in ids if not uri_cache.get(i))
    print(f"[A1] uri info ready for {len(ids) - n_zero}/{len(ids)} ids "
          f"({n_zero} ids have no image uri)", flush=True)
    return uri_cache


def refetch_failed(ids, cached, uris, workers=RPC_WORKERS):
    """第二次重取:URL 未全部解析的 carousel,重试其全部 uri 的 URL 解析一次。"""
    incomplete = [i for i in ids if len(cached.get(i, [])) < len(uris.get(i, []))]
    print(f"[A2] second pass for {len(incomplete)} carousels with incomplete urls",
          flush=True)
    if not incomplete:
        return cached

    all_uris = list(dict.fromkeys(u for i in incomplete for u in uris[i]))
    resolved = {}
    for start in range(0, len(all_uris), 500):
        resolved.update(mget_urls(all_uris[start:start + 500]))
        print(f"[A2] url retry {min(start + 500, len(all_uris))}/{len(all_uris)} uris "
              f"({len(resolved)} resolved)", flush=True)
    for i in incomplete:
        new = [resolved[u] for u in uris[i] if u in resolved]
        if len(new) >= len(cached.get(i, [])):
            cached[i] = new

    still = [i for i in ids if len(cached.get(i, [])) < len(uris.get(i, []))]
    print(f"[A2] after retry: {len(ids) - len(still)}/{len(ids)} carousels have all urls, "
          f"{len(still)} incomplete", flush=True)
    return cached


# ---------------------------------------------------------------- HTTP validation
def check_url(url):
    """返回 (ok, reason);reason ∈ ok / http_<code> / err。403/404/410 视为永久失效。"""
    for attempt in range(HTTP_ATTEMPTS):
        try:
            r = requests.get(url, timeout=20, stream=True)
            ct = (r.headers.get("content-type") or "").lower()
            try:
                next(r.iter_content(256))
            except StopIteration:
                pass
            finally:
                r.close()
            if r.status_code in (200, 206) and ct.startswith("image/"):
                return True, "ok"
            if r.status_code in (403, 404, 410):
                return False, f"http_{r.status_code}"
        except Exception:
            pass
        if attempt < HTTP_ATTEMPTS - 1:
            time.sleep(0.3 * (attempt + 1))
    return False, "err"


def validate_all(raw, valid_path, workers=HTTP_WORKERS):
    """对所有 raw[id] 中的 URL 做 HTTP 校验;断点续跑。返回 {id: [valid urls]}。"""
    valid = {}
    if os.path.exists(valid_path):
        with open(valid_path) as f:
            valid = json.load(f)
        print(f"[B] resume: {len(valid)} ids validated", flush=True)

    todo_ids = [i for i in raw if i not in valid]
    print(f"[B] validating {len(todo_ids)} ids, "
          f"{sum(len(raw[i]) for i in todo_ids)} urls with {workers} threads", flush=True)

    def save():
        tmp = valid_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(valid, f, ensure_ascii=False)
        os.replace(tmp, valid_path)

    # 按 id 组织,避免一次性展开过多 future;每批固定 id,内部并发校验 URL
    batch_ids = 200
    t0 = time.time()
    done = 0
    for start in range(0, len(todo_ids), batch_ids):
        ids = todo_ids[start:start + batch_ids]
        url_owner = {}
        for i in ids:
            for u in raw[i]:
                url_owner.setdefault(u, []).append(i)
        urls = list(url_owner)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(check_url, urls))
        # 网络类错误再补一轮(用户要求的"第二次获取")
        err_urls = [u for u, (ok, why) in zip(urls, results) if not ok and why == "err"]
        if err_urls:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                retry_res = list(ex.map(check_url, err_urls))
            res_map = dict(zip(urls, results))
            res_map.update(dict(zip(err_urls, retry_res)))
            results = [res_map[u] for u in urls]

        url_ok = dict(zip(urls, (ok for ok, _ in results)))
        for i in ids:
            valid[i] = [u for u in raw[i] if url_ok.get(u, False)]
        done += len(ids)
        if (start // batch_ids) % 5 == 0:
            save()
            rate = done / max(1e-6, time.time() - t0)
            print(f"[B] {done}/{len(todo_ids)} ids validated, {rate:.1f} ids/s", flush=True)
    save()
    print(f"[B] done: per-url validation finished for {len(valid)} ids", flush=True)
    return valid


# ---------------------------------------------------------------- join
def join_csv(pairs_csv, valid, out_csv):
    with open(pairs_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        rows = list(reader)
    header = rows[0]
    ia, ib = header.index("aweme_a"), header.index("aweme_b")
    header_out = header + ["image_urls_a", "image_urls_b"]

    total = kept = drop_a = drop_b = drop_both = 0
    with open(out_csv + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header_out)
        for row in rows[1:]:
            total += 1
            a = valid.get(row[ia].strip(), [])
            b = valid.get(row[ib].strip(), [])
            if not a and not b:
                drop_both += 1
                continue
            if not a:
                drop_a += 1
                continue
            if not b:
                drop_b += 1
                continue
            w.writerow(row + [json.dumps(a, ensure_ascii=False), json.dumps(b, ensure_ascii=False)])
            kept += 1
    os.replace(out_csv + ".tmp", out_csv)
    print(f"[C] pairs total={total} kept={kept} dropped(a missing)={drop_a} "
          f"(b missing)={drop_b} (both missing)={drop_both}", flush=True)
    return total, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-csv", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--raw-json", default="", help="中间产物: id -> 原始 URL")
    ap.add_argument("--uri-json", default="", help="中间产物: id -> 图片 uri 列表")
    ap.add_argument("--valid-json", default="", help="中间产物: id -> 有效 URL")
    ap.add_argument("--limit-ids", type=int, default=0, help=">0 时只处理前 N 个唯一 id(冒烟)")
    ap.add_argument("--http-workers", type=int, default=HTTP_WORKERS)
    ap.add_argument("--skip-http", action="store_true", help="跳过 HTTP 校验(调试用)")
    args = ap.parse_args()

    raw_path = args.raw_json or (args.out_json + ".raw.json")
    uri_path = args.uri_json or (args.out_json + ".uris.json")
    valid_path = args.valid_json or (args.out_json + ".valid.json")

    with open(args.pairs_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        ia, ib = header.index("aweme_a"), header.index("aweme_b")
        ids = []
        seen = set()
        for row in reader:
            for idx in (ia, ib):
                v = row[idx].strip()
                if v and v not in seen:
                    seen.add(v)
                    ids.append(v)
    if args.limit_ids:
        ids = ids[:args.limit_ids]
    print(f"[0] {len(ids)} unique carousel ids", flush=True)

    raw, _missing, uris = fetch_all(ids, raw_path, uri_path)
    uris = fetch_uris_missing(ids, uris, uri_path)
    raw = refetch_failed(ids, raw, uris)

    if args.skip_http:
        valid = {i: raw.get(i, []) for i in ids}
    else:
        valid = validate_all(raw, valid_path, workers=args.http_workers)

    # 全有或全无:carousel 的每一张图都必须有有效 URL,缺一张即整条无效
    out = {}
    incomplete = empty = 0
    for i in ids:
        total = len(uris.get(i, []))
        v = valid.get(i, [])
        if total == 0:
            empty += 1
        elif len(v) == total:
            out[i] = v
        else:
            incomplete += 1
    _save_json(args.out_json, out)
    n_urls = sum(len(v) for v in out.values())
    print(f"[JSON] {len(out)}/{len(ids)} carousels fully valid -> {args.out_json} "
          f"({n_urls} urls); incomplete={incomplete}, no-image={empty}", flush=True)

    join_csv(args.pairs_csv, out, args.out_csv)


if __name__ == "__main__":
    main()
