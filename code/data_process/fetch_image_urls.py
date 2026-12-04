"""根据 aweme_item_id 从物料存储中心获取图集图片的 URL,并以新列 image_urls 写回 CSV。

链路:
  1. aweme_item_id --(ies.item.info GetItem)--> image_post.Images[].ImageUri
  2. ImageUri --(ad.lego.core MGetImageUrlByUri)--> 图片 URL

用法:
  python3 code/data_process/fetch_image_urls.py                # 处理 tmp/benchmark/carousel_reward 下全部 csv
  python3 code/data_process/fetch_image_urls.py a.csv b.csv    # 处理指定 csv
"""

import argparse
import csv
import glob
import json
import os
import time

import euler
from overpass_ies_item_info.euler_gen.cpputil.service_rpc_idl.ugc.item_info_service_thrift import (
    IdListRequest,
    ItemInfoService,
)
from overpass_ad_lego_core.clients.rpc.ad_lego_core import AdLegoCoreClient

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "tmp", "benchmark", "carousel_reward")

# 与验证通过的调用一致;ad.lego.core 需显式 idc,本机默认服务发现为空
ITEM_INFO_TARGET = "sd://ies.item.info?idc=my2&cluster=online"
LEGO_IDC = "my2"
GET_ITEM_BATCH = 50
RPC_RETRIES = 3

_item_client = None
_lego_client = None


def _get_item_client():
    global _item_client
    if _item_client is None:
        _item_client = euler.Client(ItemInfoService, ITEM_INFO_TARGET, transport="ttheader", timeout=1000)
    return _item_client


def _get_lego_client():
    global _lego_client
    if _lego_client is None:
        _lego_client = AdLegoCoreClient(idc=LEGO_IDC)
    return _lego_client


def _get_items_once(chunk):
    """单次 GetItem,返回 {item_id: content_dict}。"""
    ret = _get_item_client().GetItem(IdListRequest(Ids=chunk))
    if ret.BaseResp.StatusCode != 0 or not ret.Items:
        return {}
    id_to_item = {}
    for item in ret.Items:
        if not item.Content:
            continue
        try:
            id_to_item[item.Id] = json.loads(item.Content)
        except (TypeError, ValueError) as e:
            print(f"[WARN] invalid item content for {item.Id}: {e}")
    return id_to_item


def _is_compliance_reject(err):
    return "compliance" in str(err).lower()


def get_items_by_ids(item_ids):
    """批量拉取 item 信息,返回 {item_id: content_dict};查不到/被合规拒绝的 id 不在结果里。

    合规网关会因批量内任一 id 不合规而拒绝整批请求,此时降级为逐个拉取,
    保证其余 id 不受影响;单个 id 仍被拒则跳过该 id。
    """
    id_to_item = {}
    for i in range(0, len(item_ids), GET_ITEM_BATCH):
        chunk = item_ids[i:i + GET_ITEM_BATCH]
        try:
            for attempt in range(RPC_RETRIES):
                try:
                    id_to_item.update(_get_items_once(chunk))
                    break
                except Exception as e:
                    if _is_compliance_reject(e):
                        raise  # 合规拒绝重试无意义,直接走降级
                    if attempt == RPC_RETRIES - 1:
                        raise
                    time.sleep(1.0 * (attempt + 1))
        except Exception as e:
            if not (_is_compliance_reject(e) and len(chunk) > 1):
                print(f"[WARN] GetItem batch failed ({len(chunk)} ids): {e}")
                continue
            print(f"[INFO] batch of {len(chunk)} rejected by compliance gateway, fallback to per-id")
            for item_id in chunk:
                try:
                    id_to_item.update(_get_items_once([item_id]))
                except Exception:
                    pass  # 单个 id 被合规拒绝或拉取失败,跳过
                time.sleep(0.02)
    return id_to_item


def get_image_uris_by_item_id(item_id, item_cache):
    """从单个 item 的 image_post 字段解析图集各图的 ImageUri 列表。"""
    if item_id not in item_cache:
        return []
    item_info = item_cache[item_id]
    try:
        image_post = json.loads(item_info.get("image_post", "{}") or "{}")
    except (TypeError, ValueError):
        return []
    images = image_post.get("Images") or []
    return [img["ImageUri"] for img in images if img.get("ImageUri")]


def mget_image_urls_by_uris(uris):
    """单次 LEGO RPC 批量解析 uri -> url,返回 {uri: url}(仅含解析成功的)。"""
    unique_uris = list(dict.fromkeys(u for u in uris if u))
    if not unique_uris:
        return {}
    for attempt in range(RPC_RETRIES):
        try:
            code, msg, resp = _get_lego_client().MGetImageUrlByUri(
                Uris=unique_uris,
                UseInternal=False,
                UriExpirationByHour=24 * 180,
                need_resp2json=True,
            )
            break
        except Exception as e:
            if attempt == RPC_RETRIES - 1:
                print(f"[WARN] MGetImageUrlByUri failed ({len(unique_uris)} uris): {e}")
                return {}
            time.sleep(1.0 * (attempt + 1))
    if code != 0 or not resp:
        print(f"[WARN] MGetImageUrlByUri code={code} msg={msg}")
        return {}
    uri_to_url = resp.get("UriToUrlMap") or {}
    return {u: uri_to_url[u] for u in unique_uris if uri_to_url.get(u)}


def process_csv(csv_path, uri_cache, url_cache):
    """给一个 csv 增加并回填 image_urls 列(已存在则覆盖),原样保留其他列。"""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        print(f"[SKIP] empty file: {csv_path}")
    header = rows[0]

    id_col = header.index("aweme_item_id")
    if "image_urls" in header:
        urls_col = header.index("image_urls")
    else:
        urls_col = len(header)
        header.append("image_urls")

    item_ids = sorted({int(row[id_col]) for row in rows[1:] if row[id_col].strip().isdigit()})
    item_cache = get_items_by_ids(item_ids)
    print(f"[INFO] {os.path.basename(csv_path)}: {len(rows) - 1} rows, {len(item_ids)} unique item ids, "
          f"{len(item_cache)} items fetched")

    for item_id in item_ids:
        uri_cache[item_id] = get_image_uris_by_item_id(item_id, item_cache)
    all_uris = [u for uris in uri_cache.values() for u in uris]
    url_cache.update(mget_image_urls_by_uris([u for u in all_uris if u not in url_cache]))

    resolved = 0
    for row in rows[1:]:
        if not row[id_col].strip().isdigit():
            row.extend([""] * (urls_col + 1 - len(row)))
            row[urls_col] = "[]"
            continue
        uris = uri_cache.get(int(row[id_col]), [])
        urls = [url_cache[u] for u in uris if u in url_cache]
        resolved += bool(urls)
        row.extend([""] * (urls_col + 1 - len(row)))
        row[urls_col] = json.dumps(urls, ensure_ascii=False)

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)
    print(f"[DONE] {os.path.basename(csv_path)}: {resolved}/{len(rows) - 1} rows resolved with >=1 image url -> "
          f"{os.path.basename(csv_path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csvs", nargs="*", help="待处理的 csv 路径,缺省处理 tmp/benchmark/carousel_reward 下全部 csv")
    args = parser.parse_args()
    csv_paths = args.csvs or sorted(glob.glob(os.path.join(DEFAULT_DATA_DIR, "*.csv")))
    if not csv_paths:
        raise SystemExit(f"no csv found under {DEFAULT_DATA_DIR}")

    uri_cache, url_cache = {}, {}  # 跨文件复用,重复 item_id / uri 只拉一次
    for path in csv_paths:
        process_csv(path, uri_cache, url_cache)
    print(f"[STATS] uris resolved: {len(url_cache)} / {sum(len(v) for v in uri_cache.values())}")


if __name__ == "__main__":
    main()
