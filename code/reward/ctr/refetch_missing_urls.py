"""给还没有视觉特征的 aweme 重新签发图片 URL（RPC 链路，需在开发机跑）。

新 CSV 自带的 image_urls 是旧的签名 URL，已过期（403）；
这里用 item.info + ad.lego.core 重新换取有效 URL，并覆盖 aweme_urls.json 中的对应项。
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "code/data_process"))
DEFAULT_OUT = os.path.join(REPO_ROOT, "tmp/cache/data/aweme_urls.json")
DEFAULT_EMB = os.path.join(REPO_ROOT, "tmp/cache/data/vision_emb_l14.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-csv", required=True)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--emb", default=DEFAULT_EMB)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    import csv
    import fetch_image_urls as F

    with np.load(args.emb, allow_pickle=False) as z:
        have = set(z.files)
    need = set()
    with open(args.pairs_csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for k in ("a", "b"):
                a = r.get(f"aweme_{k}")
                if a and a not in have:
                    need.add(a)
    need = sorted(need)
    print(f"[refetch] {len(need)} aweme need fresh urls")

    with open(args.out) as f:
        urls = json.load(f)

    chunks = [need[i:i + 50] for i in range(0, len(need), 50)]

    def work(chunk):
        chunk = [int(x) for x in chunk]
        items = F.get_items_by_ids(chunk)
        uris = {i: F.get_image_uris_by_item_id(i, items) for i in chunk}
        all_uris = [u for us in uris.values() for u in us]
        url_map = F.mget_image_urls_by_uris(all_uris)
        return {str(i): [url_map[u] for u in uris[i] if u in url_map][:8] for i in chunk}

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for part in ex.map(work, chunks):
            urls.update(part)
            done += len(part)
            if done % 500 == 0:
                print(f"[refetch] {done}/{len(need)}", flush=True)
    with open(args.out + ".tmp", "w") as f:
        json.dump(urls, f)
    os.replace(args.out + ".tmp", args.out)
    got = sum(1 for i in need if urls.get(i))
    print(f"[refetch] done: {got}/{len(need)} aweme have urls")


if __name__ == "__main__":
    main()
