"""从带 image_urls 列的 pairs CSV 直接构建 aweme -> urls 索引（不走 RPC）。

与已有 aweme_urls.json 合并，只补新增的 aweme。
"""

import argparse
import csv
import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = os.path.join(REPO_ROOT, "tmp/cache/data/aweme_urls.json")
MAX_IMAGES = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-csv", required=True)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    merged = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            merged = json.load(f)
    before = len(merged)

    added = 0
    with open(args.pairs_csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for side in ("a", "b"):
                aweme = (r.get(f"aweme_{side}") or "").strip()
                if not aweme or aweme in merged:
                    continue
                try:
                    urls = json.loads(r.get(f"image_urls_{side}") or "[]")
                except (TypeError, ValueError):
                    urls = []
                if urls:
                    merged[aweme] = urls[:MAX_IMAGES]
                    added += 1
    with open(args.out + ".tmp", "w") as f:
        json.dump(merged, f)
    os.replace(args.out + ".tmp", args.out)
    print(f"[urls] before={before} added={added} total={len(merged)}")


if __name__ == "__main__":
    main()
