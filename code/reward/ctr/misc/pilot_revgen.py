#!/usr/bin/env python3
"""在任意 feed 窗口上运行 revgen.py，不改动 revgen.py 的硬编码路径。

revgen.py 的窗口路径写死在模块顶层（revgen.py:31-35），`load_carousels()` 的
缓存路径也写死成 /tmp/ctrplan_carousels.json（revgen.py:74）。本脚本只做三件事：
  1. 改写 revgen 的模块级常量（FEED / PAIRS_CSV / URL_PARSE / OUT_DIR / IMG_CACHE）；
  2. 把 load_carousels 的缓存换成按窗口区分的路径，避免跨窗口串味；
  3. 把参数翻译成 revgen.main() 认识的形式后调用它。

用法（MODELHUB_AK 仍需在环境里，revgen 直连 ModelHub）：
  python3 code/reward/ctr/misc/pilot_revgen.py \
    --feed tmp/benchmark/20260809_20261129_feed \
    --url-parse tmp/benchmark/20260809_20261129_feed/feature/20261204_url_parse_gemini-3.8-flash/url_parse_res.json \
    --out      tmp/output/_runtime_logs/plan_infer_pilot \
    --limit 20 --workers 8 --min-imgs 2 --only-cids 1,2,3
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.misc import revgen  # noqa: E402

_ORIG_LOAD = revgen.load_carousels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feed", required=True, help="tmp/benchmark/<window> 目录")
    ap.add_argument("--pairs-csv", default="", help="默认 <feed>/feed_pairs_all_v2_with_img_url.csv")
    ap.add_argument("--url-parse", required=True, help="该窗口的 url_parse_res.json")
    ap.add_argument("--out", required=True, help="plan_infer 输出目录（试跑请用 plan_infer_pilot）")
    ap.add_argument("--img-cache", default="", help="默认 <out>/../_img_cache")
    ap.add_argument("--carousel-cache", default="", help="默认 <out>/../_cache/carousels.json")
    ap.add_argument("--limit", type=int, default=20, help="0 = 不限制（revgen 内部 todo[:0] 会切空，这里转成 10^9）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-imgs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--only-cids", default=None)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    feed = os.path.abspath(a.feed)
    pairs = os.path.abspath(a.pairs_csv) if a.pairs_csv else os.path.join(feed, "base_data/feed_pairs_all_v2_with_img_url.csv")
    out = os.path.abspath(a.out)
    img_cache = os.path.abspath(a.img_cache) if a.img_cache else os.path.join(os.path.dirname(out), "_img_cache")
    cache = os.path.abspath(a.carousel_cache) if a.carousel_cache else os.path.join(os.path.dirname(out), "_cache", "carousels.json")

    for p, name in ((pairs, "pairs csv"), (a.url_parse, "url_parse_res.json")):
        if not os.path.exists(p):
            print(f"ERROR: {name} not found: {p}", file=sys.stderr)
            return 2

    revgen.FEED = feed
    revgen.PAIRS_CSV = pairs
    revgen.URL_PARSE = os.path.abspath(a.url_parse)
    revgen.OUT_DIR = out
    revgen.IMG_CACHE = img_cache

    def _load() -> dict:
        if os.path.exists(cache):
            return json.load(open(cache))
        stale = "/tmp/ctrplan_carousels.json"  # revgen.py:74 的全局缓存，跨窗口会串味
        if os.path.exists(stale):
            os.remove(stale)
        data = _ORIG_LOAD()
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        tmp = cache + ".tmp"
        json.dump(data, open(tmp, "w"))
        os.replace(tmp, cache)
        print(f"[pilot_revgen] carousel cache -> {cache} ({len(data)} carousels)", flush=True)
        return data

    revgen.load_carousels = _load

    sys.argv = [sys.argv[0], "--limit", str(a.limit or 10 ** 9), "--workers", str(a.workers),
                "--min-imgs", str(a.min_imgs), "--seed", str(a.seed)]
    if a.only_cids:
        sys.argv += ["--only-cids", a.only_cids]
    if a.resume:
        sys.argv += ["--resume"]
    print(f"[pilot_revgen] feed={feed}\n  out={out}\n  url_parse={revgen.URL_PARSE}\n  cache={cache}", flush=True)
    return revgen.main()


if __name__ == "__main__":
    sys.exit(main())