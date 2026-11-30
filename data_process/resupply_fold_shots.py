#!/usr/bin/env python3
"""给 url_parse 缓存补 fold 截图：只重渲染、不跑 LLM 抽取。

  python3 data_process/resupply_fold_shots.py [--limit N]

目标：验证集 1,000 个 carousel 中，缓存里缺 fold.jpg 的页面（多为渲染失败/未处理）。
"""

import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_landing_pages as P  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEED = os.path.join(REPO_ROOT, "data/carousel_reward/20261001_20261030_feed")
CACHE = os.path.join(FEED, "url_parse/url_parse_cache")


def targets():
    cars = json.load(open(os.path.join(FEED, "carousel_info/carousels.json")))
    up = json.load(open(os.path.join(FEED, "url_parse/url_parse_res.json")))
    url_map = up.get("url_map") or {}
    val = json.load(open(os.path.join(FEED, "carousel_query/carousel_query_gen_val1000.json")))
    out = []
    for cid in val:
        car = cars.get(cid) or {}
        raw = car.get("external_url") or ""
        key = url_map.get(raw) or raw
        if not key:
            continue
        fold = os.path.join(CACHE, P.url_key(key), "fold.jpg")
        if os.path.exists(fold) and os.path.getsize(fold) > 0:
            continue
        out.append((P.url_key(key), key))
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=45000)
    args = ap.parse_args()
    todo = targets()
    if args.limit:
        todo = todo[:args.limit]
    print(f"[fold] {len(todo)} pages missing screenshot", flush=True)

    from playwright.async_api import async_playwright
    ok = err = 0
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(args=["--no-sandbox"])
        for i, (key, url) in enumerate(todo, 1):
            d = os.path.join(CACHE, key)
            os.makedirs(d, exist_ok=True)
            fold = os.path.join(d, "fold.jpg")
            ctx = None
            try:
                ctx = await browser.new_context(viewport=P.VIEWPORT, user_agent=P.UA,
                                                locale="en-US", ignore_https_errors=True)
                page = await ctx.new_page()
                page.set_default_timeout(30000)
                await page.goto(url, wait_until="domcontentloaded", timeout=args.timeout)
                try:
                    await page.wait_for_load_state("networkidle", timeout=6000)
                except Exception:
                    pass
                try:
                    await page.mouse.wheel(0, 500)
                    await page.wait_for_timeout(400)
                    await page.evaluate("window.scrollTo(0,0)")
                except Exception:
                    pass
                await page.wait_for_timeout(700)
                try:
                    await P.dismiss_overlays(page)
                except Exception:
                    pass
                await page.screenshot(path=fold + ".part", type="jpeg", quality=70, animations="disabled")
                os.replace(fold + ".part", fold)
                ok += 1
                print(f"[fold] {i}/{len(todo)} ok {url[:80]}", flush=True)
            except Exception as e:
                err += 1
                print(f"[fold] {i}/{len(todo)} FAIL {type(e).__name__}: {str(e)[:160]} {url[:70]}", flush=True)
                if os.path.exists(fold + ".part"):
                    try:
                        os.remove(fold + ".part")
                    except OSError:
                        pass
            finally:
                if ctx is not None:
                    try:
                        await ctx.close()
                    except Exception:
                        pass
        await browser.close()
    print(f"[fold] done ok={ok} fail={err}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
