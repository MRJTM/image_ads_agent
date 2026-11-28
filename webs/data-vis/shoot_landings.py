"""为 Dataset 页面的每个 feed pair 落地页批量截图(原始网页缩略图)。

    python3 webs/data-vis/shoot_landings.py [--n 1000] [--seed 42] [-j 4] [--force] [--limit K]

截图落在 tmp/web_cache/landing_cache/<sha1(url)>.jpg,由 app.py 的
/landing_shot?u=<url> 直接读取(不对外发请求)。

保持与页面一致的口径:只给 /api/pairs 实际返回的 sample(n, seed) 中
出现的 external_url 截图,同一 URL 只截一次。
"""

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
OUT_DIR = os.path.join(REPO_ROOT, "tmp", "web_cache", "landing_cache")
FAIL_LOG = os.path.join(OUT_DIR, "_failures.json")

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
VIEWPORT = {"width": 1280, "height": 800}
JPEG_QUALITY = 75

# 只点明确的"同意/接受"类按钮,避免误触 Continue / Subscribe
CONSENT_RE = r"^(accept( all)?( cookies)?|i agree|agree|allow all|got it|ok(ay)?|同意|接受|全部接受)$"


def load_sample_urls(n, seed):
    spec = importlib.util.spec_from_file_location("datavis_app", os.path.join(HERE, "app.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    data = mod.load_pairs_sample(n, seed)
    urls = {r["external_url_a"] for r in data["rows"] if r.get("external_url_a")}
    return sorted(urls), len(data["rows"])


def cache_path(url):
    return os.path.join(OUT_DIR, hashlib.sha1(url.encode()).hexdigest() + ".jpg")


async def dismiss_overlays(page):
    """点掉常见 cookie 横幅;再移除遮挡面积大的 consent/newsletter 浮层。"""
    try:
        btns = page.get_by_role("button", name=CONSENT_RE)
        for i in range(min(await btns.count(), 4)):
            b = btns.nth(i)
            if await b.is_visible():
                await b.click(timeout=1500)
                await page.wait_for_timeout(600)
                break
    except Exception:
        pass
    try:
        await page.evaluate("""() => {
          for (const el of document.querySelectorAll('body *')) {
            const s = getComputedStyle(el);
            if (s.position !== 'fixed' && s.position !== 'sticky') continue;
            if ((parseInt(s.zIndex) || 0) < 1000) continue;
            const r = el.getBoundingClientRect();
            if (r.width * r.height < innerWidth * innerHeight * 0.2) continue;
            const t = (el.innerText || '').toLowerCase();
            if (/cookie|consent|privacy|newsletter|subscribe|sign up|discount/.test(t)) el.remove();
          }
        }""")
    except Exception:
        pass


async def shoot_one(browser, url, force):
    out = cache_path(url)
    if os.path.exists(out) and os.path.getsize(out) > 0 and not force:
        return "skip"
    ctx = await browser.new_context(viewport=VIEWPORT, user_agent=UA,
                                    locale="en-US", ignore_https_errors=True)
    try:
        async def block_media(route):
            if route.request.resource_type in ("media", "websocket"):
                await route.abort()
            else:
                await route.continue_()

        await ctx.route("**/*", block_media)
        page = await ctx.new_page()
        page.set_default_timeout(30000)
        await page.goto(url, wait_until="domcontentloaded", timeout=35000)
        try:
            await page.wait_for_load_state("networkidle", timeout=7000)
        except Exception:
            pass
        # 触发 hero / 懒加载图片
        try:
            await page.mouse.wheel(0, 600)
            await page.wait_for_timeout(700)
            await page.evaluate("window.scrollTo(0, 0)")
        except Exception:
            pass
        await page.wait_for_timeout(1200)
        await dismiss_overlays(page)
        await page.wait_for_timeout(400)
        tmp = out + ".part"
        await page.screenshot(path=tmp, type="jpeg", quality=JPEG_QUALITY,
                              animations="disabled")
        os.replace(tmp, out)
        return "ok"
    finally:
        await ctx.close()


async def main_async(urls, workers, force):
    from playwright.async_api import async_playwright

    os.makedirs(OUT_DIR, exist_ok=True)
    failures = {}
    if os.path.exists(FAIL_LOG):
        try:
            with open(FAIL_LOG) as f:
                failures = json.load(f)
        except (OSError, ValueError):
            pass
    sem = asyncio.Semaphore(workers)
    done = ok = fail = skipped = 0
    t0 = time.time()

    async with async_playwright() as p:
        browser = await p.chromium.launch()

        async def work(url):
            nonlocal done, ok, fail, skipped
            async with sem:
                try:
                    r = await asyncio.wait_for(shoot_one(browser, url, force), timeout=75)
                    if r == "ok":
                        ok += 1
                        failures.pop(url, None)
                    else:
                        skipped += 1
                except Exception as e:
                    fail += 1
                    failures[url] = f"{type(e).__name__}: {str(e)[:200]}"
                done += 1
                if done % 20 == 0 or done == len(urls):
                    print(f"[{done}/{len(urls)}] ok={ok} skip={skipped} fail={fail} "
                          f"{time.time() - t0:.0f}s", flush=True)
                    with open(FAIL_LOG, "w") as f:
                        json.dump(failures, f, ensure_ascii=False, indent=1)

        await asyncio.gather(*(work(u) for u in urls))
        await browser.close()

    with open(FAIL_LOG, "w") as f:
        json.dump(failures, f, ensure_ascii=False, indent=1)
    print(f"done: ok={ok} skip={skipped} fail={fail} in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("-j", "--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="已有截图也重截")
    ap.add_argument("--limit", type=int, default=0, help="只截前 K 个(调试)")
    ap.add_argument("--url", action="append", help="直接指定 URL(调试,可多次)")
    args = ap.parse_args()

    if args.url:
        urls, nrows = args.url, 0
    else:
        urls, nrows = load_sample_urls(args.n, args.seed)
    if args.limit:
        urls = urls[:args.limit]
    print(f"sample rows={nrows} distinct urls={len(urls)} -> {OUT_DIR}", flush=True)
    asyncio.run(main_async(urls, args.workers, args.force))


if __name__ == "__main__":
    sys.exit(main())
