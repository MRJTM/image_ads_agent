#!/usr/bin/env python3
"""plan_infer 产物后处理：修 P0（ref 无依据的 R0）+ 打 P1 标记。

背景（20261205 review）：revgen.py 读 `page["reference_images"]`，但 url_parse 输出的是
`page["images"]`，所以 refs 恒为空，而 prompt 在 refs 为空时仍注入 "R0 = main product image"。
模型据此引用的 `imgs.*.ref = ["R0"]` 全部没有参考图依据。

处理（不重跑生成，只改已有 78,947 个 json）：
1. ref：全部清空为 []（旧值均无依据）；`refs_available` / `n_refs_available` 按落地页
   `page.images` 实际数量标出；`ref_status="cleared_ungrounded"`，需要 ref 标签时按
   `refs_available=true` 的子集重跑（revgen.py 已一并修正）。
2. label：保留原值，顶上 `label_source` 标明是"首行 pair 观测"，不可当训练标签。
3. 截断：写 `n_images_true` / `truncated`，并汇总 `truncation.jsonl`。
4. 落地页错配：`page.page_match` 记录匹配方式/歧义/换域名/品牌不相交，顶上加 `page_mismatch`；
   汇总 `page_mismatch.jsonl`；url_parse 结果里也写 `page_mismatch` 标记。
5. 引号内非拉丁文字：逐文件扫描，汇总 `nonenglish_quotes.jsonl`。

幂等：每个文件写 `_pp_rev`，重跑跳过已处理；中断可续。

用法：
  python3 code/reward/ctr/misc/postprocess_plan_infer.py \
    --feed tmp/benchmark/20260809_20261129_feed \
    --plan-dir tmp/benchmark/20260809_20261129_feed/feature/20261204_plan_infer_gemini-3.8-flash \
    --url-parse tmp/benchmark/20260809_20261129_feed/feature/20261204_url_parse_gemini-3.8-flash/url_parse_res.json \
    --workers 32 [--dry-run] [--limit 200] [--skip-urlparse]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

PP_REV = 2

# ---- 引号内非拉丁文字检测 -------------------------------------------------
QUOTE_RE = re.compile(r"'([^'\n]{1,300})'|\"([^\"\n]{1,300})\"|‘([^’\n]{1,300})’|“([^”\n]{1,300})”")
SCRIPT_RES = {
    "arabic": re.compile(r"[؀-ۿݐ-ݿﭐ-﷿]"),
    "cyrillic": re.compile(r"[Ѐ-ӿ]"),
    "cjk": re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]"),
    # 越南语/法语等拉丁附加符：用于标记"非 ASCII 拉丁文"，不严格区分语种
    "latin_diacritic": re.compile(r"[À-ÖØ-öø-ÿĀ-ſ]"),
}
VIET_CHARS = set("ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ")


def norm_url(u: str) -> str:
    """与 revgen.py 一致：host + path（丢弃 query），用于复现它的 host+path 回退匹配。"""
    s = urlsplit(u or "")
    return s.netloc.lower() + s.path.rstrip("/")


def host(u: str) -> str:
    try:
        return urlsplit(u or "").netloc.lower()
    except ValueError:
        return ""


def tokens(s: str) -> set:
    return {t for t in re.split(r"[^a-z0-9]+", (s or "").lower()) if len(t) >= 3}


def iter_json_object(path: str, chunk_size: int = 1 << 22):
    """流式遍历顶层 JSON object，避免把 157MB 的 carousels.json 整个读进内存。"""
    f = open(path, encoding="utf-8")
    dec = json.JSONDecoder()
    buf = ""
    eof = False

    def fill() -> bool:
        nonlocal buf, eof
        if eof:
            return False
        d = f.read(chunk_size)
        if not d:
            eof = True
            return False
        buf += d
        return True

    while not buf.strip():
        if not fill():
            f.close()
            return
    i = buf.index("{") + 1
    buf = buf[i:]
    try:
        while True:
            while True:
                buf = buf.lstrip(" \n\r\t")
                if buf.startswith(",") or buf.startswith("}"):
                    if buf.startswith("}"):
                        return
                    buf = buf[1:]
                    continue
                if not buf:
                    if not fill():
                        return
                    continue
                break
            while True:
                try:
                    key, end = dec.raw_decode(buf)
                    break
                except ValueError:
                    if not fill():
                        raise
            buf = buf[end:].lstrip()
            if not buf.startswith(":"):
                raise ValueError(f"bad object at {key!r}")
            buf = buf[1:].lstrip()
            while True:
                try:
                    val, end2 = dec.raw_decode(buf)
                    break
                except ValueError:
                    if not fill():
                        raise
            yield key, val
            buf = buf[end2:]
            if not buf:
                fill()
    finally:
        f.close()


def scan_nonlatin(text: str):
    """返回（命中的 script 集合, 采样片段）。只检查引号内片段。"""
    hits = set()
    samples = []
    for m in QUOTE_RE.finditer(text or ""):
        seg = next((g for g in m.groups() if g), "")
        if not seg:
            continue
        for name, rx in SCRIPT_RES.items():
            if rx.search(seg):
                hits.add(name)
                if len(samples) < 2:
                    samples.append(seg[:120])
    return hits, samples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feed", required=True)
    ap.add_argument("--plan-dir", required=True)
    ap.add_argument("--url-parse", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-cids", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-urlparse", action="store_true")
    ap.add_argument("--skip-sidecars", action="store_true",
                    help="不重写 sidecar 清单（二次补丁时避免覆盖上一次的统计）")
    ap.add_argument("--cars-cache", default="/tmp/ctrplan_cars_compact.json",
                    help="carousels.json 的紧凑字段缓存，二次跑可省 8 分钟流式解析")
    ap.add_argument("--force", action="store_true", help="忽略 _pp_rev 重做")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[pp] loading url_parse {args.url_parse}", flush=True)
    parse = json.load(open(args.url_parse))
    results = parse["results"]
    norm_keys = collections.defaultdict(list)
    for k in results:
        norm_keys[norm_url(k)].append(k)
    print(f"[pp] {len(results)} parse results, {sum(1 for v in norm_keys.values() if len(v) > 1)} "
          f"ambiguous host+path groups", flush=True)

    # carousels.json 流式取需要的字段（不出内存峰值）
    cars_path = os.path.join(args.feed, "base_data", "carousels.json")
    cars = None
    if args.cars_cache and os.path.exists(args.cars_cache):
        try:
            cached = json.load(open(args.cars_cache))
            cars = {k: tuple(v) for k, v in cached.items()}
            print(f"[pp] cars from cache {args.cars_cache} ({len(cars)})", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[pp] cars cache unusable ({e}); streaming", flush=True)
            cars = None
    if cars is None:
        print(f"[pp] streaming {cars_path}", flush=True)
        cars = {}
        for cid, c in iter_json_object(cars_path):
            cars[cid] = (c.get("n_images") or len(c.get("image_urls") or []),
                         c.get("external_url") or "",
                         c.get("advertiser_brand_name") or "")
        print(f"[pp] {len(cars)} carousels", flush=True)
        if args.cars_cache:
            try:
                json.dump({k: list(v) for k, v in cars.items()}, open(args.cars_cache, "w"))
            except OSError:
                pass
    sys.stdout.flush()

    files = [f for f in os.listdir(args.plan_dir)
             if f.endswith(".json") and not f.startswith("_")]
    if args.limit:
        files = files[: args.limit]
    if args.only_cids:
        keep = set(args.only_cids.split(","))
        files = [f for f in files if f[:-5] in keep]
    print(f"[pp] {len(files)} plan files, workers={args.workers}", flush=True)

    stats = collections.Counter()
    ref_cleared = []
    truncation = []
    mismatches = []
    nonlatin = []

    def page_lookup(url: str):
        if url in results:
            return results[url], "exact", 1
        ks = norm_keys.get(norm_url(url)) or []
        if ks:
            return results[ks[0]], "host_path", len(ks)
        return None, "miss", 0

    def work(fn: str):
        path = os.path.join(args.plan_dir, fn)
        try:
            d = json.load(open(path))
        except Exception as e:  # noqa: BLE001
            return {"err": f"{fn}: {e}"}
        if d.get("_pp_rev") == PP_REV and not args.force:
            return {"skip": 1}
        d.pop("_bench", None)  # 清理早期写盘测速留下的临时键
        cid = d.get("carousel_id") or fn[:-5]
        n_images, ext_url, adv_brand = cars.get(cid, (None, "", ""))
        page, method, n_cand = page_lookup(ext_url)
        refs = ((page or {}).get("images") or [])[:6]
        prod = (page or {}).get("product") or {}

        # P0: 清空所有无依据 ref
        cleared = 0
        imgs = d.get("imgs") or {}
        for v in imgs.values():
            if isinstance(v, dict):
                r = v.get("ref")
                if isinstance(r, list):
                    if r:
                        cleared += 1
                    v["ref"] = []
                elif r is None:
                    v["ref"] = []
                else:
                    v["ref"] = []
                    cleared += 1
        d["refs_available"] = bool(refs)
        d["n_refs_available"] = len(refs)
        d["ref_status"] = "cleared_ungrounded"

        pg = d.setdefault("page", {})
        pg["n_refs"] = len(refs)
        pg["refs_available"] = bool(refs)

        external_host = host(ext_url)
        final_host = host((page or {}).get("final_url") or "")
        brand_disjoint = False
        if adv_brand and (prod.get("brand") or prod.get("name")):
            a = tokens(adv_brand)
            b = tokens(str(prod.get("brand") or "") + " " + str(prod.get("name") or ""))
            brand_disjoint = bool(a and b and not (a & b))
        page_mismatch = bool(n_cand > 1 or (external_host and final_host and external_host != final_host)
                             or brand_disjoint)
        pg["page_match"] = {
            "method": method,
            "ambiguous": n_cand > 1,
            "n_candidates": n_cand,
            "domain_changed": bool(external_host and final_host and external_host != final_host),
            "brand_disjoint": brand_disjoint,
        }
        d["page_mismatch"] = page_mismatch

        # P1-1 / Kimi P0-3: label 物理废弃——它是 pairs CSV 首行 pair 观测，不是 carousel 聚合，
    # 也不是训练标签；改名后旧读取方会直接 KeyError 而不是静默拿错值。
        if "label" in d:
            d["label_deprecated"] = d.pop("label")
        d["label_source"] = ("first_pair_observation; deprecated, NOT a training label; "
                            "use labels_v2_pairs.y_ctr20")
        # P1-2: 真图数与截断
        d["n_images_true"] = n_images
        d["truncated"] = bool(n_images is not None and n_images > 6)
        d["_pp_rev"] = PP_REV
        d["_pp_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        text = " ".join([str(d.get("query") or ""), str(d.get("plan") or "")] +
                        [str((v or {}).get("prompt") or "") for v in imgs.values() if isinstance(v, dict)])
        hits, samples = scan_nonlatin(text)

        if not args.dry_run:
            tmp = path + ".pp.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=1)
            os.replace(tmp, path)

        return {"cid": cid, "cleared": cleared, "refs": len(refs), "trunc": bool(d["truncated"]),
                "n_images": n_images, "mismatch": page_mismatch, "m": pg["page_match"],
                "nonlatin": sorted(hits), "samples": samples, "ext_host": external_host,
                "final_host": final_host}

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(work, files):
            done += 1
            if "err" in r:
                stats["error"] += 1
                print(f"[pp] ERROR {r['err']}", flush=True)
                continue
            if r.get("skip"):
                stats["skip"] += 1
                continue
            stats["ok"] += 1
            stats["cleared_refs"] += r["cleared"]
            stats["refs_available"] += int(r["refs"] > 0)
            stats["truncated"] += int(r["trunc"])
            stats["page_mismatch"] += int(r["mismatch"])
            stats["brand_disjoint"] += int(r["m"]["brand_disjoint"])
            stats["ambiguous"] += int(r["m"]["ambiguous"])
            stats["domain_changed"] += int(r["m"]["domain_changed"])
            if r["nonlatin"]:
                stats["nonlatin"] += 1
                nonlatin.append({"cid": r["cid"], "scripts": r["nonlatin"], "samples": r["samples"]})
            if r["cleared"]:
                ref_cleared.append({"cid": r["cid"], "cleared": r["cleared"],
                                    "refs_available": r["refs"] > 0, "n_refs_available": r["refs"]})
            if r["trunc"]:
                truncation.append({"cid": r["cid"], "n_images_true": r["n_images"], "n_used": 6})
            if r["mismatch"]:
                mismatches.append({"cid": r["cid"], "external_host": r["ext_host"],
                                   "final_host": r["final_host"], **r["m"]})
            if done % 5000 == 0:
                print(f"[pp] {done}/{len(files)} {dict(stats)} {time.time()-t0:.0f}s", flush=True)

    def dump_jsonl(name, rows):
        if args.dry_run or args.skip_sidecars:
            return
        p = os.path.join(args.plan_dir, name)
        with open(p, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[pp] wrote {p} ({len(rows)} rows)", flush=True)

    dump_jsonl("ref_cleared.jsonl", ref_cleared)
    dump_jsonl("truncation.jsonl", truncation)
    dump_jsonl("page_mismatch.jsonl", mismatches)
    dump_jsonl("nonenglish_quotes.jsonl", nonlatin)

    summary = {"pp_rev": PP_REV, "plan_dir": args.plan_dir, "dry_run": args.dry_run,
               "n_files": len(files), "stats": dict(stats),
               "elapsed_s": round(time.time() - t0, 1),
               "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if not args.dry_run:
        p = os.path.join(args.plan_dir,
                         "_postprocess_summary.json" if not args.skip_sidecars
                         else f"_postprocess_summary_rev{PP_REV}.json")
        json.dump(summary, open(p, "w"), ensure_ascii=False, indent=1)
    print(f"[pp] summary: {json.dumps(summary, ensure_ascii=False)}", flush=True)

    # ---- url_parse 标记（P1-3）----
    if not args.skip_urlparse and not args.dry_run:
        print("[pp] marking url_parse results with page_mismatch", flush=True)
        rows = []
        changed = 0
        for k, v in results.items():
            nk = norm_url(k)
            n_same = len(norm_keys[nk])
            dom_changed = bool(host(k) and host(v.get("final_url") or "")
                               and host(k) != host(v.get("final_url") or ""))
            pm = {"ambiguous_group": n_same > 1, "n_same_path": n_same, "domain_changed": dom_changed}
            v["page_mismatch"] = pm
            if pm["ambiguous_group"] or dom_changed:
                changed += 1
                rows.append({"url": k, "final_url": v.get("final_url"), **pm})
        tmp = args.url_parse + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(parse, f, ensure_ascii=False, indent=1)
        os.replace(tmp, args.url_parse)
        up = os.path.join(os.path.dirname(args.url_parse), "page_mismatch_urls.jsonl")
        with open(up, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[pp] url_parse marked: {changed}/{len(results)} flagged -> {up}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())