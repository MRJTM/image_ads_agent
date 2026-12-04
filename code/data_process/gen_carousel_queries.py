#!/usr/bin/env python3
"""为 carousels.json 中的每个 carousel 生成 20 个带相关性分级的 query。

输入:
  - carousels.json            : carousel 信息(核心是 image_urls)
  - url_parse_res.json        : 落地页解析结果,以 url 为 key(这里只用解析出的文本)
  - search_carousel_post_hoc_show50.json : 线上 search <query, carousel> 参考

做法:
  1. 证据 = carousel 标题/类目/广告主/国家 + 落地页解析文本 + 线上参考 query
     + carousel 图片(多模态)
  2. 多模态模型一次调用同时生成并打分:每个分数区间 6 条候选,返回 query + score + reason
     - 默认 gemini-3.6-flash(ToAPIs)
     - 可切换 deepseek-flash(DeepSeek 官方 API,支持图片输入)
  3. 按分数归类:高 0.8-1 / 中 0.5-0.8 / 低 0.1-0.5 / 不相关 <0.1
  4. 某区间不足 5 条时补生成;最终每个区间保留 5 条

输出:
  - carousel_query_gen_res.json : {carousel_id: {"高相关":[5],"中相关":[5],"低相关":[5],"不相关":[5]}}
  - carousel_query_gen_scores.json : {carousel_id: {query: {score,label,reason}}}(审计用)
  - carousel_query_cache/<carousel_id>.json : 单 carousel 断点缓存

用法:
  # 默认 Gemini(ToAPIs,环境变量 TOAPIS_API_KEY)
  python3 code/data_process/gen_carousel_queries.py \
      --carousels-json tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_info/carousels.json \
      --url-parse-json tmp/benchmark/carousel_reward/20261001_20261030_feed/url_parse/url_parse_res.json \
      --search-ref-json tmp/benchmark/carousel_reward/20261003_20261017_search_3d/search_carousel_post_hoc_show50.json \
      --out-json tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_query/carousel_query_gen_res.json \
      --cache-dir tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_query_cache

  # DeepSeek 官方 API(环境变量 DEEPSEEK_API_KEY)
  ... --provider deepseek --deepseek-effort low
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_landing_pages as P  # noqa: E402

PROVIDER = "gemini"
MODEL = "gemini-3.6-flash"
DEEPSEEK_BASE = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_EFFORT = "low"
LOCAL_BASE = "http://127.0.0.1:8000/v1"
PROMPT_VARIANT = "v1"
LEVELS = ["高相关", "中相关", "低相关", "不相关"]
N_PER_LEVEL = 5
GEN_PER_LEVEL = 6
MAX_IMAGES = 5

COMBINED_PROMPT = """You generate AND score search queries for training an ad relevance reward model.

CAROUSEL EVIDENCE (JSON; the landing page is described by its parsed product/service facts AND its image descriptions/captions/OCR; no landing-page images are attached):
{evidence}

REFERENCE QUERIES from online search (style reference only; may be in other languages; never copy product facts from them):
{refs}

TASK:
Produce exactly {n} realistic English search queries for EACH relevance range below, and assign each query a score 0-1 using the definitions. Return one flat JSON array in random order.

Definitions:
- 0.8-1.0 高相关 (high): the subject aligns. If the query only states the subject (no detail), it is high. If it states a detail (brand, function, attribute, selling point, origin, size, color, material, etc.), that detail MUST be visibly supported by the carousel images or the parsed product text.
- 0.5-0.8 中相关 (medium): the subject aligns, and the query states a detail that is NOT evidenced by the images/text but is also NOT contradicted (it could plausibly be true).
- 0.1-0.5 低相关 (low): the subject aligns, but the query states a detail that is CONTRADICTED by the images/text (e.g. wrong color/material/function/size).
- 0.0 不相关 (irrelevant): the query targets a DIFFERENT product category (not the carousel's product).

Rules:
- Real user search queries: 2-8 words, lowercase, no punctuation, no quotes.
- Do not duplicate or near-duplicate queries.
- High queries must be fully verifiable from the evidence.
- Medium queries must be plausible but not verifiable.
- Low queries must contain a clear contradiction.
- Irrelevant queries must be a different category.
- Use the attached carousel images as primary visual evidence; use the landing page parsed product/service facts AND the landing-page image descriptions/captions/OCR as text evidence.
- If the carousel is a service (education, real estate, event, etc.), treat the service as the subject.
Return ONLY a valid JSON array, no markdown:
[{{"query":"...","score":0.93,"reason":"..."}}]
"""

QWEN_PROMPT = """You generate AND score search queries for training an ad relevance reward model.

STEP 1 - SUBJECT (do this silently): from the evidence, identify the subject = the product or service category (e.g. "pizza buy-one-get-one deal", "online casino free spins", "apartment for sale") plus the brand if any. Every query you write must be a search query a real user could type.

CAROUSEL EVIDENCE (JSON; landing page is described by parsed product facts AND image captions/OCR):
{evidence}

REFERENCE QUERIES from online search (style reference only; never copy product facts from them):
{refs}

TASK: produce exactly {n} realistic English search queries for EACH of the four levels below, score each 0-1, and give a one-sentence reason.

Level definitions (strict):
- 高相关 (0.8-1.0): the query has the SAME subject. Either it only names the subject, or every extra detail it adds is directly supported by the evidence.
- 中相关 (0.5-0.8): the query has the SAME subject plus ONE detail that the evidence neither supports nor contradicts (plausible, could be true).
- 低相关 (0.1-0.5): the query has the SAME subject plus a detail that CONTRADICTS the evidence: wrong location, wrong size/number/quantity, wrong material/color, wrong feature, wrong price, wrong audience. The reason must name the exact contradiction.
- 不相关 (0.0): the query targets a DIFFERENT product or service category. It MUST NOT contain the brand name, the product noun, or any distinctive word of the subject phrase.

HARD RULES (violating any of these invalidates the answer):
1. Before returning, check every 不相关 query: if it still contains any subject word or the brand, rewrite it to a clearly different category (e.g. for a pizza ad use earbuds, car insurance, flights, coffee beans).
2. NEVER place a query that repeats the ad's own claim or offer (e.g. its discount, its product name) in 低相关 - that is 高相关.
3. 低相关 queries must all be about the subject; 不相关 queries must all be about something else.
4. 2-8 words, lowercase, natural user phrasing, no punctuation, no quotes.
5. No duplicate or near-duplicate queries across all four levels.
6. Every "reason" must state the subject and, for 低相关, the exact contradicted detail; for 不相关, the different category.

Return ONLY a valid JSON array, no markdown:
[{{"query":"...","score":0.93,"reason":"..."}}]
"""

EXTRA_PROMPT = """You generate AND score additional search queries for an ad relevance model.

CAROUSEL EVIDENCE (JSON):
{evidence}

Existing queries (do NOT repeat or paraphrase any of these):
{existing}

TASK:
Produce exactly these NEW queries with scores, in English:
{needs}

Definitions:
- 0.8-1.0 高相关: subject aligned; details (if any) fully supported by images/parsed text/image descriptions.
- 0.5-0.8 中相关: subject aligned; a detail is not evidenced and not contradicted (ambiguous).
- 0.1-0.5 低相关: subject aligned; a detail is contradicted by the evidence.
- 0.0 不相关: a different product category.
Rules: real user queries, 2-8 words, lowercase, no punctuation; no duplicates with existing queries.
Return ONLY a JSON array:
[{{"query":"...","score":0.3,"reason":"..."}}]
"""


# ---------------------------------------------------------------- input
def load_json(path):
    with open(path) as f:
        return json.load(f)


def _save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def build_ref_index(ref):
    by_vertical = defaultdict(list)
    all_q = []
    for r in ref.values():
        qs = list((r.get("post_hoc") or {}).keys())
        all_q.extend(qs)
        for vt in r.get("vertical_tags") or []:
            by_vertical[(vt.get("l1"), vt.get("l2"))].extend(qs)
    by_vertical = {k: list(dict.fromkeys(v)) for k, v in by_vertical.items()}
    return by_vertical, list(dict.fromkeys(all_q))


def get_refs(cid, car, ref, by_vertical, all_q):
    r = ref.get(cid)
    if r:
        ph = r.get("post_hoc") or {}
        qs = sorted(ph, key=lambda q: (ph[q].get("show", 0), ph[q].get("click", 0)), reverse=True)
        return qs[:8], "direct"
    pool = by_vertical.get((car.get("l1_vertical_tag"), car.get("l2_vertical_tag"))) or all_q
    if not pool:
        return [], "none"
    h = int(hashlib.sha1(cid.encode()).hexdigest(), 16)
    start = h % len(pool)
    qs = [pool[(start + i) % len(pool)] for i in range(min(5, len(pool)))]
    return list(dict.fromkeys(qs)), "vertical/global"


def build_evidence(car, parsed):
    """落地页解析结果只用文本:商品/服务信息 + 落地页图片描述(caption/OCR/alt),不送图。"""
    p = (parsed or {}).get("product") or {}
    pt = (parsed or {}).get("page_text") or {}
    price = p.get("price") or {}
    img_desc = []
    for im in (parsed or {}).get("images") or []:
        cap = str(im.get("caption") or "").strip()
        ocr = str(im.get("ocr_text") or "").strip()
        alt = str(im.get("alt") or "").strip()
        if not (cap or ocr or alt):
            continue
        img_desc.append({
            "role": im.get("role"),
            "caption": cap[:300],
            "ocr_text": ocr[:200],
            "alt": alt[:200],
        })
    ev = {
        "title": car.get("title"),
        "advertiser": car.get("advertiser_name"),
        "brand": car.get("advertiser_brand_name") or p.get("brand"),
        "vertical": [car.get(f"l{i}_vertical_tag") for i in range(1, 5)],
        "country": car.get("deliver_country_code"),
        "product_name": p.get("name"),
        "product_brand": p.get("brand"),
        "category_path": p.get("category_path"),
        "description": (p.get("description") or "")[:600],
        "selling_points": (p.get("selling_points") or [])[:6],
        "attributes": dict(list((p.get("attributes") or {}).items())[:10]),
        "price": price if price.get("amount") is not None else None,
        "page_meta_description": (pt.get("meta_description") or "")[:300],
        "page_bullets": (pt.get("bullets") or [])[:8],
        "page_spec": (pt.get("spec_table") or [])[:3],
        "landing_page_image_descriptions": img_desc[:6],
    }
    return {k: v for k, v in ev.items() if v not in (None, "", [], {})}


def load_images(car):
    """carousel 图片 -> base64 data URL(多模态输入);不包含落地页图片。"""
    urls = (car.get("image_urls") or [])[:MAX_IMAGES]
    if not urls:
        return []
    with ThreadPoolExecutor(max_workers=min(len(urls), 5)) as ex:
        data = list(ex.map(P._image_data_url, urls))
    return [d or u for d, u in zip(data, urls)]


# ---------------------------------------------------------------- llm
def normalize_q(q):
    q = str(q or "").strip().lower()
    q = q.strip("\"'`“”‘’ ")
    q = " ".join(q.split())
    return q


def _dedupe(qs):
    out, seen = [], set()
    for q in qs:
        q = normalize_q(q)
        if q and q not in seen:
            seen.add(q)
            out.append(q)
    return out


def _parse_array(text):
    """容错解析 JSON array:允许 markdown fence 和未转义的控制字符。"""
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    idx = s.find("[")
    if idx < 0:
        raise ValueError("no json array found")
    return json.loads(s[idx:], strict=False)


def score_label(score):
    if score >= 0.8:
        return "高相关"
    if score >= 0.5:
        return "中相关"
    if score >= 0.1:
        return "低相关"
    return "不相关"


def _deepseek_chat(messages, max_tokens, temperature, retries=3):
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY not set")
    last = None
    for attempt in range(retries):
        try:
            payload = {"model": MODEL, "messages": messages,
                       "temperature": temperature, "max_tokens": max_tokens}
            if DEEPSEEK_EFFORT:
                payload["effort"] = DEEPSEEK_EFFORT
            r = requests.post(f"{DEEPSEEK_BASE}/chat/completions", json=payload,
                              headers={"Authorization": f"Bearer {key}"}, timeout=300)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After") or 5))
                continue
            if r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            j = r.json()
            if "choices" not in j:
                raise RuntimeError(str(j)[:300])
            ch = j["choices"][0]
            msg = ch.get("message") or {}
            usage = j.get("usage") or {}
            P._track_usage(MODEL, usage)
            return msg.get("content") or "", usage, ch.get("finish_reason")
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"deepseek chat failed: {last}")


def _local_chat(messages, max_tokens, temperature, retries=3):
    """本地 vLLM/SGLang 的 OpenAI 兼容接口（Qwen3.5 等）。"""
    last = None
    for attempt in range(retries):
        try:
            payload = {"model": MODEL, "messages": messages,
                       "temperature": temperature, "max_tokens": max_tokens,
                       "chat_template_kwargs": {"enable_thinking": False}}
            r = requests.post(f"{LOCAL_BASE}/chat/completions", json=payload, timeout=600)
            if r.status_code == 429:
                time.sleep(3 * (attempt + 1)); continue
            if r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                time.sleep(2 * (attempt + 1)); continue
            r.raise_for_status()
            j = r.json()
            ch = j["choices"][0]
            usage = j.get("usage") or {}
            P._track_usage(MODEL, usage)
            return (ch.get("message") or {}).get("content") or "", usage, ch.get("finish_reason")
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"local chat failed: {last}")


def _chat_with_images(prompt, images, max_tokens, temperature):
    content = [{"type": "text", "text": prompt}]
    for i, src in enumerate(images):
        content.append({"type": "text", "text": f"Carousel image {i+1}:"})
        content.append({"type": "image_url", "image_url": {"url": src}})
    messages = [{"role": "user", "content": content}]
    if PROVIDER == "deepseek":
        return _deepseek_chat(messages, max_tokens, temperature)
    if PROVIDER == "local":
        return _local_chat(messages, max_tokens, temperature)
    return P.chat(MODEL, messages, max_tokens=max_tokens, temperature=temperature)


def gen_and_score(evidence, refs, images, n_per=GEN_PER_LEVEL, needs=None, existing=None, retries=2):
    """一次调用同时生成+打分;返回 [{query, score, label, reason}]。"""
    if needs:
        prompt = EXTRA_PROMPT.format(
            evidence=json.dumps(evidence, ensure_ascii=False),
            existing=json.dumps(existing or [], ensure_ascii=False),
            needs=json.dumps(needs, ensure_ascii=False),
        )
        max_tokens = 8000 if PROVIDER == "deepseek" else 500 + 110 * sum(needs.values())
    else:
        tmpl = QWEN_PROMPT if PROMPT_VARIANT == "v2" else COMBINED_PROMPT
        prompt = tmpl.format(
            evidence=json.dumps(evidence, ensure_ascii=False),
            refs=json.dumps(refs, ensure_ascii=False),
            n=n_per,
        )
        max_tokens = 12000 if PROVIDER == "deepseek" else 3500
    last = None
    for imgs, mode in ((images, "with_images"), ([], "text_only")):
        prompt_i = prompt if imgs else prompt + \
            "\nNo images are attached in this retry; rely on the parsed text evidence."
        for attempt in range(retries):
            try:
                text, _, finish = _chat_with_images(prompt_i, imgs, max_tokens, 0.7)
                try:
                    arr = _parse_array(text)
                except Exception:
                    arr = P.parse_json_text(text, "array")
                out = []
                for it in arr:
                    if not isinstance(it, dict):
                        continue
                    q = normalize_q(it.get("query"))
                    if not q:
                        continue
                    try:
                        s = float(it.get("score"))
                    except (TypeError, ValueError):
                        continue
                    s = max(0.0, min(1.0, s))
                    out.append({
                        "query": q,
                        "score": round(s, 3),
                        "label": score_label(s),
                        "reason": str(it.get("reason") or "")[:300],
                    })
                if out:
                    return out
            except Exception as e:
                last = f"{mode}/{type(e).__name__}: {str(e)[:120]}"
                time.sleep(1.5 * (attempt + 1))
    print(f"[WARN] gen_and_score failed: {last}", flush=True)
    return []


# ---------------------------------------------------------------- per carousel
def process_one(cid, car, parsed, ref, by_vertical, all_q, cache_dir, force):
    out_path = os.path.join(cache_dir, f"{cid}.json")
    if os.path.exists(out_path) and not force:
        try:
            with open(out_path) as f:
                cached = json.load(f)
            same_provider = cached.get("provider") == PROVIDER and cached.get("model") == MODEL
            if same_provider and all(len(cached.get("result", {}).get(k, [])) == N_PER_LEVEL for k in LEVELS):
                return "skip"
        except (OSError, ValueError):
            pass

    evidence = build_evidence(car, parsed)
    refs, ref_source = get_refs(cid, car, ref, by_vertical, all_q)
    images = load_images(car)
    warnings = []

    # round 0: generate + score
    candidates = gen_and_score(evidence, refs, images, n_per=GEN_PER_LEVEL)
    seen = set()
    uniq = []
    for c in candidates:
        if c["query"] not in seen:
            seen.add(c["query"])
            uniq.append(c)
    candidates = uniq
    if not candidates:
        warnings.append("generation_empty")

    buckets = {k: [] for k in LEVELS}
    for c in candidates:
        buckets[c["label"]].append(c)

    # extra rounds for deficient levels
    for _round in range(2):
        needs = {k: N_PER_LEVEL - len(buckets[k]) for k in LEVELS
                 if len(buckets[k]) < N_PER_LEVEL}
        if not needs:
            break
        extra = gen_and_score(evidence, refs, images, needs=needs,
                              existing=[c["query"] for c in candidates])
        new = []
        for c in extra:
            if c["query"] not in seen:
                seen.add(c["query"])
                new.append(c)
        if not new:
            warnings.append("extra_empty")
            break
        candidates.extend(new)
        for c in new:
            buckets[c["label"]].append(c)

    # select 5 per level
    result = {k: [] for k in LEVELS}
    selected = set()
    for level in LEVELS:
        items = sorted(buckets[level], key=lambda c: c["score"], reverse=(level != "不相关"))
        for c in items:
            if len(result[level]) >= N_PER_LEVEL:
                break
            if c["query"] not in selected:
                result[level].append(c["query"])
                selected.add(c["query"])
    # fill short buckets from remaining candidates (closest score to target)
    for level in LEVELS:
        if len(result[level]) >= N_PER_LEVEL:
            continue
        target = {"高相关": 0.9, "中相关": 0.65, "低相关": 0.3, "不相关": 0.0}[level]
        pool = [c for c in candidates if c["query"] not in selected]
        pool.sort(key=lambda c: abs(c["score"] - target))
        for c in pool:
            if len(result[level]) >= N_PER_LEVEL:
                break
            result[level].append(c["query"])
            selected.add(c["query"])
        if len(result[level]) < N_PER_LEVEL:
            warnings.append(f"short_{level}")
        else:
            warnings.append(f"filled_{level}")

    scores = {c["query"]: {"score": c["score"], "label": c["label"], "reason": c["reason"]}
              for c in candidates}
    _save_json(out_path, {
        "carousel_id": cid,
        "result": result,
        "scores": scores,
        "ref_source": ref_source,
        "refs": refs,
        "warnings": warnings,
        "model": MODEL,
        "provider": PROVIDER,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    return "ok"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--carousels-json", required=True)
    ap.add_argument("--url-parse-json", required=True)
    ap.add_argument("--search-ref-json", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--scores-json", default="", help="审计用分数输出;缺省为 out-json 同目录 carousel_query_gen_scores.json")
    ap.add_argument("--provider", choices=["gemini", "deepseek", "local"], default="gemini",
                    help="gemini=ToAPIs; deepseek=DeepSeek 官方 API; local=本地 vLLM/SGLang")
    ap.add_argument("--model", default="", help="覆盖默认模型名")
    ap.add_argument("--base-url", default="", help="local provider 的 OpenAI 兼容地址,如 http://127.0.0.1:8000/v1")
    ap.add_argument("--prompt-variant", choices=["v1", "v2"], default="v1", help="v2=更严格的分级约束(供本地模型用)")
    ap.add_argument("--deepseek-effort", choices=["low", "high", "max"], default="low",
                    help="DeepSeek reasoning effort(默认 low,生成 6x4 更稳定)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--ids-file", default="", help="只处理该文件中的 carousel id(JSON list 或每行一个)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    global PROVIDER, MODEL, DEEPSEEK_EFFORT, LOCAL_BASE, PROMPT_VARIANT
    PROVIDER = args.provider
    PROMPT_VARIANT = args.prompt_variant
    if args.base_url:
        LOCAL_BASE = args.base_url.rstrip("/")
    MODEL = args.model or ("deepseek-flash" if PROVIDER == "deepseek" else "gemini-3.6-flash")
    DEEPSEEK_EFFORT = args.deepseek_effort
    if PROVIDER == "deepseek" and not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("DEEPSEEK_API_KEY not set")

    cars = load_json(args.carousels_json)
    urlp = load_json(args.url_parse_json)
    ref = load_json(args.search_ref_json)
    by_vertical, all_q = build_ref_index(ref)
    um = urlp.get("url_map") or {}
    results_map = urlp.get("results") or {}

    ids = list(cars.keys())
    if args.ids_file:
        with open(args.ids_file) as f:
            if args.ids_file.endswith(".json"):
                wanted = json.load(f)
            else:
                wanted = [line.strip() for line in f if line.strip()]
        wanted = {str(x) for x in wanted}
        ids = [cid for cid in ids if cid in wanted]
    if args.sample:
        random.seed(args.seed)
        ids = random.sample(ids, min(args.sample, len(ids)))
    if args.limit:
        ids = ids[:args.limit]
    os.makedirs(args.cache_dir, exist_ok=True)
    print(f"[0] {len(ids)} carousels -> {args.cache_dir}", flush=True)

    def one(cid):
        car = cars[cid]
        key = um.get(car.get("external_url") or "")
        parsed = results_map.get(key) if key else None
        return process_one(cid, car, parsed, ref, by_vertical, all_q,
                           args.cache_dir, args.force)

    done = ok = skipped = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(one, ids):
            done += 1
            if r == "ok":
                ok += 1
            else:
                skipped += 1
            if done % 20 == 0 or done == len(ids):
                print(f"[gen] {done}/{len(ids)} ok={ok} skip={skipped} "
                      f"{time.time()-t0:.0f}s", flush=True)

    results, all_scores = {}, {}
    warn = Counter()
    for cid in ids:
        p = os.path.join(args.cache_dir, f"{cid}.json")
        if not os.path.exists(p):
            continue
        try:
            with open(p) as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        results[cid] = d.get("result") or {k: [] for k in LEVELS}
        all_scores[cid] = d.get("scores") or {}
        for w in d.get("warnings") or []:
            warn[w] += 1
    _save_json(args.out_json, results)
    scores_path = args.scores_json or os.path.join(os.path.dirname(args.out_json) or ".",
                                                   "carousel_query_gen_scores.json")
    _save_json(scores_path, all_scores)
    full = sum(1 for r in results.values()
               if all(len(r.get(k, [])) == N_PER_LEVEL for k in LEVELS))
    print(f"[done] {len(results)} carousels -> {args.out_json} | full_5x4={full} | "
          f"warnings={dict(warn)}", flush=True)
    print(f"[scores] {scores_path}", flush=True)
    if P._USAGE:
        print(f"[usage] {dict(P._USAGE)}", flush=True)


if __name__ == "__main__":
    main()
