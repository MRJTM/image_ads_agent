#!/usr/bin/env python3
"""从 carousels.json 中分层抽取 1,000 个 carousel 作为验证集。

分层维度:
  - l2_vertical_tag(商品/服务大类)
  - 图片数量桶: 1 / 2 / 3-4 / 5-6 / 7+

约束:
  - 同一 external_url(落地页/商品)最多选 1 个 carousel,提升商品多样性
  - 配额按 carousel 总体分布比例分配,每个非空层至少 1 个

输出:
  - carousel_query_val1000_ids.json  : ["<carousel_id>", ...]
  - carousel_query_val1000_meta.json : 选择方法 + 总体/验证集分布对比
"""

import json
import math
import random
import sys
from collections import Counter, defaultdict

CARS = "tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_info/carousels.json"
OUT_IDS = "tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_query_val1000_ids.json"
OUT_META = "tmp/benchmark/carousel_reward/20261001_20261030_feed/carousel_query_val1000_meta.json"
N = 1000
SEED = 20261106


def bucket(n):
    n = int(n or 0)
    if n <= 1:
        return "1"
    if n == 2:
        return "2"
    if n <= 4:
        return "3-4"
    if n <= 6:
        return "5-6"
    return "7+"


def dist(counter):
    total = sum(counter.values()) or 1
    return {k: {"n": v, "pct": round(v * 100 / total, 2)} for k, v in sorted(counter.items())}


def main():
    cars = json.load(open(CARS))
    rng = random.Random(SEED)

    # carousel-level population by stratum
    pop = Counter()
    url_stratum = defaultdict(set)          # (l2, ib) -> set(url)
    url_candidates = defaultdict(list)      # (url, l2, ib) -> [carousel_id]
    url_to_ids = defaultdict(list)
    for cid, c in cars.items():
        l2 = c.get("l2_vertical_tag") or "Unknown"
        ib = bucket(c.get("n_images"))
        url = c.get("external_url") or cid
        pop[(l2, ib)] += 1
        url_stratum[(l2, ib)].add(url)
        url_candidates[(url, l2, ib)].append(cid)
        url_to_ids[url].append(cid)

    strata = sorted(pop, key=lambda k: (-pop[k], k))
    total = sum(pop.values())

    # quota: at least 1 per non-empty stratum, remaining proportional to carousel counts
    quota = {k: 1 for k in strata}
    remaining = N - len(strata)
    if remaining < 0:
        raise SystemExit(f"strata={len(strata)} > N={N}")
    wsum = sum(pop[k] for k in strata)
    raw = {k: remaining * pop[k] / wsum for k in strata}
    base = {k: int(math.floor(raw[k])) for k in strata}
    rem = N - sum(quota.values()) - sum(base.values())
    for k in sorted(strata, key=lambda k: raw[k] - base[k], reverse=True)[:max(0, rem)]:
        base[k] += 1
    for k in strata:
        quota[k] += base[k]

    def pick_carousel(url, l2, ib):
        cands = url_candidates.get((url, l2, ib)) or []
        if not cands:
            cands = [cid for cid in url_to_ids[url]
                     if bucket(cars[cid].get("n_images")) == ib]
        if not cands:
            cands = url_to_ids[url]
        # 同一落地页内优先曝光量更高的 carousel,保证指标稳定
        return max(cands, key=lambda cid: (
            (cars[cid].get("metrics") or {}).get("show_total") or 0,
            cars[cid].get("n_images") or 0,
            cid,
        ))

    selected_urls = set()
    selected_ids = []
    selected_stratum = Counter()

    for k in sorted(strata, key=lambda k: (-quota[k], k)):
        pool = [u for u in url_stratum[k] if u not in selected_urls]
        rng.shuffle(pool)
        take = min(quota[k], len(pool))
        for u in pool[:take]:
            cid = pick_carousel(u, *k)
            selected_urls.add(u)
            selected_ids.append(cid)
            selected_stratum[k] += 1

    # fill remaining slots from any unselected URL, prioritizing under-filled strata
    if len(selected_ids) < N:
        for k in strata:
            if len(selected_ids) >= N:
                break
            need = quota[k] - selected_stratum[k]
            if need <= 0:
                continue
            pool = [u for u in url_stratum[k] if u not in selected_urls]
            rng.shuffle(pool)
            for u in pool[:need]:
                cid = pick_carousel(u, *k)
                selected_urls.add(u)
                selected_ids.append(cid)
                selected_stratum[k] += 1
                if len(selected_ids) >= N:
                    break
    if len(selected_ids) < N:
        pool = [u for u in url_to_ids if u not in selected_urls]
        rng.shuffle(pool)
        for u in pool[:N - len(selected_ids)]:
            first = cars[url_to_ids[u][0]]
            cid = pick_carousel(u, first.get("l2_vertical_tag") or "Unknown",
                                bucket(first.get("n_images")))
            selected_urls.add(u)
            selected_ids.append(cid)
    selected_ids = selected_ids[:N]

    # distributions
    sel = [cars[cid] for cid in selected_ids]
    pop_l2 = Counter(k[0] for k in pop for _ in range(pop[k]))
    sel_l2 = Counter(c.get("l2_vertical_tag") or "Unknown" for c in sel)
    pop_ib = Counter()
    for k in pop:
        pop_ib[k[1]] += pop[k]
    sel_ib = Counter(bucket(c.get("n_images")) for c in sel)
    pop_l1 = Counter(c.get("l1_vertical_tag") or "Unknown" for c in cars.values())
    sel_l1 = Counter(c.get("l1_vertical_tag") or "Unknown" for c in sel)

    meta = {
        "n_requested": N,
        "n_selected": len(selected_ids),
        "method": "stratified by l2_vertical_tag x image-count bucket; at most 1 carousel per external_url",
        "seed": SEED,
        "unique_external_urls": len(selected_urls),
        "population_carousels": len(cars),
        "population_unique_urls": len(url_to_ids),
        "l2_distribution": {
            "population": dist(pop_l2),
            "validation": dist(sel_l2),
        },
        "image_bucket_distribution": {
            "population": dist(pop_ib),
            "validation": dist(sel_ib),
        },
        "l1_distribution": {
            "population": dist(pop_l1),
            "validation": dist(sel_l1),
        },
        "selected_strata": {f"{k[0]} | {k[1]}": v for k, v in sorted(selected_stratum.items())},
    }
    json.dump(selected_ids, open(OUT_IDS, "w"), ensure_ascii=False, indent=1)
    json.dump(meta, open(OUT_META, "w"), ensure_ascii=False, indent=1)
    print(f"[val] selected {len(selected_ids)} carousels from {len(selected_urls)} unique urls")
    print(f"[val] image buckets: population={dict(pop_ib)} | validation={dict(sel_ib)}")
    print(f"[val] l2: population={dict(pop_l2)}")
    print(f"[val] l2: validation={dict(sel_l2)}")
    print(f"[val] wrote {OUT_IDS} and {OUT_META}")


if __name__ == "__main__":
    main()
