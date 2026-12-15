#!/usr/bin/env python3
"""任务 F 阶段 A：FLUX 渲染一致性检验 —— 抽样 + 渲染任务清单。

pair 全集与 I0（W2 cv_image_vs_plan.common_rows）完全相同：strict_ok=1 且两侧有 l14 + plan_emb_E0_en。
1. 巨型 campaign = strict 公共 pair 数 top-3；候选 = fold∈{0,2,3} 的其余 campaign。
2. 合格 campaign：camp_eq 口径合格（≥5 对 L0 pair 且两类都有），且 ≥3 个 carousel 有 plan_infer_en（status=ok、
   至少一个非空 prompt）——Spearman 至少要 3 个点。
3. 固定种子抽 200 个合格 campaign，每个随机取 ≤6 个有 plan 的 carousel。
4. 渲染清单与 RL rollout 一致：plan 的 img key 按数字排序取前 IMGS_PER_PLAN=2 个；refs 按 RL 的方式解析
   （code/agent/data/dataset._build_refs → planner.build_candidates 的 R0..R2 → local_path）；seed = rollout.stable_seed
   (cid, plan_idx, key)，plan_idx=0/1 即两个渲染 seed。

  python flux_consist_sample.py --out-dir <run_dir>
产物：<run_dir>/sample_manifest.json（campaign/carousel 清单 + 每张渲染图的 prompt/refs/seed）、sample_stats.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)
import importlib.util  # noqa: E402
from code.reward.ctr.eval import cv_image_vs_plan as W2  # noqa: E402  （会把 code/reward/ctr 的 dataset 占成 sys.modules["dataset"]）
from code.agent.inference import planner  # noqa: E402

# code/agent/data/dataset.py 与 ctr 的 dataset 同名：按文件路径另起模块名加载（只用 _build_refs / normalize_url / 源路径）
_spec = importlib.util.spec_from_file_location("rl_dataset", os.path.join(REPO, "code", "agent", "data", "dataset.py"))
RLD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RLD)

FEED = W2.FEED
PLAN_DIR = os.path.join(FEED, "feature/20261201_plan_infer_en_gemini-3.8-flash")
IMGS_PER_PLAN = 2  # submit.yaml IMGS_PER_PLAN


def stable_seed(case_id, plan_idx, img_key):
    """= code/agent/inference/rollout.stable_seed（rollout 会 import score_carousel，这里复制避免拉起重依赖）。"""
    h = hashlib.sha1(f"{case_id}:p{plan_idx}:{img_key}".encode("utf-8")).hexdigest()
    return 20261121 + int(h[:8], 16) % (2 ** 31 - 1)


def img_no(key):
    d = "".join(ch for ch in str(key) if ch.isdigit())
    return int(d) if d else 9999


def load_plan(cid):
    p = os.path.join(PLAN_DIR, f"{cid}.json")
    if not os.path.isfile(p):
        return None
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception:
        return None
    imgs = d.get("imgs")
    if d.get("status") != "ok" or not isinstance(imgs, dict):
        return None
    keys = sorted(imgs.keys(), key=img_no)[:IMGS_PER_PLAN]
    items = [(k, imgs[k]) for k in keys if isinstance(imgs[k], dict) and str(imgs[k].get("prompt") or "").strip()]
    if not items:
        return None
    return d, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-camp", type=int, default=200)
    ap.add_argument("--max-car", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    rows = W2.common_rows()
    pairs_by_c = collections.Counter(r["campaign_id"] for r in rows)
    giant = [c for c, _ in pairs_by_c.most_common(3)]
    fold_of = {}
    by_c = collections.defaultdict(list)
    for r in rows:
        by_c[r["campaign_id"]].append(r)
        fold_of[r["campaign_id"]] = r["_fold"]
    cand = sorted(c for c in by_c if fold_of[c] in (0, 2, 3) and c not in giant)

    # RL 方式的参考图：carousels.json external_url -> url_parse url_map -> manifest page images
    cars = RLD.load_json(RLD.CAROUSELS)
    up = RLD.load_json(RLD.URL_PARSE)
    man = RLD.load_json(RLD.URL_PARSE_MANIFEST)
    url_map, pages = up.get("url_map") or {}, man.get("pages") or {}

    def rl_refs(cid):
        car = cars.get(cid) or {}
        orig = car.get("external_url") or ""
        norm = RLD.normalize_url(orig)
        key = url_map.get(orig) or url_map.get(norm) or norm
        refs = RLD._build_refs(pages.get(key) or {})
        return {c["id"]: c["local_path"] for c in planner.build_candidates({"reference_images": refs})}

    elig, plan_cache, stats = [], {}, collections.Counter()
    for c in cand:
        rs = by_c[c]
        y = [r["_y0"] for r in rs]
        if not (len(rs) >= 5 and 0 < sum(y) < len(y)):
            stats["camp_not_campeq_eligible"] += 1
            continue
        cars_c = sorted({r[f"aweme_{s}"].strip() for r in rs for s in "ab"})
        ok = []
        for cid in cars_c:
            if cid not in plan_cache:
                plan_cache[cid] = load_plan(cid)
            if plan_cache[cid] is not None:
                ok.append(cid)
        if len(ok) < 3:
            stats["camp_lt3_plans"] += 1
            continue
        elig.append((c, ok))
    rng = random.Random(a.seed)
    picked = rng.sample(elig, min(a.n_camp, len(elig)))
    picked.sort(key=lambda x: x[0])

    camps, jobs = [], []
    n_ref_hit = collections.Counter()
    for c, ok in picked:
        sel = sorted(rng.sample(ok, min(a.max_car, len(ok))))
        camps.append({"campaign_id": c, "fold": fold_of[c], "n_pairs_strict": len(by_c[c]),
                      "n_carousels_with_plan": len(ok), "carousels": sel})
        for cid in sel:
            d, items = plan_cache[cid]
            cands = rl_refs(cid)
            for key, spec in items:
                want = list(spec.get("ref") or [])
                refs = [cands[r] for r in want if r in cands]
                n_ref_hit["wanted" if want else "no_ref"] += 1
                n_ref_hit["resolved" if refs else ("dropped" if want else "none")] += 1
                for pidx in (0, 1):
                    jobs.append({"job": len(jobs), "campaign_id": c, "carousel_id": cid, "key": key,
                                 "seed_idx": pidx, "seed": stable_seed(cid, pidx, key),
                                 "prompt": str(spec["prompt"]).strip(), "ref_ids": want, "refs": refs,
                                 "n_carousel_imgs": d.get("n_carousel_imgs")})
    man_out = {"seed": a.seed, "giant_campaigns": giant, "imgs_per_plan": IMGS_PER_PLAN,
               "flux": {"model": "flux-3-klein", "steps": 8, "size": [768, 1344]},
               "campaigns": camps, "jobs": jobs}
    json.dump(man_out, open(os.path.join(a.out_dir, "sample_manifest.json"), "w"), ensure_ascii=False, indent=1)
    st = {"n_common_pairs": len(rows), "giant": {g: pairs_by_c[g] for g in giant},
          "n_candidate_campaigns_f023_nongiant": len(cand), "n_eligible": len(elig), "n_picked": len(picked),
          "n_carousels": sum(len(x["carousels"]) for x in camps), "n_prompts": len(jobs) // 2, "n_images": len(jobs),
          "ref_resolution_per_prompt": dict(n_ref_hit), "filter": dict(stats)}
    json.dump(st, open(os.path.join(a.out_dir, "sample_stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
