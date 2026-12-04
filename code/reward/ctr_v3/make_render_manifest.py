#!/usr/bin/env python3
"""CTR RM v3 step 3: render manifest for extra generated orig/notext pairs (tie pairs for training + held-out check).

Carousels: units of labels_v2 with a plan_infer_en plan, excluding the 100 RL eval cases (image_gen_baseline/cases.json),
≤ --per-camp per campaign, random.Random(--seed). Prompts = the plan's first 2 image prompts (= RL IMGS_PER_PLAN);
refs resolved the RL way (same as code/reward/ctr_plan/flux_consist_sample.py); seed = rollout.stable_seed(cid, 0, key).
Each prompt is rendered twice with the same seed/refs: as is (orig) and with strip_text_prompt (notext), the
exact ablation of the step640 eval (code/rl/eval/imgctr_ckpt_eval.py).
Output: <out>/render_manifest.json  {"jobs": [... flux_consist_render.py job schema ...], "items": [... gen_feats items ...]}

  python make_render_manifest.py --out tmp/benchmark/carousel_reward/20261001_20261030_feed/ctr_v3/gen_render_v1 --n 1600
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

import v3common as C

sys.path.insert(0, str(C.REPO / "code/reward/ctr_plan"))
sys.path.insert(0, str(C.REPO / "code/agent"))
import flux_consist_sample as FCS  # noqa: E402  (load_plan, stable_seed, RLD, planner)


def strip_text_prompt(prompt):
    """verbatim copy of code/rl/eval/imgctr_ckpt_eval.strip_text_prompt (importing that module pulls in RL deps)."""
    import re
    rx = re.compile(r"text|overlay|font|headline|caption|typograph|letter|word|slogan|"
                    r"title|label|logo|['\"“‘]", re.I)
    parts = re.split(r"(?<=[.;!?])\s+", prompt.strip())
    kept = [x for x in parts if not rx.search(x)]
    return (" ".join(kept).strip() + " No text, no letters, no words, "
            "no typography anywhere in the image.").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1600)
    ap.add_argument("--per-camp", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--render-root", default="/mnt/local/localcache00/ctr_v3_render")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    units = C.load_units()
    eval_cids = {str(v["carousel_id"]) for v in json.load(open(C.FEED / "image_gen_baseline/cases.json")).values()}
    eval_camps = {u["campaign_id"] for u in units if u["aweme"] in eval_cids}
    by_c = collections.defaultdict(set)
    fold = {}
    for u in units:
        if u["aweme"] in eval_cids:
            continue
        by_c[u["campaign_id"]].add(u["aweme"]); fold[u["campaign_id"]] = u["fold"]
    rng = random.Random(a.seed)
    camps = sorted(by_c)
    rng.shuffle(camps)
    cars = FCS.RLD.load_json(FCS.RLD.CAROUSELS)
    up = FCS.RLD.load_json(FCS.RLD.URL_PARSE)
    man = FCS.RLD.load_json(FCS.RLD.URL_PARSE_MANIFEST)
    url_map, pages = up.get("url_map") or {}, man.get("pages") or {}

    def rl_refs(cid):
        car = cars.get(cid) or {}
        orig = car.get("external_url") or ""
        norm = FCS.RLD.normalize_url(orig)
        key = url_map.get(orig) or url_map.get(norm) or norm
        refs = FCS.RLD._build_refs(pages.get(key) or {})
        return {c["id"]: c["local_path"] for c in FCS.planner.build_candidates({"reference_images": refs})}

    picked = []
    # round-robin over campaigns so the sample spreads over many campaigns
    for rnd in range(a.per_camp):
        for c in camps:
            if len(picked) >= a.n:
                break
            cands = sorted(x for x in by_c[c] if x not in {p[1] for p in picked})
            rng.shuffle(cands)
            for cid in cands:
                pl = FCS.load_plan(cid)
                if pl is not None:
                    picked.append((c, cid, pl))
                    break
    jobs, items, st = [], [], collections.Counter()
    for c, cid, (d, its) in picked:
        cands = rl_refs(cid)
        imgs = {"orig": [], "notext": []}
        for key, spec in its:
            want = list(spec.get("ref") or [])
            refs = [cands[r] for r in want if r in cands]
            p = str(spec["prompt"]).strip()
            seed = FCS.stable_seed(cid, 0, key)
            for var, prompt in (("orig", p), ("notext", strip_text_prompt(p))):
                k = key if var == "orig" else f"{key}_notext"
                jobs.append({"job": len(jobs), "campaign_id": c, "carousel_id": cid, "key": k, "seed_idx": 0, "seed": seed,
                             "prompt": prompt, "ref_ids": want, "refs": refs, "variant": var})
                imgs[var].append(os.path.join(a.render_root, cid, f"{k}_s0.png"))
            st["prompts"] += 1
            st["prompt_mentions_text"] += int(FCS_wants_text(p))
        for var in ("orig", "notext"):
            items.append({"key": f"render|{cid}|0|{var}", "tag": "render", "case_id": cid, "carousel_id": cid, "g": 0,
                          "variant": var, "images": imgs[var], "rl_ctr": None, "campaign_id": c, "fold": fold[c]})
    folds = collections.Counter(fold[c] for c, _, _ in picked)
    stats = {"n_carousels": len(picked), "n_campaigns": len({c for c, _, _ in picked}), "n_jobs": len(jobs),
             "folds": dict(folds), "excluded_eval_cases": len(eval_cids), "eval_campaigns_also_used": len(eval_camps & {c for c, _, _ in picked}),
             **st}
    json.dump({"seed": a.seed, "render_root": a.render_root, "flux": {"model": "flux-3-klein", "steps": 8, "size": [768, 1344]},
               "stats": stats, "jobs": jobs, "items": items}, open(os.path.join(a.out, "render_manifest.json"), "w"), indent=0)
    print(json.dumps(stats, indent=1))


def FCS_wants_text(prompt):
    import re
    return bool(re.search(r"['\"“‘][^'\"”’]{2,}['\"”’]", prompt)
                or (re.search(r"overlay|headline|caption|bold (white )?text|text reading|text:", prompt, re.I)
                    and not re.search(r"\bno (visible |overlay )?text\b", prompt, re.I)))


if __name__ == "__main__":
    main()
