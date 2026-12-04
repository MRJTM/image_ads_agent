#!/usr/bin/env python
"""Summarize imgctr_ckpt_eval.py output (base vs adapter) into summary.json + report tables.

Light-weight (json parsing only).  Usage:
  python code/rl/eval/summarize_ckpt_eval.py --out <run_dir> --tags base,step640
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import defaultdict

M = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUN = os.path.join(M, "outputs/rl/imgctr_8gpu_v2_20261130/overlap1_steps3000")
VAL = os.path.join(M, "tmp/benchmark/carousel_reward/20261001_20261030_feed/image_gen_baseline/cases.json")
TRAIN = os.path.join(M, "outputs/rl/_dataset_cache/train_cases.json")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sign_p(pos, neg):
    n = pos + neg
    if n == 0:
        return None
    k = min(pos, neg)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_ci(d, B=2000, seed=0):
    if len(d) < 3:
        return None
    rnd = random.Random(seed)
    ms = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(B))
    return [round(ms[int(0.025 * B)], 3), round(ms[int(0.975 * B)], 3)]


def r3(x):
    return None if x is None else round(x, 4)


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.isfile(path) else []


def tag_stats(rows):
    n = len(rows)
    ok = [r for r in rows if r.get("parse_ok")]
    comp = [r for r in ok if r.get("complete")]
    sc = [r for r in comp if r.get("ctr") is not None]
    rel = [r for r in comp if r.get("rel_pass") is not None]
    return {
        "n_samples": n,
        "parse_fail": r3(1 - len(ok) / n) if n else None,
        "render_incomplete_of_parsed": r3(1 - len(comp) / len(ok)) if ok else None,
        "cjk_ratio": r3(mean([r.get("cjk_ratio") for r in ok])),
        "plan_chars": r3(mean([r.get("plan_chars") for r in ok])),
        "tokens": r3(mean([r.get("tokens") for r in rows])),
        "tokens_max": max([r.get("tokens") or 0 for r in rows], default=None),
        "n_imgs_plan": r3(mean([r.get("n_imgs_plan") for r in ok])),
        "wants_text": r3(mean([1.0 if r.get("wants_text") else 0.0 for r in comp])),
        "raw_ctr_mean": r3(mean([r["ctr"] for r in sc])),
        "rel_score_mean": r3(mean([r.get("rel_score") for r in rel])),
        "rel_pass_rate": r3(mean([1.0 if r["rel_pass"] else 0.0 for r in rel])),
        "rel_high_rate": r3(mean([1.0 if r.get("rel_label") == "高相关" else 0.0 for r in rel])),
        "ctr_wants_text": r3(mean([r["ctr"] for r in sc if r.get("wants_text")])),
        "ctr_no_text": r3(mean([r["ctr"] for r in sc if not r.get("wants_text")])),
    }


def per_case(rows, key, fail_value=None):
    d = defaultdict(list)
    for r in rows:
        v = r.get(key)
        if v is None and fail_value is not None:
            v = fail_value
        if v is not None:
            d[r["case_id"]].append(float(v))
    return {k: sum(v) / len(v) for k, v in d.items() if v}


def paired(a, b, subset=None):
    ids = [k for k in a if k in b and (subset is None or k in subset)]
    d = [b[k] - a[k] for k in ids]
    pos = sum(1 for x in d if x > 0)
    neg = sum(1 for x in d if x < 0)
    return {"n_cases": len(ids), "base_mean": r3(mean([a[k] for k in ids])),
            "new_mean": r3(mean([b[k] for k in ids])), "delta_mean": r3(mean(d)),
            "delta_ci95": boot_ci(d), "win_rate": r3(pos / len(ids)) if ids else None,
            "wins": pos, "losses": neg, "sign_p": r3(sign_p(pos, neg))}


def subsets():
    val = json.load(open(VAL))
    vid2url = {str(c["carousel_id"]): c.get("url") for c in val.values()}
    order = [str(c["carousel_id"]) for c in val.values()]
    seen = set()
    sp = os.path.join(RUN, "samples.jsonl")
    for l in open(sp, encoding="utf-8"):
        seen.add(json.loads(l)["case_id"])
    tr = json.load(open(TRAIN))
    id2url = {str(c.get("carousel_id")): c.get("url") for c in tr.values()}
    seen_urls = {id2url.get(s) for s in seen}
    unseen = {k for k, u in vid2url.items() if u not in seen_urls}
    return {"all100": set(order), "first20_trainval": set(order[:20]),
            "url_unseen_in_run": unseen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tags", default="base,step640")
    args = ap.parse_args()
    ta, tb = args.tags.split(",")
    A = load(os.path.join(args.out, ta, "samples.jsonl"))
    B = load(os.path.join(args.out, tb, "samples.jsonl"))
    S = subsets()
    res = {"tags": [ta, tb], "subset_sizes": {k: len(v) for k, v in S.items()},
           "per_tag": {ta: tag_stats(A), tb: tag_stats(B)}, "paired": {}}
    for name, sub in S.items():
        res["paired"][name] = {
            "raw_ctr_scored_only": paired(per_case(A, "ctr"), per_case(B, "ctr"), sub),
            "rel_score": paired(per_case(A, "rel_score"), per_case(B, "rel_score"), sub),
            "rel_pass": paired(
                per_case([dict(r, rp=None if r.get("rel_pass") is None else float(r["rel_pass"])) for r in A], "rp"),
                per_case([dict(r, rp=None if r.get("rel_pass") is None else float(r["rel_pass"])) for r in B], "rp"), sub),
            "cjk_ratio": paired(per_case(A, "cjk_ratio"), per_case(B, "cjk_ratio"), sub),
            "plan_chars": paired(per_case(A, "plan_chars"), per_case(B, "plan_chars"), sub),
            "wants_text": paired(
                per_case([dict(r, wt=None if not r.get("complete") else float(bool(r.get("wants_text")))) for r in A], "wt"),
                per_case([dict(r, wt=None if not r.get("complete") else float(bool(r.get("wants_text")))) for r in B], "wt"), sub),
            # failures (parse fail / incomplete render) counted as success=0
            "success_rate": paired(
                per_case([dict(r, s=float(r.get("ctr") is not None)) for r in A], "s"),
                per_case([dict(r, s=float(r.get("ctr") is not None)) for r in B], "s"), sub),
        }
    # text ablation: same plan, same seed, text instructions stripped
    abl = {}
    for t, rows in ((ta, A), (tb, B)):
        xs = [r for r in rows if r.get("abl_ctr") is not None and r.get("ctr") is not None]
        d = [r["abl_ctr"] - r["ctr"] for r in xs]
        pos = sum(1 for x in d if x > 0)
        neg = sum(1 for x in d if x < 0)
        dr = [r["abl_rel_score"] - r["rel_score"] for r in xs
              if r.get("abl_rel_score") is not None and r.get("rel_score") is not None]
        rpos = sum(1 for x in dr if x > 0)
        rneg = sum(1 for x in dr if x < 0)
        by_case_orig = per_case(xs, "ctr")
        by_case_abl = per_case(xs, "abl_ctr")
        by_case_rel_orig = per_case(xs, "rel_score")
        by_case_rel_abl = per_case(xs, "abl_rel_score")
        abl[t] = {"n": len(xs), "ctr_with_text": r3(mean([r["ctr"] for r in xs])),
                  "ctr_text_stripped": r3(mean([r["abl_ctr"] for r in xs])),
                  "delta_mean": r3(mean(d)), "delta_ci95": boot_ci(d),
                  "frac_stripped_better": r3(mean([1.0 if x > 0 else 0.0 for x in d])),
                  "wins": pos, "losses": neg, "sign_p": r3(sign_p(pos, neg)),
                  "per_case_ctr": paired(by_case_orig, by_case_abl),
                  "rel_delta_mean": r3(mean(dr)), "rel_sign_p": r3(sign_p(rpos, rneg)),
                  "per_case_rel": paired(by_case_rel_orig, by_case_rel_abl),
                  "rel_pass_with_text": r3(mean([float(r["rel_label"] != "低相关") for r in xs if r.get("rel_label")])),
                  "rel_pass_text_stripped": r3(mean([float(r["abl_rel_label"] != "低相关") for r in xs if r.get("abl_rel_label")]))}
    res["text_ablation"] = abl
    # in-training val images, rescored
    vr = load(os.path.join(args.out, "offline", "val_rescore.jsonl"))
    if vr:
        by = defaultdict(lambda: defaultdict(list))
        for r in vr:
            if r.get("ctr") is not None:
                by[r["val_step"]][r["case_id"]].append(r)
        out = {}
        base = {c: mean([x["ctr"] for x in v]) for c, v in by.get(0, {}).items()}
        for s in sorted(by):
            cm = {c: mean([x["ctr"] for x in v]) for c, v in by[s].items()}
            allr = [x for v in by[s].values() for x in v]
            out[str(s)] = {"n_plans": len(allr), "ctr_mean": r3(mean([x["ctr"] for x in allr])),
                           "rel_pass": r3(mean([float(x["rel_label"] != "低相关") for x in allr if x.get("rel_label")])),
                           "rel_score": r3(mean([x.get("rel_score") for x in allr])),
                           "one_image_frac": r3(mean([float(x["n_imgs"] == 1) for x in allr])),
                           "paired_vs_step0": paired(base, cm) if s else None}
        res["intraining_val_rescore"] = out
    json.dump(res, open(os.path.join(args.out, "summary.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
