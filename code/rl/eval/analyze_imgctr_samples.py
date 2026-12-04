#!/usr/bin/env python
"""Offline analysis of an img-ctr RL run's samples.jsonl (no GPU).

Outputs (to --out):
  bucket_stats.csv      per 50-step bucket: reward, CJK, length, #imgs, prompt
                        features, partial renders, rel reject, parse fail
  within_group_corr.json  step-range within-group (case-step demeaned)
                        Spearman of reward vs features
  examples_step{0,300,600}.md  plan + prompts + reward for manual review
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np

CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")


def cjk_ratio(s):
    chars = [c for c in (s or "") if not c.isspace()]
    return (sum(1 for c in chars if CJK.match(c)) / len(chars)) if chars else 0.0


def parse_completion(txt):
    try:
        a, b = txt.index("{"), txt.rindex("}")
        return json.loads(txt[a:b + 1])
    except Exception:  # noqa: BLE001
        return None


def features(r):
    obj = parse_completion(r.get("completion") or "")
    imgs = (obj or {}).get("imgs") or {}
    if not isinstance(imgs, dict):
        imgs = {}
    prompts = [str((v or {}).get("prompt") or "") for v in imgs.values() if isinstance(v, dict)]
    refs = sum(len((v or {}).get("ref") or []) for v in imgs.values() if isinstance(v, dict))
    recs = r.get("image_records") or []
    n_ok = sum(1 for x in recs if x.get("ok"))
    exp = min(2, len(imgs))
    ptxt = r.get("plan_text") or ""
    allp = " ".join(prompts)
    return {
        "reward": r.get("reward"),
        "score": r.get("score"),
        "plan_ok": bool(r.get("plan_ok")),
        "tokens": r.get("tokens") or 0,
        "plan_chars": len([c for c in ptxt if not c.isspace()]),
        "plan_cjk": cjk_ratio(ptxt),
        "prompt_cjk": cjk_ratio(allp),
        "n_imgs": len(imgs),
        "n_refs": refs,
        "prompt_words": np.mean([len(p.split()) for p in prompts]) if prompts else 0,
        "quoted_text": int(bool(re.search(r"['\"“‘][^'\"”’]{2,}['\"”’]", allp))),
        "no_text": int(bool(re.search(r"\bno (visible )?text\b|without text|no words", allp, re.I))),
        "partial": int(r.get("score") is not None and exp > 0 and n_ok < exp),
        "img_fail": int(r.get("score") is None),
        "rel_reject": int(r.get("rel_pass") is False),
    }


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5 or x.std() == 0 or y.std() == 0:
        return None
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corr-lo", type=int, default=550)
    ap.add_argument("--corr-hi", type=int, default=600)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = [json.loads(l) for l in open(args.samples, encoding="utf-8")]
    for r in rows:
        r["_f"] = features(r)

    # --- bucket stats
    keys = ["reward", "score", "tokens", "plan_chars", "plan_cjk", "prompt_cjk", "n_imgs",
            "n_refs", "prompt_words", "quoted_text", "no_text", "partial", "img_fail",
            "rel_reject"]
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["step"] // 50) * 50].append(r["_f"])
    lines = ["bucket,n," + ",".join(keys) + ",parse_fail"]
    for b in sorted(buckets):
        fs = buckets[b]
        vals = []
        for k in keys:
            v = [f[k] for f in fs if f[k] is not None and (k not in ("plan_cjk", "plan_chars", "prompt_cjk", "n_imgs", "prompt_words") or f["plan_ok"])]
            vals.append(f"{np.mean(v):.4f}" if v else "")
        pf = np.mean([not f["plan_ok"] for f in fs])
        lines.append(f"{b},{len(fs)}," + ",".join(vals) + f",{pf:.4f}")
    open(os.path.join(args.out, "bucket_stats.csv"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # --- within-group correlation (demean reward per case-step group, scored only)
    groups = defaultdict(list)
    for r in rows:
        if args.corr_lo <= r["step"] <= args.corr_hi and r["_f"]["score"] is not None:
            groups[(r["step"], r["case_id"])].append(r["_f"])
    feats = ["plan_cjk", "prompt_cjk", "plan_chars", "tokens", "n_imgs", "n_refs",
             "prompt_words", "quoted_text", "no_text", "partial"]
    dem = defaultdict(list)
    raw = defaultdict(list)
    for g, fs in groups.items():
        if len(fs) < 3:
            continue
        rw = np.array([f["score"] for f in fs], float)
        rwd = rw - rw.mean()
        for f, v in zip(fs, rwd):
            dem["reward"].append(v)
            raw["reward"].append(f["score"])
            for k in feats:
                xs = np.array([ff[k] for ff in fs], float)
                dem[k].append(f[k] - xs.mean())
                raw[k].append(f[k])
    res = {"step_range": [args.corr_lo, args.corr_hi], "n_groups": len(groups),
           "n": len(dem["reward"]), "within_group_spearman": {}, "pooled_spearman": {}}
    for k in feats:
        res["within_group_spearman"][k] = spearman(dem[k], dem["reward"])
        res["pooled_spearman"][k] = spearman(raw[k], raw["reward"])
    # mean score by n_imgs, within group
    by_n = defaultdict(list)
    for k_n, v in zip(dem["n_imgs"], dem["reward"]):
        pass
    for g, fs in groups.items():
        m = np.mean([f["score"] for f in fs])
        for f in fs:
            by_n[f["n_imgs"]].append(f["score"] - m)
    res["demeaned_score_by_n_imgs"] = {str(k): [round(float(np.mean(v)), 3), len(v)] for k, v in sorted(by_n.items())}
    by_p = defaultdict(list)
    for g, fs in groups.items():
        m = np.mean([f["score"] for f in fs])
        for f in fs:
            by_p[f["partial"]].append(f["score"] - m)
    res["demeaned_score_by_partial"] = {str(k): [round(float(np.mean(v)), 3), len(v)] for k, v in sorted(by_p.items())}
    json.dump(res, open(os.path.join(args.out, "within_group_corr.json"), "w"), indent=1)
    print(json.dumps(res, indent=1, ensure_ascii=False))

    # --- examples
    for st in (0, 300, 600):
        sel = [r for r in rows if r["step"] == st]
        out = [f"# step {st} samples ({len(sel)})\n"]
        bycase = defaultdict(list)
        for r in sel:
            bycase[r["case_id"]].append(r)
        for cid, rs in bycase.items():
            rs.sort(key=lambda r: -(r.get("reward") or -99))
            out.append(f"\n## case {cid}\n")
            for r in rs[:3] + rs[-2:]:
                obj = parse_completion(r.get("completion") or "") or {}
                imgs = obj.get("imgs") or {}
                out.append(f"- plan{r['plan_idx']} reward={r.get('reward')} tok={r.get('tokens')} "
                           f"cjk={cjk_ratio(r.get('plan_text')):.2f} n_imgs={len(imgs) if isinstance(imgs, dict) else '?'} rel={r.get('rel_pass')}\n"
                           f"  - plan: {(r.get('plan_text') or '')[:300]}\n")
                if isinstance(imgs, dict):
                    for k, v in list(imgs.items())[:3]:
                        if isinstance(v, dict):
                            out.append(f"  - {k} ref={v.get('ref')}: {str(v.get('prompt'))[:300]}\n")
                pp = [x.get("persist_path") for x in r.get("image_records") or []]
                out.append(f"  - images: {pp}\n")
        open(os.path.join(args.out, f"examples_step{st}.md"), "w").write("".join(out))


if __name__ == "__main__":
    main()
