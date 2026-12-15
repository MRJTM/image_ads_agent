#!/usr/bin/env python3
"""plan_infer → plan_infer_en 翻译质检（纯文本统计，轻量）。

输出到 --out-dir：
  qc.json                      成功率 / CJK 残留 / 句数与 chunk 数分布对比
  samples_50.md                随机 50 条中英对照（plan + 含中文的 prompt）
  sentence_mismatch.jsonl      句数不一致的条目（cid、中英句数、原文、译文）

  python3 code/reward/ctr/misc/qc_plan_translation.py --out-dir tmp/output/<run>/translation_qc
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.data.prepare_plan_feats import chunks_of, split_plan  # noqa: E402
from code.reward.ctr.data.prepare_plan_feats_multi import load_records  # noqa: E402
from code.paths import REPO_ROOT  # noqa: E402

FEED = os.path.join(str(REPO_ROOT), "tmp/benchmark/20261001_20261030_feed")
CJK = re.compile(r"[　-〿぀-ヿ㐀-䶿一-鿿가-힯豈-﫿！-｠]")
HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")


def hist(xs):
    c = collections.Counter(xs)
    return {str(k): c[k] for k in sorted(c)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-samples", type=int, default=50)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    zh = dict(load_records(plan_dir=os.path.join(FEED, "feature/20261124_plan_infer_gemini-3.8-flash")))
    en = dict(load_records(refresh=True, plan_dir=os.path.join(FEED, "feature/20261201_plan_infer_en_gemini-3.8-flash")))
    miss = sorted(set(zh) - set(en))

    n_chars = n_cjk = 0
    p_chars = p_cjk = 0
    rec_with_cjk = 0
    query_changed = 0
    sz, se, cz, ce = [], [], [], []
    mism = []
    prompt_tr = 0
    for cid, r in en.items():
        z = zh[cid]
        pe = r.get("plan") or ""
        n_chars += len(pe)
        n_cjk += len(CJK.findall(pe))
        any_cjk = bool(CJK.search(pe))
        for k, v in (r.get("imgs") or {}).items():
            p = (v or {}).get("prompt") or ""
            p_chars += len(p)
            p_cjk += len(CJK.findall(p))
            any_cjk |= bool(CJK.search(p))
            if p != (((z.get("imgs") or {}).get(k) or {}).get("prompt") or ""):
                prompt_tr += 1
        rec_with_cjk += any_cjk
        query_changed += (r.get("query") or "") != (z.get("query") or "")
        a_, b_ = len(split_plan(z.get("plan") or "")), len(split_plan(pe))
        sz.append(a_); se.append(b_)
        cz.append(len(chunks_of(z))); ce.append(len(chunks_of(r)))
        if a_ != b_:
            mism.append({"cid": cid, "n_zh": a_, "n_en": b_, "zh": z.get("plan"), "en": pe})

    n = len(en)
    d_sent = [b - a for a, b in zip(sz, se)]
    d_chunk = [b - a for a, b in zip(cz, ce)]
    zh_han_ratio = [len(HAN.findall(r.get("plan") or "")) / max(len(r.get("plan") or ""), 1) for r in zh.values()]
    qc = {
        "src_records": len(zh), "en_records": n, "success_rate": n / max(len(zh), 1), "missing": miss[:50],
        "n_missing": len(miss),
        "zh_plan_han_ratio_median": sorted(zh_han_ratio)[len(zh_han_ratio) // 2],
        "en_plan_cjk_ratio": n_cjk / max(n_chars, 1), "en_prompt_cjk_ratio": p_cjk / max(p_chars, 1),
        "en_records_with_any_cjk": rec_with_cjk, "query_changed": query_changed,
        "prompts_translated": prompt_tr,
        "sent_zh_hist": hist(sz), "sent_en_hist": hist(se),
        "sent_mean_zh": sum(sz) / n, "sent_mean_en": sum(se) / n,
        "sent_equal_frac": sum(x == 0 for x in d_sent) / n, "sent_delta_hist": hist(d_sent),
        "chunk_zh_hist": hist(cz), "chunk_en_hist": hist(ce),
        "chunk_mean_zh": sum(cz) / n, "chunk_mean_en": sum(ce) / n,
        "chunk_equal_frac": sum(x == 0 for x in d_chunk) / n, "chunk_delta_hist": hist(d_chunk),
    }
    json.dump(qc, open(os.path.join(a.out_dir, "qc.json"), "w"), ensure_ascii=False, indent=2)
    with open(os.path.join(a.out_dir, "sentence_mismatch.jsonl"), "w") as f:
        for m in mism:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    rng = random.Random(0)
    pick = rng.sample(sorted(en), min(a.n_samples, n))
    lines = ["# plan 翻译抽样（50 条，random seed 0）", "",
             f"来源 `plan_infer/` → `plan_infer_en/`；句数按 `split_plan` 统计。", ""]
    for i, cid in enumerate(pick, 1):
        z, r = zh[cid], en[cid]
        lines += [f"## {i}. `{cid}`  query: {r.get('query')}",
                  f"- 句数 中/英：{len(split_plan(z.get('plan') or ''))} / {len(split_plan(r.get('plan') or ''))}；"
                  f"chunk 中/英：{len(chunks_of(z))} / {len(chunks_of(r))}",
                  f"- **ZH**：{z.get('plan')}", f"- **EN**：{r.get('plan')}"]
        for k, v in (z.get("imgs") or {}).items():
            pz = (v or {}).get("prompt") or ""
            if CJK.search(pz):
                lines += [f"- prompt {k} ZH：{pz}", f"- prompt {k} EN：{((r.get('imgs') or {}).get(k) or {}).get('prompt')}"]
        lines.append("")
    open(os.path.join(a.out_dir, "samples_50.md"), "w").write("\n".join(lines))
    print(json.dumps({k: v for k, v in qc.items() if not k.endswith("hist") and k != "missing"}, ensure_ascii=False))
    print("sent_delta_hist", qc["sent_delta_hist"], "chunk_delta_hist", qc["chunk_delta_hist"])


if __name__ == "__main__":
    main()
