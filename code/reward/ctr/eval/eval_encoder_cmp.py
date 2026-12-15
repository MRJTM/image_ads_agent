#!/usr/bin/env python3
"""plan-ctr RM 文本 encoder 对比实验的统一评估（严格口径 + 盲区检验 + 相对 E0 的 paired bootstrap）。

口径与 cmp_plan_vs_image.py 一致：
  - 评估 pair 来自 feed_pairs_all_v2_with_img_url.csv，经 PairDataset（show/ΔCTR≥20% 过滤）；
  - 严格 holdout：split_date=20261024 且两侧日期都 ≥ 切分点（strict_dates=True）；
  - 非严格：训练时的口径（max(date) ≥ 切分点），对照用；
  - train AUC：pairs_ctr20.csv 的训练侧（与训练一致）；
  - 所有 encoder 只在「各 encoder 特征 key 的交集」上评估，保证 pair 集合完全相同；
  - 用 ckpt.pt（最后一步，与 hermes4 的 cmp 一致，不用按非严格 val 选出来的 best.pt）。

盲区检验：严格 holdout pair 的两侧换成 plan_emb_<id>_noplan.npz（plan 字段置空后重编码），
  报告 AUC 下降；以及每个 campaign 组内「原分数 vs 去 plan 分数」的 Spearman（组内 ≥3 个 carousel）。

用法：
  python3 code/reward/ctr/eval/eval_encoder_cmp.py --exp tmp/output/<ts>_plan_rm_encoder_cmp
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
from code.reward.ctr.data.dataset import PairDataset, collate, load_rows  # noqa: E402
from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1  # noqa: E402

REPO = str(REPO_ROOT)
FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
CACHE = os.path.join(REPO, "tmp/cache/data")


def fast_auc(labels, scores):
    labels = np.asarray(labels) > 0.5
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(labels.sum()); n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s))
    _, first, counts = np.unique(s, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def build_model(run_dir, ckpt_name="ckpt.pt"):
    s = json.load(open(os.path.join(run_dir, "settings.json")))
    ck = torch.load(os.path.join(run_dir, ckpt_name), map_location="cpu")
    model = CTRRewardModelV1(struct_dim=ck["struct_dim"], vision_dim=s["vision_dim"], text_dim=s["text_dim"],
                           vision_arch=s.get("vision_arch", "pool"), fusion=s.get("fusion", "concat"),
                           adapter=bool(s.get("adapter", False)))
    model.load_state_dict(ck["model"])
    return model.eval(), ck, s


@torch.no_grad()
def score_ds(model, ds):
    """返回 pair 级 (a-b) 分数、label、campaign，以及每侧 (aweme, 单侧分数)。"""
    out, labels, camps, side = [], [], [], []
    for b in DataLoader(ds, batch_size=512, collate_fn=collate):
        va, ma, ta, qa, sa, _oa, _om, vb, mb, tb, qb, sb, _ob, _omb, y, camp = b
        s_a = model.score(va, ma, ta, qa, sa).view(-1)
        s_b = model.score(vb, mb, tb, qb, sb).view(-1)
        out.append((s_a - s_b).numpy()); labels.append(y.numpy()); camps.append(camp.numpy())
        side.append(np.stack([s_a.numpy(), s_b.numpy()], 1))
    return np.concatenate(out), np.concatenate(labels), np.concatenate(camps), np.concatenate(side)


def cluster_boot_idx(camps, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(camps)
    by = {c: np.where(camps == c)[0] for c in uniq}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        yield np.concatenate([by[c] for c in pick])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="实验目录（含各 run 子目录）")
    ap.add_argument("--split-date", type=int, default=20261024)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--baseline", default="E0")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()

    runs = sorted(d for d in os.listdir(args.exp)
                  if os.path.exists(os.path.join(args.exp, d, "done.json")))
    meta = {}
    for d in runs:
        s = json.load(open(os.path.join(args.exp, d, "settings.json")))
        meta[d] = {"enc": d.split("_s")[0], "seed": s.get("seed"), "feat": s["vision_emb_file"]}
    encs = sorted({m["enc"] for m in meta.values()})
    print(f"runs={len(runs)} encoders={encs}", flush=True)

    feats = {m["feat"]: None for m in meta.values()}
    for f in feats:
        feats[f] = load_npz(f)
    noplan = {}
    for f in feats:
        p = f[:-4] + "_noplan.npz" if not f.endswith("_whole.npz") else f[:-len("_whole.npz")] + "_noplan_whole.npz"
        if os.path.exists(p):
            noplan[f] = load_npz(p)
    common = set.intersection(*[set(v) for v in feats.values()])
    print(f"feature files={len(feats)} common keys={len(common)} noplan files={len(noplan)}", flush=True)
    text = load_npz(os.path.join(CACHE, "text_emb.npz"))
    # hermes4 文档里 0.5417 的口径：再与图像特征 vision_emb_l14 求交集（pair 更少），这里作为附加列
    with np.load(os.path.join(FEED, "feature/20261104_image_embedding_clip-L14", "vision_emb_l14.npz"), allow_pickle=False) as z:
        v768_keys = set(z.files)

    allrows = list(csv.DictReader(open(os.path.join(FEED, "base_data/feed_pairs_all_v2_with_img_url.csv"))))
    allrows = [r for r in allrows if r["aweme_a"].strip() in common and r["aweme_b"].strip() in common]
    tr_rows = [r for r in load_rows(os.path.join(FEED, "feature/20261124_plan_infer_gemini-3.8-flash/plan_pairs/pairs_ctr20.csv"))
               if str(r["aweme_a"]).strip() in common and str(r["aweme_b"]).strip() in common]

    res = {}           # run -> dict
    strict_scores = {}  # run -> pair scores (strict)
    labels_ref = camps_ref = None
    for d in runs:
        rd = os.path.join(args.exp, d)
        cache = os.path.join(rd, "eval_strict_scores.npz")
        if os.path.exists(cache) and os.path.exists(os.path.join(rd, "eval.json")) and \
                os.path.getmtime(cache) > os.path.getmtime(os.path.join(rd, "ckpt.pt")):
            with np.load(cache) as z:
                strict_scores[d] = z["scores"]
                if labels_ref is None:
                    labels_ref, camps_ref = z["labels"], z["camps"]
                assert np.array_equal(z["labels"], labels_ref) and np.array_equal(z["camps"], camps_ref)
            res[d] = json.load(open(os.path.join(rd, "eval.json")))
            print("cached", json.dumps(res[d], ensure_ascii=False), flush=True)
            continue
        model, ck, s = build_model(rd)
        F = feats[meta[d]["feat"]]
        Fc = {k: F[k] for k in common}
        ds_s = PairDataset(allrows, Fc, text, ck["vocab"], args.split_date, "val", strict_dates=True)
        ds_n = PairDataset(allrows, Fc, text, ck["vocab"], args.split_date, "val", strict_dates=False)
        ds_t = PairDataset(tr_rows, Fc, text, ck["vocab"], args.split_date, "train")
        sc, lab, camp, side = score_ds(model, ds_s)
        if labels_ref is None:
            labels_ref, camps_ref = lab, camp
        assert np.array_equal(lab, labels_ref) and np.array_equal(camp, camps_ref), "严格 holdout pair 不一致"
        strict_scores[d] = sc
        vmask = np.array([rr["aweme_a"].strip() in v768_keys and rr["aweme_b"].strip() in v768_keys
                          for rr, _ in ds_s.samples])
        boots = [fast_auc(lab[i], sc[i]) for i in cluster_boot_idx(camp, args.bootstrap)]
        r = {"run": d, "encoder": meta[d]["enc"], "seed": meta[d]["seed"],
             "strict_auc": fast_auc(lab, sc), "strict_ci": [float(np.percentile(boots, 2.5)),
                                                             float(np.percentile(boots, 97.5))],
             "n_strict": int(len(lab)), "n_strict_campaign": int(len(np.unique(camp))),
             "strict_auc_v768subset": fast_auc(lab[vmask], sc[vmask]), "n_strict_v768subset": int(vmask.sum())}
        sn, ln_, _, _ = score_ds(model, ds_n)
        r["nonstrict_auc"] = fast_auc(ln_, sn); r["n_nonstrict"] = int(len(ln_))
        st, lt, _, _ = score_ds(model, ds_t)
        r["train_auc"] = fast_auc(lt, st); r["n_train"] = int(len(lt))

        # 盲区：plan 置空后重新编码的特征
        NP = noplan.get(meta[d]["feat"])
        if NP is not None:
            Fn = {k: (NP[k] if k in NP else F[k]) for k in common}
            miss = sum(1 for k in {x for rr, _ in ds_s.samples for x in (rr["aweme_a"].strip(), rr["aweme_b"].strip())}
                       if k not in NP)
            ds_b = PairDataset(allrows, Fn, text, ck["vocab"], args.split_date, "val", strict_dates=True)
            sb_, lb, cb, side_b = score_ds(model, ds_b)
            assert np.array_equal(lb, lab)
            r["noplan_auc"] = fast_auc(lb, sb_)
            r["noplan_dauc"] = r["noplan_auc"] - r["strict_auc"]
            r["noplan_missing_awemes"] = miss
            # 组内 Spearman：campaign 内每个 carousel 一个分数（原 vs 去 plan）
            per = collections.defaultdict(dict)
            for (rr, _), s2, s3 in zip(ds_s.samples, side, side_b):
                c = rr.get("campaign_id")
                per[c][rr["aweme_a"].strip()] = (s2[0], s3[0])
                per[c][rr["aweme_b"].strip()] = (s2[1], s3[1])
            rhos = [spearman(np.array([v[0] for v in g.values()]), np.array([v[1] for v in g.values()]))
                    for g in per.values() if len(g) >= 3]
            rhos = [x for x in rhos if not np.isnan(x)]
            r["noplan_group_spearman_median"] = float(np.median(rhos)) if rhos else None
            r["noplan_group_spearman_mean"] = float(np.mean(rhos)) if rhos else None
            r["noplan_n_groups"] = len(rhos)
            r["noplan_global_spearman"] = spearman(side.reshape(-1), side_b.reshape(-1))
        res[d] = r
        json.dump(r, open(os.path.join(rd, "eval.json"), "w"), ensure_ascii=False, indent=2)
        np.savez(cache, scores=sc, labels=lab, camps=camp)
        print(json.dumps(r, ensure_ascii=False), flush=True)

    # 按 encoder 汇总 + 相对 baseline 的 paired cluster bootstrap（seed 平均 AUC 之差）
    by_enc = collections.defaultdict(list)
    for d, r in res.items():
        by_enc[r["encoder"]].append(d)
    summ = {}
    boot_idx = list(cluster_boot_idx(camps_ref, args.bootstrap, seed=1))
    base_runs = by_enc.get(args.baseline, [])
    base_boot = (np.array([[fast_auc(labels_ref[i], strict_scores[d][i]) for i in boot_idx] for d in base_runs]).mean(0)
                 if base_runs else None)
    for e, ds in sorted(by_enc.items()):
        def ms(k):
            v = [res[d][k] for d in ds if res[d].get(k) is not None]
            return [float(np.mean(v)), float(np.std(v))] if v else None
        # seed 平均分数（ensemble）上的 CI，作为该 encoder 的代表 CI
        ens = np.mean([strict_scores[d] for d in ds], 0)
        eb = [fast_auc(labels_ref[i], ens[i]) for i in boot_idx]
        o = {"encoder": e, "n_seeds": len(ds), "strict_auc": ms("strict_auc"),
             "strict_ci_seedmean_runs": [float(np.mean([res[d]["strict_ci"][0] for d in ds])),
                                         float(np.mean([res[d]["strict_ci"][1] for d in ds]))],
             "strict_auc_ensemble": fast_auc(labels_ref, ens),
             "strict_ci_ensemble": [float(np.percentile(eb, 2.5)), float(np.percentile(eb, 97.5))],
             "strict_auc_v768subset": ms("strict_auc_v768subset"),
             "nonstrict_auc": ms("nonstrict_auc"), "train_auc": ms("train_auc"),
             "noplan_auc": ms("noplan_auc"), "noplan_dauc": ms("noplan_dauc"),
             "noplan_group_spearman_median": ms("noplan_group_spearman_median"),
             "noplan_global_spearman": ms("noplan_global_spearman")}
        if base_boot is not None and e != args.baseline:
            cur = np.array([[fast_auc(labels_ref[i], strict_scores[d][i]) for i in boot_idx] for d in ds]).mean(0)
            delta = cur - base_boot
            o["delta_vs_base"] = float(np.mean([res[d]["strict_auc"] for d in ds]) -
                                       np.mean([res[d]["strict_auc"] for d in base_runs]))
            o["delta_ci"] = [float(np.percentile(delta, 2.5)), float(np.percentile(delta, 97.5))]
            o["delta_p_two_sided"] = float(min(1.0, 2 * min((delta <= 0).mean(), (delta >= 0).mean())))
        summ[e] = o
        print("SUMMARY", json.dumps(o, ensure_ascii=False), flush=True)

    out = {"per_run": list(res.values()), "per_encoder": summ, "n_common_keys": len(common),
           "bootstrap": args.bootstrap, "split_date": args.split_date, "elapsed_s": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(args.exp, "eval_results.json"), "w"), ensure_ascii=False, indent=2)
    print(f"EVAL_DONE elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
