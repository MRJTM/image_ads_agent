#!/usr/bin/env python3
"""Does the carousel CTR RM's preference for text-free images match real CTR?

CPU-only analysis on real served carousels (feed 20261001-20261030):
  1. text labels per image / carousel from existing PP-OCRv4 output (ocr/ocr_lines.jsonl):
     text-area ratio (sum of box polygon areas / image area) and character count,
     3-level bucket 0 none / 1 light / 2 heavy.
  2. within-campaign pairs (pairs CSV rows, same unit as RM training): real smoothed CTR of the
     lighter-text vs heavier-text carousel -> win rate, mean log ratio, campaign-cluster bootstrap CI;
     split by l1 vertical and country.
  3. RM (default SCORE_CTR_CKPT = big2_v1_pool) scores both sides from cached CLIP-L/14 features:
     RM win rate / implied P(lighter wins) vs real; calibration; holdout pairwise AUC on
     text-differing vs same-bucket pairs.
Writes results.json + tables.md into --out-dir.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[4]) not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[4]))
from code.paths import REPO_ROOT  # noqa: E402
REPO = REPO_ROOT
CTR_DIR = REPO / "code/reward/ctr"
FEED = REPO / "tmp/benchmark/20261001_20261030_feed"

# image-level bucket thresholds (fixed a priori, also reported as distribution)
MIN_CONF = 0.6        # drop low-confidence OCR boxes
NONE_CHARS = 4        # <4 alnum chars -> treated as no text (logo / noise)
NONE_AREA = 0.005     # <0.5% of image area -> no text
HEAVY_AREA = 0.03     # >=3% of image area -> heavy text
SPLIT_DATE = 20261024  # big2_v1_pool holdout: max(date_a, date_b) >= split
ALPHA = 100.0          # smoothing pseudo-shows, prior = pair pooled CTR


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- OCR labels
def poly_area(box):
    x = [p[0] for p in box]
    y = [p[1] for p in box]
    s = 0.0
    for i in range(len(x)):
        j = (i + 1) % len(x)
        s += x[i] * y[j] - x[j] * y[i]
    return abs(s) / 2.0


def img_bucket(area, chars):
    if chars < NONE_CHARS or area < NONE_AREA:
        return 0
    return 2 if area >= HEAVY_AREA else 1


def load_ocr(path):
    per = defaultdict(dict)  # aweme -> idx -> (area, chars)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            W, H = float(r.get("w") or 0), float(r.get("h") or 0)
            if W <= 0 or H <= 0:
                continue
            area, chars = 0.0, 0
            for ln in r.get("lines") or []:
                if float(ln.get("c") or 0) < MIN_CONF:
                    continue
                area += poly_area(ln["box"])
                chars += sum(ch.isalnum() for ch in str(ln.get("t") or ""))
            per[str(r["aweme"])][int(r["idx"])] = (min(1.0, area / (W * H)), chars)
    out = {}
    for aw, d in per.items():
        idxs = sorted(d)
        areas = np.array([d[i][0] for i in idxs])
        chars = np.array([d[i][1] for i in idxs])
        bk = np.array([img_bucket(a, c) for a, c in zip(areas, chars)])
        mean_area = float(areas.mean())
        mean_chars = float(chars.mean())
        car_bucket = img_bucket(mean_area, mean_chars) if bk.max() > 0 else 0
        out[aw] = {
            "n": len(idxs), "mean_area": mean_area, "cover_area": float(areas[0]),
            "mean_chars": mean_chars, "frac_text": float((bk > 0).mean()),
            "bucket": int(car_bucket), "cover_bucket": int(bk[0]),
            "all_none": bool(bk.max() == 0),
        }
    return out


# ---------------------------------------------------------------- stats helpers
def auc(labels, scores):
    labels = np.asarray(labels) > 0.5
    scores = np.asarray(scores, dtype=np.float64)
    npos, nneg = labels.sum(), (~labels).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s))
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt)
    avg = cum - (cnt - 1) / 2.0
    ranks[order] = avg[inv]
    return float((ranks[labels].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=np.float64)))


class Boot:
    """campaign-cluster bootstrap over a fixed index set."""

    def __init__(self, camp_ids, B=2000, seed=0):
        uniq, inv = np.unique(camp_ids, return_inverse=True)
        self.inv = inv
        self.nc = len(uniq)
        rng = np.random.default_rng(seed)
        self.w = rng.multinomial(self.nc, np.full(self.nc, 1.0 / self.nc), size=B).astype(np.float64)  # (B, nc)

    def mean_ci(self, x):
        x = np.asarray(x, dtype=np.float64)
        s = np.bincount(self.inv, weights=x, minlength=self.nc)
        c = np.bincount(self.inv, minlength=self.nc).astype(np.float64)
        bs = (self.w @ s) / np.maximum(self.w @ c, 1e-9)
        return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    def camp_eq_ci(self, x):
        """each campaign weighted equally: mean over campaigns of the per-campaign mean."""
        x = np.asarray(x, dtype=np.float64)
        s = np.bincount(self.inv, weights=x, minlength=self.nc)
        c = np.bincount(self.inv, minlength=self.nc).astype(np.float64)
        cm = s / c
        bs = (self.w @ cm) / self.nc
        return float(cm.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    def diff_ci(self, x, y):
        """mean(x) - mean(y) on the same rows (paired)."""
        return self.mean_ci(np.asarray(x, float) - np.asarray(y, float))


def fmt_ci(t, nd=3, pct=False):
    m, lo, hi = t
    if pct:
        return f"{100*m:.1f}% [{100*lo:.1f}, {100*hi:.1f}]"
    return f"{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def calib_slope(d, y):
    """fit P(y=1) = sigmoid(a*d) by grid search on log-loss; a=1 calibrated, a<1 RM over-confident."""
    d = np.asarray(d, np.float64)
    y = np.asarray(y, np.float64)
    best = (np.inf, 1.0)
    for a in np.exp(np.linspace(np.log(1e-3), np.log(10.0), 400)):
        z = a * d
        ll = np.mean(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y))
        if ll < best[0]:
            best = (ll, float(a))
    return best[1]


def ece(p, y, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    tab, e = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        tab.append({"p_mean": float(p[m].mean()), "y_mean": float(y[m].mean()), "n": int(m.sum())})
        e += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return float(e), tab


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pairs-csv", default=str(FEED / "base_data/feed_pairs_all_v2_with_img_url.csv"))
    ap.add_argument("--ocr-jsonl", default=str(FEED / "feature/20261106_ocr_rapidocr-1.4.4/ocr_lines.jsonl"))
    ap.add_argument("--cache-dir", default=str(REPO / "tmp/cache/data"))
    ap.add_argument("--ckpt", default=str(REPO / "tmp/output/20261104_120012_big2_v1_pool/ckpt.pt"))
    ap.add_argument("--min-show", type=float, default=50)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--min-group", type=int, default=300, help="min pairs for vertical/country split rows")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_num_threads(args.threads)
    os.environ["CTR_MIN_REL_DIFF"] = "0"
    from code.reward.ctr.data.dataset import PairDataset  # noqa: E402
    from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1  # noqa: E402
    from code.reward import score_carousel as sc  # noqa: E402

    t0 = time.time()
    log("load OCR", args.ocr_jsonl)
    ocr = load_ocr(args.ocr_jsonl)
    log("ocr carousels", len(ocr))

    log("load features")
    with np.load(os.path.join(args.cache_dir, "vision_emb_l14.npz")) as z:
        vision = {k: z[k] for k in z.files}
    with np.load(os.path.join(args.cache_dir, "text_emb_l14.npz")) as z:
        text = {k: z[k] for k in z.files}
    log("vision", len(vision), "text", len(text))

    log("load pairs", args.pairs_csv)
    with open(args.pairs_csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    log("rows", len(rows))

    # ---- filter rows
    keep = []
    drop = defaultdict(int)
    for r in rows:
        try:
            sa, sb = float(r["show_a"]), float(r["show_b"])
            ca, cb = float(r["click_a"]), float(r["click_b"])
        except (KeyError, ValueError, TypeError):
            drop["parse"] += 1
            continue
        a, b = r["aweme_a"].strip(), r["aweme_b"].strip()
        if sa < args.min_show or sb < args.min_show:
            drop["show"] += 1
            continue
        if a not in vision or b not in vision:
            drop["no_vision"] += 1
            continue
        if a not in ocr or b not in ocr:
            drop["no_ocr"] += 1
            continue
        if ocr[a]["n"] != min(len(vision[a]), 8) or ocr[b]["n"] != min(len(vision[b]), 8):
            drop["ocr_partial"] += 1
            continue
        keep.append(r)
    log("kept rows", len(keep), dict(drop))

    # ---- RM scoring
    ck = sc._torch_load(args.ckpt)
    state = ck["model"]
    vdim, tdim = sc._infer_model_dims(state)
    arch = sc._infer_ctr_arch(state)
    model = CTRRewardModelV1(struct_dim=int(ck["struct_dim"]), vision_dim=vdim, text_dim=tdim,
                           vision_arch=arch["vision_arch"], fusion=arch["fusion"], adapter=arch["adapter"],
                           use_ocr=arch["use_ocr"], ocr_in_dim=arch["ocr_in_dim"], ocr_arch=arch["ocr_arch"])
    model.load_state_dict(state)
    model.eval()
    log("RM", args.ckpt, arch)
    ds = PairDataset(keep[:200], vision, text, ck["vocab"], split_date=None)
    assert len(ds) > 0

    N = len(keep)
    s_a = np.zeros(N, np.float32)
    s_b = np.zeros(N, np.float32)
    bs = 2048
    with torch.no_grad():
        for st in range(0, N, bs):
            chunk = keep[st:st + bs]
            for side, dst in (("a", s_a), ("b", s_b)):
                feats = [ds._side(r, side) for r in chunk]
                v = torch.from_numpy(np.stack([x[0] for x in feats]))
                m = torch.from_numpy(np.stack([x[1] for x in feats]))
                t = torch.from_numpy(np.stack([x[2] for x in feats]))
                q = torch.from_numpy(np.stack([x[3] for x in feats]))
                s = torch.from_numpy(np.stack([x[4] for x in feats]))
                dst[st:st + len(chunk)] = model.score(v, m, t, q, s).reshape(-1).numpy()
            if (st // bs) % 20 == 0:
                log(f"scored {st+len(chunk)}/{N}")
    log("scoring done", f"{time.time()-t0:.0f}s")

    # ---- arrays
    def arr(fn, dtype=np.float64):
        return np.array([fn(r) for r in keep], dtype=dtype)

    show_a, show_b = arr(lambda r: float(r["show_a"])), arr(lambda r: float(r["show_b"]))
    clk_a, clk_b = arr(lambda r: float(r["click_a"])), arr(lambda r: float(r["click_b"]))
    p0 = (clk_a + clk_b) / (show_a + show_b)
    ctr_a_s = (clk_a + ALPHA * p0) / (show_a + ALPHA)
    ctr_b_s = (clk_b + ALPHA * p0) / (show_b + ALPHA)
    raw_a, raw_b = arr(lambda r: float(r["ctr_a"])), arr(lambda r: float(r["ctr_b"]))  # RM training label columns
    cs_a, cs_b = clk_a / show_a, clk_b / show_b
    lab_agree = float(np.mean((cs_a > cs_b) == (raw_a > raw_b)))
    log("label agreement ctr-column vs click/show:", lab_agree,
        "median |ctr_col - click/show|:", float(np.median(np.abs(raw_a - cs_a))))
    eps = 1e-6
    camp = np.array([r["campaign_id"] for r in keep])
    dmax = arr(lambda r: max(int(r["date_a"] or 0), int(r["date_b"] or 0)), np.int64)
    holdout = dmax >= SPLIT_DATE
    reldiff = np.abs(raw_a - raw_b) / np.maximum(np.maximum(raw_a, raw_b), 1e-12)
    rm_filter = (raw_a != raw_b) & (reldiff >= 0.2)  # RM training label filter
    l1 = np.array([(r.get("l1_vertical_tag_a") or "__NA__") for r in keep])
    country = np.array([(r.get("country_a") or "__NA__") for r in keep])
    aw_a = [r["aweme_a"].strip() for r in keep]
    aw_b = [r["aweme_b"].strip() for r in keep]
    bk_a = np.array([ocr[a]["bucket"] for a in aw_a])
    bk_b = np.array([ocr[b]["bucket"] for b in aw_b])
    cbk_a = np.array([ocr[a]["cover_bucket"] for a in aw_a])
    cbk_b = np.array([ocr[b]["cover_bucket"] for b in aw_b])
    ar_a = np.array([ocr[a]["mean_area"] for a in aw_a])
    ar_b = np.array([ocr[b]["mean_area"] for b in aw_b])

    res = {"config": {"pairs_csv": args.pairs_csv, "ckpt": args.ckpt, "min_show": args.min_show,
                      "alpha": ALPHA, "split_date": SPLIT_DATE, "min_conf": MIN_CONF,
                      "none_chars": NONE_CHARS, "none_area": NONE_AREA, "heavy_area": HEAVY_AREA,
                      "boot": args.boot, "rows_total": len(rows), "rows_kept": N, "drop": dict(drop)}}
    res["label_check"] = {"agree_ctrcol_vs_click_over_show": lab_agree}

    # ---- label distribution (unique carousels in kept pairs)
    used = sorted(set(aw_a) | set(aw_b))
    cb = np.array([ocr[a]["bucket"] for a in used])
    cov = np.array([ocr[a]["cover_bucket"] for a in used])
    ma = np.array([ocr[a]["mean_area"] for a in used])
    mc = np.array([ocr[a]["mean_chars"] for a in used])
    res["label_dist"] = {
        "n_carousels": len(used),
        "bucket_frac": {str(k): float((cb == k).mean()) for k in range(3)},
        "cover_bucket_frac": {str(k): float((cov == k).mean()) for k in range(3)},
        "mean_area_quantiles": {str(q): float(np.quantile(ma, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "mean_chars_quantiles": {str(q): float(np.quantile(mc, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "bucket_mean_area": {str(k): float(ma[cb == k].mean()) if (cb == k).any() else None for k in range(3)},
    }
    log("label dist", res["label_dist"])

    # ---- oriented text-differing comparisons
    def oriented(mask, ba, bb):
        """orient each row so L = lighter-text side, H = heavier-text side."""
        idx = np.where(mask & (ba != bb))[0]
        a_light = ba[idx] < bb[idx]
        cL = np.where(a_light, ctr_a_s[idx], ctr_b_s[idx])
        cH = np.where(a_light, ctr_b_s[idx], ctr_a_s[idx])
        rL = np.where(a_light, raw_a[idx], raw_b[idx])
        rH = np.where(a_light, raw_b[idx], raw_a[idx])
        sL = np.where(a_light, s_a[idx], s_b[idx]).astype(np.float64)
        sH = np.where(a_light, s_b[idx], s_a[idx]).astype(np.float64)
        return idx, cL, cH, rL, rH, sL, sH

    def summarize(mask, ba, bb, name):
        idx, cL, cH, rL, rH, sL, sH = oriented(mask, ba, bb)
        if len(idx) < 30:
            return {"name": name, "n": int(len(idx))}
        boot = Boot(camp[idx], B=args.boot)
        real_win = (cL > cH).astype(float)
        lr = np.log(cL + eps) - np.log(cH + eps)
        d = sL - sH
        rm_win = (d > 0).astype(float)
        rm_p = sigmoid(d)
        # among RM-filter rows: the strict RM training label
        f = rm_filter[idx]
        out = {
            "name": name, "n": int(len(idx)), "n_campaigns": int(len(np.unique(camp[idx]))),
            "real_win_L": boot.mean_ci(real_win),
            "real_logratio_L": boot.mean_ci(lr),
            "rm_win_L": boot.mean_ci(rm_win),
            "rm_implied_pL": boot.mean_ci(rm_p),
            "rm_dscore_L": boot.mean_ci(d),
            "bias_implied_minus_real": boot.diff_ci(rm_p, real_win),
            "rm_acc": boot.mean_ci(((d > 0) == (cL > cH)).astype(float)),
            "ce_real_win_L": boot.camp_eq_ci(real_win),
            "ce_real_logratio_L": boot.camp_eq_ci(lr),
            "ce_rm_win_L": boot.camp_eq_ci(rm_win),
            "ce_rm_implied_pL": boot.camp_eq_ci(rm_p),
            "ce_bias_implied_minus_real": boot.camp_eq_ci(rm_p - real_win),
            "ce_rm_dscore_L": boot.camp_eq_ci(d),
            "top_campaign_row_share": float(np.max(np.bincount(boot.inv)) / len(idx)),
        }
        if f.sum() >= 30:
            bf = Boot(camp[idx][f], B=args.boot)
            yf = (rL[f] > rH[f]).astype(float)
            out["rmfilter"] = {"n": int(f.sum()), "real_win_L": bf.mean_ci(yf),
                               "rm_win_L": bf.mean_ci((d[f] > 0).astype(float)),
                               "rm_implied_pL": bf.mean_ci(sigmoid(d[f])),
                               "bias_implied_minus_real": bf.diff_ci(sigmoid(d[f]), yf),
                               "ce_real_win_L": bf.camp_eq_ci(yf),
                               "ce_rm_win_L": bf.camp_eq_ci((d[f] > 0).astype(float)),
                               "ce_rm_implied_pL": bf.camp_eq_ci(sigmoid(d[f]))}
            # conditional accuracy: when real winner is the lighter vs the heavier side
            wl, wh = yf == 1, yf == 0
            out["rmfilter"]["acc_when_light_wins"] = float((d[f][wl] > 0).mean()) if wl.any() else None
            out["rmfilter"]["acc_when_heavy_wins"] = float((d[f][wh] < 0).mean()) if wh.any() else None
            out["rmfilter"]["auc"] = auc(yf, d[f])
        return out

    all_m = np.ones(N, bool)
    contrasts = {}
    for split_name, sm in (("all", all_m), ("train", ~holdout), ("holdout", holdout)):
        for cname, cm_fn in (
            ("any_diff", lambda ba, bb: np.ones(N, bool)),
            ("none_vs_light", lambda ba, bb: ((ba == 0) & (bb == 1)) | ((ba == 1) & (bb == 0))),
            ("none_vs_heavy", lambda ba, bb: ((ba == 0) & (bb == 2)) | ((ba == 2) & (bb == 0))),
            ("light_vs_heavy", lambda ba, bb: ((ba == 1) & (bb == 2)) | ((ba == 2) & (bb == 1))),
        ):
            for lvl, (ba, bb) in (("carousel", (bk_a, bk_b)), ("cover", (cbk_a, cbk_b))):
                key = f"{split_name}/{lvl}/{cname}"
                contrasts[key] = summarize(sm & cm_fn(ba, bb), ba, bb, key)
                c = contrasts[key]
                if "real_win_L" in c:
                    log(key, "n", c["n"], "camps", c["n_campaigns"], "| row: real", fmt_ci(c["real_win_L"], pct=True),
                        "rm", fmt_ci(c["rm_win_L"], pct=True), "| camp-eq: real", fmt_ci(c["ce_real_win_L"], pct=True),
                        "rm", fmt_ci(c["ce_rm_win_L"], pct=True), "rm_p", fmt_ci(c["ce_rm_implied_pL"], pct=True))
    res["contrasts"] = contrasts

    # ---- by vertical / country (carousel-level any_diff and none_vs_heavy, all dates)
    groups = {}
    for gname, garr in (("l1", l1), ("country", country)):
        vals, cnts = np.unique(garr[bk_a != bk_b], return_counts=True)
        for v, c in sorted(zip(vals, cnts), key=lambda x: -x[1]):
            if c < args.min_group:
                continue
            gm = garr == v
            groups[f"{gname}={v}"] = {
                "any_diff": summarize(gm, bk_a, bk_b, f"{gname}={v}/any_diff"),
                "none_vs_heavy": summarize(gm & (((bk_a == 0) & (bk_b == 2)) | ((bk_a == 2) & (bk_b == 0))),
                                           bk_a, bk_b, f"{gname}={v}/none_vs_heavy"),
            }
    res["groups"] = groups

    # ---- dose response: bin |Δ mean_area| among rows, oriented lighter vs heavier by area
    da = np.abs(ar_a - ar_b)
    a_light = ar_a < ar_b
    cL = np.where(a_light, ctr_a_s, ctr_b_s)
    cH = np.where(a_light, ctr_b_s, ctr_a_s)
    dS = np.where(a_light, s_a - s_b, s_b - s_a).astype(np.float64)
    edges = [0, 0.005, 0.01, 0.02, 0.04, 0.08, 1.01]
    dose = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (da >= lo) & (da < hi)
        if m.sum() < 30:
            continue
        b = Boot(camp[m], B=args.boot)
        dose.append({"d_area_lo": lo, "d_area_hi": hi, "n": int(m.sum()),
                     "real_win_L": b.mean_ci((cL[m] > cH[m]).astype(float)),
                     "real_logratio_L": b.mean_ci(np.log(cL[m] + eps) - np.log(cH[m] + eps)),
                     "rm_win_L": b.mean_ci((dS[m] > 0).astype(float)),
                     "rm_implied_pL": b.mean_ci(sigmoid(dS[m])),
                     "ce_real_win_L": b.camp_eq_ci((cL[m] > cH[m]).astype(float)),
                     "ce_real_logratio_L": b.camp_eq_ci(np.log(cL[m] + eps) - np.log(cH[m] + eps)),
                     "ce_rm_win_L": b.camp_eq_ci((dS[m] > 0).astype(float)),
                     "ce_rm_implied_pL": b.camp_eq_ci(sigmoid(dS[m]))})
    res["dose_response_area"] = dose

    # ---- holdout pairwise AUC / calibration with RM training filter
    hm = holdout & rm_filter
    y = (raw_a > raw_b).astype(float)
    d_ab = (s_a - s_b).astype(np.float64)
    diff = bk_a != bk_b
    auc_tab = {}
    for name, m in (("holdout_all", hm), ("holdout_text_diff", hm & diff), ("holdout_same_bucket", hm & ~diff),
                    ("holdout_none_vs_heavy", hm & (((bk_a == 0) & (bk_b == 2)) | ((bk_a == 2) & (bk_b == 0)))),
                    ("holdout_cover_diff", hm & (cbk_a != cbk_b)),
                    ("train_all", ~holdout & rm_filter), ("train_text_diff", ~holdout & rm_filter & diff),
                    ("train_same_bucket", ~holdout & rm_filter & ~diff)):
        n = int(m.sum())
        if n < 30:
            auc_tab[name] = {"n": n}
            continue
        # bootstrap AUC by campaign (resample campaigns)
        idx = np.where(m)[0]
        uc, inv = np.unique(camp[idx], return_inverse=True)
        groups_idx = [[] for _ in range(len(uc))]
        for k, g in enumerate(inv):
            groups_idx[g].append(idx[k])
        groups_idx = [np.array(g) for g in groups_idx]
        rng = np.random.default_rng(1)
        boots = []
        for _ in range(300):
            pick = rng.integers(0, len(uc), len(uc))
            ii = np.concatenate([groups_idx[p] for p in pick])
            boots.append(auc(y[ii], d_ab[ii]))
        e, tab = ece(sigmoid(d_ab[m]), y[m])
        auc_tab[name] = {"n": n, "n_campaigns": int(len(uc)), "auc": auc(y[m], d_ab[m]),
                         "auc_ci": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))],
                         "acc": float(((d_ab[m] > 0) == (y[m] > 0.5)).mean()),
                         "ece": e, "calib_slope": calib_slope(d_ab[m], y[m]), "reliability": tab,
                         "camp_eq_acc": Boot(camp[idx], B=args.boot).camp_eq_ci(((d_ab[m] > 0) == (y[m] > 0.5)).astype(float)),
                         "top_campaign_row_share": float(max(len(g) for g in groups_idx) / n)}
        log(name, {k: v for k, v in auc_tab[name].items() if k != "reliability"})
    res["auc_calibration"] = auc_tab

    # ---- campaign-aggregated carousel-level robustness check
    agg = defaultdict(lambda: [0.0, 0.0])  # (camp, aweme) -> [show, click] over unique dates
    seen = set()
    rm_sum = defaultdict(lambda: [0.0, 0])
    for i, r in enumerate(keep):
        for side, s_arr in (("a", s_a), ("b", s_b)):
            aw = r[f"aweme_{side}"].strip()
            key = (r["campaign_id"], aw, r[f"date_{side}"])
            if key not in seen:
                seen.add(key)
                agg[(r["campaign_id"], aw)][0] += float(r[f"show_{side}"])
                agg[(r["campaign_id"], aw)][1] += float(r[f"click_{side}"])
            rm_sum[(r["campaign_id"], aw)][0] += float(s_arr[i])
            rm_sum[(r["campaign_id"], aw)][1] += 1
    by_camp = defaultdict(list)
    for (c, aw), (sh, ck_) in agg.items():
        by_camp[c].append((aw, sh, ck_, rm_sum[(c, aw)][0] / rm_sum[(c, aw)][1], ocr[aw]["bucket"]))
    camp_rows = []
    for c, lst in by_camp.items():
        sh = sum(x[1] for x in lst)
        p = sum(x[2] for x in lst) / sh if sh else 0
        lo = [x for x in lst if x[4] == 0]
        hi = [x for x in lst if x[4] >= 1]
        if not lo or not hi:
            continue
        lctr = lambda x: math.log((x[2] + ALPHA * p) / (x[1] + ALPHA) + eps)  # noqa: E731
        camp_rows.append((np.mean([lctr(x) for x in lo]) - np.mean([lctr(x) for x in hi]),
                          np.mean([x[3] for x in lo]) - np.mean([x[3] for x in hi])))
    if camp_rows:
        cr = np.array(camp_rows)
        rng = np.random.default_rng(2)
        bidx = rng.integers(0, len(cr), (args.boot, len(cr)))

        def ci(v):
            b = v[bidx].mean(1)
            return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

        res["campaign_agg_none_vs_text"] = {
            "n_campaigns": int(len(cr)),
            "real_mean_logctr_diff": ci(cr[:, 0]), "real_win": ci((cr[:, 0] > 0).astype(float)),
            "rm_mean_score_diff": ci(cr[:, 1]), "rm_win": ci((cr[:, 1] > 0).astype(float)),
            "rm_implied_p": ci(sigmoid(cr[:, 1])),
        }
        log("campaign agg", res["campaign_agg_none_vs_text"])

    # ---- global RM score scale for reference (sd of within-pair Δs)
    res["rm_score_scale"] = {"sd_dscore_all": float(np.std(d_ab)), "mean_abs_dscore": float(np.mean(np.abs(d_ab))),
                             "sd_dscore_holdout_rmfilter": float(np.std(d_ab[hm]))}
    res["elapsed_s"] = time.time() - t0
    with open(out / "results.json", "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    # per-row dump for follow-ups
    np.savez_compressed(out / "pair_scores.npz", s_a=s_a, s_b=s_b, ctr_a_s=ctr_a_s, ctr_b_s=ctr_b_s,
                        raw_a=raw_a, raw_b=raw_b, bk_a=bk_a, bk_b=bk_b, cbk_a=cbk_a, cbk_b=cbk_b,
                        area_a=ar_a, area_b=ar_b, holdout=holdout, rm_filter=rm_filter, campaign=camp,
                        aweme_a=np.array(aw_a), aweme_b=np.array(aw_b), l1=l1, country=country)
    log("DONE", out / "results.json", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
