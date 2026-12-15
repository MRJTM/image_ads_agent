#!/usr/bin/env python3
"""CTR RM v3 step 2 exploration (CPU): is overlay text linearly encoded in CLIP-L/14, and is it the same
direction for real carousels and FLUX renders?

1. per-image probe on real images: ridge CLIP -> text area / has_text (OCR), carousel-grouped 5-fold CV
2. apply probe to generated orig/notext images (OCR labels of gen): AUC / correlation
3. text subspaces: real (probe weights, INLP-style iterative), gen (top PCs of orig-notext diffs)
   cosine between them
4. effect on I0 (existing nets): project subspace out of the image features (real + gen), rescore:
   gen shift, OOF camp_eq on all / text-diff pairs (no retraining: a quick upper bound on what is lost)
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np

import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.eval import v3common as C


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def per_image_ocr(path):
    """(aweme, idx) -> (area, chars) with text_bias_check rules."""
    out = {}
    for line in open(path):
        r = json.loads(line)
        W, H = float(r.get("w") or 0), float(r.get("h") or 0)
        if W <= 0 or H <= 0:
            continue
        area, chars = 0.0, 0
        for ln in r.get("lines") or []:
            if float(ln.get("c") or 0) < C.tbc.MIN_CONF:
                continue
            area += C.tbc.poly_area(ln["box"])
            chars += sum(ch.isalnum() for ch in str(ln.get("t") or ""))
        out[(str(r["aweme"]), int(r["idx"]))] = (min(1.0, area / (W * H)), chars)
    return out


def ridge(X, y, lam):
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)


def auc(y, s):
    return C.pooled_auc(np.asarray(y, bool), np.asarray(s, float))


def inlp(X, y, k, lam):
    """k directions by iteratively fitting ridge (y=has_text) and projecting out."""
    U = []
    Xp = X.copy()
    for _ in range(k):
        w = ridge(Xp, y, lam)
        w = w / np.linalg.norm(w)
        for u in U:
            w -= (w @ u) * u
        w /= np.linalg.norm(w)
        U.append(w)
        Xp = Xp - np.outer(Xp @ w, w)
    return np.stack(U)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    res = {}
    vision = C.load_npz(C.VISION_NPZ)
    ocr = per_image_ocr(C.OCR_LINES)
    keys, X, area, chars, grp = [], [], [], [], []
    for aw, v in vision.items():
        for i in range(min(len(v), 8)):
            if (aw, i) in ocr:
                keys.append((aw, i)); X.append(v[i]); ar, ch = ocr[(aw, i)]
                area.append(ar); chars.append(ch); grp.append(aw)
    X = np.asarray(X, np.float32); area = np.array(area); chars = np.array(chars)
    has = (area >= C.tbc.NONE_AREA) & (chars >= C.tbc.NONE_CHARS)
    heavy = area >= C.tbc.HEAVY_AREA
    log("real images", len(X), "has_text", has.mean(), "heavy", heavy.mean())
    mu = X.mean(0)
    Xc = X - mu
    # grouped 5-fold CV probe
    ug = np.unique(grp); rng = np.random.default_rng(0); fold_of = dict(zip(ug, rng.integers(0, 5, len(ug))))
    f = np.array([fold_of[g] for g in grp])
    for lam in (1.0, 10.0, 100.0):
        p_has = np.zeros(len(X)); p_area = np.zeros(len(X))
        for k in range(5):
            tr, te = f != k, f == k
            p_has[te] = Xc[te] @ ridge(Xc[tr], has[tr].astype(float) - has[tr].mean(), lam)
            p_area[te] = Xc[te] @ ridge(Xc[tr], np.sqrt(area[tr]) - np.sqrt(area[tr]).mean(), lam)
        res[f"real_probe_lam{lam}"] = {"auc_has": auc(has, p_has), "auc_heavy_vs_none": auc(heavy[heavy | ~has], p_has[heavy | ~has]),
                                       "r_sqrt_area": float(np.corrcoef(p_area, np.sqrt(area))[0, 1])}
    log("real probe", json.dumps(res))
    lam = 10.0
    w_has = ridge(Xc, has.astype(float) - has.mean(), lam)
    w_area = ridge(Xc, np.sqrt(area) - np.sqrt(area).mean(), lam)
    # generated
    man = json.load(open(C.GEN_DIR / "manifest.json"))
    gv = C.load_npz(C.GEN_DIR / "vision_l14.npz")
    gocr = per_image_ocr(C.GEN_DIR / "ocr_lines.jsonl")
    G, ga, gch, gvar, gkey = [], [], [], [], []
    for it in man:
        k = it["key"]
        for i, v in enumerate(gv[k]):
            ar, ch = gocr.get((k, i), (np.nan, 0))
            G.append(v); ga.append(ar); gch.append(ch); gvar.append(it["variant"]); gkey.append((k, i))
    G = np.asarray(G, np.float32); ga = np.array(ga); gch = np.array(gch); gvar = np.array(gvar)
    ghas = (ga >= C.tbc.NONE_AREA) & (gch >= C.tbc.NONE_CHARS)
    Gc = G - mu
    res["gen_probe"] = {"auc_has_by_ocr": auc(ghas, Gc @ w_has), "auc_orig_vs_notext": auc(gvar == "orig", Gc @ w_has),
                        "r_sqrt_area": float(np.corrcoef(Gc @ w_area, np.sqrt(np.nan_to_num(ga)))[0, 1]),
                        "mean_pred_has_orig": float((Gc @ w_has)[gvar == "orig"].mean() + has.mean()),
                        "mean_pred_has_notext": float((Gc @ w_has)[gvar == "notext"].mean() + has.mean())}
    # gen diff directions (base only, paired by key prefix + image idx)
    gidx = {kk: j for j, kk in enumerate(gkey)}
    D = []
    case_of = []
    for (k, i), j in gidx.items():
        if k.endswith("|orig"):
            k2 = k[:-5] + "|notext"
            if (k2, i) in gidx:
                D.append(G[j] - G[gidx[(k2, i)]]); case_of.append(k.split("|")[1])
    D = np.asarray(D)
    dmean = D.mean(0)
    _, S, Vt = np.linalg.svd(D - 0 * dmean, full_matrices=False)
    res["gen_diff"] = {"n": len(D), "mean_diff_norm": float(np.linalg.norm(dmean)), "mean_abs_diff_norm": float(np.linalg.norm(D, axis=1).mean()),
                       "sv_top10_frac": (S[:10] ** 2 / (S ** 2).sum()).tolist(),
                       "cos(mean_diff, w_has_real)": float(dmean @ w_has / np.linalg.norm(dmean) / np.linalg.norm(w_has)),
                       "cos(pc1, w_has_real)": float(abs(Vt[0] @ w_has) / np.linalg.norm(w_has))}
    # fraction of gen diff energy inside real INLP subspace
    for k in (1, 4, 16, 32):
        U = inlp(Xc[::3], has[::3].astype(float) - has.mean(), k, lam)
        res["gen_diff"][f"energy_in_real_inlp{k}"] = float(((D @ U.T) ** 2).sum() / (D ** 2).sum())
        res["gen_diff"][f"meandiff_energy_in_real_inlp{k}"] = float(((dmean @ U.T) ** 2).sum() / (dmean ** 2).sum())
    log("gen", json.dumps({k: res[k] for k in ("gen_probe", "gen_diff")}))
    np.savez(Path(a.out) / "text_dirs.npz", mu=mu, w_has=w_has, w_area=w_area, gen_vt=Vt[:64], gen_dmean=dmean)

    # ---- effect on existing I0 nets of projecting subspaces out (no retraining)
    from code.reward.ctr.model import ctr_rm_v2 as v2
    units = C.load_units(); P = C.load_pairs()
    u_fold = np.array([u["fold"] for u in units])
    d = v2.CTRDataV2("I0", torch.device("cpu"), data_dir=str(C.FEED), folds_path=str(C.FOLDS),
                vision_emb=str(C.VISION_NPZ), text_emb=str(C.TEXT_NPZ))
    nets = C.load_i0_nets()
    ocrc = C.ocr_labels(); _, bucket, _, _ = C.unit_text(units, ocrc)
    ua, ub = P["ua"], P["ub"]
    small = P["fold"] != "B"
    tdiff = (bucket[ua] >= 0) & (bucket[ub] >= 0) & (bucket[ua] != bucket[ub])
    sets = {"main_all": P["is20"] & small, "main_textdiff": P["is20"] & small & tdiff}
    evs = {s: (np.flatnonzero(m), C.CampEq(P["campaign_id"][np.flatnonzero(m)], P["y"][np.flatnonzero(m)], B=200, min_n=5 if s == "main_all" else 2)) for s, m in sets.items()}
    V0 = d.V.clone()
    cases = {str(v["carousel_id"]): v for v in json.load(open(C.REPO / "tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json")).values()}
    last = {}
    for i, u in enumerate(units):
        if u["aweme"] not in last or int(u["date"]) >= int(units[last[u["aweme"]]]["date"]):
            last[u["aweme"]] = i
    prs = collections.defaultdict(dict)
    for it in man:
        if it["tag"] == "base":
            prs[(it["case_id"], it["g"])][it["variant"]] = it
    variants = {"none": None, "real_inlp4": inlp(Xc[::3], has[::3].astype(float) - has.mean(), 4, lam),
                "real_inlp16": inlp(Xc[::3], has[::3].astype(float) - has.mean(), 16, lam),
                "gen_pc4": Vt[:4], "gen_pc16": Vt[:16]}
    variants["real16+gen16"] = np.linalg.qr(np.concatenate([variants["real_inlp16"], Vt[:16]]).T)[0].T
    res["proj_effect"] = {}
    for name, U in variants.items():
        if U is None:
            d.V = V0
            proj = lambda x: x  # noqa: E731
        else:
            Ut = torch.tensor(U, dtype=torch.float32); mut = torch.tensor(mu)
            proj = lambda x, Ut=Ut, mut=mut: x - ((x - mut) @ Ut.T) @ Ut  # noqa: E731
            d.V = proj(V0) * d.M.unsqueeze(-1)
        allS = C.i0_all_unit_scores(d, nets)
        s_oof = C.i0_oof(u_fold, allS)
        row = {}
        for s, (idx, ev) in evs.items():
            r, _ = ev.summary(s_oof[ua[idx]] - s_oof[ub[idx]])
            row[s] = r["camp_eq"]
        # gen shift with fold nets
        dl = []
        with torch.no_grad():
            for (cid, g), vv in prs.items():
                if "orig" not in vv or "notext" not in vv or cid not in last:
                    continue
                uid = last[cid]; fold = units[uid]["fold"]; fs = f"f{fold}" if fold != "B" else "B"
                sc = []
                for var in ("orig", "notext"):
                    v = torch.tensor(gv[vv[var]["key"]]); n = len(v)
                    Vx = torch.zeros(1, 8, 768); Vx[0, :n] = proj(v)
                    Mx = torch.zeros(1, 8, dtype=torch.bool); Mx[0, :n] = True
                    st = d.struct[uid:uid + 1].clone(); st[0, v2.STRUCT_DIM - 2] = n / 8
                    sc.append(np.mean([float(nets[(fs, sd)].score(Vx, Mx, d.title[uid:uid + 1], d.query.unsqueeze(0), st)[0]) for sd in (42, 43, 44)]))
                dl.append(sc[1] - sc[0])
        row["gen_shift"] = float(np.mean(dl)); row["gen_win"] = float((np.array(dl) > 0).mean())
        res["proj_effect"][name] = row
        log("proj", name, json.dumps(row))
    C.jdump(res, Path(a.out) / "explore_text_dir.json")
    log("ALL_DONE")


if __name__ == "__main__":
    main()
