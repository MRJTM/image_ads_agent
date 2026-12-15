#!/usr/bin/env python3
"""CTR RM v3 step 1 — diagnose the text reaction of big2_v1_pool and I0 (ctr20_cap).

A. real carousels (labels_v2 pairs, OCR text buckets from ocr/ocr_lines.jsonl):
   - campaign-equal AUC (two-level bootstrap) on: main OOF, oot, oot_all, big2 holdout (max date >= 1024),
     each on all ctr20 pairs / text-differing pairs / none-vs-heavy pairs
   - text shift on real pairs: lighter-text side minus heavier side, model Δs vs real win / log CTR ratio
   - calibration on real pairs: b_log (Δs -> log CTR ratio) and a_win (P = σ(aΔs))
B. generated carousels (step640 eval text ablation, gen_feats.py output): Δ = s(notext) − s(orig)
   per plan / per case, raw + calibrated, against the generated-image OCR text amount.
CPU only:  CUDA_VISIBLE_DEVICES= nice -n 19 python diag_text_shift.py --out-dir tmp/output/<ts>_ctr_rm_v3_diag
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time
from pathlib import Path

import numpy as np

import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.eval import v3common as C


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gen-dir", default=str(C.GEN_DIR))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(a.threads)
    t0 = time.time()
    units = C.load_units()
    P = C.load_pairs()
    ocr = C.ocr_labels()
    has, bucket, area, chars = C.unit_text(units, ocr)
    u_fold = np.array([u["fold"] for u in units]); u_camp = np.array([u["campaign_id"] for u in units])
    log("units", len(units), "pairs", P["n"], "ocr coverage", has.mean())

    # ---- scores
    vision = C.load_npz(C.VISION_NPZ)
    text = C.load_npz(C.TEXT_NPZ)
    big2, vocab = C.load_big2()
    s_big2 = C.big2_unit_scores(units, big2, vocab, vision, text)
    log("big2 scored", f"{time.time()-t0:.0f}s")
    from code.reward.ctr.model import ctr_rm_v2 as v2
    d = v2.CTRDataV2("I0", torch.device("cpu"), data_dir=str(C.FEED), folds_path=str(C.FOLDS),
                vision_emb=str(C.VISION_NPZ), text_emb=str(C.TEXT_NPZ))
    nets = C.load_i0_nets()
    allS = C.i0_all_unit_scores(d, nets)
    s_oof = C.i0_oof(u_fold, allS)
    s_oot = C.i0_split_mean(allS, "OOT")
    log("I0 scored", f"{time.time()-t0:.0f}s")
    np.savez(out / "unit_scores.npz", big2=s_big2, i0_oof=s_oof, i0_oot=s_oot, bucket=bucket, area=area, chars=chars)

    ua, ub = P["ua"], P["ub"]
    small = P["fold"] != "B"
    per = P["period"]
    is20, y = P["is20"], P["y"]
    ba, bb = bucket[ua], bucket[ub]
    both = (ba >= 0) & (bb >= 0)
    tdiff = both & (ba != bb)
    n_vs_h = both & (np.minimum(ba, bb) == 0) & (np.maximum(ba, bb) == 2)
    sets = {  # name: (mask, {model: unit scores})
        "main_oof": (is20 & small, {"big2(in-sample E)": s_big2, "I0": s_oof}),
        "oot": (is20 & small & (per == "L"), {"big2": s_big2, "I0": s_oot}),
        "oot_all": (is20 & (per == "L"), {"big2": s_big2, "I0": s_oot}),
        "big2_holdout": (is20 & ((per == "L") | (per == "X")), {"big2": s_big2, "I0": s_oot}),
    }
    res = {"meta": {"B": a.B, "n_units": len(units), "n_pairs": int(P["n"]), "ocr_unit_coverage": float(has.mean()),
                    "i0_cfg": "I0_ctr20_cap (seeds 42-44, OOF fold models / OOT model)",
                    "big2": str(C.BIG2_CKPT.relative_to(C.REPO)),
                    "text_bucket_rules": "text_bias_check: conf>=0.6; none <4 chars or <0.5% area; heavy >=3% area; carousel = mean"},
           "auc": {}, "real_shift": {}, "calib": {}, "gen": {}}
    for sname, (mask, models) in sets.items():
        res["auc"][sname] = {}
        for sub, smask, mins in (("all", mask, (5,)), ("text_diff", mask & tdiff, (5, 2)), ("none_vs_heavy", mask & n_vs_h, (5, 2))):
            idx = np.flatnonzero(smask)
            for mn in mins:
                ev = C.CampEq(P["campaign_id"][idx], y[idx], B=a.B, min_n=mn, outer=sname != "big")
                row, boots = {}, {}
                for mname, s in models.items():
                    dd = s[ua[idx]] - s[ub[idx]]
                    r, b = ev.summary(dd)
                    r["pooled_auc"] = C.pooled_auc(y[idx], dd)
                    row[mname], boots[mname] = r, b
                ks = list(models)
                if len(ks) == 2:
                    row["delta_" + ks[1] + "_minus_" + ks[0]] = C.cmp_boot(boots[ks[1]], boots[ks[0]])
                res["auc"][sname][f"{sub}_min{mn}"] = {"n_pairs_total": int(len(idx)), **row}
        log("auc", sname, json.dumps({k: {m: round(v[m]["camp_eq"], 4) for m in v if isinstance(v.get(m), dict) and "camp_eq" in v[m]}
                                     for k, v in res["auc"][sname].items()}))

    # ---- calibration on real pairs (all pairs with bt_n>0, period L for OOT scores; small folds for OOF)
    win = (P["logr"] > 0).astype(float)
    cal_sets = {"I0_oot": (per == "L", s_oot), "big2_oot": (per == "L", s_big2), "I0_oof": (small, s_oof),
                "big2_all(in-sample)": (np.ones(P["n"], bool), s_big2)}
    for k, (m, s) in cal_sets.items():
        m = m & (P["logr"] != 0)
        idx = np.flatnonzero(m)
        dd = s[ua[idx]] - s[ub[idx]]
        cf = C.calib_fit(dd, P["logr"][idx], win[idx], P["campaign_id"][idx])
        # within-campaign SD of unit scores (units in this set)
        uu = np.unique(np.concatenate([ua[idx], ub[idx]]))
        sds = [np.std(s[ix]) for c, ix in _group(u_camp[uu], uu).items() if len(ix) >= 3]
        cf["within_camp_sd_median"] = float(np.median(sds))
        cf["n_pairs"] = int(len(idx))
        res["calib"][k] = cf
    log("calib", json.dumps(res["calib"]))

    # ---- real text shift: lighter (L) minus heavier (H)
    L_is_a = ba < bb
    def lh(x_a, x_b):
        return np.where(L_is_a, x_a, x_b), np.where(L_is_a, x_b, x_a)
    comps = {"any_diff": tdiff, "none_vs_heavy": n_vs_h, "none_vs_light": both & (np.minimum(ba, bb) == 0) & (np.maximum(ba, bb) == 1),
             "light_vs_heavy": both & (np.minimum(ba, bb) == 1) & (np.maximum(ba, bb) == 2)}
    shift_sets = {"oot_L": (per == "L", {"big2": (s_big2, "big2_oot"), "I0": (s_oot, "I0_oot")}),
                  "all_oof": (np.ones(P["n"], bool), {"big2(in-sample)": (s_big2, "big2_all(in-sample)"), "I0": (s_oof, "I0_oof")})}
    logr_L = np.where(L_is_a, P["logr"], -P["logr"])
    for ss, (pm, models) in shift_sets.items():
        res["real_shift"][ss] = {}
        for cname, cm in comps.items():
            idx = np.flatnonzero(pm & cm)
            camp = P["campaign_id"][idx]
            nz = P["logr"][idx] != 0
            row = {"n_pairs": int(len(idx)), "n_camps": int(len(set(camp))),
                   "real_win_L": C.campeq_mean_ci((logr_L[idx] > 0)[nz].astype(float), camp[nz], a.B),
                   "real_logr_L": C.campeq_mean_ci(logr_L[idx], camp, a.B)}
            for mname, (s, ck) in models.items():
                dl = np.where(L_is_a[idx], s[ua[idx]] - s[ub[idx]], s[ub[idx]] - s[ua[idx]])
                cf = res["calib"][ck]
                row[mname] = {"dscore_L": C.campeq_mean_ci(dl, camp, a.B),
                              "calib_logr_L": C.campeq_mean_ci(cf["b_log"] * dl, camp, a.B),
                              "implied_P_L": C.campeq_mean_ci(C.sigmoid(cf["a_win"] * dl), camp, a.B),
                              "model_win_L": C.campeq_mean_ci((dl > 0).astype(float), camp, a.B)}
            res["real_shift"][ss][cname] = row
    log("real shift done", f"{time.time()-t0:.0f}s")

    # ---- generated text ablation
    gdir = Path(a.gen_dir)
    if (gdir / "done.json").is_file():
        res["gen"] = gen_part(gdir, d, nets, big2, vocab, res["calib"], units, a.B)
        log("gen done")
    C.jdump(res, out / "results.json")
    write_tables(res, out / "tables.md")
    json.dump({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "secs": round(time.time() - t0, 1)}, open(out / "done.json", "w"))
    log("ALL_DONE", f"{time.time()-t0:.0f}s")


def _group(keys, vals):
    g = collections.defaultdict(list)
    for k, v in zip(keys, vals):
        g[k].append(v)
    return {k: np.array(v) for k, v in g.items()}


def gen_text_stats(path):
    """key -> (mean_area, mean_chars, bucket) of a generated carousel."""
    lab = C.tbc.load_ocr(str(path))
    return lab


def gen_part(gdir, d, nets, big2, vocab, calib, units, B):
    import torch
    man = json.load(open(gdir / "manifest.json"))
    vis = C.load_npz(gdir / "vision_l14.npz")
    tf = C.load_npz(gdir / "case_text_l14.npz")
    glab = gen_text_stats(gdir / "ocr_lines.jsonl")
    cases_raw = json.load(open(C.REPO / "tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json"))
    cases = {str(v["carousel_id"]): v for v in cases_raw.values()}
    # case -> latest unit
    last = {}
    for i, u in enumerate(units):
        if u["aweme"] not in last or int(u["date"]) >= int(units[last[u["aweme"]]]["date"]):
            last[u["aweme"]] = i
    from code.reward.ctr.model import ctr_rm_v2 as v2
    rows = []
    for it in man:
        k, cid = it["key"], it["carousel_id"]
        if k not in vis or cid not in last:
            continue
        v = vis[k]; n = len(v)
        uid = last[cid]
        fold = units[uid]["fold"]
        V = torch.zeros(1, 8, 768); V[0, :n] = torch.from_numpy(v)
        M = torch.zeros(1, 8, dtype=torch.bool); M[0, :n] = True
        st = d.struct[uid:uid + 1].clone(); st[0, v2.STRUCT_DIM - 2] = n / 8
        T = d.title[uid:uid + 1]; Q = d.query.unsqueeze(0)
        sc = {}
        with torch.no_grad():
            for (sp, sd), net in nets.items():
                sc[(sp, sd)] = float(net.score(V, M, T, Q, st)[0])
        fsp = f"f{fold}" if fold != "B" else "B"
        r = {"key": k, "tag": it["tag"], "case": cid, "g": it["g"], "variant": it["variant"], "rl_ctr": it["rl_ctr"],
             "big2": C.big2_gen_score(big2, vocab, cases[cid], v, tf[f"{cid}|title"], tf[f"{cid}|query"]),
             "I0_fold": float(np.mean([sc[(fsp, s)] for s in (42, 43, 44)])),
             "I0_oot": float(np.mean([sc[("OOT", s)] for s in (42, 43, 44)])),
             "I0_all21": float(np.mean(list(sc.values())))}
        gl = glab.get(k)
        r.update(area=gl["mean_area"] if gl else np.nan, chars=gl["mean_chars"] if gl else np.nan,
                 bucket=gl["bucket"] if gl else -1)
        rows.append(r)
    out = {"n_rows": len(rows)}
    rl = np.array([r["rl_ctr"] if r["rl_ctr"] is not None else np.nan for r in rows], float)
    b2 = np.array([r["big2"] for r in rows])
    ok = ~np.isnan(rl)
    out["big2_repro_vs_rl_ctr"] = {"pearson": float(np.corrcoef(rl[ok], b2[ok])[0, 1]),
                                   "mean_abs_diff": float(np.mean(np.abs(rl[ok] - b2[ok])))}
    # text amount on generated images
    for var in ("orig", "notext"):
        for tag in ("base", "step640"):
            sel = [r for r in rows if r["variant"] == var and r["tag"] == tag]
            if not sel:
                continue
            bk = np.array([r["bucket"] for r in sel])
            out.setdefault("gen_ocr", {})[f"{tag}_{var}"] = {
                "n": len(sel), "mean_area": float(np.nanmean([r["area"] for r in sel])),
                "median_area": float(np.nanmedian([r["area"] for r in sel])),
                "mean_chars": float(np.nanmean([r["chars"] for r in sel])),
                "bucket_frac": {str(b): float((bk == b).mean()) for b in (0, 1, 2)}}
    # paired shift
    idx = {(r["tag"], r["case"], r["g"], r["variant"]): r for r in rows}
    cal_key = {"big2": "big2_oot", "I0_fold": "I0_oof", "I0_oot": "I0_oot", "I0_all21": "I0_oot"}
    rng = np.random.default_rng(0)
    for tag in ("base", "step640"):
        prs = [(idx[(t, c, g, "orig")], idx[(t, c, g, "notext")]) for (t, c, g, v) in idx
               if t == tag and v == "orig" and (t, c, g, "notext") in idx]
        if not prs:
            continue
        cases_l = np.array([o["case"] for o, _ in prs])
        dA = np.array([o["area"] - n["area"] for o, n in prs])
        res_t = {"n_plans": len(prs), "n_cases": int(len(set(cases_l))), "area_removed_mean": float(np.nanmean(dA))}
        for m in ("big2", "I0_fold", "I0_oot", "I0_all21"):
            dl = np.array([n[m] - o[m] for o, n in prs])
            cf = calib[cal_key[m]]
            u, inv = np.unique(cases_l, return_inverse=True)
            cm = np.bincount(inv, weights=dl) / np.bincount(inv)
            W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
            bs = W @ cm / len(u)
            # heavy-text originals only
            heavy = np.array([o["bucket"] == 2 for o, _ in prs])
            res_t[m] = {"delta_mean": float(dl.mean()), "delta_case_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                        "case_win_frac": float((cm > 0).mean()), "plan_win_frac": float((dl > 0).mean()),
                        "calib_logr": float(cf["b_log"] * dl.mean()),
                        "calib_logr_ci95": [float(cf["b_log"] * np.percentile(bs, 2.5)), float(cf["b_log"] * np.percentile(bs, 97.5))],
                        "implied_P_notext": float(np.mean(C.sigmoid(cf["a_win"] * dl))),
                        "delta_in_within_camp_sd": float(dl.mean() / cf["within_camp_sd_median"]),
                        "delta_heavy_orig_only": float(dl[heavy].mean()) if heavy.any() else None,
                        "n_heavy_orig": int(heavy.sum()),
                        "corr_delta_vs_area_removed": float(np.corrcoef(dl[~np.isnan(dA)], dA[~np.isnan(dA)])[0, 1])}
            res_t[m].update(scale_free(prs, m))
        out[tag] = res_t
    out["rows"] = rows
    return out


def scale_free(prs, m):
    """GRPO-relevant, scale-free view (calibration cannot change it):
    sd_orig_within_case = mean over cases of SD of the orig plans' scores (the group spread RL normalises by);
    delta_over_sd = mean Δ / that SD; eta2_text = within-case share of score variance explained by the text toggle."""
    by = collections.defaultdict(lambda: ([], []))
    for o, n in prs:
        by[o["case"]][0].append(o[m]); by[o["case"]][1].append(n[m])
    sds, eta = [], []
    for o, n in by.values():
        o, n = np.array(o), np.array(n)
        if len(o) >= 2:
            sds.append(o.std(ddof=1))
        x = np.concatenate([o, n]); mu = x.mean()
        tot = ((x - mu) ** 2).sum()
        if tot > 0:
            eta.append((len(o) * (o.mean() - mu) ** 2 + len(n) * (n.mean() - mu) ** 2) / tot)
    dl = np.mean([n[m] - o[m] for o, n in prs])
    sd = float(np.mean(sds)) if sds else float("nan")
    return {"sd_orig_within_case": sd, "delta_over_sd": float(dl / sd) if sd > 0 else None,
            "eta2_text_within_case": float(np.mean(eta)) if eta else None}


def write_tables(res, path):
    L = ["# ctr_rm_v3 step1 diagnosis tables", ""]
    L += ["## AUC (campaign-equal, ctr20 pairs, two-level bootstrap)", "", "| set | subset | model | camp_eq [95%CI] | camps/pairs | pooled AUC |", "|---|---|---|---|---|---|"]
    for s, subs in res["auc"].items():
        for sub, row in subs.items():
            for m, r in row.items():
                if isinstance(r, dict) and "camp_eq" in r:
                    L.append(f"| {s} | {sub} | {m} | {r['camp_eq']:.4f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] | {r['n_camps']}/{r['n_pairs']} | {r['pooled_auc']:.4f} |")
                elif m.startswith("delta_"):
                    L.append(f"| {s} | {sub} | {m} | {r['delta']:+.4f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] p={r['p']:.3f} | | |")
    L += ["", "## calibration", "", "```", json.dumps(res["calib"], indent=1), "```", ""]
    L += ["## real text shift (L = lighter text side; campaign-equal mean [95%CI])", "",
          "| set | comparison | pairs/camps | real win L | real log CTR L | model | Δs L | calibrated log CTR | implied P(L) |", "|---|---|---|---|---|---|---|---|---|"]
    f = lambda t, nd=3: f"{t[0]:+.{nd}f} [{t[1]:+.{nd}f},{t[2]:+.{nd}f}]"  # noqa: E731
    for s, comps in res["real_shift"].items():
        for c, row in comps.items():
            for m, r in row.items():
                if isinstance(r, dict):
                    L.append(f"| {s} | {c} | {row['n_pairs']}/{row['n_camps']} | {f(row['real_win_L'])} | {f(row['real_logr_L'])} | {m} | "
                             f"{f(r['dscore_L'])} | {f(r['calib_logr_L'])} | {f(r['implied_P_L'])} |")
    g = res.get("gen") or {}
    if g:
        L += ["", "## generated text ablation (Δ = notext − orig)", "", f"big2 repro vs RL ctr: {g['big2_repro_vs_rl_ctr']}", "",
              "OCR on generated: " + json.dumps(g.get("gen_ocr")), "",
              "| tag | model | Δ mean [case CI] | case win | calibrated log CTR [CI] | implied P(notext) | Δ / real within-camp SD | Δ / gen within-case SD | η² text | Δ heavy-orig only |", "|---|---|---|---|---|---|---|---|---|---|"]
        for tag in ("base", "step640"):
            if tag not in g:
                continue
            for m in ("big2", "I0_fold", "I0_oot", "I0_all21"):
                r = g[tag][m]
                L.append(f"| {tag} ({g[tag]['n_plans']} plans) | {m} | {r['delta_mean']:+.3f} [{r['delta_case_ci95'][0]:+.3f},{r['delta_case_ci95'][1]:+.3f}] | "
                         f"{r['case_win_frac']:.2f} | {r['calib_logr']:+.3f} [{r['calib_logr_ci95'][0]:+.3f},{r['calib_logr_ci95'][1]:+.3f}] | "
                         f"{r['implied_P_notext']:.3f} | {r['delta_in_within_camp_sd']:+.2f} | {r['delta_over_sd']:+.2f} | {r['eta2_text_within_case']:.3f} | {r['delta_heavy_orig_only']:+.3f} |")
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
