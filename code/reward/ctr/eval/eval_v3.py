#!/usr/bin/env python3
"""CTR RM v3 evaluation: real-data ranking (campaign-equal, two-level bootstrap, Holm) + text-shift checks.

Reads <exp>/runs/<cfg>/<split>_s<seed>/{all_unit_scores.npy, gen_scores.json} from train_ctr_rm_v3.py, plus baselines
big2 (unit scores from the step-1 diag unit_scores.npz; generated scores recomputed in diag results.json).
Per cfg (seed-mean camp_eq; same bootstrap draws for every cfg -> paired deltas):
  sets   main_oof (fold models) | oot, oot_all, big2_holdout (OOT model)
  subs   all (min5) | text_diff (min5, min2) | none_vs_heavy (min2)
  text   real shift L−H on OOF pairs (raw / calibrated b_log fit on main OOF pairs of that cfg) vs real log CTR
  gen    case-CV generated text ablation: each case scored by the model of its own fold (never trained on its ties);
         Δ = notext − orig: raw, calibrated, Δ / within-case SD, η²; per gen source
Acceptance (pre-registered in shared_context/code_dev/20261201_ctr_rm_v3.md):
  (1) big2_holdout/oot camp_eq ≥ big2 and ≥ I0 (point estimate; Δ CI reported)
  (2) text_diff camp_eq > I0 (main_oof) and > big2 (big2_holdout)
  (3) gen calibrated shift ≤ +0.033 log CTR (none vs heavy real upper point) and |Δ| ≤ 0.3 within-case SD, η² ≤ 0.05

  python eval_v3.py --exp tmp/output/<ts>_ctr_rm_v3_train --diag tmp/output/20261201_205004_ctr_rm_v3_diag --ref A0
"""
from __future__ import annotations

import argparse
import collections
import glob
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


def load_runs(exp):
    runs = collections.defaultdict(lambda: collections.defaultdict(dict))
    gens = collections.defaultdict(lambda: collections.defaultdict(dict))
    for f in glob.glob(os.path.join(exp, "runs", "*", "*", "all_unit_scores.npy")):
        rd = os.path.dirname(f)
        if not os.path.exists(os.path.join(rd, "done.json")):
            continue
        cfg = rd.split(os.sep)[-2]
        split, seed = os.path.basename(rd).rsplit("_s", 1)
        runs[cfg][int(seed)][split] = np.load(f).astype(np.float64)
        gp = os.path.join(rd, "gen_scores.json")
        if os.path.exists(gp):
            gens[cfg][int(seed)][split] = json.load(open(gp))
    return runs, gens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--diag", default=str(C.REPO / "tmp/output/20261201_205004_ctr_rm_v3_diag"))
    ap.add_argument("--ref", default="A0")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--gen-dirs", default=str(C.GEN_DIR))
    ap.add_argument("--tables-only", action="store_true")
    a = ap.parse_args()
    if a.tables_only:
        res = json.load(open(os.path.join(a.exp, "eval.json")))
        fill_sd(res)
        C.jdump(res, os.path.join(a.exp, "eval.json"))
        write_tables(res, os.path.join(a.exp, "tables.md"))
        return
    t0 = time.time()
    units = C.load_units(); P = C.load_pairs()
    u_fold = np.array([u["fold"] for u in units])
    ocr = C.ocr_labels(); _, bucket, _, _ = C.unit_text(units, ocr)
    runs, gens = load_runs(a.exp)
    seeds_of = {c: sorted(v) for c, v in runs.items()}
    log("cfgs", {c: [len(runs[c][s]) for s in seeds_of[c]] for c in runs})
    diag = np.load(os.path.join(a.diag, "unit_scores.npz"))
    big2 = diag["big2"].astype(np.float64)

    def unit_scores(cfg, seed, mode):
        r = runs[cfg][seed]
        if mode == "oot":
            return r.get("OOT")
        s = np.full(len(units), np.nan)
        for k in "01234":
            if f"f{k}" not in r:
                return None
            m = u_fold == k
            s[m] = r[f"f{k}"][m]
        if "B" not in r:
            return None
        s[u_fold == "B"] = r["B"][u_fold == "B"]
        return s

    ua, ub = P["ua"], P["ub"]
    small = P["fold"] != "B"; per = P["period"]; is20, y = P["is20"], P["y"]
    ba, bb = bucket[ua], bucket[ub]
    both = (ba >= 0) & (bb >= 0)
    tdiff = both & (ba != bb)
    nvh = both & (np.minimum(ba, bb) == 0) & (np.maximum(ba, bb) == 2)
    sets = {"main_oof": (is20 & small, "oof"), "oot": (is20 & small & (per == "L"), "oot"),
            "oot_all": (is20 & (per == "L"), "oot"), "big2_holdout": (is20 & ((per == "L") | (per == "X")), "oot")}
    subs = [("all_min5", None, 5), ("text_diff_min5", tdiff, 5), ("text_diff_min2", tdiff, 2), ("none_vs_heavy_min2", nvh, 2)]
    res = {"meta": {"exp": a.exp, "ref": a.ref, "B": a.B, "seeds": seeds_of, "created_at": time.strftime("%Y-%m-%d %H:%M:%S")},
           "auc": {}, "cmp": {}, "calib": {}, "real_shift": {}, "gen": {}}
    for sname, (mask, mode) in sets.items():
        res["auc"][sname] = {}; res["cmp"][sname] = {}
        for sub, sm, mn in subs:
            idx = np.flatnonzero(mask & (sm if sm is not None else True))
            ev = C.CampEq(P["campaign_id"][idx], y[idx], B=a.B, min_n=mn)
            row, boots = {}, {}
            if sname != "main_oof":
                r, b = ev.summary(big2[ua[idx]] - big2[ub[idx]])
                row["big2"], boots["big2"] = r, b
            if sname != "main_oof":
                ba_ = ev.boot_acc(big2[ua[idx]] - big2[ub[idx]])
                row["big2"]["camp_acc"] = float(ba_[0])
                row["big2"]["acc_ci95"] = [float(np.nanpercentile(ba_[1:], 2.5)), float(np.nanpercentile(ba_[1:], 97.5))]
            for cfg in runs:
                bl, al = [], []
                for sd in seeds_of[cfg]:
                    s = unit_scores(cfg, sd, mode)
                    if s is None:
                        break
                    r, b = ev.summary(s[ua[idx]] - s[ub[idx]])
                    bl.append(b); al.append(ev.boot_acc(s[ua[idx]] - s[ub[idx]]))
                if len(bl) != len(seeds_of[cfg]) or not bl:
                    continue
                bm = np.mean(bl, 0); am = np.mean(al, 0)
                boots[cfg] = bm
                row[cfg] = {"camp_eq": float(bm[0]), "ci95": [float(np.nanpercentile(bm[1:], 2.5)), float(np.nanpercentile(bm[1:], 97.5))],
                            "camp_acc": float(am[0]), "acc_ci95": [float(np.nanpercentile(am[1:], 2.5)), float(np.nanpercentile(am[1:], 97.5))],
                            "n_camps": len(ev.camps), "n_pairs": ev.n_pairs}
            res["auc"][sname][sub] = row
            cm = []
            for cfg in boots:
                for refm in (a.ref, "big2"):
                    if cfg != refm and refm in boots:
                        c = C.cmp_boot(boots[cfg], boots[refm]); c.update(a=cfg, b=refm); cm.append(c)
            for refm in (a.ref, "big2"):
                fam = [c for c in cm if c["b"] == refm]
                for c, ph in zip(fam, C.holm([c["p"] for c in fam])):
                    c["p_holm"] = float(ph)
            res["cmp"][sname][sub] = cm
        log("auc", sname, f"{time.time()-t0:.0f}s")

    # calibration (main OOF pairs, all pairs with logr != 0) + real text shift (OOF)
    win = (P["logr"] > 0).astype(float)
    L_is_a = ba < bb
    logr_L = np.where(L_is_a, P["logr"], -P["logr"])
    comps = {"none_vs_heavy": nvh, "none_vs_light": both & (np.minimum(ba, bb) == 0) & (np.maximum(ba, bb) == 1),
             "light_vs_heavy": both & (np.minimum(ba, bb) == 1) & (np.maximum(ba, bb) == 2)}
    cal_idx = np.flatnonzero(small & (P["logr"] != 0))
    for cfg in runs:
        so = [unit_scores(cfg, sd, "oof") for sd in seeds_of[cfg]]
        if any(s is None for s in so):
            continue
        s = np.mean(so, 0)
        dd = s[ua[cal_idx]] - s[ub[cal_idx]]
        cf = C.calib_fit(dd, P["logr"][cal_idx], win[cal_idx], P["campaign_id"][cal_idx])
        res["calib"][cfg] = cf
        res["real_shift"][cfg] = {}
        for cn, cmk in comps.items():
            idx = np.flatnonzero(small & cmk)
            dl = np.where(L_is_a[idx], s[ua[idx]] - s[ub[idx]], s[ub[idx]] - s[ua[idx]])
            res["real_shift"][cfg][cn] = {"n_pairs": int(len(idx)), "real_logr_L": C.campeq_mean_ci(logr_L[idx], P["campaign_id"][idx], a.B),
                                         "dscore_L": C.campeq_mean_ci(dl, P["campaign_id"][idx], a.B),
                                         "calib_logr_L": C.campeq_mean_ci(cf["b_log"] * dl, P["campaign_id"][idx], a.B)}
    # generated text ablation, case-CV
    last = {}
    for i, u in enumerate(units):
        if u["aweme"] not in last or int(u["date"]) >= int(units[last[u["aweme"]]]["date"]):
            last[u["aweme"]] = i
    for gd in a.gen_dirs.split(","):
        gd = Path(gd)
        man = json.load(open(gd / "manifest.json"))
        by = collections.defaultdict(dict)
        for it in man:
            by[(it.get("tag", "gen"), it["key"].rsplit("|", 1)[0])][it["variant"]] = it
        groups = collections.defaultdict(list)
        for (tag, pk), v in by.items():
            if "orig" in v and "notext" in v and str(v["orig"]["carousel_id"]) in last:
                groups[tag].append(v)
        for tag, prs in groups.items():
            gname = f"{gd.name}/{tag}"
            res["gen"][gname] = {}
            for cfg in runs:
                if cfg not in gens:
                    continue
                rows = []
                for v in prs:
                    cid = str(v["orig"]["carousel_id"]); fold = u_fold[last[cid]]
                    sp = f"f{fold}" if fold != "B" else "B"
                    vals = []
                    for sd in seeds_of[cfg]:
                        g = gens[cfg][sd].get(sp)
                        if g is None:
                            break
                        ko, kn = v["orig"]["key"] + "@" + gd.name, v["notext"]["key"] + "@" + gd.name
                        if ko not in g or kn not in g:
                            break
                        vals.append((g[ko], g[kn]))
                    if len(vals) == len(seeds_of[cfg]):
                        o, n = np.mean(vals, 0)
                        rows.append((cid, o, n))
                if not rows:
                    continue
                res["gen"][gname][cfg] = gen_metrics(rows, res["calib"].get(cfg), a.B)
            # big2 reference from diag rows (base/step640 only)
        log("gen", gd.name, f"{time.time()-t0:.0f}s")
    dj = json.load(open(os.path.join(a.diag, "results.json")))
    for tag in ("base", "step640"):
        rows = collections.defaultdict(dict)
        for r in dj["gen"]["rows"]:
            if r["tag"] == tag:
                rows[(r["case"], r["g"])][r["variant"]] = r["big2"]
        rr = [(c, v["orig"], v["notext"]) for (c, g), v in rows.items() if len(v) == 2]
        if rr:
            res["gen"].setdefault(f"{C.GEN_DIR.name}/{tag}", {})["big2"] = gen_metrics(rr, dj["calib"]["big2_oot"], a.B)
    fill_sd(res)
    C.jdump(res, os.path.join(a.exp, "eval.json"))
    write_tables(res, os.path.join(a.exp, "tables.md"))
    log("EVAL_DONE", f"{time.time()-t0:.0f}s")


def fill_sd(res):
    """Sets with one plan per case (renders) have no within-case SD: use the same cfg's SD on the RL-style
    gen_textabl/base set (4 plans per case) so Δ/SD stays comparable."""
    base = res["gen"].get(f"{C.GEN_DIR.name}/base", {})
    for g, row in res["gen"].items():
        for c, r in row.items():
            if r.get("delta_over_sd") is None and c in base and base[c].get("sd_orig_within_case"):
                sd = base[c]["sd_orig_within_case"]
                r["sd_from"] = f"{C.GEN_DIR.name}/base"
                r["delta_over_sd"] = r["delta"] / sd
                r["delta_over_sd_ci95"] = [r["delta_ci95"][0] / sd, r["delta_ci95"][1] / sd]


def gen_metrics(rows, cf, B):
    cases = np.array([r[0] for r in rows]); o = np.array([r[1] for r in rows]); n = np.array([r[2] for r in rows])
    dl = n - o
    u, inv = np.unique(cases, return_inverse=True)
    cm = np.bincount(inv, weights=dl) / np.bincount(inv)
    rng = np.random.default_rng(0)
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    bs = W @ cm / len(u)
    sds, eta = [], []
    for c in range(len(u)):
        m = inv == c
        if m.sum() >= 2:
            sds.append(o[m].std(ddof=1))
        x = np.concatenate([o[m], n[m]]); mu = x.mean(); tot = ((x - mu) ** 2).sum()
        if tot > 0:
            eta.append((m.sum() * (o[m].mean() - mu) ** 2 + m.sum() * (n[m].mean() - mu) ** 2) / tot)
    sd = float(np.mean(sds)) if sds else float("nan")
    # null η²: randomly swap orig/notext within each plan pair (no systematic text effect)
    eta_null = []
    for _ in range(200):
        f = rng.random(len(o)) < 0.5
        o2, n2 = np.where(f, n, o), np.where(f, o, n)
        e = []
        for c in range(len(u)):
            m = inv == c
            x = np.concatenate([o2[m], n2[m]]); mu = x.mean(); tot = ((x - mu) ** 2).sum()
            if tot > 0:
                e.append((m.sum() * (o2[m].mean() - mu) ** 2 + m.sum() * (n2[m].mean() - mu) ** 2) / tot)
        eta_null.append(np.mean(e))
    out = {"n_plans": int(len(dl)), "n_cases": int(len(u)), "delta": float(dl.mean()),
           "delta_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "case_win": float((cm > 0).mean()), "sd_orig_within_case": sd,
           "delta_over_sd": float(dl.mean() / sd) if sd > 0 else None, "eta2": float(np.mean(eta)) if eta else None,
           "eta2_null": float(np.mean(eta_null)), "eta2_excess": float(np.mean(eta) - np.mean(eta_null)) if eta else None,
           "delta_over_sd_ci95": [float(np.percentile(bs, 2.5) / sd), float(np.percentile(bs, 97.5) / sd)] if sd > 0 else None}
    if cf:
        out["calib_logr"] = float(cf["b_log"] * dl.mean())
        out["calib_logr_ci95"] = [float(cf["b_log"] * np.percentile(bs, 2.5)), float(cf["b_log"] * np.percentile(bs, 97.5))]
    return out


def _f(x, nd=2):
    return "—" if x is None else f"{x:+.{nd}f}"


def write_tables(res, path):
    L = ["# ctr_rm_v3 eval", "", f"ref = {res['meta']['ref']}; B = {res['meta']['B']}; seeds = {res['meta']['seeds']}", ""]
    for s, subs in res["auc"].items():
        L += [f"## {s}", "", "| cfg | " + " | ".join(subs) + " |", "|---|" + "---|" * len(subs)]
        cfgs = sorted({c for row in subs.values() for c in row})
        for c in cfgs:
            cells = []
            for sub, row in subs.items():
                r = row.get(c)
                cells.append("—" if r is None else f"{r['camp_eq']:.4f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}]")
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        L += ["", "| subset | a − b | Δ | 95%CI | p | p_holm |", "|---|---|---|---|---|---|"]
        for sub, cm in res["cmp"][s].items():
            for c in cm:
                L.append(f"| {sub} | {c['a']} − {c['b']} | {c['delta']:+.4f} | [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}] | {c['p']:.3f} | {c.get('p_holm', float('nan')):.3f} |")
        L.append("")
    L += ["## campaign-equal pairwise accuracy (all_min5)", "", "| cfg | " + " | ".join(res["auc"]) + " |", "|---|" + "---|" * len(res["auc"])]
    for c in sorted({c for v in res["auc"].values() for c in v["all_min5"]}):
        cells = []
        for sname in res["auc"]:
            r = res["auc"][sname]["all_min5"].get(c)
            cells.append("—" if not r or "camp_acc" not in r else f"{r['camp_acc']:.4f} [{r['acc_ci95'][0]:.3f},{r['acc_ci95'][1]:.3f}]")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L.append("")
    L += ["## real text shift (main OOF, L = lighter text; calibrated = b_log·Δs, log CTR)", "",
          "| cfg | b_log | none vs heavy (real +logr) | none vs light | light vs heavy |", "|---|---|---|---|---|"]
    for c, rs in res["real_shift"].items():
        cells = [f"{rs[k]['calib_logr_L'][0]:+.3f} (Δs {rs[k]['dscore_L'][0]:+.3f}; real {rs[k]['real_logr_L'][0]:+.3f})" for k in ("none_vs_heavy", "none_vs_light", "light_vs_heavy")]
        L.append(f"| {c} | {res['calib'][c]['b_log']:.3f} | " + " | ".join(cells) + " |")
    L += ["", "## generated text ablation, case-CV (Δ = notext − orig)", "",
          "| source | cfg | plans/cases | Δ [CI] | case win | calibrated log CTR [CI] | Δ / within-case SD [CI] | η² excess over null |", "|---|---|---|---|---|---|---|---|"]
    for g, row in res["gen"].items():
        for c, r in sorted(row.items()):
            cal = f"{r['calib_logr']:+.4f} [{r['calib_logr_ci95'][0]:+.4f},{r['calib_logr_ci95'][1]:+.4f}]" if "calib_logr" in r else "—"
            L.append(f"| {g} | {c} | {r['n_plans']}/{r['n_cases']} | {r['delta']:+.4f} [{r['delta_ci95'][0]:+.4f},{r['delta_ci95'][1]:+.4f}] | "
                     f"{r['case_win']:.2f} | {cal} | {_f(r.get('delta_over_sd'))} [{_f((r.get('delta_over_sd_ci95') or [None, None])[0])},{_f((r.get('delta_over_sd_ci95') or [None, None])[1])}] | {_f(r.get('eta2_excess'), 3)} |")
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
