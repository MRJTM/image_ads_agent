#!/usr/bin/env python3
"""CTR RM v3.2 E1 evaluator: the §4 guard set of shared_context/code_dev/20261203_ctr_rm_v32_design.md.

Reads <exp>/runs/<cfg>/<split>_s<seed>/{all_unit_scores.npy,gen_scores.json} (same layout as train_ctr_rm_v3.py, so the
v3.1 rehearsal runs are usable as fixed controls) and applies the pre-registered E1 gates
(code/reward/ctr/eval/PREREGISTRATION.md; constants in v32common.THRESH):

  main OOF      campaign-equal AUC on ctr20 small-fold pairs (f0-f4 OOF, seed mean); Δ vs V2 must have
                point >= -0.005 and one-sided 95% lower bound > -0.02 (paired two-level bootstrap)
  D_lv          D_light/D_heavy/D_full = s(clean_lv) - s(none) on the overlay set, case-CV (each case scored only
                by the model of its own fold), per generator: light in [-0.3,+0.8]; heavy point <= +0.1 and
                full point <= 0 with 95% upper < +0.3; 95% lower > -3.5; D_light >= max(D_heavy,D_full) - 0.3
  G             G = s(garbled_lv) - s(clean_lv) per area layer x region band x generator: point in [-1.0, 0],
                95% upper < +0.1, 95% lower > -1.5 (two-sided: V4 failed the lower bound, V0/V1-V3 the upper one)
  clean harm    share of real clean carousels (light/heavy/full) whose explicit text head punishes the text by
                more than 1 sigma0 (T_pen = g(t) - g(0)); must be <= 1%
  eta^2         reported as excess over the permutation null only, never a gate
Every contrast is divided by the frozen I0 sigma0 of the fold that scored the case, so fold scores are pooled in
one unit and no candidate SD or guard-set SD enters the denominator.

  python eval_v32.py --exp <new exp>,<rehearsal exp> --cands M01,M02,M03 --report V2,V4 --ref V0 --baseline V2 \
      --sigma0-json <exp>/sigma0.json --gen-dirs <textabl>,<render_v1>,<overlay_v1> --out <exp>
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.eval import v3common as C
from code.reward.ctr.eval import v32common as W
from code.reward.ctr.model import ctr_rm_v3 as V3
from code.reward.ctr.eval.eval_v3 import load_runs, gen_metrics
from code.reward.ctr.eval.eval_v31 import bucket_of

FOLDS = tuple("01234")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_runs_multi(exps):
    """Merge several exp dirs; a later exp wins for the same (cfg, seed, split)."""
    runs, gens, cfg_exp = {}, {}, {}
    for e in exps:
        r, g = load_runs(e)
        for cfg in r:
            runs.setdefault(cfg, {}).update(r[cfg])
            gens.setdefault(cfg, {}).update(g.get(cfg, {}))
            cfg_exp[cfg] = e
    return runs, gens, cfg_exp


def oof_scores(runs, cfg, seeds, u_fold, n_units):
    """Seed list of OOF unit scores (fold k -> f{k} model); None if a split is missing."""
    out = []
    for sd in seeds:
        r = runs[cfg].get(sd) or {}
        s = np.full(n_units, np.nan)
        for k in FOLDS:
            if f"f{k}" not in r:
                return None
            m = u_fold == k
            s[m] = r[f"f{k}"][m]
        out.append(s)
    return out


def load_net(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = V3.CTRRewardModelV3(ck["struct_dim"], text_mode=ck["text_mode"], t_clip=ck.get("t_clip", False))
    net.load_state_dict(ck["model"])
    return net.eval().to(dev), ck


def text_penalty(nets, D, tdim):
    """T_pen = g(tfeat) - g(0) per unit (seed mean). 0 when the model has no explicit text head."""
    if not hasattr(nets[0], "g"):
        return np.zeros(len(D.u_awi))
    T = D.T_aw
    zero = torch.zeros(1, tdim, device=T.device)
    out = []
    with torch.no_grad():
        for net in nets:
            TT = T
            if getattr(net, "t_clip", False):   # same clamp as CTRRewardModelV3.score (clamp only the 6 geometry dims)
                TT = torch.cat([torch.minimum(T[:, :V3.TDIM], net.t_max), T[:, V3.TDIM:]], 1)
            out.append((net.g(TT) - net.g(zero)).reshape(-1).cpu().numpy())
    pen = np.mean(out, 0)
    return pen[D.u_awi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="comma list; later dirs win per (cfg, seed, split)")
    ap.add_argument("--cands", default="M01,M02,M03", help="E1 candidates (eligible for selection)")
    ap.add_argument("--report", default="V2,V4", help="fixed controls: guards computed, never selected")
    ap.add_argument("--ref", default="V0")
    ap.add_argument("--baseline", default="V2", help="counterfactual for the ΔAUC gate (same recipe, no v3.2 terms)")
    ap.add_argument("--sigma0-json", required=True)
    ap.add_argument("--gen-dirs", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min-cases", type=int, default=W.THRESH["min_cases"])
    ap.add_argument("--skip-clean-harm", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    out = a.out or a.exp.split(",")[0].rstrip("/")
    os.makedirs(out, exist_ok=True)
    exps = [e for e in a.exp.split(",") if e]
    units = C.load_units(); P = C.load_pairs()
    u_fold = np.array([u["fold"] for u in units])
    u_lang = np.array([(u.get("adgroup_text_language") or "__MISSING__").strip() for u in units])
    u_l1 = np.array([(u.get("l1_vertical_tag") or "__MISSING__").strip() for u in units])
    ocr = C.ocr_labels(); _, bucket3, area, chars = C.unit_text(units, ocr)
    ub4 = np.array([bucket_of(ar, ch) if b >= 0 else None for ar, ch, b in zip(area, chars, bucket3)], object)
    runs, gens, cfg_exp = load_runs_multi(exps)
    cfgs = list(dict.fromkeys([a.ref] + [c for c in a.report.split(",") if c in runs]
                              + [c for c in a.cands.split(",") if c in runs]))
    seeds_of = {c: sorted(runs[c]) for c in cfgs}
    sig, sig_doc = W.load_sigma0(a.sigma0_json, [f"f{k}" for k in FOLDS])
    res = {"meta": {"exp": exps, "ref": a.ref, "baseline": a.baseline, "cands": a.cands.split(","),
                    "report": a.report.split(","), "B": a.B, "min_cases": a.min_cases, "split": C.SPLIT,
                    "feed": str(C.FEED), "gen_dirs": a.gen_dirs.split(","), "sigma0_json": a.sigma0_json,
                    "thresh": W.THRESH, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "prereg_sha256": (open(os.path.join(out, "prereg.sha256")).read().split()[0]
                                      if os.path.isfile(os.path.join(out, "prereg.sha256")) else None)},
           "sigma0": sig_doc}
    log("cfgs", {c: seeds_of[c] for c in cfgs}, "sigma0", {k: round(v, 5) for k, v in sig.items()})

    # ---------------------------------------------------------------- 1. main OOF ranking
    ua, ub = P["ua"], P["ub"]
    small = P["fold"] != "B"; is20, y = P["is20"], P["y"]
    idx = np.flatnonzero(is20 & small)
    ev = C.CampEq(P["campaign_id"][idx], y[idx], B=a.B, min_n=5)
    main_oof, boots = {}, {}
    for cfg in cfgs:
        so = oof_scores(runs, cfg, seeds_of[cfg], u_fold, len(units))
        if so is None:
            log("WARN main_oof: missing split for", cfg)
            continue
        bl = [ev.boot(s[ua[idx]] - s[ub[idx]]) for s in so]
        al = [ev.boot_acc(s[ua[idx]] - s[ub[idx]]) for s in so]
        bm, am = np.mean(bl, 0), np.mean(al, 0)
        boots[cfg] = bm
        main_oof[cfg] = {"auc": float(bm[0]),
                         "ci95": [float(np.nanpercentile(bm[1:], 2.5)), float(np.nanpercentile(bm[1:], 97.5))],
                         "acc": float(am[0]),
                         "acc_ci95": [float(np.nanpercentile(am[1:], 2.5)), float(np.nanpercentile(am[1:], 97.5))],
                         "n_seeds": len(so)}
    for cfg in main_oof:
        for ref in (a.ref, a.baseline):
            if ref in boots and cfg != ref:
                main_oof[cfg][f"delta_vs_{ref}"] = W.paired_delta(boots[cfg], boots[ref])
    res["main_oof"] = {"n_campaigns": len(ev.camps), "n_pairs": ev.n_pairs, "cfg": main_oof}
    log("main oof", {c: round(v["auc"], 4) for c, v in main_oof.items()},
        "dAUC vs " + a.baseline,
        {c: (round(v[f"delta_vs_{a.baseline}"]["delta"], 4) if f"delta_vs_{a.baseline}" in v else None)
         for c, v in main_oof.items()})

    # ---------------------------------------------------------------- 2. generated-set contrasts
    last = {}
    for i, u in enumerate(units):
        if u["aweme"] not in last or int(u["date"]) >= int(units[last[u["aweme"]]]["date"]):
            last[u["aweme"]] = i
    gen_items, ovl = {}, collections.defaultdict(dict)
    for gd in a.gen_dirs.split(","):
        gd = Path(gd)
        man = json.load(open(gd / "manifest.json"))
        lab = C.tbc.load_ocr(str(gd / "ocr_lines.jsonl"))
        for it in man:
            cid = str(it["carousel_id"])
            if cid not in last:
                continue
            o = lab.get(it["key"])
            k = it["key"] + "@" + gd.name
            gen_items[k] = {**it, "src": gd.name, "uid": last[cid], "gen": W.gen_tag(it), "case": cid,
                            "lv": W.level_of(it),
                            "bucket": bucket_of(o["mean_area"], o["mean_chars"]) if o else None,
                            "area": o["mean_area"] if o else None}
            if str(it["key"]).startswith("ovl|"):
                ovl[(gd.name, it["key"].rsplit("|", 1)[0])][it["variant"]] = k
    log("gen items", len(gen_items), "overlay pairs", len(ovl))

    def gscore(cfg, key):
        it = gen_items[key]
        fold = u_fold[it["uid"]]
        sp = f"f{fold}" if fold != "B" else "B"
        v = []
        for sd in seeds_of[cfg]:
            g = gens[cfg][sd].get(sp) or {}
            if key not in g:
                return None
            v.append(g[key])
        return float(np.mean(v))

    rows = {"D": collections.defaultdict(list), "G": collections.defaultdict(list)}
    for cfg in cfgs:
        for (src_dir, pk), v in ovl.items():
            if "none" not in v:
                continue
            sn = gscore(cfg, v["none"])
            if sn is None:
                continue
            for lv in W.LEVELS:
                kc = v.get(f"clean_{lv}")
                if kc is None:
                    continue
                it = gen_items[kc]
                if u_fold[it["uid"]] == "B":      # no E1 model for fold B; the rehearsal cache has no such case
                    continue
                s0 = sig[f"f{u_fold[it['uid']]}"]
                sc = gscore(cfg, kc)
                if sc is not None:
                    for gen in (it["gen"], "all"):
                        rows["D"][(cfg, lv, gen)].append((it["case"], (sc - sn) / s0, sc - sn))
                kg = v.get(f"garbled_{lv}")
                if kg is not None and sc is not None:
                    sg = gscore(cfg, kg)
                    if sg is not None:
                        for gen in (it["gen"], "all"):
                            rows["G"][(cfg, lv, gen)].append((it["case"], (sg - sc) / s0, sg - sc))

    cells, by_key = [], {}
    for kind in ("D", "G"):
        for (cfg, lv, gen), rw in rows[kind].items():
            cases = np.array([r[0] for r in rw])
            sdv = np.array([r[1] for r in rw]); raw = np.array([r[2] for r in rw])
            b = W.boot_ci(cases, sdv, a.B)
            u, inv = np.unique(cases, return_inverse=True)
            c = {"kind": kind, "cfg": cfg, "layer": lv, "region": W.REGION[lv], "generator": gen,
                 "n_cases": b["n_cases"], "delta_sd": b["mean"], "lo95_sd": b["lo95"], "hi95_sd": b["hi95"],
                 "delta_raw": float((np.bincount(inv, weights=raw) / np.bincount(inv)).mean()),
                 "judged": bool(b["n_cases"] >= a.min_cases), "pass": None}
            cells.append(c); by_key[(kind, cfg, lv, gen)] = c
    for cfg in cfgs:   # the "light not below heavy/full" belt needs the three point estimates of one scope
        for gen in ("all",) + W.GEN_TAGS:
            g3 = [by_key.get(("D", cfg, lv, gen)) for lv in ("light", "heavy", "full")]
            if all(g3):
                gap = g3[0]["delta_sd"] - max(g3[1]["delta_sd"], g3[2]["delta_sd"])
                for c in g3:
                    c[f"order_gap_{gen}"] = gap

    # ---------------------------------------------------------------- 3. gates
    def gate(cfg):
        T = W.THRESH
        fails, judged = [], 0
        for r in cells:
            if r["cfg"] != cfg or not r["judged"]:
                continue
            if r["kind"] == "G":
                judged += 1
                r["pass"] = bool(T["G_point_lo"] <= r["delta_sd"] <= T["G_point_hi"]
                                 and r["hi95_sd"] < T["G_hi95_max"] and r["lo95_sd"] > T["G_lo95_min"])
            elif r["layer"] in W.AREA_GATED:
                judged += 1
                if r["layer"] == "light":
                    r["pass"] = bool(T["D_light_lo"] <= r["delta_sd"] <= T["D_light_hi"])
                    gap = r.get(f"order_gap_{r['generator']}")
                    if gap is not None and gap < -T["D_light_vs_max_gap"]:
                        r["pass"] = False
                else:
                    pt = T["D_heavy_point_max"] if r["layer"] == "heavy" else T["D_full_point_max"]
                    r["pass"] = bool(r["delta_sd"] <= pt and r["hi95_sd"] < T["D_hi95_max"]
                                     and r["lo95_sd"] > T["D_lo95_min"])
            if r["pass"] is False:
                gap = (r.get(f"order_gap_{r['generator']}")
                       if r["kind"] == "D" and r["layer"] == "light" else None)
                extra = f" (light - max(heavy,full) = {gap:+.2f}SD)" if gap is not None else ""
                fails.append(f"{r['kind']}:{r['layer']}/{r['region']}/{r['generator']} "
                             f"{r['delta_sd']:+.2f}SD [{r['lo95_sd']:+.2f},{r['hi95_sd']:+.2f}]{extra}")
        row = main_oof.get(cfg, {})
        d = row.get(f"delta_vs_{a.baseline}")
        if d:
            judged += 1
            ok = d["delta"] >= W.THRESH["dAUC_point_min"] and d["lo95_one_sided"] > W.THRESH["dAUC_lo95_min"]
            row[f"pass_vs_{a.baseline}"] = bool(ok)
            if not ok:
                fails.append(f"dAUC vs {a.baseline} {d['delta']:+.4f} lo95 {d['lo95_one_sided']:+.4f}")
        else:
            fails.append(f"dAUC vs {a.baseline}: missing")
        return {"pass": not fails, "fails": fails, "n_judged": judged}

    verdict = {cfg: gate(cfg) for cfg in cfgs}

    # ---------------------------------------------------------------- 4. real clean false-harm (text head)
    res["clean_harm"] = {}
    if not a.skip_clean_harm:
        dev = torch.device("cpu")
        D = V3.CTRDataV3(dev, a.gen_dirs.split(","), "ocr")
        tdim = D.T_aw.shape[1]
        txt = np.array([b in ("light", "heavy", "full") for b in ub4]) & np.isin(u_fold, list(FOLDS))
        s0u = np.array([sig.get(f"f{f}", np.nan) for f in u_fold])
        log("clean-harm units", int(txt.sum()))
        for cfg in cfgs:
            pen = np.full(len(units), np.nan)
            ok = True
            for k in FOLDS:
                nets, miss = [], None
                for sd in seeds_of[cfg]:
                    p = Path(cfg_exp[cfg]) / "runs" / cfg / f"f{k}_s{sd}" / "best.pt"
                    if not p.is_file():
                        miss = str(p); break
                    nets.append(load_net(p, dev)[0])
                if miss:
                    ok = False; break
                pen[u_fold == k] = text_penalty(nets, D, tdim)[u_fold == k]
            if not ok:
                res["clean_harm"][cfg] = {"error": f"checkpoint missing: {miss}"}
                continue
            thr = -W.THRESH["clean_harm_sd"] * s0u
            base = txt & np.isfinite(thr) & np.isfinite(pen)
            h = int(((pen < thr) & base).sum())
            row = {"n_units": int(base.sum()), "n_harm": h, "rate": float(h / max(1, base.sum())),
                   "pass": bool(h / max(1, base.sum()) <= W.THRESH["clean_harm_rate_max"]),
                   "no_text_head": not hasattr(nets[0], "g"), "by_language": {}, "by_vertical": {}}
            for name, arr in (("by_language", u_lang), ("by_vertical", u_l1)):
                for g in np.unique(arr[base]):
                    sel = base & (arr == g)
                    if sel.sum() >= a.min_cases:
                        row[name][str(g)] = {"n": int(sel.sum()), "rate": float((pen[sel] < thr[sel]).mean())}
            res["clean_harm"][cfg] = row
            verdict[cfg]["n_judged"] += 1
            if not row["pass"]:
                verdict[cfg]["fails"].append(f"clean-harm {row['rate']:.2%} > {W.THRESH['clean_harm_rate_max']:.0%}")
                verdict[cfg]["pass"] = False
            log("clean harm", cfg, f"{row['rate']:.2%}", "n", row["n_units"])

    # ---------------------------------------------------------------- 5. eta^2 excess (diagnostic only)
    res["eta2"] = {}
    abl = collections.defaultdict(dict)
    for k, it in gen_items.items():
        if it["src"].endswith("gen_textabl") and str(it["key"]).split("|")[0] == "base":
            abl[it["key"].rsplit("|", 1)[0]][it["variant"]] = k
    for cfg in cfgs:
        rws = []
        for pk, v in abl.items():
            if "orig" in v and "notext" in v:
                so, sn = gscore(cfg, v["orig"]), gscore(cfg, v["notext"])
                if so is not None and sn is not None:
                    rws.append((gen_items[v["orig"]]["case"], so, sn))
        if rws:
            res["eta2"][f"textabl_base:{cfg}"] = gen_metrics(rws, None, a.B)
        for lv in W.LEVELS:
            rws = []
            for (src_dir, pk), v in ovl.items():
                kc, kg = v.get(f"clean_{lv}"), v.get(f"garbled_{lv}")
                if kc is None or kg is None:
                    continue
                sc, sg = gscore(cfg, kc), gscore(cfg, kg)
                if sc is not None and sg is not None:
                    rws.append((gen_items[kc]["case"], sc, sg))
            if len(rws) >= 2:
                res["eta2"][f"overlay_{lv}:{cfg}"] = gen_metrics(rws, None, a.B)

    # ---------------------------------------------------------------- 6. verdict and selection
    cands = [c for c in a.cands.split(",") if c in verdict]
    passing = [c for c in cands if verdict[c]["pass"] and c in main_oof]
    sel = max(passing, key=lambda c: main_oof[c]["auc"]) if passing else None
    res["cells"] = cells
    res["verdict"] = verdict
    res["selection"] = {"passing": passing, "selected": sel,
                        "rule": "highest main-OOF campaign-equal AUC among E1 candidates that pass every judged "
                                "gate (PREREGISTRATION.md §5); controls are never selected"}
    res["e1"] = {"success": bool(passing),
                 "note": "E1 success only licenses the cross-generator E1b run, never deployment"}
    C.jdump(res, os.path.join(out, "eval_v32.json"))
    write_tables(res, out)
    write_csv(res, out)
    log("VERDICT", {c: ("PASS" if verdict[c]["pass"] else verdict[c]["fails"][:3]) for c in verdict})
    log("SELECTED", sel, "passing", passing, f"{time.time() - t0:.0f}s")
    log("EVAL32_DONE")


# ------------------------------------------------------------------ output
def write_tables(res, out):
    T = res["meta"]["thresh"]
    f2 = lambda x: "—" if x is None else f"{x:+.2f}"  # noqa: E731
    f4 = lambda x: "—" if x is None else f"{x:+.4f}"  # noqa: E731
    L = ["# CTR RM v3.2 E1 — V4-Bounded vs fixed controls", "",
         f"exp: `{', '.join(res['meta']['exp'])}`  ",
         f"prereg sha256: `{res['meta']['prereg_sha256']}`  ",
         f"created: {res['meta']['created_at']}; B={res['meta']['B']}; min_cases={res['meta']['min_cases']}; "
         f"sigma0 from `{res['meta']['sigma0_json']}`", "",
         "## 1. Frozen sigma0 (I0 within-case SD, per fold, that fold's training cases only)", "",
         "| fold | sigma0 | n_cases |", "|---|---|---|"]
    for k, v in res["sigma0"]["sigma0"].items():
        L.append(f"| {k} | {v:.5f} | {res['sigma0']['n_cases'].get(k, '—')} |")
    L += ["", "## 2. Real ranking on main OOF (campaign-equal AUC; the only set used for selection)", "",
          f"campaigns {res['main_oof']['n_campaigns']}, pairs {res['main_oof']['n_pairs']}", "",
          f"| cfg | AUC [95% CI] | acc | Δ vs {res['meta']['ref']} | Δ vs {res['meta']['baseline']} "
          f"[95% CI, one-sided 95% lo] | gate |", "|---|---|---|---|---|---|"]
    for c, r in res["main_oof"]["cfg"].items():
        d0 = r.get(f"delta_vs_{res['meta']['ref']}")
        d1 = r.get(f"delta_vs_{res['meta']['baseline']}")
        L.append(f"| {c} | {r['auc']:.4f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] | {r['acc']:.4f} | "
                 + (f"{d0['delta']:+.4f} [{d0['ci95'][0]:+.3f},{d0['ci95'][1]:+.3f}]" if d0 else "—") + " | "
                 + (f"{d1['delta']:+.4f} [{d1['ci95'][0]:+.4f},{d1['ci95'][1]:+.4f}] lo {d1['lo95_one_sided']:+.4f}"
                    if d1 else "—") + " | "
                 + ("PASS" if r.get(f"pass_vs_{res['meta']['baseline']}") else ("FAIL" if d1 else "—")) + " |")
    L += ["", "## 3. Area safety: D = s(clean_layer) − s(none), case-CV, per generator (sigma0 units)", "",
          f"gates: light ∈ [{T['D_light_lo']:+.1f},{T['D_light_hi']:+.1f}] and light ≥ max(heavy,full) − "
          f"{T['D_light_vs_max_gap']:+.1f}; heavy point ≤ {T['D_heavy_point_max']:+.2f}; full point ≤ "
          f"{T['D_full_point_max']:+.1f}; 95% band ({T['D_lo95_min']:+.1f}, {T['D_hi95_max']:+.1f})", "",
          "| cfg | layer | region | generator | cases | Δ SD [95% CI] | Δ raw | gate |",
          "|---|---|---|---|---|---|---|---|"]
    for r in sorted([c for c in res["cells"] if c["kind"] == "D"],
                    key=lambda c: (c["cfg"], c["layer"], c["generator"])):
        L.append(f"| {r['cfg']} | {r['layer']} | {r['region']} | {r['generator']} | {r['n_cases']} | "
                 f"{f2(r['delta_sd'])} [{f2(r['lo95_sd'])},{f2(r['hi95_sd'])}] | {f4(r['delta_raw'])} | "
                 f"{'—' if r['pass'] is None else ('PASS' if r['pass'] else 'FAIL')} |")
    L += ["", "## 4. Garbled-text quality: G = s(garbled) − s(clean), case-CV, per layer × region × generator", "",
          f"gates: point ∈ [{T['G_point_lo']:+.1f},{T['G_point_hi']:+.1f}], 95% upper < {T['G_hi95_max']:+.1f}, "
          f"95% lower > {T['G_lo95_min']:+.1f}", "",
          "| cfg | layer | region | generator | cases | Δ SD [95% CI] | Δ raw | gate |",
          "|---|---|---|---|---|---|---|---|"]
    for r in sorted([c for c in res["cells"] if c["kind"] == "G"],
                    key=lambda c: (c["cfg"], c["layer"], c["generator"])):
        L.append(f"| {r['cfg']} | {r['layer']} | {r['region']} | {r['generator']} | {r['n_cases']} | "
                 f"{f2(r['delta_sd'])} [{f2(r['lo95_sd'])},{f2(r['hi95_sd'])}] | {f4(r['delta_raw'])} | "
                 f"{'—' if r['pass'] is None else ('PASS' if r['pass'] else 'FAIL')} |")
    L += ["", "## 5. Real clean false-harm (explicit text head: T_pen = g(t)−g(0) < −1 sigma0)", "",
          f"gate: rate ≤ {T['clean_harm_rate_max']:.0%}; units = real carousels with light/heavy/full OCR text, "
          "each scored by the model of its own fold", "", "| cfg | units | harm | rate | gate |",
          "|---|---|---|---|---|"]
    for c, r in res.get("clean_harm", {}).items():
        if "error" in r:
            L.append(f"| {c} | — | — | — | {r['error']} |")
        else:
            L.append(f"| {c} | {r['n_units']} | {r['n_harm']} | {r['rate']:.2%} | "
                     f"{'PASS' if r['pass'] else 'FAIL'}{' (no text head)' if r.get('no_text_head') else ''} |")
    for c, r in res.get("clean_harm", {}).items():
        for name, key in (("adgroup_text_language", "by_language"), ("l1_vertical_tag", "by_vertical")):
            if r.get(key):
                L.append(f"- {c} by {name}: " + ", ".join(f"{k} {v['rate']:.2%}/{v['n']}" for k, v in r[key].items()))
    L += ["", "## 6. η² excess over the permutation null (diagnostic, no gate)", "",
          "| set | cfg | Δ raw | η² | η² null | excess |", "|---|---|---|---|---|---|"]
    for k, r in sorted(res.get("eta2", {}).items()):
        L.append(f"| {k.rsplit(':', 1)[0]} | {k.rsplit(':', 1)[1]} | {f4(r['delta'])} | {r['eta2']:.3f} | "
                 f"{r['eta2_null']:.3f} | {f4(r['eta2_excess'])} |")
    L += ["", "## 7. Verdict (every judged gate) and selection", "",
          "| cfg | judged cells | verdict | failing gates |", "|---|---|---|---|"]
    for c, v in res["verdict"].items():
        L.append(f"| {c} | {v['n_judged']} | {'PASS' if v['pass'] else 'FAIL'} | "
                 + ("; ".join(v["fails"]) if v["fails"] else "—") + " |")
    s = res["selection"]
    L += ["", f"**E1 success: {res['e1']['success']}**; passing E1 candidates: {s['passing']}; "
          f"selected: **{s['selected']}**. {s['rule']}.  ", f"{res['e1']['note']}.", "",
          "### Known limits (pre-registered)",
          "- overlay v1 has one font, one colour, one stroke and ASCII-only substitution, so font/colour/language",
          "  stratification cannot be judged here; the area layer and the region band are the same axis",
          "  (light=bottom, heavy=top, full=center, light_edge=edge), so a per-region failure cannot be split into",
          "  area and position. E1b's newly generated set is required for both.",
          "- the training saw the same generator the guards measure (case-CV only): E1 can reject a recipe, it",
          "  cannot certify cross-generator robustness.", ""]
    open(os.path.join(out, "tables_v32.md"), "w").write("\n".join(L) + "\n")


def write_csv(res, out):
    cols = ["cfg", "kind", "layer", "region", "generator", "n_cases", "delta_sd", "lo95_sd", "hi95_sd", "delta_raw",
            "judged", "pass"]
    with open(os.path.join(out, "tables_v32.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for r in sorted(res["cells"], key=lambda c: (c["cfg"], c["kind"], c["layer"], c["generator"])):
            wr.writerow({"cfg": r["cfg"], "kind": r["kind"], "layer": r["layer"], "region": r["region"],
                         "generator": r["generator"], "n_cases": r["n_cases"],
                         "delta_sd": round(r["delta_sd"], 5), "lo95_sd": round(r["lo95_sd"], 5),
                         "hi95_sd": round(r["hi95_sd"], 5), "delta_raw": round(r["delta_raw"], 5),
                         "judged": int(r["judged"]),
                         "pass": "" if r["pass"] is None else int(bool(r["pass"]))})


if __name__ == "__main__":
    main()
