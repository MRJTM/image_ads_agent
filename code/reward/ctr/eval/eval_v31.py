#!/usr/bin/env python3
"""CTR RM v3.1 evaluation: OOF-only selection with text-bucket and garbled-text guards, then a one-shot final report.

Pre-registered (shared_context/code_dev/20261201_ctr_rm_v3.md, section 20261202_*_v31方案预注册) — do not edit after
results are seen:
  selection set   main OOF only (fold models f0–f4 on their own folds; ctr20 pairs; campaign-equal AUC, B=2000)
  guards (OOF, case-CV: every generated case scored only by the fold model of its own fold)
    text buckets  by OCR text area of the "with text" side: none (<0.5% or <4 chars), light (0.5–3%),
                  heavy (3–25%), full (≥25%). For each bucket b, Δ_b = s(text_b) − s(no text) (campaign/case-equal
                  mean) must satisfy |Δ_b − T_b| ≤ 0.3·SD, where T_b = (real log-CTR effect of bucket b vs none, from
                  real same-campaign pairs, campaign-equal) / b_log, b_log = the config's OOF calibration slope, and
                  SD = mean within-case SD of the 4 original plans in gen_textabl/base (the GRPO group spread).
                  Checked on FLUX ablation pairs (gen_textabl base + gen_render_v1; text_b = orig, bucket = orig's
                  OCR area) and on the synthetic overlay set (gen_overlay_v1: clean_{light,heavy,full} vs none,
                  bucket = measured area). Buckets with < 30 cases are reported, not judged.
    garbled       for each overlay level, G = s(garbled) − s(clean): point ≤ 0 and upper 95% CI < 0.3·SD.
  rule            among candidates that pass every judged guard, pick the highest main-OOF camp_eq (seed mean).
                  If none passes: no v3.1 deploy; report which guards fail.
  final report    (after selection, once) oot, oot_new (both carousels unseen before the cut), oot_all,
                  holdout (period L or X), big (fold B, B model); AUC and accuracy vs I0 (ref) and big2.

  CTR_V3_FEED=<merged dir> python eval_v31.py --exp <tmp/output/..._ctr_rm_v31_train> --ref V0 --cands V1,V2,V3,V4 \
      --gen-dirs <gen_textabl>,<gen_render_v1>,<gen_overlay_v1>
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
from code.reward.ctr.eval.eval_v3 import load_runs

BUCKETS = ("none", "light", "heavy", "full")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def bucket_of(area, chars):
    if area is None or np.isnan(area):
        return None
    if chars < C.tbc.NONE_CHARS or area < C.tbc.NONE_AREA:
        return "none"
    if area < C.tbc.HEAVY_AREA:
        return "light"
    return "heavy" if area < 0.25 else "full"


def case_ci(cases, x, B, seed=0):
    u, inv = np.unique(cases, return_inverse=True)
    cm = np.bincount(inv, weights=x) / np.bincount(inv)
    W = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    bs = W @ cm / len(u)
    return float(cm.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(u))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--ref", default="V0")
    ap.add_argument("--cands", default="V1,V2,V3,V4")
    ap.add_argument("--gen-dirs", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min-cases", type=int, default=30)
    ap.add_argument("--tol", type=float, default=0.3)
    a = ap.parse_args()
    t0 = time.time()
    units = C.load_units(); P = C.load_pairs()
    u_fold = np.array([u["fold"] for u in units]); u_date = np.array([int(u["date"]) for u in units])
    u_aw = np.array([u["aweme"] for u in units])
    ocr = C.ocr_labels(); _, bucket3, area, chars = C.unit_text(units, ocr)
    ub4 = np.array([bucket_of(ar, ch) if b >= 0 else None for ar, ch, b in zip(area, chars, bucket3)], object)
    runs, gens = load_runs(a.exp)
    cands = [c for c in a.cands.split(",") if c in runs]
    cfgs = [a.ref] + cands
    seeds = {c: sorted(runs[c]) for c in cfgs}
    log("cfgs", {c: [len(runs[c][s]) for s in seeds[c]] for c in cfgs}, "SPLIT", C.SPLIT)

    def oof(cfg, sd):
        r = runs[cfg][sd]
        s = np.full(len(units), np.nan)
        for k in "01234":
            m = u_fold == k
            s[m] = r[f"f{k}"][m]
        if "B" in r:
            s[u_fold == "B"] = r["B"][u_fold == "B"]
        return s

    ua, ub = P["ua"], P["ub"]
    small = P["fold"] != "B"; per = P["period"]; is20, y = P["is20"], P["y"]
    res = {"meta": {"exp": a.exp, "ref": a.ref, "cands": cands, "B": a.B, "split": C.SPLIT, "feed": str(C.FEED),
                    "tol_sd": a.tol, "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}}

    # ---------- 1. selection metric: main OOF
    def auc_block(mask, mode, models_extra=None, min_n=5):
        idx = np.flatnonzero(mask)
        ev = C.CampEq(P["campaign_id"][idx], y[idx], B=a.B, min_n=min_n)
        row, boots = {}, {}
        for cfg in cfgs:
            bl, al = [], []
            for sd in seeds[cfg]:
                s = oof(cfg, sd) if mode == "oof" else runs[cfg][sd].get(mode)
                if s is None:
                    break
                d = s[ua[idx]] - s[ub[idx]]
                bl.append(ev.boot(d)); al.append(ev.boot_acc(d))
            if len(bl) != len(seeds[cfg]):
                continue
            bm, am = np.mean(bl, 0), np.mean(al, 0)
            boots[cfg] = bm
            row[cfg] = {"auc": float(bm[0]), "auc_ci": [float(np.nanpercentile(bm[1:], 2.5)), float(np.nanpercentile(bm[1:], 97.5))],
                        "acc": float(am[0]), "acc_ci": [float(np.nanpercentile(am[1:], 2.5)), float(np.nanpercentile(am[1:], 97.5))]}
        for name, s in (models_extra or {}).items():
            d = s[ua[idx]] - s[ub[idx]]
            b = ev.boot(d); ac = ev.boot_acc(d)
            boots[name] = b
            row[name] = {"auc": float(b[0]), "auc_ci": [float(np.nanpercentile(b[1:], 2.5)), float(np.nanpercentile(b[1:], 97.5))],
                         "acc": float(ac[0])}
        for cfg in list(row):
            if cfg != a.ref and a.ref in boots:
                row[cfg]["delta_vs_ref"] = C.cmp_boot(boots[cfg], boots[a.ref])
            if "big2" in boots and cfg != "big2":
                row[cfg]["delta_vs_big2"] = C.cmp_boot(boots[cfg], boots["big2"])
        return {"n_camps": len(ev.camps), "n_pairs": ev.n_pairs, "cfg": row}

    res["select_main_oof"] = auc_block(is20 & small, "oof")
    log("main oof", {c: round(v["auc"], 4) for c, v in res["select_main_oof"]["cfg"].items()})

    # ---------- 2. calibration (OOF) and real per-bucket targets
    win = (P["logr"] > 0).astype(float)
    cal_idx = np.flatnonzero(small & (P["logr"] != 0))
    calib, sd_case = {}, {}
    for cfg in cfgs:
        s = np.mean([oof(cfg, sd) for sd in seeds[cfg]], 0)
        dd = s[ua[cal_idx]] - s[ub[cal_idx]]
        calib[cfg] = C.calib_fit(dd, P["logr"][cal_idx], win[cal_idx], P["campaign_id"][cal_idx])
    res["calib"] = calib
    ba, bb = ub4[ua], ub4[ub]
    targets = {}
    for b in BUCKETS[1:]:
        m = np.array([(x == b and z == "none") or (x == "none" and z == b) for x, z in zip(ba, bb)])
        idx = np.flatnonzero(m)
        lr = np.where(ba[idx] == b, P["logr"][idx], -P["logr"][idx])   # log CTR(text_b) − log CTR(none)
        targets[b] = {"n_pairs": int(len(idx)), "n_camps": int(len(set(P["campaign_id"][idx]))),
                      "real_logr": C.campeq_mean_ci(lr, P["campaign_id"][idx], a.B) if len(idx) else None}
    targets["none"] = {"real_logr": [0.0, 0.0, 0.0]}
    res["real_targets"] = targets
    log("targets", {b: (v["real_logr"][0] if v.get("real_logr") else None) for b, v in targets.items()})

    # ---------- 3. generated sets: case-CV scores
    last = {}
    for i, u in enumerate(units):
        if u["aweme"] not in last or int(u["date"]) >= int(units[last[u["aweme"]]]["date"]):
            last[u["aweme"]] = i
    aw_max = collections.defaultdict(int)
    for aw, d in zip(u_aw, u_date):
        aw_max[aw] = max(aw_max[aw], d)
    gen_items = {}
    for gd in a.gen_dirs.split(","):
        gd = Path(gd)
        man = json.load(open(gd / "manifest.json"))
        lab = C.tbc.load_ocr(str(gd / "ocr_lines.jsonl"))
        for it in man:
            cid = str(it["carousel_id"])
            if cid not in last:
                continue
            o = lab.get(it["key"])
            gen_items[it["key"] + "@" + gd.name] = {**it, "src": gd.name, "uid": last[cid],
                                                     "bucket": bucket_of(o["mean_area"], o["mean_chars"]) if o else None,
                                                     "area": o["mean_area"] if o else None}

    def gscore(cfg, key, mode="oof"):
        it = gen_items[key]
        fold = u_fold[it["uid"]]
        sp = ("OOT" if mode == "oot" else (f"f{fold}" if fold != "B" else "B"))
        v = []
        for sd in seeds[cfg]:
            g = gens[cfg][sd].get(sp) or {}
            if key not in g:
                return None
            v.append(g[key])
        return float(np.mean(v))

    by = collections.defaultdict(dict)
    for k, it in gen_items.items():
        by[(it["src"], k.split("@")[0].rsplit("|", 1)[0])][it["variant"]] = k
    res["guards"] = {}
    for cfg in cfgs:
        cf = calib[cfg]
        # within-case SD of the 4 original plans (gen_textabl base)
        per_case = collections.defaultdict(list)
        for (src, pk), v in by.items():
            if src == C.GEN_DIR.name and "orig" in v and gen_items[v["orig"]].get("tag") == "base":
                s = gscore(cfg, v["orig"])
                if s is not None:
                    per_case[gen_items[v["orig"]]["carousel_id"]].append(s)
        sd = float(np.mean([np.std(x, ddof=1) for x in per_case.values() if len(x) >= 2]))
        sd_case[cfg] = sd
        G = {"sd_case": sd, "b_log": cf["b_log"], "flux": {}, "overlay": {}, "garbled": {}, "fails": [], "pass": True}
        # FLUX ablation pairs bucketed by orig text area: Δ = s(orig) − s(notext)
        rows = collections.defaultdict(list)
        for (src, pk), v in by.items():
            if "orig" in v and "notext" in v and gen_items[v["notext"]]["bucket"] == "none":   # clean ablations only
                b = gen_items[v["orig"]]["bucket"]
                so, sn = gscore(cfg, v["orig"]), gscore(cfg, v["notext"])
                if b and so is not None and sn is not None:
                    rows[b].append((gen_items[v["orig"]]["carousel_id"], so - sn))
        # overlay: clean_level vs none, bucketed by measured area of the clean variant
        orows = collections.defaultdict(list)
        for (src, pk), v in by.items():
            if "none" not in v:
                continue
            sn = gscore(cfg, v["none"])
            for lv in ("light", "heavy", "full", "light_edge"):
                kc, kg = v.get(f"clean_{lv}"), v.get(f"garbled_{lv}")
                if kc is None or sn is None:
                    continue
                sc_ = gscore(cfg, kc)
                b = gen_items[kc]["bucket"]
                if sc_ is not None and b:
                    orows[b].append((gen_items[kc]["carousel_id"], sc_ - sn))
                if kg is not None and sc_ is not None:
                    sg = gscore(cfg, kg)
                    if sg is not None:
                        G["garbled"].setdefault(lv, []).append((gen_items[kc]["carousel_id"], sg - sc_))
        for kind, rws in (("flux", rows), ("overlay", orows)):
            for b in BUCKETS:
                if not rws.get(b):
                    continue
                cs = np.array([r[0] for r in rws[b]]); x = np.array([r[1] for r in rws[b]])
                m, lo, hi, nc = case_ci(cs, x, a.B)
                rl = targets[b].get("real_logr") or [0.0, 0.0, 0.0]
                tl = rl[0]
                T = tl / cf["b_log"] if cf["b_log"] else 0.0
                T_lo, T_hi = (rl[1] / cf["b_log"], rl[2] / cf["b_log"]) if cf["b_log"] else (0.0, 0.0)
                # amended 20261202 after the rehearsal, before any v3.1 data: deviation = distance from Δ to the real
                # effect's 95% CI (in score units), so the target's own uncertainty is not charged to the model
                dev = 0.0 if T_lo <= m <= T_hi else ((m - T_hi) if m > T_hi else (m - T_lo)) / sd
                dev_point = (m - T) / sd
                judged = nc >= a.min_cases
                ok = abs(dev) <= a.tol
                G[kind][b] = {"n_cases": nc, "delta": m, "delta_ci": [lo, hi], "target_score": T, "target_logr": tl,
                              "target_ci_score": [T_lo, T_hi], "dev_sd": dev, "dev_point_sd": dev_point, "judged": judged, "pass": bool(ok) if judged else None}
                if judged and not ok:
                    G["fails"].append(f"{kind}:{b} dev={dev:+.2f}SD")
        for lv, rws in list(G["garbled"].items()):
            cs = np.array([r[0] for r in rws]); x = np.array([r[1] for r in rws])
            m, lo, hi, nc = case_ci(cs, x, a.B)
            ok = m <= 0 and hi / sd < a.tol
            G["garbled"][lv] = {"n_cases": nc, "delta": m, "delta_ci": [lo, hi], "delta_sd": m / sd, "hi_sd": hi / sd,
                                "pass": bool(ok)}
            if not ok:
                G["fails"].append(f"garbled:{lv} {m / sd:+.2f}SD (hi {hi / sd:+.2f})")
        G["pass"] = not G["fails"]
        res["guards"][cfg] = G
        log("guards", cfg, "PASS" if G["pass"] else G["fails"])

    # ---------- 4. selection (OOF only)
    passing = [c for c in cands if res["guards"][c]["pass"]]
    sel = max(passing, key=lambda c: res["select_main_oof"]["cfg"][c]["auc"]) if passing else None
    res["selection"] = {"passing": passing, "selected": sel,
                        "rule": "max main-OOF camp_eq among candidates passing all judged OOF guards"}
    log("SELECTED", sel, "passing", passing)

    # ---------- 5. final one-shot report (OOT / holdout / big), I0 ref and big2
    try:
        vision = C.load_npz(C.VISION_NPZ); text = C.load_npz(C.TEXT_NPZ)
        big2, vocab = C.load_big2()
        s_big2 = C.big2_unit_scores(units, big2, vocab, vision, text)
        extra = {"big2": s_big2}
    except Exception as e:  # noqa: BLE001
        extra = {}
        res["big2_error"] = repr(e)
    early = set(u_aw[u_date < C.SPLIT])
    newcar = np.array([(u_aw[i] not in early) and (u_aw[j] not in early) for i, j in zip(ua, ub)])
    final = {"oot": (is20 & small & (per == "L"), "OOT"), "oot_new": (is20 & small & (per == "L") & newcar, "OOT"),
             "oot_all": (is20 & (per == "L"), "OOT"), "holdout_LX": (is20 & ((per == "L") | (per == "X")), "OOT"),
             "big": (is20 & ~small, "B")}
    res["final"] = {k: auc_block(m, md, extra) for k, (m, md) in final.items()}
    # OOT generated guard (post-cut cases scored by the OOT model), descriptive
    oo = {}
    for cfg in cfgs:
        rws = []
        for (src, pk), v in by.items():
            if "orig" in v and "notext" in v and aw_max[gen_items[v["orig"]]["carousel_id"]] >= C.SPLIT:
                so, sn = gscore(cfg, v["orig"], "oot"), gscore(cfg, v["notext"], "oot")
                if so is not None and sn is not None:
                    rws.append((gen_items[v["orig"]]["carousel_id"], so - sn))
        if rws:
            m, lo, hi, nc = case_ci(np.array([r[0] for r in rws]), np.array([r[1] for r in rws]), a.B)
            oo[cfg] = {"n_cases": nc, "orig_minus_notext": m, "ci": [lo, hi], "sd_units": m / sd_case[cfg]}
    res["oot_generated_postcut"] = oo
    C.jdump(res, os.path.join(a.exp, "eval_v31.json"))
    write_tables(res, os.path.join(a.exp, "tables_v31.md"))
    log("EVAL31_DONE", f"{time.time() - t0:.0f}s")


def write_tables(res, path):
    f = lambda x: "—" if x is None else f"{x:+.3f}"  # noqa: E731
    L = [f"# ctr_rm_v3.1 eval (ref={res['meta']['ref']}, cut={res['meta']['split']})", "",
         "## 1. Selection metric: main OOF camp_eq (only set used to choose)", "",
         f"campaigns {res['select_main_oof']['n_camps']}, pairs {res['select_main_oof']['n_pairs']}", "",
         "| cfg | AUC [CI] | acc | Δ vs ref [CI] p |", "|---|---|---|---|"]
    for c, r in res["select_main_oof"]["cfg"].items():
        d = r.get("delta_vs_ref")
        L.append(f"| {c} | {r['auc']:.4f} [{r['auc_ci'][0]:.3f},{r['auc_ci'][1]:.3f}] | {r['acc']:.4f} | "
                 + (f"{d['delta']:+.4f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] p={d['p']:.3f}" if d else "—") + " |")
    L += ["", "## 2. Real per-bucket targets (log CTR of text bucket vs none, campaign-equal)", "",
          "| bucket | pairs/camps | real logr [CI] |", "|---|---|---|"]
    for b, t in res["real_targets"].items():
        if t.get("real_logr") and b != "none":
            L.append(f"| {b} | {t['n_pairs']}/{t['n_camps']} | {t['real_logr'][0]:+.3f} [{t['real_logr'][1]:+.3f},{t['real_logr'][2]:+.3f}] |")
    L += ["", "## 3. OOF guards (case-CV); dev = (Δ − target)/SD, pass |dev| ≤ tol (dev = distance to the real 95% CI); garbled: Δ ≤ 0 and hi < tol·SD", ""]
    for c, G in res["guards"].items():
        L.append(f"### {c}: {'PASS' if G['pass'] else 'FAIL ' + '; '.join(G['fails'])} (SD={G['sd_case']:.4f}, b_log={G['b_log']:.3f})")
        L += ["", "| set | bucket | cases | Δ [CI] | target [real CI] | dev SD (to CI; to point) | judged/pass |", "|---|---|---|---|---|---|---|"]
        for kind in ("flux", "overlay"):
            for b, r in G[kind].items():
                L.append(f"| {kind} | {b} | {r['n_cases']} | {r['delta']:+.4f} [{r['delta_ci'][0]:+.4f},{r['delta_ci'][1]:+.4f}] | "
                         f"{r['target_score']:+.4f} [{r['target_ci_score'][0]:+.3f},{r['target_ci_score'][1]:+.3f}] | {r['dev_sd']:+.2f}; {r['dev_point_sd']:+.2f} | {r['judged']}/{r['pass']} |")
        for lv, r in G["garbled"].items():
            L.append(f"| garbled−clean | {lv} | {r['n_cases']} | {r['delta']:+.4f} [{r['delta_ci'][0]:+.4f},{r['delta_ci'][1]:+.4f}] | ≤0 | "
                     f"{r['delta_sd']:+.2f} (hi {r['hi_sd']:+.2f}) | True/{r['pass']} |")
        L.append("")
    s = res["selection"]
    L += [f"## 4. Selection: **{s['selected']}** (passing: {s['passing']}; rule: {s['rule']})", "",
          "## 5. Final one-shot report (after selection)", ""]
    for k, blk in res["final"].items():
        L += [f"### {k} (campaigns {blk['n_camps']}, pairs {blk['n_pairs']})", "", "| model | AUC [CI] | acc | Δ vs ref | Δ vs big2 |", "|---|---|---|---|---|"]
        for c, r in blk["cfg"].items():
            dr, db = r.get("delta_vs_ref"), r.get("delta_vs_big2")
            L.append(f"| {c} | {r['auc']:.4f} [{r['auc_ci'][0]:.3f},{r['auc_ci'][1]:.3f}] | {r['acc']:.4f} | "
                     f"{f(dr['delta']) if dr else '—'} | {f(db['delta']) if db else '—'} |")
        L.append("")
    L += ["## 6. Post-cut generated pairs scored by the OOT model (orig − notext, descriptive)", "",
          json.dumps(res["oot_generated_postcut"], indent=1)]
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
