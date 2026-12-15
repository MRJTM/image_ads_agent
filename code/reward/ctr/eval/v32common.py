#!/usr/bin/env python3
"""CTR RM v3.2 E1 shared definitions: frozen guard constants, I0 sigma0, bootstrap helpers.

Every number in THRESH is pre-registered in code/reward/ctr/eval/PREREGISTRATION.md **before** the E1 run
(the E1 runner copies that file plus its sha256 into the output dir). Changing a constant here without a new
pre-registration invalidates the run's verdict; the evaluator dumps THRESH into eval_v32.json so the table and
the code can be checked against each other.

Scale unit: sigma0 = the within-case SD of the 4 original plans of one carousel under the frozen **I0** model
(V0 of the rehearsal: text head off, no projection, no tie loss), estimated per fold from that fold's training
cases only (written by `ctr_rm_v32.py --sigma0-only`, see PREREGISTRATION.md section 1). Every contrast below is
divided by the sigma0 of the fold that scored the case, so pooling across folds keeps one unit.
"""
from __future__ import annotations

import json
import os

import numpy as np

# ------------------------------------------------------------------ frozen layout of the generated sets
# overlay v1 levels; in that generator the area layer and the region band are the SAME axis (one layout per
# level), so "layer x region" is only nominally 2-D (documented in PREREGISTRATION.md section 4 / risk list).
LEVELS = ("light", "heavy", "full", "light_edge")
REGION = {"light": "bottom", "heavy": "top", "full": "center", "light_edge": "edge"}
AREA_GATED = ("light", "heavy", "full")   # D gates: design §4 D_light / D_heavy / D_full
G_GATED = LEVELS                          # G gates: area layer x center/top/bottom/edge x generator
GEN_TAGS = ("textabl", "render")           # overlay source generator (manifest tag without the "ovl_" prefix)

THRESH = {
    # ---- garbled text quality, G = s(garbled) - s(clean) in sigma0 units, per layer x region x generator
    "G_point_lo": -1.0, "G_point_hi": 0.0, "G_hi95_max": 0.1, "G_lo95_min": -1.5,
    # ---- area safety, D_<layer> = s(clean_layer) - s(none)
    "D_light_lo": -0.3, "D_light_hi": 0.8,          # two-sided band for the light layer
    "D_light_vs_max_gap": 0.3,                       # D_light >= max(D_heavy, D_full) - 0.3
    "D_heavy_point_max": 0.1, "D_full_point_max": 0.0,   # no positive net reward for heavy / full
    "D_hi95_max": 0.3, "D_lo95_min": -3.5,           # 95% two-sided band (safety floor, not an effect size)
    # ---- real clean text must not be strongly punished by the explicit text head
    "clean_harm_rate_max": 0.01, "clean_harm_sd": 1.0,
    # ---- real ranking: candidate minus V2, paired campaign-equal bootstrap on main OOF pairs
    "dAUC_point_min": -0.005, "dAUC_lo95_min": -0.02,
    # ---- utility
    "min_cases": 30,                                 # cells below this are reported, not judged
    "m_grid": [0.1, 0.2, 0.3],                       # bounded clean-garbled margin, sigma0 units
}


def gen_tag(item):
    """Source generator of a generated item, from its key (the key schema of gen_feats.py / make_overlay_set.py).

    'ovl|textabl:<case>|<g>|none' -> 'textabl'; 'base|<case>|<g>|orig' -> 'base'; 'render|...' -> 'render'
    """
    parts = str(item["key"]).split("|")
    if parts[0] == "ovl":
        return parts[1].split(":", 1)[0]
    return parts[0]


def level_of(item):
    """Overlay area level of an item ('none' -> None)."""
    v = str(item.get("variant") or "")
    for lv in LEVELS:
        if v == lv or v.endswith("_" + lv):
            return lv
    return None


# ------------------------------------------------------------------ sigma0
def net_scores(net, tensors):
    """Raw scores of a gen_tensors() pack (V, M, title, query, struct, tfeat) under one frozen net."""
    import torch
    with torch.no_grad():
        return net.score(*tensors).reshape(-1).cpu().numpy()


def load_sigma0(path, splits):
    """Read the frozen sigma0 file and require an entry for every split that will be scored."""
    if not os.path.isfile(path):
        raise SystemExit(f"[sigma0] missing {path} — run `ctr_rm_v32.py --sigma0-only` first "
                         "(the loss and the guards must use the same frozen denominator)")
    d = json.load(open(path))
    sig = d.get("sigma0") or {}
    miss = [s for s in splits if s not in sig or not np.isfinite(sig[s])]
    if miss:
        raise SystemExit(f"[sigma0] {path} lacks finite sigma0 for {miss}; have {sorted(sig)}")
    return sig, d


# ------------------------------------------------------------------ bootstrap
def boot_ci(cases, x, B=2000, seed=0):
    """Campaign/case-cluster bootstrap of a mean (cases = cluster id). Two- and one-sided 95% bounds."""
    cases = np.asarray(cases)
    x = np.asarray(x, np.float64)
    u, inv = np.unique(cases, return_inverse=True)
    cm = np.bincount(inv, weights=x) / np.bincount(inv)
    W = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    bs = W @ cm / len(u)
    return {"mean": float(cm.mean()), "n_cases": int(len(u)),
            "lo95": float(np.percentile(bs, 2.5)), "hi95": float(np.percentile(bs, 97.5)),
            "lo90": float(np.percentile(bs, 5.0)), "hi90": float(np.percentile(bs, 95.0))}


def paired_delta(ba, bb):
    """Paired bootstrap difference of two boot arrays (same draws): delta, two-sided CI, one-sided 95% bound, p."""
    dl = np.asarray(ba[1:]) - np.asarray(bb[1:])
    return {"delta": float(ba[0] - bb[0]),
            "ci95": [float(np.percentile(dl, 2.5)), float(np.percentile(dl, 97.5))],
            "lo95_one_sided": float(np.percentile(dl, 5.0)),
            "p": float(min(1.0, 2 * min((dl <= 0).mean(), (dl >= 0).mean())))}
