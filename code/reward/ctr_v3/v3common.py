"""CTR RM v3 shared helpers: data loading, text labels, model scoring, campaign-equal evaluation.

Everything is numpy/csv (worker venvs may lack pandas/scipy). Reuses
  code/reward/ctr_plan/ctr_rm_v2.py       (Data / build_net for I0)
  code/reward/ctr_plan/ctr_rm_v2_eval.py  (wauc, holm)
  code/reward/ctr/analysis/text_bias_check.py (OCR text labels: area / chars / bucket)
"""
from __future__ import annotations

import collections
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
# data directory is switchable (a wider feed window can be dropped in later): CTR_V3_FEED=<tmp/benchmark/carousel_reward/..._feed>
FEED = Path(os.environ.get("CTR_V3_FEED", str(REPO / "tmp/benchmark/carousel_reward/20261001_20261030_feed")))
if not FEED.is_absolute():
    FEED = REPO / FEED
V2_EXP = REPO / "outputs/20261201_184600_ctr_rm_data_label_v2"
BIG2_CKPT = REPO / "outputs/20261104_120012_big2_v1_pool/ckpt.pt"
GEN_DIR = Path(os.environ.get("CTR_V3_GEN_DIR", str(REPO / "tmp/benchmark/carousel_reward/20261001_20261030_feed/ctr_v3/gen_textabl")))
def _split_of(feed):
    """OOT cut of a data dir = first date of period L in labels_v2_units.csv (20261024 for the old window)."""
    try:
        late = [int(u["date"]) for u in csv.DictReader(open(Path(feed) / "labels_v2_units.csv")) if u.get("period") == "L"]
        return min(late) if late else 20261024
    except FileNotFoundError:
        return 20261024


SPLIT = _split_of(FEED)
ALPHA = 100.0
_PATHS = [str(REPO / "code/reward/ctr"), str(REPO / "code/reward/ctr_plan"), str(REPO / "code/reward/ctr/analysis"),
          str(REPO / "code/reward")]
# `dataset` / `model` must resolve to code/reward/ctr even inside the RL process, where code/rl/dataset.py (same
# name) is already imported and code/rl precedes us on sys.path (see the note in code/reward/ctr/infer.py).
# Every import from those dirs runs inside ctr_ctx(): our dirs first, then sys.path and any foreign sys.modules
# entries are restored EXACTLY (appending our dirs would make a later `import infer` skip its own prepend and pick
# code/rl/dataset.py -> ImportError in the default big2 path; found by tests/test_switch.py, 20261202).
import contextlib  # noqa: E402


@contextlib.contextmanager
def ctr_ctx():
    saved_path = list(sys.path)
    foreign = {}
    for m in ("dataset", "model"):
        mod = sys.modules.get(m)
        if mod is not None and os.path.dirname(getattr(mod, "__file__", "") or "") != _PATHS[0]:
            foreign[m] = sys.modules.pop(m)
    sys.path[:0] = _PATHS
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for m in ("dataset", "model"):
            if m in foreign:
                sys.modules[m] = foreign[m]


with ctr_ctx():
    from ctr_rm_v2_eval import holm, wauc  # noqa: E402,F401
    import ctr_rm_v2 as v2  # noqa: E402
    import text_bias_check as tbc  # noqa: E402
    import prepare_ocr_gpu as po  # noqa: E402,F401  (OCR line ordering / stats, used by score_v3 and gen tools)

# point the v2 Data loader at the same data directory
v2.FEED, v2.PAIRS = str(FEED), str(FEED / "labels_v2_pairs.csv")
v2.UNITS, v2.FOLDS = str(FEED / "labels_v2_units.csv"), str(FEED / "cv_folds_v2.json")
v2.SPLIT = SPLIT


# ------------------------------------------------------------------ data
def load_units():
    return list(csv.DictReader(open(FEED / "labels_v2_units.csv")))


def load_pairs():
    P = list(csv.DictReader(open(FEED / "labels_v2_pairs.csv")))
    d = {k: np.array([p[k] for p in P]) for k in ("campaign_id", "fold", "period", "aweme_a", "aweme_b")}
    for k in ("ua", "ub"):
        d[k] = np.array([int(p[k]) for p in P])
    for k in ("show_a", "show_b", "click_a", "click_b", "y_ctr20", "bt_n", "bt_t", "log_show_ratio"):
        d[k] = np.array([float(p[k]) for p in P])
    d["is20"] = np.array([p["is_ctr20"] == "1" for p in P])
    d["y"] = d["y_ctr20"] > 0.5
    p0 = (d["click_a"] + d["click_b"]) / np.maximum(d["show_a"] + d["show_b"], 1.0)
    sa = (d["click_a"] + ALPHA * p0) / (d["show_a"] + ALPHA)
    sb = (d["click_b"] + ALPHA * p0) / (d["show_b"] + ALPHA)
    d["logr"] = np.log(np.maximum(sa, 1e-9)) - np.log(np.maximum(sb, 1e-9))   # smoothed log CTR ratio a/b
    d["n"] = len(P)
    return d


def ocr_labels(path=None):
    """aweme -> {mean_area, mean_chars, bucket(0 none/1 light/2 heavy), cover_bucket, ...} (text_bias_check rules)."""
    return tbc.load_ocr(str(path or FEED / "ocr/ocr_lines.jsonl"))


def unit_text(units, ocr):
    aw = [u["aweme"] for u in units]
    has = np.array([a in ocr for a in aw])
    bucket = np.array([ocr[a]["bucket"] if a in ocr else -1 for a in aw])
    area = np.array([ocr[a]["mean_area"] if a in ocr else np.nan for a in aw])
    chars = np.array([ocr[a]["mean_chars"] if a in ocr else np.nan for a in aw])
    return has, bucket, area, chars


# ------------------------------------------------------------------ models
def load_npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_big2(device="cpu"):
    import torch
    import score_carousel as sc
    with ctr_ctx():
        from model import CTRRewardModel
    ck = sc._torch_load(BIG2_CKPT)
    st = ck["model"]
    vd, td = sc._infer_model_dims(st)
    arch = sc._infer_ctr_arch(st)
    m = CTRRewardModel(struct_dim=int(ck["struct_dim"]), vision_dim=vd, text_dim=td, vision_arch=arch["vision_arch"],
                       fusion=arch["fusion"], adapter=arch["adapter"], use_ocr=arch["use_ocr"],
                       ocr_in_dim=arch["ocr_in_dim"], ocr_arch=arch["ocr_arch"])
    m.load_state_dict(st)
    m.eval().to(device)
    return m, ck["vocab"]


def big2_unit_scores(units, model, vocab, vision, text, bs=2048):
    """big2 on v2 units with its own vocab/struct (same features as its training PairDataset)."""
    import torch
    with ctr_ctx():
        import infer as ctr_infer
    CAT_FIELDS, _date_ord = v2.CAT_FIELDS, v2._date_ord
    feed = np.asarray(text["[FEED]"], np.float32)
    out = np.full(len(units), np.nan, np.float32)
    for s in range(0, len(units), bs):
        ch = units[s:s + bs]
        V = np.zeros((len(ch), 8, 768), np.float32); M = np.zeros((len(ch), 8), bool)
        T = np.zeros((len(ch), 768), np.float32); Q = np.zeros((len(ch), 768), np.float32)
        S = []
        for i, u in enumerate(ch):
            v = np.asarray(vision[u["aweme"]], np.float32)[:8]
            V[i, :len(v)] = v; M[i, :len(v)] = True
            T[i] = np.asarray(text.get((u.get("title") or "").strip() or "[FEED]", feed), np.float32)
            Q[i] = np.asarray(text.get((u.get("query") or "").strip() or "[FEED]", feed), np.float32)
            attrs = {ctr_infer.FIELD_TO_COL[n]: u.get(n) for n, _ in CAT_FIELDS}
            d0, d1 = _date_ord(u["date"]), _date_ord(u.get("creative_create_date"))
            attrs["age"] = max(0, d0 - d1) if d0 and d1 else 0
            attrs["n_img"] = len(v)
            S.append(ctr_infer._struct_vec(vocab, attrs))
        with torch.no_grad():
            out[s:s + len(ch)] = model.score(torch.from_numpy(V), torch.from_numpy(M), torch.from_numpy(T),
                                             torch.from_numpy(Q), torch.from_numpy(np.stack(S))).reshape(-1).numpy()
    return out


def big2_gen_score(model, vocab, case, vis, title_f, query_f):
    """Exactly score_carousel.score_ctr given precomputed CLIP features."""
    import torch
    with ctr_ctx():
        import infer as ctr_infer
    import score_carousel as sc
    n = len(vis)
    V = np.zeros((1, 8, vis.shape[1]), np.float32); V[0, :n] = vis
    M = np.zeros((1, 8), bool); M[0, :n] = True
    st = ctr_infer._struct_vec(vocab, sc._ctr_attrs(case, n))
    with torch.no_grad():
        return float(model.score(torch.from_numpy(V), torch.from_numpy(M), torch.from_numpy(title_f[None].astype(np.float32)),
                                 torch.from_numpy(query_f[None].astype(np.float32)), torch.from_numpy(st[None]))[0])


I0_SPLITS = ["f0", "f1", "f2", "f3", "f4", "B", "OOT"]


def load_i0_nets(cfg="I0_ctr20_cap", seeds=(42, 43, 44), exp=V2_EXP, device="cpu"):
    import torch
    import ctr_rm_v2 as v2
    nets = {}
    for sp in I0_SPLITS:
        for sd in seeds:
            f = Path(exp) / "runs" / cfg / f"{sp}_s{sd}" / "best.pt"
            ck = torch.load(f, map_location="cpu", weights_only=False)
            net = v2.CTRRewardModel(struct_dim=v2.STRUCT_DIM, vision_dim=ck["dim"], text_dim=ck["dim"],
                                    vision_arch="pool", fusion="concat", adapter=False)
            net.load_state_dict(ck["model"])
            nets[(sp, sd)] = net.eval().to(device)
    return nets


def i0_all_unit_scores(d, nets, bs=4096):
    """(split, seed) -> score for every unit."""
    import torch
    out = {}
    n = d.n_units
    with torch.no_grad():
        for k, net in nets.items():
            out[k] = torch.cat([d.score(net, torch.arange(s, min(n, s + bs))) for s in range(0, n, bs)]).numpy()
    return out


def i0_oof(units_fold, all_scores, seeds=(42, 43, 44)):
    """OOF unit score: fold k -> f{k} model, fold B -> B model; mean over seeds."""
    s = np.zeros(len(units_fold))
    for sd in seeds:
        for k in "01234":
            m = units_fold == k
            s[m] += all_scores[(f"f{k}", sd)][m]
        m = units_fold == "B"
        s[m] += all_scores[("B", sd)][m]
    return s / len(seeds)


def i0_split_mean(all_scores, split, seeds=(42, 43, 44)):
    return np.mean([all_scores[(split, sd)] for sd in seeds], 0)


# ------------------------------------------------------------------ evaluation
class CampEq:
    """Campaign-equal pairwise AUC, two-level bootstrap (outer campaigns, inner pairs) as ctr_rm_v2_eval."""

    def __init__(self, camp, y, B=2000, min_n=5, seed=0, outer=True):
        rng = np.random.default_rng(seed)
        by = collections.defaultdict(list)
        for i, c in enumerate(camp):
            by[c].append(i)
        cl = sorted(c for c, ix in by.items() if len(ix) >= min_n and 0 < y[ix].sum() < len(ix))
        self.camps, self.y, self.B = cl, y, B
        self.inner = []
        for c in cl:
            n = len(by[c])
            W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.ones(n) / n, size=B)]).astype(np.float32)
            self.inner.append((np.array(by[c]), W))
        C = len(cl)
        self.outer = (np.vstack([np.ones((1, C)), rng.multinomial(C, np.ones(C) / C, size=B)]).astype(np.float32)
                      if outer else np.ones((B + 1, C), np.float32))
        self.n_pairs = int(sum(len(ix) for ix, _ in self.inner))

    def boot(self, d):
        if not self.camps:
            return np.full(self.B + 1, np.nan)
        A = np.stack([wauc(self.y[ix], d[ix], W) for ix, W in self.inner], 1)
        M = self.outer * ~np.isnan(A)
        return np.nansum(np.nan_to_num(A) * M, 1) / np.maximum(M.sum(1), 1e-9)

    def boot_acc(self, d):
        """campaign-equal pairwise accuracy (sign(d) == y, ties 0.5), same bootstrap draws."""
        if not self.camps:
            return np.full(self.B + 1, np.nan)
        A = np.stack([(W * np.where(d[ix] == 0, 0.5, ((d[ix] > 0) == self.y[ix]).astype(float))).sum(1) / W.sum(1)
                      for ix, W in self.inner], 1)
        return (A * self.outer).sum(1) / self.outer.sum(1)

    def summary(self, d):
        b = self.boot(d)
        return {"camp_eq": float(b[0]), "ci95": [float(np.nanpercentile(b[1:], 2.5)), float(np.nanpercentile(b[1:], 97.5))],
                "n_camps": len(self.camps), "n_pairs": self.n_pairs}, b


def cmp_boot(ba, bb):
    dl = ba[1:] - bb[1:]
    p = float(min(1.0, 2 * min((dl <= 0).mean(), (dl >= 0).mean())))
    return {"delta": float(ba[0] - bb[0]), "ci95": [float(np.nanpercentile(dl, 2.5)), float(np.nanpercentile(dl, 97.5))], "p": p}


def pooled_auc(y, d):
    return float(wauc(y, d, np.ones((1, len(y))))[0])


def camp_weights(camp):
    c = collections.Counter(camp)
    return np.array([1.0 / c[x] for x in camp])


def campeq_mean_ci(x, camp, B=2000, seed=0):
    """mean over campaigns of the per-campaign mean, campaign-cluster bootstrap CI."""
    x = np.asarray(x, np.float64)
    u, inv = np.unique(camp, return_inverse=True)
    s = np.bincount(inv, weights=x, minlength=len(u)); c = np.bincount(inv, minlength=len(u))
    cm = s / c
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    bs = (W @ cm) / len(u)
    return [float(cm.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def calib_fit(dscore, logr, win, camp):
    """Calibration of a score difference on real pairs (campaign-equal weights):
    b_log: least squares logr ≈ b·Δs through origin  -> calibrated score = b·s is in log-CTR units;
    a_win: P(win) = σ(a·Δs) max-likelihood grid (text_bias_check.calib_slope with weights)."""
    w = camp_weights(camp)
    b = float((w * dscore * logr).sum() / max((w * dscore * dscore).sum(), 1e-12))
    best = (np.inf, 1.0)
    for a in np.exp(np.linspace(np.log(1e-3), np.log(10.0), 400)):
        z = a * dscore
        ll = np.sum(w * (np.logaddexp(0, -z) * win + np.logaddexp(0, z) * (1 - win))) / w.sum()
        if ll < best[0]:
            best = (ll, float(a))
    return {"b_log": b, "a_win": best[1]}


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, np.float64)))


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    json.dump(obj, open(path, "w"), indent=1, ensure_ascii=False, default=conv)
