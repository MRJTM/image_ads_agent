#!/usr/bin/env python3
"""CTR RM v3 scoring entry, drop-in for code/reward/score_carousel.score_ctr (same signature, same return keys).

Switch in RL (default unchanged = big2_v1_pool):
    export SCORE_CTR_BACKEND=v3                      # score_carousel.score_ctr delegates here
    export SCORE_CTR_V3_BUNDLE=<tmp/output/<run>/deploy/<cfg>/bundle.json>   # REQUIRED, no default
    export SCORE_CTR_V3_SCALE=<float>                # optional, overrides bundle["scale"]
Returned "score" = scale · mean over the bundle's ALL-split seed models of the v3 raw score; scale is set at export so
that the within-campaign SD on real carousels equals big2's (RL floors such as IMG_FAIL_REWARD=-20 keep their meaning).
Also returned: "raw", "calibrated_logctr" (= b_log · raw, log-CTR units, fit on campaign-equal OOF pairs), "text".
Features follow the v3 training recipe exactly:
  images  CLIP-L/14 get_image_features (score_carousel._clip_image_features; fp16 on GPU like the training cache)
  title   CLIP-L/14 text of the carousel unit title (labels_v2_units, latest unit of case["carousel_id"]) or case title
  query   always the "[FEED]" text embedding (I0 / v3 never use the query)
  struct  v2 vocab (bundle["vocab"]) from the known unit's attributes, else from the case fields; n_img = #images / 8
  text    bundle["text_mode"]: "ocr"/"ocr_rich" run RapidOCR (PP-OCRv4, tmp/env/pylibs/ocr_py311) on each image;
          "probe"/"none" need no OCR.
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[4]) not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[4]))
from code.paths import REPO_ROOT  # noqa: E402
REPO = REPO_ROOT

# No default bundle (coordinator 20261202): SCORE_CTR_BACKEND=v3 requires an explicit SCORE_CTR_V3_BUNDLE, so no run
# picks up a v3 model by accident. C1 was rejected and C3 is cleared for a monitored pilot only (review 20261201_232500).
DEFAULT_BUNDLE = None
MAXI = 8
_LOCK = threading.Lock()
_CACHE: dict = {}


def _load_bundle(path, device):
    key = (str(path), device)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        import torch
        from code.reward.ctr.model import ctr_rm_v3 as V3
        b = json.load(open(path))
        base = Path(path).parent
        nets = []
        for rel in b["ckpts"]:
            ck = torch.load(base / rel if not os.path.isabs(rel) else rel, map_location="cpu", weights_only=False)
            net = V3.CTRRewardModelV3(ck["struct_dim"], text_mode=ck["text_mode"], t_clip=ck.get("t_clip", False))
            net.U = torch.zeros(ck["proj_dim"], ck["dim"])
            net.load_state_dict(ck["model"])
            nets.append(net.eval().to(device))
        units = {}
        ufs = b.get("units_csvs") or [b["units_csv"]]
        for rel in ufs:
            uf = REPO / rel
            if not uf.is_file():   # silent fallback to case fields would change struct/title for every case
                raise FileNotFoundError(f"bundle units csv missing: {uf}")
            import csv
            for u in csv.DictReader(open(uf)):
                if u["aweme"] not in units or int(u["date"]) >= int(units[u["aweme"]]["date"]):
                    units[u["aweme"]] = u
        st = {"bundle": b, "nets": nets, "units": units, "device": device, "lock": threading.Lock(),
              "ocr": None, "ocr_lock": threading.Lock()}
        _CACHE[key] = st
        return st


def _struct(vocab, attrs, n_img):
    from code.reward.ctr.model import ctr_rm_v3 as V3
    CAT_FIELDS, STRUCT_DIM, _date_ord = V3.v2.CAT_FIELDS, V3.v2.STRUCT_DIM, V3.v2._date_ord
    v = np.zeros(STRUCT_DIM, np.float32)
    o = 0
    for name, dim in CAT_FIELDS:
        v[o + vocab[name].get(str(attrs.get(name) or "__MISSING__").strip(), 0) % dim] = 1.0
        o += dim
    d0, d1 = _date_ord(attrs.get("date")), _date_ord(attrs.get("creative_create_date"))
    age = max(0, d0 - d1) if d0 and d1 else int(attrs.get("age") or 0)
    v[o + 1] = min(1.0, math.log1p(age) / math.log1p(90))
    v[STRUCT_DIM - 2] = min(n_img, MAXI) / MAXI
    return v


OCR_PYLIB_CANDIDATES = (os.environ.get("SCORE_OCR_PYLIBS", ""), "/mnt/local/localcache00/pylibs_ocr_py311",
                        str(REPO / "tmp/env/pylibs/ocr_py311"))


def _ocr_engine(st):
    """RapidOCR (PP-OCRv4) engine, created once per bundle; node-local staged pylibs preferred over NFS."""
    if st["ocr"] is None:
        pl = next((c for c in OCR_PYLIB_CANDIDATES if c and os.path.isdir(c)), None)
        if pl and pl not in sys.path:
            sys.path.append(pl)
        from rapidocr_onnxruntime import RapidOCR
        st["ocr"] = RapidOCR(intra_op_num_threads=int(os.environ.get("SCORE_CTR_V3_OCR_THREADS", "4")),
                             inter_op_num_threads=1, use_cls=False)
    return st["ocr"]


def _ocr_lines(st, paths):
    """OCR every image under the bundle's OCR lock only (never under score_carousel._CLIP_INFER_LOCK)."""
    from code.reward.ctr.model import ctr_rm_v3 as V3
    po = V3.C.po
    from PIL import Image
    recs = []
    with st["ocr_lock"]:
        eng = _ocr_engine(st)
        for p in paths:
            with Image.open(p) as im:
                w, h = im.size
            res, _ = eng(p)
            lines = po._order_lines(res or [])
            recs.append({"w": w, "h": h, "lines": [{k: x[k] for k in ("t", "c", "box")} for x in lines],
                         "text": " ".join(x["t"] for x in lines).strip()})
    return recs


def _ocr_feats(st, paths, mode, clip, proc, device):
    from code.reward.ctr.model import ctr_rm_v3 as V3
    from code.reward import score_carousel as sc
    recs = _ocr_lines(st, paths)
    per = []
    for rec in recs:
        area, chars = 0.0, 0
        for ln in rec["lines"]:
            if ln["c"] >= V3.C.tbc.MIN_CONF:
                area += V3.C.tbc.poly_area(ln["box"]); chars += sum(ch.isalnum() for ch in ln["t"])
        per.append(V3.img_text_feats(min(1.0, area / (rec["w"] * rec["h"])), chars))
    t = V3.carousel_tfeat(per)
    if mode == "ocr_rich":
        stats = [V3.C.po._stats(r) for r in recs]
        E = np.zeros((len(paths), 768), np.float32)
        nz = [(i, r["text"]) for i, r in enumerate(recs) if r["text"]]
        if nz:
            with sc._CLIP_INFER_LOCK:
                f = sc._clip_text_features(clip, proc, device, [x for _, x in nz])
            for (i, _), v in zip(nz, f):
                E[i] = v
        t = np.concatenate([t, V3.rich_extra(np.stack(stats), E)])
    return t.astype(np.float32), per


def score_ctr(case: dict, image_paths: list, *, bundle: str | None = None, device: str | None = None,
              clip_name: str | None = None) -> dict:
    from code.reward import score_carousel as sc
    note = "同广告内相对分（ctr_rm_v3）"
    bundle = bundle or os.environ.get("SCORE_CTR_V3_BUNDLE", "").strip()
    if not bundle:
        return {"score": None, "note": note,
                "error": "SCORE_CTR_BACKEND=v3 needs an explicit SCORE_CTR_V3_BUNDLE=<.../deploy/<cfg>/bundle.json>"}
    device = sc._clip_device(device)
    clip_name = clip_name or os.environ.get("SCORE_CLIP_MODEL", sc.DEFAULT_CTR_CLIP)
    if not Path(bundle).is_file():
        return {"score": None, "note": note, "error": f"ctr v3 bundle not found: {bundle}"}
    paths = [str(sc._resolve_path(p)) for p in image_paths][:MAXI]
    if not paths:
        return {"score": None, "note": note, "error": "no candidate images"}
    bad = [p for p in paths if not sc._valid_image(p)]
    if bad:
        return {"score": None, "note": note, "error": f"invalid image(s): {bad}"}
    try:
        import torch
        st = _load_bundle(bundle, device)
        b = st["bundle"]
        clip, proc = sc._get_clip(clip_name, device)
        cid = str(case.get("carousel_id") or case.get("case_id") or "")
        unit = st["units"].get(cid)
        if unit is not None:   # = training: unit title, empty -> "[FEED]"
            title = (unit.get("title") or "").strip() or "[FEED]"
        else:
            product = case.get("product") or {}
            title = (case.get("title") or (product.get("name") if isinstance(product, dict) else "") or "").strip() or "[FEED]"
        with sc._CLIP_INFER_LOCK:   # CLIP only; OCR and the nets run outside this process-wide lock
            img = sc._clip_image_features(clip, proc, device, paths)
            tq = sc._clip_text_features(clip, proc, device, [title, "[FEED]"])
        attrs = dict(unit) if unit else sc._ctr_attrs(case, len(paths))
        s_vec = _struct(b["vocab"], attrs, len(paths))
        tfeat, per = (None, None)
        if b["text_mode"] in ("ocr", "ocr_rich"):
            tfeat, per = _ocr_feats(st, paths, b["text_mode"], clip, proc, device)
        n = len(img)
        with st["lock"]:
            V = torch.zeros(1, MAXI, img.shape[1], device=device); V[0, :n] = torch.from_numpy(img).to(device)
            M = torch.zeros(1, MAXI, dtype=torch.bool, device=device); M[0, :n] = True
            args = (V, M, torch.from_numpy(tq[0][None]).to(device), torch.from_numpy(tq[1][None]).to(device),
                    torch.from_numpy(s_vec[None]).to(device),
                    None if tfeat is None else torch.from_numpy(tfeat[None]).to(device))
            with torch.no_grad():
                raw = float(np.mean([float(net.score(*args)[0]) for net in st["nets"]]))
        scale = float(os.environ.get("SCORE_CTR_V3_SCALE", b.get("scale", 1.0)))
        out = {"score": round(scale * raw, 4), "raw": round(raw, 5), "calibrated_logctr": round(b["b_log"] * raw, 5),
               "note": note, "model": b.get("name"), "struct_from": "unit" if unit is not None else "case"}
        if per is not None:
            out["text"] = {"per_image_sqrt_area_has_heavy": [[round(x, 3) for x in r] for r in per]}
        return out
    except Exception as e:  # noqa: BLE001
        return {"score": None, "note": note, "error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-json", required=True, help="cases.json entry (json file) or cases.json + --case-id")
    ap.add_argument("--case-id", default="")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    c = json.load(open(a.case_json))
    if a.case_id:
        c = next(v for v in c.values() if str(v.get("carousel_id")) == a.case_id)
    print(json.dumps(score_ctr(c, a.images, device=a.device), ensure_ascii=False))
