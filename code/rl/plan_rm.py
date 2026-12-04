"""Plan-only CTR reward model: score a sampled plan without rendering images.

Feature construction is delegated to ``code/reward/ctr_plan/score_plan.py``
(chunks_of -> frozen CLIP text tower -> struct one-hots -> CTRRewardModel), so
a batch score here equals the per-record number that
``python3 code/reward/ctr_plan/score_plan.py --query .. --plan .. --prompt ..``
prints (verified to <1e-4).  The model and the CLIP text tower load once per
process; a case's G plans go through a single forward.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
_CTR_DIR = os.path.join(REPO, "code/reward/ctr")
_CTR_PLAN_DIR = os.path.join(REPO, "code/reward/ctr_plan")

# score_plan.py does bare `from dataset import ...`: code/rl/dataset.py shadows
# code/reward/ctr/dataset.py whenever code/rl is earlier on sys.path (it is,
# in run_debug).  Import under a path prefix that puts the reward dirs first,
# then restore both sys.path and sys.modules so the rest of the process keeps
# seeing the RL modules.
_AMBIGUOUS = ("dataset", "model", "prepare_plan_feats", "score_plan")


def _import_score_plan():
    prev_path = list(sys.path)
    stashed = {k: sys.modules.pop(k) for k in _AMBIGUOUS if k in sys.modules}
    sys.path[:0] = [_CTR_DIR, _CTR_PLAN_DIR]
    try:
        import prepare_data  # noqa: F401  (encode_texts imports it lazily)
        import score_plan  # noqa: F401
    finally:
        sys.path[:] = prev_path
        for k in _AMBIGUOUS:
            sys.modules.pop(k, None)
        sys.modules.update(stashed)
    return score_plan


_sp = _import_score_plan()
MAX_IMAGES = _sp.MAX_IMAGES
chunks_of = _sp.chunks_of
encode_texts = _sp.encode_texts
load_ckpt = _sp.load_ckpt
DEFAULT_CKPT = _sp.DEFAULT_CKPT
_CAT_FIELDS = _sp.CAT_FIELDS

FEED_DIR = os.path.join(REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed")
PLAN_INFER_DIR = os.path.join(FEED_DIR, "plan_infer")
PAIRS_CSV = os.path.join(FEED_DIR, "plan_pairs", "pairs_ctr20.csv")
PAIRS_FALLBACK = os.path.join(FEED_DIR, "feed_pairs_all_v2_with_img_url.csv")
META_CACHE = os.path.join(FEED_DIR, "plan_rm_case_meta.json")
# P1-2: the frozen title/query text cache RM training read from
# (`tmp/cache/data/text_emb.npz`, 11-02 vintage).  Only its key set is used.
TEXT_EMB_NPZ = os.path.join(REPO, "tmp/cache/data/text_emb.npz")
FEED_TOKEN = "[FEED]"
_TITLE_VOCAB_KEYS: Optional[set] = None
_TITLE_VOCAB_LOCK = threading.Lock()

# P0-2: RL scoring must use the same feature definition as RM training.
# Every switch defaults ON (new behaviour); "0" restores the old RL behaviour.
_META_FIELDS = ("country", "adgroup_text_language", "adgroup_optimize_goal",
                "inventory_type", "ad_type", "is_smb_advertiser")


def _flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0", "false", "no", "off")


def title_vocab_keys() -> Optional[set]:
    """Keys of the frozen ``text_emb.npz`` that RM training used (P1-2).

    ``code/reward/ctr/dataset.py`` scores a title with
    ``text_emb.get(title, text_emb["[FEED]"])``, so a title absent from the
    11-02 cache was silently embedded as ``[FEED]`` during training.  RL used
    to re-encode every real title, which is a different (sometimes wildly
    different) score for the 26% of training pairs whose title is missing.
    Returns ``None`` when the cache is unreadable, so the caller can fall back
    to the old "encode as-is" behaviour.
    """
    global _TITLE_VOCAB_KEYS
    if _TITLE_VOCAB_KEYS is not None:
        return _TITLE_VOCAB_KEYS
    with _TITLE_VOCAB_LOCK:
        if _TITLE_VOCAB_KEYS is None:
            try:
                with np.load(TEXT_EMB_NPZ, allow_pickle=False) as z:
                    _TITLE_VOCAB_KEYS = set(z.files)
            except Exception as e:  # noqa: BLE001 - degrade, never crash
                print(f"[plan_rm] title vocab unavailable ({e!r}); "
                      f"encoding titles as-is")
                _TITLE_VOCAB_KEYS = set()
    return _TITLE_VOCAB_KEYS


def title_tower_text(rec: Dict[str, Any]) -> str:
    """Title string for the title tower, mirroring RM training (P1-2).

    ``PLAN_RM_TITLE_VOCAB=1`` (default): a title absent from the training text
    cache, or an empty title, becomes ``[FEED]``.  ``=0`` restores the old RL
    behaviour (empty title falls back to the query, unknown titles re-encoded).
    """
    title = str(rec.get("title") or "").strip()
    if not _flag("PLAN_RM_TITLE_VOCAB"):
        return title or str(rec.get("query") or "")
    keys = title_vocab_keys()
    if not title or not keys or title not in keys:
        return FEED_TOKEN
    return title


def _date_ord(s: Any) -> Optional[int]:
    s = str(s or "").strip()
    if len(s) != 8 or not s.isdigit():
        return None
    from datetime import date
    return date(int(s[:4]), int(s[4:6]), int(s[6:])).toordinal()


def _build_case_meta() -> Dict[str, Dict[str, Any]]:
    """Join country/language/goal/inventory/ad_type/smb + age by carousel_id.

    RL cases only carry l1..l4, but every RL carousel is in the RM training
    pairs CSV (``aweme_a``/``aweme_b`` are carousel ids).  Both sides are
    indexed so a carousel that only appears as ``b`` is covered too.
    """
    src = PAIRS_CSV if os.path.exists(PAIRS_CSV) else PAIRS_FALLBACK
    out: Dict[str, Dict[str, Any]] = {}
    with open(src, newline="") as f:
        for row in csv.DictReader(f):
            for side in ("a", "b"):
                cid = str(row.get(f"aweme_{side}") or "").strip()
                if not cid or cid in out:
                    continue
                d0 = _date_ord(row.get(f"date_{side}"))
                d1 = _date_ord(row.get(f"creative_create_date_{side}"))
                age = max(0, d0 - d1) if d0 and d1 else 0
                rec = {k: str(row.get(f"{k}_{side}") or "").strip()
                       for k in _META_FIELDS if k != "ad_type"}
                rec["ad_type"] = str(row.get("ad_type") or "").strip()
                rec["age_norm"] = min(1.0, math.log1p(age) / math.log1p(90))
                out[cid] = rec
    return out


def load_case_meta(verbose: bool = True) -> Dict[str, Dict[str, Any]]:
    """Build once, cache to ``META_CACHE`` (JSON) and reuse afterwards."""
    if os.path.exists(META_CACHE):
        try:
            with open(META_CACHE) as f:
                blob = json.load(f)
            cases = blob.get("cases") if isinstance(blob, dict) else None
            if cases:
                if verbose:
                    print(f"[plan_rm] meta cache hit {META_CACHE} "
                          f"n={len(cases)} source={blob.get('source')}")
                return cases
        except Exception as e:  # corrupt cache -> rebuild
            print(f"[plan_rm] meta cache unreadable ({e}); rebuilding")
    t0 = time.time()
    cases = _build_case_meta()
    src = PAIRS_CSV if os.path.exists(PAIRS_CSV) else PAIRS_FALLBACK
    try:
        tmp = META_CACHE + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"source": os.path.relpath(src, REPO), "n": len(cases),
                       "cases": cases}, f, ensure_ascii=False)
        os.replace(tmp, META_CACHE)
    except Exception as e:
        print(f"[plan_rm] meta cache write failed: {e}")
    if verbose:
        print(f"[plan_rm] meta built n={len(cases)} "
              f"seconds={time.time() - t0:.1f} source={os.path.relpath(src, REPO)}")
    return cases


_PLAN_Q_CACHE: Dict[str, str] = {}


def plan_infer_query(cid: str) -> str:
    """The revgen/Gemini query that produced the training ``search query:`` chunk."""
    cid = str(cid)
    if cid in _PLAN_Q_CACHE:
        return _PLAN_Q_CACHE[cid]
    q = ""
    path = os.path.join(PLAN_INFER_DIR, cid + ".json")
    try:
        with open(path) as f:
            q = str(json.load(f).get("query") or "").strip()
    except Exception:
        q = ""
    _PLAN_Q_CACHE[cid] = q
    return q


def struct_vec(rec: Dict[str, Any], vocab, struct_dim: int):
    """P0-2 struct vector aligned with ``code/reward/ctr/dataset.py``.

    ``n_img`` is the **chunk count**/8 (training plan_emb rows), not the number
    of images; ``age_norm`` comes from the pairs-CSV join.  Switches:
      PLAN_RM_NIMG_FROM_CHUNKS=0 -> old ``len(imgs)/8``
      PLAN_RM_JOIN_META=0        -> age stays 0 (and case_fields keeps l1..l4)
    """
    vec = []
    fields = rec.get("fields") or {}
    for name, dim in _CAT_FIELDS:
        key = str(fields.get(name, "__MISSING__")).strip() or "__MISSING__"
        idx = vocab[name].get(key, 0)
        one = np.zeros(dim, dtype=np.float32)
        one[idx % dim] = 1.0
        vec.append(one)
    if _flag("PLAN_RM_NIMG_FROM_CHUNKS"):
        n = int(rec.get("_n_chunks") or 0) or len(rec.get("imgs") or {})
        n_img = min(n, MAX_IMAGES) / MAX_IMAGES
    else:
        n_img = min(len(rec.get("imgs") or {}), MAX_IMAGES) / MAX_IMAGES
    age_norm = float(fields.get("age_norm") or 0.0) if _flag(
        "PLAN_RM_JOIN_META") else 0.0
    vec.append(np.array([n_img, age_norm], dtype=np.float32))
    v = np.concatenate(vec)
    if v.shape[0] < struct_dim:                              # 兼容额外维度
        v = np.concatenate([v, np.zeros(struct_dim - v.shape[0],
                                        dtype=np.float32)])
    return v[:struct_dim]

# case key -> RM categorical field; the first present key wins.  RL cases carry
# only the vertical tags (l1..l4) and no ad-group metadata, so everything else
# stays "__MISSING__" (the RM was trained with missing fields).
_FIELD_KEYS = (
    ("l1_vertical_tag", ("l1", "l1_vertical_tag")),
    ("l2_vertical_tag", ("l2", "l2_vertical_tag")),
    ("l3_vertical_tag", ("l3", "l3_vertical_tag")),
    ("l4_vertical_tag", ("l4", "l4_vertical_tag")),
    ("country", ("country", "deliver_country_code")),
    ("adgroup_text_language", ("adgroup_text_language", "language")),
    ("adgroup_optimize_goal", ("adgroup_optimize_goal", "optimize_goal")),
    ("inventory_type", ("inventory_type",)),
    ("ad_type", ("ad_type",)),
    ("is_smb_advertiser", ("is_smb_advertiser", "is_smb")),
)


def case_fields(case: Dict[str, Any]) -> Dict[str, Any]:
    fields: Dict[str, Any] = {}
    for name, keys in _FIELD_KEYS:
        for k in keys:
            v = case.get(k)
            if v is None or not str(v).strip():
                continue
            fields[name] = v
            break
    return fields


def plan_record(case: Dict[str, Any], plan: Dict[str, Any],
                meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """score_plan jsonl record for one parsed plan of a case.

    P0-2: when ``PLAN_RM_JOIN_META`` is on, missing struct fields and the
    creative age are filled from the pairs-CSV metadata.  When
    ``PLAN_RM_TRAIN_QUERY`` is on, the ``search query:`` chunk uses the
    revgen/Gemini query that RM training saw, while the query tower uses
    ``[FEED]`` (``tower_query``) exactly like ``dataset.py``.
    """
    cid = str(case.get("carousel_id"))
    fields = case_fields(case)
    m = (meta or {}).get(cid) or {}
    if m and _flag("PLAN_RM_JOIN_META"):
        for k in _META_FIELDS:
            if k not in fields and m.get(k) not in (None, ""):
                fields[k] = m[k]
        if "age_norm" in m:
            fields["age_norm"] = m["age_norm"]
    imgs = plan.get("imgs") or {}
    rec = {
        "carousel_id": cid,
        "query": case.get("query") or "",
        "title": case.get("title") or "",
        "plan": plan.get("plan") or "",
        "imgs": {str(k): {"prompt": str((v or {}).get("prompt") or "")}
                 for k, v in imgs.items()},
        "fields": fields,
    }
    if _flag("PLAN_RM_TRAIN_QUERY"):
        rec["query"] = plan_infer_query(cid) or rec["query"]
        rec["tower_query"] = "[FEED]"
    return rec


class PlanRM:
    """In-process plan reward model (eval only, no gradients)."""

    def __init__(self, ckpt: Optional[str] = None,
                 device: Optional[str] = None):
        import torch

        self.ckpt = ckpt or DEFAULT_CKPT
        self.torch = torch
        self.device = device or os.environ.get(
            "PLAN_RM_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
        t0 = time.time()
        self.model, self.vocab, self.struct_dim, self.tdim = load_ckpt(self.ckpt)
        self.model.requires_grad_(False)
        if self.device != "cpu":
            self.model = self.model.to(self.device)
        self.model.eval()
        self.load_seconds = round(time.time() - t0, 2)
        self._lock = threading.Lock()
        # P0-2: struct metadata join (country/lang/goal/inventory/ad_type/smb/age)
        self.meta = load_case_meta() if _flag("PLAN_RM_JOIN_META") else None
        self.meta_hit = 0
        self.meta_miss = 0

    # ------------------------------------------------------------------
    def _text_of(self, s: str):
        s = (s or "").strip()
        if not s:
            return np.zeros(self.tdim, dtype=np.float32)
        e = np.asarray(encode_texts([s]), dtype=np.float32)[0]
        return e if e.shape[0] == self.tdim else np.zeros(
            self.tdim, dtype=np.float32)

    def _features(self, rec: Dict[str, Any]):
        chunks = chunks_of(rec)
        if not chunks:
            return None
        rec["_n_chunks"] = len(chunks)
        emb = np.asarray(encode_texts(chunks), dtype=np.float32)
        n = min(len(emb), MAX_IMAGES)
        vis = np.zeros((MAX_IMAGES, emb.shape[1]), dtype=np.float32)
        vis[:n] = emb[:n]
        mask = np.zeros(MAX_IMAGES, dtype=bool)
        mask[:n] = True
        t = self._text_of(title_tower_text(rec))
        q = self._text_of(rec.get("tower_query") or rec.get("query"))
        st = struct_vec(rec, self.vocab, self.struct_dim)
        return vis, mask, t, q, st

    def _features_batched(self, recs: Sequence[Dict[str, Any]]) -> List[Any]:
        """C6: same features as ``_features`` but ONE ``encode_texts`` call.

        The per-record path issued 1 chunk call + 2 title/query calls per
        record (48 tiny CLIP forwards for G=16, each with a ``.cpu()`` sync).
        Here every distinct string of every record is encoded in a single
        padded batch and sliced back; ``_text_of``'s rules (strip, empty ->
        zeros, wrong dim -> zeros) are preserved exactly.
        """
        texts: List[str] = []
        index: Dict[str, int] = {}

        def _idx(x: str) -> int:
            if x not in index:
                index[x] = len(texts)
                texts.append(x)
            return index[x]

        plan: List[Any] = []
        for rec in recs:
            chunks = chunks_of(rec)
            if not chunks:
                plan.append(None)
                continue
            rec["_n_chunks"] = len(chunks)
            t = title_tower_text(rec)
            q = (rec.get("tower_query") or rec.get("query") or "").strip()
            plan.append(([_idx(c) for c in chunks],
                         _idx(t) if t else None,
                         _idx(q) if q else None))
        if not texts:
            return [None] * len(recs)
        emb_all = np.asarray(encode_texts(texts), dtype=np.float32)
        zero = np.zeros(self.tdim, dtype=np.float32)

        def _tq(i: Optional[int]):
            if i is None:
                return zero.copy()
            e = emb_all[i]
            return e.copy() if e.shape[0] == self.tdim else zero.copy()

        feats: List[Any] = []
        for rec, pl in zip(recs, plan):
            if pl is None:
                feats.append(None)
                continue
            chunk_ids, t_i, q_i = pl
            emb = emb_all[chunk_ids]
            n = min(len(emb), MAX_IMAGES)
            vis = np.zeros((MAX_IMAGES, emb.shape[1]), dtype=np.float32)
            vis[:n] = emb[:n]
            mask = np.zeros(MAX_IMAGES, dtype=bool)
            mask[:n] = True
            st = struct_vec(rec, self.vocab, self.struct_dim)
            feats.append((vis, mask, _tq(t_i), _tq(q_i), st))
        return feats

    def score_records(self, recs: Sequence[Dict[str, Any]]
                      ) -> List[Optional[float]]:
        """One forward for every record; ``None`` where plan/prompt is empty."""
        meta = getattr(self, "meta", None)
        if meta is not None:
            for r in recs:
                cid = str(r.get("carousel_id"))
                if cid in meta:
                    self.meta_hit += 1
                else:
                    self.meta_miss += 1
            if self.meta_miss and (self.meta_miss == 1
                                   or self.meta_miss % 500 == 0):
                print(f"[plan_rm] meta_miss={self.meta_miss} "
                      f"meta_hit={self.meta_hit} (old behaviour for misses)")
        if os.environ.get("PLAN_RM_BATCH_TEXT", "1").strip().lower() in (
                "0", "false", "no", "off"):
            feats = [self._features(r) for r in recs]   # legacy per-record
        else:
            feats = self._features_batched(recs)
        keep = [i for i, f in enumerate(feats) if f is not None]
        out: List[Optional[float]] = [None] * len(recs)
        if not keep:
            return out
        torch = self.torch
        with self._lock:
            vis = np.stack([feats[i][0] for i in keep])
            mask = np.stack([feats[i][1] for i in keep])
            tt = np.stack([feats[i][2] for i in keep])
            qq = np.stack([feats[i][3] for i in keep])
            st = np.stack([feats[i][4] for i in keep])
            tensors = [torch.from_numpy(a) for a in (vis, mask, tt, qq, st)]
            if self.device != "cpu":
                tensors = [x.to(self.device) for x in tensors]
            with torch.no_grad():
                scores = self.model.score(*tensors)
        vals = scores.detach().float().cpu().view(-1).tolist()
        for j, i in enumerate(keep):
            out[i] = float(vals[j])
        return out

    def score_case_plans(self, case: Dict[str, Any],
                         plans: Sequence[Dict[str, Any]]
                         ) -> List[Optional[float]]:
        """Reward for all parseable plans of one case (single batched forward)."""
        meta = getattr(self, "meta", None)
        return self.score_records([plan_record(case, p, meta=meta)
                                   for p in plans])

    def score_group_plans(self, items: Sequence[Any]
                          ) -> List[List[Optional[float]]]:
        """C6: every case of a step/group in ONE text encode + ONE RM forward.

        ``items`` is ``[(case, [plan, ...]), ...]``; returns one score list per
        item, in order (same values as calling ``score_case_plans`` per case).
        """
        recs: List[Dict[str, Any]] = []
        sizes: List[int] = []
        meta = getattr(self, "meta", None)
        for case, plans in items:
            plans = list(plans or [])
            sizes.append(len(plans))
            recs.extend(plan_record(case, p, meta=meta) for p in plans)
        flat = self.score_records(recs) if recs else []
        out: List[List[Optional[float]]] = []
        off = 0
        for n in sizes:
            out.append(list(flat[off:off + n]))
            off += n
        return out

    def warmup(self) -> float:
        """Load the CLIP text tower + exercise one forward (first-step latency)."""
        t0 = time.time()
        self.score_records([{"carousel_id": "warmup", "query": "warmup",
                             "title": "warmup", "plan": "warmup",
                             "imgs": {"img1": {"prompt": "warmup"}},
                             "fields": {}}])
        return round(time.time() - t0, 2)