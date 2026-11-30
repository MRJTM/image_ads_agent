"""Plan-only CTR reward model: score a sampled plan without rendering images.

Feature construction is delegated to ``code/reward/ctr_plan/score_plan.py``
(chunks_of -> frozen CLIP text tower -> struct one-hots -> CTRRewardModel), so
a batch score here equals the per-record number that
``python3 code/reward/ctr_plan/score_plan.py --query .. --plan .. --prompt ..``
prints (verified to <1e-4).  The model and the CLIP text tower load once per
process; a case's G plans go through a single forward.
"""
from __future__ import annotations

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
struct_vec = _sp.struct_vec
load_ckpt = _sp.load_ckpt
DEFAULT_CKPT = _sp.DEFAULT_CKPT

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


def plan_record(case: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
    """score_plan jsonl record for one parsed plan of a case."""
    imgs = plan.get("imgs") or {}
    return {
        "carousel_id": str(case.get("carousel_id")),
        "query": case.get("query") or "",
        "title": case.get("title") or "",
        "plan": plan.get("plan") or "",
        "imgs": {str(k): {"prompt": str((v or {}).get("prompt") or "")}
                 for k, v in imgs.items()},
        "fields": case_fields(case),
    }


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
        emb = np.asarray(encode_texts(chunks), dtype=np.float32)
        n = min(len(emb), MAX_IMAGES)
        vis = np.zeros((MAX_IMAGES, emb.shape[1]), dtype=np.float32)
        vis[:n] = emb[:n]
        mask = np.zeros(MAX_IMAGES, dtype=bool)
        mask[:n] = True
        t = self._text_of(rec.get("title") or rec.get("query"))
        q = self._text_of(rec.get("query"))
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
            t = (rec.get("title") or rec.get("query") or "").strip()
            q = (rec.get("query") or "").strip()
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
        return self.score_records([plan_record(case, p) for p in plans])

    def score_group_plans(self, items: Sequence[Any]
                          ) -> List[List[Optional[float]]]:
        """C6: every case of a step/group in ONE text encode + ONE RM forward.

        ``items`` is ``[(case, [plan, ...]), ...]``; returns one score list per
        item, in order (same values as calling ``score_case_plans`` per case).
        """
        recs: List[Dict[str, Any]] = []
        sizes: List[int] = []
        for case, plans in items:
            plans = list(plans or [])
            sizes.append(len(plans))
            recs.extend(plan_record(case, p) for p in plans)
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