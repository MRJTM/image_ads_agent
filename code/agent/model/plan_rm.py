"""Plan 文本粒度 CTR 奖励模型（PlanRM）进程内打分器：无需渲染图片即可评估采样 plan。

核心作用：
  为 GRPO 的 ``--reward-mode plan_rm`` 分支提供进程内、无梯度的批量 reward 打分，
  将 ``(case, parsed_plan)`` 对齐到 CTR RM 训练时的特征口径（文本分块 + 冻结 CLIP 文本塔 +
  结构化 one-hot 与创龄特征），经 ``CTRRewardModelV1.score`` 输出与 ``score_plan.py`` 数值等价（<1e-4）的 logit 奖励。

输入：
  - ``case`` 字典（含 ``carousel_id``/``query``/``title``/``l1..l4`` 等）与解析后的 ``plan`` 字典
    （含 ``plan`` 概述文本与 ``imgs: {imgK: {"prompt": ...}}``）。
  - 依赖数据与 ckpt：
    - 默认 RM checkpoint：``score_plan.DEFAULT_CKPT``（``CTRRewardModelV1`` 权重 + 类目 ``vocab``）；
    - ``PAIRS_CSV`` / ``PAIRS_FALLBACK`` -> 缓存至 ``META_CACHE``：按 ``carousel_id`` 补齐广告组元信息与创龄 ``age_norm``；
    - ``PLAN_INFER_DIR/{cid}.json``：补齐 RM 训练期使用的 revgen/Gemini ``search query:``；
    - ``TEXT_EMB_NPZ``（11-02 冻结文本缓存）：仅读取键集合用于对齐 title OOV 回退为 ``"[FEED]"``。

输出：
  - ``score_case_plans`` / ``score_group_plans`` / ``score_records`` 返回与输入对齐的 ``float | None``
    CTR logit 分数列表（plan/prompt 全空时返回 ``None``，交由 ``scheduler.py`` 置为组内 floor）。

特征到打分头的形状链路（单批 ``B`` 条有效记录）：
  1) ``chunks_of(rec)`` 将 query / plan / 逐图 prompt 拆分为文本块 -> 冻结 CLIP 文本塔编码（去重批量一次前向）
     -> 截取/零填充至 ``vis [B, MAX_IMAGES, D]`` 与布尔掩码 ``mask [B, MAX_IMAGES]``（复用视觉槽位承载文本块序列）；
  2) title 与 query 分别过同一文本塔 -> ``tt [B, D]``、``qq [B, D]``；
  3) 类目 one-hot + ``[n_img, age_norm]`` 拼接并对齐至 ``st [B, struct_dim]``；
  4) 五个张量送入 ``CTRRewardModelV1.score(vis, mask, tt, qq, st)`` -> 输出 ``[B]`` 标量 logit。

与其他模块的关系：
  - 复用 ``code/reward/ctr/inference/score_plan.py`` 的 ``load_ckpt``/``chunks_of``/``encode_texts``/``CAT_FIELDS``/``MAX_IMAGES``。
  - 由 ``code/agent/train/train_planner_policy_step.py`` 在 ``--reward-mode plan_rm`` 时实例化并挂到 ``engine.plan_rm``；
  - 由 ``code/agent/trainer/scheduler.py``（训练期 ``score_group_plans`` / ``score_case_plans``）及
    ``code/agent/eval/val_eval.py``（验证期）调用。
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

from code.reward.ctr.inference.score_plan import (
    CAT_FIELDS as _CAT_FIELDS,
    DEFAULT_CKPT,
    MAX_IMAGES,
    chunks_of,
    encode_texts,
    load_ckpt,
)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))

FEED_DIR = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
PLAN_INFER_DIR = os.path.join(FEED_DIR, "feature",
                              "20261124_plan_infer_gemini-3.8-flash")
PAIRS_CSV = os.path.join(FEED_DIR, "feature/20261124_plan_infer_gemini-3.8-flash/plan_pairs", "pairs_ctr20.csv")
PAIRS_FALLBACK = os.path.join(FEED_DIR, "base_data",
                              "feed_pairs_all_v2_with_img_url.csv")
META_CACHE = os.path.join(FEED_DIR, "train_val_test",
                          "20261201_plan_ctr_reward", "plan_rm_case_meta.json")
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
    """懒加载并缓存 RM 训练期冻结文本向量库 ``text_emb.npz`` 的键集合（P1-2 对齐）。

    RM 训练脚本 ``code/reward/ctr/data/dataset.py`` 通过 ``text_emb.get(title, text_emb["[FEED]"])``
    查表，导致不在 11-02 缓存中的 title 在训练时被映射为 ``[FEED]``。缓存键集合供 ``title_tower_text``
    复现该 OOV 映射；读取失败时降级为空 ``set()`` 并打印日志（线程安全，双检锁保护）。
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
    """按 RM 训练口径决定送入 title 塔的字符串（环境变量 ``PLAN_RM_TITLE_VOCAB`` 控制）。

    默认开启（``=1``）：title 为空或不在 ``title_vocab_keys()`` 中时统一返回 ``"[FEED]"``；
    关闭（``=0``）时恢复旧行为（空 title 回退到 ``query``，未知 title 原样重编码）。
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
    """按 ``carousel_id`` 加载或构建广告组元信息与创龄映射，并原子缓存至 ``META_CACHE``。

    返回：
      dict[str, dict]: ``{carousel_id: {country, adgroup_text_language, ..., age_norm}}``。
    """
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
    """按 ``carousel_id`` 查询并进程内缓存 RM 训练期构造 ``search query:`` chunk 所用的 revgen/Gemini query。"""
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
    """构造与 ``code/reward/ctr/data/dataset.py`` 对齐的结构化特征向量，形状 ``[struct_dim]``（float32）。

    特征拼接顺序（与 ckpt 权重维度严格绑定，不可调换）：
      1) 按 ``_CAT_FIELDS`` 顺序依次做 one-hot 编码（缺失项映射为 ``"__MISSING__"``，索引越界取模）；
      2) 尾部追加 2 维连续特征 ``[n_img, age_norm]``：
         - ``PLAN_RM_NIMG_FROM_CHUNKS=1``（默认）时 ``n_img = min(_n_chunks, MAX_IMAGES) / MAX_IMAGES``，
           与训练期 ``plan_emb`` 行数对齐；``=0`` 恢复旧的 ``len(imgs) / MAX_IMAGES``；
         - ``PLAN_RM_JOIN_META=1``（默认）时填入 pairs CSV join 的 ``age_norm``，否则置 0；
      3) 不足 ``struct_dim`` 尾部补零、超出截断，兼容带额外统计维度的 ckpt。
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
    """从 RL ``case`` 字典提取 RM 所需的类目/广告组字段（按 ``_FIELD_KEYS`` 优先级取首个非空别名）。"""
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
    """将 ``(case, parsed_plan)`` 组装为与 ``score_plan.py`` 一致的打分输入记录字典。

    受两个训练-推理对齐开关控制（默认全开）：
      - ``PLAN_RM_JOIN_META``：用 ``meta[cid]`` 补齐 RL case 缺失的广告组字段与 ``age_norm``；
      - ``PLAN_RM_TRAIN_QUERY``：将用于 ``search query:`` chunk 的 ``rec["query"]`` 替换为训练期
        revgen/Gemini query，并将 query 塔输入 ``rec["tower_query"]`` 固定设为 ``"[FEED]"``（对齐 ``dataset.py``）。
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
    """进程内 Plan 粒度 CTR 奖励模型包装器（纯 eval 推理，全程无梯度）。

    加载一次 ``CTRRewardModelV1`` 权重（及按需加载 ``META_CACHE``），使用 ``self._lock`` 串行化
    模型前向以保证多线程调用安全。提供按记录、按 case 与按整组（C6 单次批量编码+前向）三种打分入口。

    参数：
      ckpt (str | None): Plan-CTR 模型路径，默认 ``score_plan.DEFAULT_CKPT``。
      device (str | None): 推理设备，默认读取 ``PLAN_RM_DEVICE``（否则优先 ``cuda:0``）。
    """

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
        """C6 批优化：将一批记录的所有去重文本块、title、query 合并为单次 ``encode_texts`` 调用。

        等价于逐条调用 ``_features``（保留 strip、空串置零、维度不匹配置零及 ``MAX_IMAGES`` 截断/padding 语义），
        但将原先 ``G=16`` 时 48 次小批 CLIP 前向与 ``.cpu()`` 同步压缩为 1 次大批量编码。
        每条有效输出为 ``(vis [MAX_IMAGES, D], mask [MAX_IMAGES], t [D], q [D], st [struct_dim])``。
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
        """对一批 ``plan_record`` 记录执行一次特征编码与一次 RM 批量前向，返回等长 logit 分数列表。

        当某条记录的 plan/prompt 全空（无有效文本块）时对应位置返回 ``None``；
        可通过环境变量 ``PLAN_RM_BATCH_TEXT=0`` 退回逐条编码路径。前向受 ``self._lock`` 保护。
        """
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
        # 将全部有效样本沿 batch 维堆叠为 [B_keep, ...] 五元组后送入 CTRRewardModelV1.score，
        # 全程在 _lock 与 no_grad 下运行，保证线程安全且不分配反向计算图。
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
        """为单个 case 下的全部可解析 plan 执行单次批量前向打分，返回等长分数列表。"""
        meta = getattr(self, "meta", None)
        return self.score_records([plan_record(case, p, meta=meta)
                                   for p in plans])

    def score_group_plans(self, items: Sequence[Any]
                          ) -> List[List[Optional[float]]]:
        """C6 组级批量打分：将多个 ``(case, [plan, ...])`` 展平为一次文本编码 + 一次 RM 前向，再按原分组切回。

        数值结果与逐 case 调用 ``score_case_plans`` 完全一致。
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
        """用一条哑样本触发 CLIP 文本塔懒加载与一次 RM 前向，消除首个训练 step 的冷启动抖动并返回耗时（秒）。"""
        t0 = time.time()
        self.score_records([{"carousel_id": "warmup", "query": "warmup",
                             "title": "warmup", "plan": "warmup",
                             "imgs": {"img1": {"prompt": "warmup"}},
                             "fields": {}}])
        return round(time.time() - t0, 2)