#!/usr/bin/env python3
"""item 49 Step 1+2 的单元测试（纯逻辑，不训练）。

覆盖：
  P0-2  dataset.build_struct_vec / build_seq 与改造前 PairDataset._side、ctr_rm_v2.CTRDataV2 的内联实现逐位一致；
        pairs CSV 列名（country_a/b、ad_type）；infer._struct_vec 同时认规范键与旧别名
  P0-1  model_config ↔ model_from_config 往返；infer.load_run 用 ckpt["config"] 复原 768 维 / use_ocr / [MISSING] 模型；
        旧 ckpt（无 config）退回默认值并告警
  P0-6  train.ModelSelector：internal_val_frac=0 时早停禁用
  P1-1  [MISSING] 前向：缺失块走可学习向量、输出有限、梯度只来自缺失样本；use_missing=False 的结构与初始化与改造前一致
  2b    listwise 交叉熵、BT 加权 BCE、分组（代表 unit / pair 映射 / 权重）、group sampler、lr schedule
  eval  Ev.prepare 与 ctr_rm_v2_eval.Evaluator.prepare 同随机数序列；Δ；report / SVG 生成
  loop  run_pairwise / run_listwise / cmd_eval 在合成数据上端到端 dry-run；build_net 与冻结基线逐位相同

"不训练"的落实：默认把 torch.optim.AdamW.step 打成空操作——前向、反向、梯度裁剪、落盘全走，但**没有任何参数更新**、
不读任何真实数据；GPU job 里另跑一遍 V4_TEST_REAL_OPT=1 + V4_TEST_DEVICE=cuda 的真优化器自检。
环境变量：V4_TEST_DEVICE（cpu / cuda，默认 cpu）、V4_TEST_REAL_OPT=1（不屏蔽优化器）。

  .venv/bin/python code/reward/ctr/tests/test_ctr_rm_v4.py
"""
import collections
import contextlib
import csv
import datetime
import io
import json
import math
import os
import shutil
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

import numpy as np

# tests/ → ctr_plan/ → reward/ → code/ → 仓库根
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
CTR_DIR = os.path.join(_REPO_ROOT, "code", "reward", "ctr")
from code.reward.ctr.model import ctr_rm_v4 as V4  # noqa: E402
from code.reward.ctr.data import dataset as D  # noqa: E402
from code.reward.ctr.inference import infer as INF  # noqa: E402
from code.reward.ctr.model import ctr_rm_v1 as MD  # noqa: E402
from code.reward.ctr.train import train_ctr_rm_v1_noattr as R48  # noqa: E402  冻结基线（只比较 build_net，不跑它的训练）
from code.reward.ctr.train import train_ctr_rm_v4 as R  # noqa: E402
from code.reward.ctr.train import train_ctr_rm_v1 as TR  # noqa: E402
from code.reward.ctr.eval.ctr_rm_v2_eval import Evaluator  # noqa: E402

assert os.path.abspath(D.__file__).startswith(CTR_DIR + os.sep), D.__file__
assert os.path.abspath(MD.__file__).startswith(CTR_DIR + os.sep), MD.__file__

DEV = os.environ.get("V4_TEST_DEVICE", "cpu")
REAL_OPT = os.environ.get("V4_TEST_REAL_OPT", "0") == "1"


def noop_opt():
    """默认屏蔽 AdamW.step（不更新参数）；V4_TEST_REAL_OPT=1 时原样放行。"""
    if REAL_OPT:
        return contextlib.nullcontext()
    return mock.patch.object(torch.optim.AdamW, "step", lambda self, *a, **k: None)


# =============================================================== 参照实现：改造前的代码逐行拷贝
def legacy_side_struct(r, side, aweme, v, vocab, image_stats, ocr_stats, text_layout):
    """改造前 PairDataset._side 的 struct 段。"""
    vec = []
    for name, dim in D.CAT_FIELDS:
        col_tpl = D.COL[name]
        col = col_tpl.format(side) if "{}" in col_tpl else col_tpl
        key = (r.get(col) or "__MISSING__").strip()
        idx = vocab[name].get(key, 0)
        one = np.zeros(dim, dtype=np.float32)
        one[idx % dim] = 1.0  # hash 到 dim 维（词表通常小于 dim，等价 one-hot）
        vec.append(one)
    n_img = min(len(v), D.MAX_IMAGES) / D.MAX_IMAGES
    d0, d1 = D._date_ord(r.get(f"date_{side}")), D._date_ord(r.get(f"creative_create_date_{side}"))
    age = max(0, (d0 - d1)) if d0 and d1 else 0
    age_norm = min(1.0, np.log1p(age) / np.log1p(90))
    vec.append(np.array([n_img, age_norm], dtype=np.float32))
    if image_stats is not None:
        st = image_stats.get(aweme)
        vec.append(np.asarray(st, dtype=np.float32) if st is not None
                   else np.zeros(D.IMG_STATS_DIM, dtype=np.float32))
    if ocr_stats is not None:
        oc = ocr_stats.get(aweme)
        vec.append(np.asarray(oc, dtype=np.float32) if oc is not None
                   else np.zeros(D.OCR_STATS_DIM, dtype=np.float32))
    if text_layout is not None:
        tl = text_layout.get(aweme)
        vec.append(np.asarray(tl, dtype=np.float32) if tl is not None
                   else np.zeros(D.TEXT_LAYOUT_DIM, dtype=np.float32))
    return np.concatenate(vec)


def legacy_side_seq(aweme, ocr_seq_emb, ocr_seq_stats):
    """改造前 PairDataset._side 的 E9 段。"""
    ocr = np.zeros((D.MAX_IMAGES, D.OCR_SEQ_EMB_DIM + D.OCR_SEQ_STATS_DIM), dtype=np.float32)
    ocr_mask = np.zeros(D.MAX_IMAGES, dtype=bool)
    emb = ocr_seq_emb.get(aweme)
    if emb is not None:
        n = min(len(emb), D.MAX_IMAGES)
        ocr[:n, :D.OCR_SEQ_EMB_DIM] = np.asarray(emb[:n], dtype=np.float32)
        st = ocr_seq_stats.get(aweme) if ocr_seq_stats is not None else None
        if st is not None:
            k = min(n, len(st))
            ocr[:k, D.OCR_SEQ_EMB_DIM:] = np.asarray(st[:k], dtype=np.float32)
        ocr_mask[:n] = True
    return ocr, ocr_mask


def legacy_v2_struct(units, vocab, nimg_u):
    """改造前 ctr_rm_v2.CTRDataV2.__init__ 的 struct 循环。"""
    st = np.zeros((len(units), D.STRUCT_DIM), np.float32)
    for i, u in enumerate(units):
        o = 0
        for name, dim in D.CAT_FIELDS:
            st[i, o + vocab[name].get((u.get(name) or "__MISSING__").strip(), 0) % dim] = 1.0
            o += dim
        d0, d1 = D._date_ord(u["date"]), D._date_ord(u.get("creative_create_date"))
        age = max(0, d0 - d1) if d0 and d1 else 0
        st[i, o + 1] = min(1.0, np.log1p(age) / np.log1p(90))
    st[:, D.STRUCT_DIM - 2] = nimg_u / D.MAX_IMAGES      # ctr_rm_v2 里 nimg = M.sum(1)/MAXI
    return st


def legacy_init_state(vision_dim=512, text_dim=512, struct_dim=88):
    """改造前 CTRRewardModelV1（pool / concat / 无 adapter / 无 ocr）的构造顺序与随机数消耗。"""
    torch.manual_seed(20261206)
    ve = MD.VisionEncoder("pool", vision_dim, 256)
    title = nn.Linear(text_dim, 128)
    query = nn.Linear(text_dim, 128)
    struct = nn.Linear(struct_dim, 128)
    mlp = nn.Sequential(nn.Linear(640, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 64), nn.ReLU(),
                        nn.Linear(64, 1))
    out = {}
    for pre, m in (("vision_enc.", ve), ("title_proj.", title), ("query_proj.", query), ("struct_proj.", struct),
                   ("mlp.", mlp)):
        for k, v in m.state_dict().items():
            out[pre + k] = v
    return out


# =============================================================== 合成数据
def ymd(y, m, d, k):
    """合法的 yyyymmdd 日期串（起点 + k 天）。"""
    return (datetime.date(y, m, d) + datetime.timedelta(days=int(k))).strftime("%Y%m%d")


def random_rows(rng, n, awemes, values):
    rows = []
    for _ in range(n):
        a, b = [str(x) for x in rng.choice(awemes, 2, replace=False)]
        sa, sb = rng.integers(60, 5000, 2)
        ca, cb = max(1, int(sa * rng.uniform(0.002, 0.04))), max(1, int(sb * rng.uniform(0.002, 0.04)))
        r = {"aweme_a": a, "aweme_b": b, "show_a": float(sa), "show_b": float(sb),
             "ctr_a": ca / sa, "ctr_b": cb / sb, "campaign_id": str(rng.integers(0, 5))}
        for side in "ab":
            for name, _ in D.CAT_FIELDS:
                r[D.col_name(name, side)] = values[name][int(rng.integers(0, len(values[name])))]
            r[f"date_{side}"] = ymd(2026, 9, 1, rng.integers(0, 60))
            r[f"creative_create_date_{side}"] = ymd(2026, 8, 1, rng.integers(0, 61))
            r[f"title_{side}"] = "Title %d" % rng.integers(0, 4)
            r[f"query_{side}"] = ""
        rows.append(r)
    return rows


def make_fake_data(model="I1", n_units=96, n_camp=10, n_aw=48, n_pairs=420, seed=0, dev=DEV):
    """run_pairwise / run_listwise / build_groups_np 需要的最小数据对象（不是 ctr_rm_v2.CTRDataV2，不读任何文件）。

    单元与 pair 先于特征生成：三种模型的 units / pairs 完全相同，只有特征维度不同。
    campaign 名 c00..c0(n-2)；最后两个 campaign（c08 / c09）只出现在 test pair 里。
    """
    rng = np.random.default_rng(seed)
    fx = np.random.default_rng(seed + 1000)
    dim = 768 if model in ("I0", "I1") else 512
    u_aw_np = rng.integers(0, n_aw, n_units)
    u_camp = np.array([f"c{k:02d}" for k in rng.integers(0, n_camp, n_units)])
    u_date = rng.integers(20260810, 20261110, n_units)
    by_camp = {c: np.flatnonzero(u_camp == c) for c in np.unique(u_camp)}
    ua = np.zeros(n_pairs, np.int64)
    ub = np.zeros(n_pairs, np.int64)
    for k in range(n_pairs):
        c = list(by_camp)[int(rng.integers(0, len(by_camp)))]
        us = by_camp[c]
        i, j = us[0], us[-1]
        for _ in range(200):
            i, j = rng.choice(us, 2, replace=False)
            if u_aw_np[i] != u_aw_np[j]:
                break
        ua[k], ub[k] = i, j
    is_test = np.isin(u_camp[ua], ["c08", "c09"])
    u_show = rng.integers(800, 9000, n_units).astype(np.float32)
    u_click = (u_show * rng.uniform(0.002, 0.05, n_units)).astype(np.float32)
    p_is20 = fx.random(n_pairs) < 0.85
    p_y20 = fx.integers(0, 2, n_pairs).astype(np.float32)
    p_btn = fx.integers(1, 600, n_pairs).astype(np.float32)
    p_btt = fx.uniform(0.02, 0.98, n_pairs).astype(np.float32)
    p_lsr = fx.normal(0, 0.5, n_pairs).astype(np.float32)
    nvalid = fx.integers(3, 9, n_aw)
    V = fx.normal(0, 0.5, (n_aw, D.MAX_IMAGES, dim)).astype(np.float32)
    M = np.arange(D.MAX_IMAGES)[None, :] < nvalid[:, None]
    V[~M] = 0
    title = fx.normal(0, 0.5, (n_units, dim)).astype(np.float32)
    query = fx.normal(0, 0.5, dim).astype(np.float32)
    vocab = {name: {f"{name}_{k}": k + 1 for k in range(6)} for name, _ in D.CAT_FIELDS}
    struct = np.stack([
        D.build_struct_vec(vocab, {name: (None if fx.random() < 0.1 else f"{name}_{fx.integers(0, 6)}")
                                   for name, _ in D.CAT_FIELDS},
                           n_img=int(nvalid[u_aw_np[i]]), age=int(fx.integers(0, 200))) for i in range(n_units)])
    plan = None
    if model == "I1":
        plan = (fx.normal(0, 0.5, (n_aw, D.MAX_IMAGES, 512)).astype(np.float32), M.copy())

    def t(x, dt=None):
        return torch.as_tensor(np.asarray(x), dtype=dt, device=dev)

    d = types.SimpleNamespace(
        dev=torch.device(dev), model=model, spec=V4.MODELS[model], kind=V4.MODELS[model]["kind"], dim=dim,
        n_units=n_units, u_aw=t(u_aw_np, torch.long), u_aw_np=u_aw_np, u_camp=u_camp, u_date=u_date, u_show=u_show,
        u_click=u_click, u_ctr=(u_click / u_show).astype(np.float32), V=t(V), M=t(M, torch.bool), title=t(title),
        query=t(query), struct=t(struct), plan=(t(plan[0]), t(plan[1], torch.bool)) if plan is not None else None,
        p_camp=u_camp[ua], p_ua=ua, p_ub=ub, p_is20=p_is20, p_y20=p_y20, p_btn=p_btn, p_btt=p_btt, p_lsr=p_lsr,
        n_pairs=n_pairs, vocab=vocab, cat_fields=[n for n, _ in D.CAT_FIELDS], vocab_source="synthetic",
        title_coverage=1.0, struct_check=None, data_dir="<synthetic>", folds_path="<synthetic>/cv_folds.json",
        vis_path=None, title_emb_path=None)
    d.train_pairs = types.MethodType(V4.CTRDataV4.train_pairs, d)
    d.train_idx = np.flatnonzero(~is_test)
    d.test_idx = np.flatnonzero(is_test)
    d.test_units = np.unique(np.concatenate([ua[d.test_idx], ub[d.test_idx]]))
    return d


def groups_of(d, **kw):
    return V4.build_groups_np(d.u_camp, d.u_aw_np, d.u_show, d.u_click, d.u_date, d.train_idx, d.p_ua, d.p_ub,
                              d.p_camp, d.p_btn, d.p_btt, d.p_lsr, d.test_idx, split=20261116, **kw)


def write_fake_dataset(root, d):
    """把合成数据写成 run_v4_83d.load_test_labels / load_split 读的目录结构。"""
    os.makedirs(os.path.join(root, "base_data"))
    sdir = os.path.join(root, "train_val_test", "20261205_image_ctr_reward")
    os.makedirs(sdir)
    with open(os.path.join(root, "base_data", "labels_v2_pairs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["campaign_id", "fold", "group", "ua", "ub", "aweme_a", "aweme_b", "date_a", "date_b", "is_ctr20",
                    "y_ctr20", "bt_n", "bt_t", "log_show_ratio", "period"])
        for k in range(d.n_pairs):
            w.writerow([d.p_camp[k], "0", "0", d.p_ua[k], d.p_ub[k], d.u_aw_np[d.p_ua[k]], d.u_aw_np[d.p_ub[k]],
                        d.u_date[d.p_ua[k]], d.u_date[d.p_ub[k]], int(d.p_is20[k]), int(d.p_y20[k]),
                        d.p_btn[k], d.p_btt[k], d.p_lsr[k], "L" if d.p_camp[k] in ("c08", "c09") else "E"])
    json.dump({"split_date": 20261116, "n_pairs_total": int(d.n_pairs), "n_train_pairs": int(len(d.train_idx)),
               "n_test_pairs": int(len(d.test_idx)), "train_idx": d.train_idx.tolist(),
               "test_idx": d.test_idx.tolist()}, open(os.path.join(sdir, "split.json"), "w"))


def configs():
    base = dict(struct_dim=88, emb_dim=128, vision_dim=512, text_dim=512, vision_out=256, vision_arch="pool",
                fusion="concat", adapter=False, use_ocr=False, ocr_in_dim=780, ocr_out=128, ocr_arch="pool_pos",
                use_missing=False)
    return [dict(base),
            dict(base, vision_dim=768, text_dim=768),                                   # I0 / B0
            dict(base, vision_dim=768, text_dim=768, use_ocr=True, ocr_in_dim=512, ocr_arch="pool"),   # I1 / B1
            dict(base, adapter=True),                                                   # P0 / S0
            dict(base, vision_dim=768, text_dim=768, use_ocr=True, ocr_in_dim=512, ocr_arch="pool",
                 use_missing=True),                                                     # B1list
            dict(base, use_missing=True, adapter=True)]


def model_inputs(cfg, n=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, D.MAX_IMAGES, int(cfg["vision_dim"]), generator=g)
    mask = torch.rand(n, D.MAX_IMAGES, generator=g) > 0.2
    mask[:, 0] = True
    t = torch.randn(n, int(cfg["text_dim"]), generator=g)
    q = torch.randn(n, int(cfg["text_dim"]), generator=g)
    st = torch.randn(n, int(cfg["struct_dim"]), generator=g).abs()
    kw = {}
    if cfg["use_ocr"]:
        kw = dict(ocr=torch.randn(n, D.MAX_IMAGES, int(cfg["ocr_in_dim"]), generator=g),
                  ocr_mask=torch.rand(n, D.MAX_IMAGES, generator=g) > 0.3)
    return (x, mask, t, q, st), kw


# =============================================================== P0-2 struct 口径
class StructVecTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        awemes = [str(7_000_000_000_000_000_000 + i) for i in range(40)]
        values = {name: ["v0", "v1", "v2", "v3", "", None, "  ", "__MISSING__", "rare_unseen"]
                  for name, _ in D.CAT_FIELDS}
        values["is_smb_advertiser"] = ["0", "1", "", None, "rare_unseen"]
        self.rows = random_rows(rng, 200, awemes, values)
        self.awemes = awemes
        self.vocab = D.build_vocab(self.rows)
        self.vision = {a: np.random.default_rng(i).normal(0, 1, (i % 11 + 1, 512)).astype(np.float32)
                       for i, a in enumerate(awemes)}                 # 1..11 张图（含 >8 的）
        self.text = {"[FEED]": np.zeros(512, np.float32),
                     **{f"Title {k}": np.full(512, k + 1, np.float32) for k in range(4)}}
        self.stats = {a: np.random.default_rng(i).normal(0, 1, 14).astype(np.float32)
                      for i, a in enumerate(awemes) if i % 3}
        self.ocr = {a: np.random.default_rng(i).normal(0, 1, 16).astype(np.float32)
                    for i, a in enumerate(awemes) if i % 2}
        self.tl = {a: np.random.default_rng(i).normal(0, 1, 10).astype(np.float32)
                   for i, a in enumerate(awemes) if i % 5}
        self.ose = {a: np.random.default_rng(i).normal(0, 1, (i % 9 + 1, 768)).astype(np.float32)
                    for i, a in enumerate(awemes) if i % 4}
        self.oss = {a: np.random.default_rng(i).normal(0, 1, (i % 7 + 1, 12)).astype(np.float32)
                    for i, a in enumerate(awemes) if i % 6}

    def test_pairdataset_side_matches_legacy(self):
        n_checked, n_rows = 0, None
        combos = [(None, None, None, False), (self.stats, None, None, False), (None, self.ocr, self.tl, False),
                  (self.stats, self.ocr, self.tl, True), (None, None, None, True)]
        for image_stats, ocr_stats, text_layout, use_ocr in combos:
            ds = D.PairDataset(self.rows, self.vision, self.text, self.vocab, image_stats=image_stats,
                               ocr_stats=ocr_stats, text_layout=text_layout,
                               ocr_seq_emb=self.ose if use_ocr else None,
                               ocr_seq_stats=self.oss if use_ocr else None)
            # PairDataset 会按 MIN_SHOW / MIN_REL_DIFF / 特征存在性过滤，不是全部 rows
            self.assertGreater(len(ds), 0)
            if n_rows is None:
                n_rows = len(ds)
            self.assertEqual(len(ds), n_rows)
            sd = D.struct_dim(image_stats is not None, ocr_stats is not None, text_layout is not None)
            self.assertEqual(ds[0][4].shape[0], sd)
            for i, (r, label) in enumerate(ds.samples):
                self.assertEqual(label, 1.0 if float(r["ctr_a"]) > float(r["ctr_b"]) else 0.0)
                for side in ("a", "b"):
                    v, m, t, q, st, ocr, om = ds._side(r, side)
                    aw = r[f"aweme_{side}"]
                    ref = legacy_side_struct(r, side, aw, self.vision[aw], self.vocab, image_stats, ocr_stats,
                                             text_layout)
                    self.assertTrue(np.array_equal(st, ref), f"struct mismatch row {i} side {side}")
                    self.assertEqual(st.dtype, np.float32)
                    self.assertEqual(int(m.sum()), min(len(self.vision[aw]), D.MAX_IMAGES))
                    self.assertTrue(np.array_equal(v[:len(self.vision[aw][:D.MAX_IMAGES])],
                                                   self.vision[aw][:D.MAX_IMAGES]))
                    self.assertTrue(np.array_equal(t, self.text.get(r[f"title_{side}"], self.text["[FEED]"])))
                    self.assertTrue(np.array_equal(q, self.text["[FEED]"]))
                    if use_ocr:
                        ro, rm = legacy_side_seq(aw, self.ose, self.oss)
                        self.assertTrue(np.array_equal(ocr, ro) and np.array_equal(om, rm))
                    else:
                        self.assertEqual(ocr.shape, (D.MAX_IMAGES, 0))
                        self.assertEqual(int(om.sum()), 0)
                    n_checked += 1
        self.assertEqual(n_checked, 2 * n_rows * len(combos))

    def test_empty_shell_like_cv_image_vs_plan(self):
        ds = D.PairDataset([], self.vision, self.text, self.vocab)       # cv_image_vs_plan.materialize 的空壳用法
        ds.vision_emb, ds.text_emb, ds.vocab = self.vision, self.text, self.vocab
        ds.image_stats = ds.ocr_stats = ds.text_layout = ds.ocr_seq_emb = ds.ocr_seq_stats = None
        ds.ocr_dim = 0
        r = self.rows[3]
        aw = r["aweme_b"]
        st = ds._side(r, "b")[4]
        self.assertTrue(np.array_equal(st, legacy_side_struct(r, "b", aw, self.vision[aw], self.vocab, None, None,
                                                             None)))

    def test_matches_legacy_ctr_rm_v2_loop(self):
        units = []
        for i in range(150):
            u = {name: self.rows[i % len(self.rows)].get(D.col_name(name, "a" if i % 2 else "b"))
                 for name, _ in D.CAT_FIELDS}
            u["date"] = ymd(2026, 9, 1, i % 30)
            u["creative_create_date"] = ymd(2026, 7, 1, i % 80) if i % 7 else None
            units.append(u)
        vocab = {name: {k: i + 1 for i, (k, c) in enumerate(
            collections.Counter((u.get(name) or "__MISSING__").strip() for u in units).most_common()) if c >= 5}
            for name, _ in D.CAT_FIELDS}
        nimg_u = np.random.default_rng(3).integers(1, 9, len(units))
        ref = legacy_v2_struct(units, vocab, nimg_u)
        new = np.stack([D.build_struct_vec(vocab, {n: u.get(n) for n, _ in D.CAT_FIELDS}, n_img=int(nimg_u[i]),
                                           age=D.age_days(u["date"], u.get("creative_create_date")))
                        for i, u in enumerate(units)])
        self.assertEqual(new.shape, (150, D.STRUCT_DIM))
        self.assertTrue(np.array_equal(ref, new))
        self.assertGreater(len(vocab["l1_vertical_tag"]), 0)

    def test_column_names_and_age(self):
        row = {"country_a": "GB", "country_b": "US", "ad_type": "feed", "is_smb_advertiser_a": "1"}
        self.assertEqual(D.col_name("country", "a"), "country_a")
        self.assertEqual(D.col_name("country", "b"), "country_b")
        self.assertEqual(D.col_name("ad_type", "a"), "ad_type")
        self.assertEqual(D.pair_side_attrs(row, "a")["country"], "GB")
        self.assertEqual(D.pair_side_attrs(row, "b")["country"], "US")
        self.assertEqual(D.pair_side_attrs(row, "a")["ad_type"], "feed")
        self.assertEqual(D.pair_side_attrs(row, "a")["is_smb_advertiser"], "1")
        self.assertEqual(D.age_days("20260910", "20260901"), 9)
        self.assertEqual(D.age_days("20260901", "20260910"), 0)          # 创建晚于投放 → 0
        self.assertEqual(D.age_days("20260901", None), 0)
        self.assertEqual(D.age_days("20260901", "bad"), 0)
        self.assertEqual(D.cat_key(None), "__MISSING__")
        self.assertEqual(D.cat_key(""), "__MISSING__")
        self.assertEqual(D.cat_key("  "), "")
        self.assertEqual(D.cat_key(" GB "), "GB")
        self.assertEqual(D.struct_dim_from_flags({"image_stats": "yes"}), D.STRUCT_DIM + D.IMG_STATS_DIM)
        self.assertEqual(D.struct_dim_from_flags(None), D.STRUCT_DIM)
        self.assertEqual(D.norm_feature_flags({"ocr_stats": "TRUE", "image_stats": 0}),
                         {"image_stats": False, "ocr_stats": True, "text_layout": False})

    def test_infer_struct_vec_canonical_and_alias_keys(self):
        vocab = {name: {"__MISSING__": 1, "GB": 2, "US": 3, "feed": 1, "0": 1, "1": 2} for name, _ in D.CAT_FIELDS}
        canon = {n: "__MISSING__" for n, _ in D.CAT_FIELDS}
        canon.update({"country": "GB", "ad_type": "feed", "is_smb_advertiser": "1", "n_img": 3, "age": 10})
        alias = {INF.FIELD_TO_COL[n]: v for n, v in canon.items() if n in INF.FIELD_TO_COL}
        alias.update({"n_img": 3, "age": 10})
        v1, v2 = INF._struct_vec(vocab, canon), INF._struct_vec(vocab, alias)
        self.assertTrue(np.array_equal(v1, v2))
        o = 0
        for name, dim in D.CAT_FIELDS:
            hit = int(np.flatnonzero(v1[o:o + dim])[0])
            if name == "country":
                self.assertEqual(hit, 2 % dim)          # GB 落在自己的槽位，不再是 __MISSING__
            if name == "ad_type":
                self.assertEqual(hit, 1 % dim)
            o += dim
        self.assertEqual(v1[-2], 3 / D.MAX_IMAGES)
        self.assertAlmostEqual(float(v1[-1]), min(1.0, math.log1p(10) / math.log1p(90)), places=6)
        self.assertEqual(v1.shape[0], D.STRUCT_DIM)
        v3 = INF._struct_vec(vocab, {**canon, "image_stats": np.ones(14, np.float32)}, {"image_stats": True})
        self.assertEqual(v3.shape[0], D.STRUCT_DIM + D.IMG_STATS_DIM)
        self.assertTrue((v3[-14:] == 1).all())
        self.assertTrue((INF._struct_vec(vocab, canon, {"image_stats": True})[-14:] == 0).all())

    def test_build_seq(self):
        aw = self.awemes[4]
        seq, m = D.build_seq(self.ose, self.oss, aw, D.OCR_SEQ_EMB_DIM + D.OCR_SEQ_STATS_DIM)
        ro, rm = legacy_side_seq(aw, self.ose, self.oss)
        self.assertTrue(np.array_equal(seq, ro) and np.array_equal(m, rm))
        seq, m = D.build_seq(self.ose, None, "nope", 768)
        self.assertEqual((seq.shape, int(m.sum())), ((D.MAX_IMAGES, 768), 0))
        seq, m = D.build_seq(None, None, aw, 0)
        self.assertEqual((seq.shape, int(m.sum())), ((D.MAX_IMAGES, 0), 0))


# =============================================================== P0-1 / P1-1 模型
class ModelConfigTest(unittest.TestCase):
    def test_roundtrip_all_variants(self):
        for cfg in configs():
            m = MD.CTRRewardModelV1(**cfg)
            m2 = MD.model_from_config(MD.model_config(m))
            m2.load_state_dict(m.state_dict(), strict=True)
            self.assertEqual(MD.model_config(m2), MD.model_config(m))
            self.assertEqual(json.loads(json.dumps(MD.model_config(m))), MD.model_config(m))      # 可 json 化
            m.eval()
            m2.eval()
            args, kw = model_inputs(cfg)
            with torch.no_grad():
                self.assertTrue(torch.equal(m.score(*args, **kw), m2.score(*args, **kw)))

    def test_config_rejects_missing(self):
        with self.assertRaises(ValueError):
            MD.model_from_config(None)
        with self.assertRaises(ValueError):
            MD.model_from_config({"model_class": "Nope"})

    def test_default_structure_and_forward_unchanged(self):
        cfg = configs()[0]
        m = MD.CTRRewardModelV1(**cfg)
        m.eval()                                                        # 关 dropout：两次前向才能逐位比较
        self.assertEqual(len(m.state_dict()), 18)                       # 改造前默认模型的参数张量数
        self.assertIsNone(m.miss_img)
        self.assertIsNone(m.miss_struct)
        self.assertIsNone(m.miss_plan)
        self.assertEqual(m.mlp[0].in_features, 640)
        args, _ = model_inputs(cfg)
        with torch.no_grad():                                          # 改造前的 forward 公式
            h = torch.cat([m.vision_enc(args[0], args[1]), torch.relu(m.title_proj(args[2])),
                           torch.relu(m.query_proj(args[3])), torch.relu(m.struct_proj(args[4]))], dim=-1)
            ref = m.mlp(h).squeeze(-1)
        self.assertTrue(torch.equal(m.score(*args), ref))
        i1 = MD.CTRRewardModelV1(**configs()[2])
        self.assertEqual(i1.mlp[0].in_features, 768)
        self.assertTrue(any(k.startswith("ocr_enc.") for k in i1.state_dict()))
        p0 = MD.CTRRewardModelV1(**configs()[3])
        self.assertTrue(any(k.startswith("adapter.") for k in p0.state_dict()))
        keys = {**i1.state_dict(), **p0.state_dict()}
        self.assertFalse(any(k.startswith("miss_") for k in keys))

    def test_init_rng_consumption_unchanged(self):
        torch.manual_seed(20261206)
        m = MD.CTRRewardModelV1(struct_dim=88)
        ref = legacy_init_state()
        self.assertEqual(set(ref), set(m.state_dict()))
        for k in ref:
            self.assertTrue(torch.equal(ref[k], m.state_dict()[k]), k)

    def test_use_missing_forward_and_gradient(self):
        for ci, cfg in enumerate(configs()[4:]):
            m = MD.CTRRewardModelV1(**cfg)
            m.eval()                                                   # 关掉 dropout，前向才可逐位比较
            self.assertIn("miss_img", m.state_dict())
            self.assertIn("miss_struct", m.state_dict())
            self.assertEqual("miss_plan" in m.state_dict(), cfg["use_ocr"])
            fused = 256 + 128 * 3 + (128 if cfg["use_ocr"] else 0) + m.n_ind
            self.assertEqual(m.mlp[0].in_features, fused)
            if cfg["adapter"]:
                self.assertEqual(m.adapter[0].in_features, fused)
                self.assertEqual(m.adapter[2].out_features, fused)
            args, kw = model_inputs(cfg, n=5, seed=ci)
            x, mask, t, q, st = args
            mask = mask.clone()
            st = st.clone()
            mask[1] = False                                  # img 缺失
            st[3] = 0                                        # struct 缺失
            if cfg["use_ocr"]:
                kw["ocr_mask"] = kw["ocr_mask"].clone()
                kw["ocr_mask"][2] = False                    # plan 缺失
            with torch.no_grad():
                s = m.score(x, mask, t, q, st, **kw)
            self.assertEqual(tuple(s.shape), (5,))
            self.assertTrue(torch.isfinite(s).all(), "缺失块前向出现 NaN")
            with torch.no_grad():                            # 缺失 img 的 unit 与"同输入但图存在"的输出不同
                s_present = m.score(x, torch.ones_like(mask), t, q, st, **kw)
            self.assertFalse(torch.equal(s[1], s_present[1]))
            m.zero_grad()
            m.score(x, mask, t, q, st, **kw)[0].sum().backward()          # 只回传 unit 0（图存在）
            self.assertTrue(m.miss_img.grad is None or float(m.miss_img.grad.abs().sum()) == 0.0)
            m.zero_grad()
            m.score(x, mask, t, q, st, **kw).sum().backward()
            self.assertGreater(float(m.miss_img.grad.abs().sum()), 0.0)
            self.assertGreater(float(m.miss_struct.grad.abs().sum()), 0.0)
            if cfg["use_ocr"]:
                self.assertGreater(float(m.miss_plan.grad.abs().sum()), 0.0)
                with torch.no_grad():                        # 没传 plan = 按"plan 缺失"处理，不再静默只用图像
                    allmiss = dict(kw, ocr_mask=torch.zeros_like(kw["ocr_mask"]))
                    self.assertTrue(torch.equal(m.score(x, mask, t, q, st), m.score(x, mask, t, q, st, **allmiss)))
        # 旧路径（use_missing=False）喂全 False 的 mask：softmax(-inf) 产生 NaN 中间量，torch.where 把权重清零后
        # 前向仍是有限值，但等价于"把一个全零 pooled 向量当成真实特征"；use_missing 要整块替换成可学习向量
        old = MD.CTRRewardModelV1(**configs()[0])
        args, _ = model_inputs(configs()[0])
        x, mask, t, q, st = args
        with torch.no_grad():
            out = old.score(x, torch.zeros_like(mask), t, q, st)
            self.assertTrue(torch.isfinite(out).all())
            # 旧路径下池化权重被清零 → 视觉分支退化成 proj 的常数 bias，不是一个可学习的"缺失"表示
            pooled = old.vision_enc(x, torch.zeros_like(mask))
            self.assertTrue(torch.allclose(pooled[0], old.vision_enc.pool.proj.bias))

    def test_use_missing_requires_concat(self):
        with self.assertRaises(ValueError):
            MD.CTRRewardModelV1(88, fusion="crossattn", use_missing=True)


class SelectorTest(unittest.TestCase):
    def test_disabled_never_selects(self):
        s = TR.ModelSelector(enabled=False, select_metric="pair_auc")
        self.assertFalse(s.update(100, 1, 0.9))
        self.assertFalse(s.update(200, 5, 0.99))
        self.assertEqual((s.best_val, s.best_step), (-1.0, None))
        self.assertIn("早停禁用", s.describe())

    def test_enabled_selects_on_improvement(self):
        s = TR.ModelSelector(enabled=True, select_metric="camp_eq", min_select_epoch=2)
        self.assertFalse(s.update(10, 1, 0.5))                 # epoch < min_select_epoch
        self.assertTrue(s.update(20, 2, 0.55))
        self.assertFalse(s.update(30, 2, 0.54))
        self.assertFalse(s.update(40, 2, None))
        self.assertTrue(s.update(50, 3, 0.60))
        self.assertEqual((s.best_val, s.best_step), (0.6, 50))
        self.assertEqual(TR.ModelSelector(True, "val_loss").value(None, None, 0.3), -0.3)
        self.assertIsNone(TR.ModelSelector(True, "pair_auc").value(0.5, None, None))
        with self.assertRaises(ValueError):
            TR.ModelSelector(True, "nope")

    def test_ckpt_payload_has_config(self):
        m = MD.CTRRewardModelV1(88)
        ck = TR.ckpt_payload(m, {"a": {}}, 88, {"image_stats": True})
        self.assertEqual(ck["config"]["feature_flags"],
                         {"image_stats": True, "ocr_stats": False, "text_layout": False})
        self.assertEqual(ck["struct_dim"], 88)
        MD.model_from_ckpt(ck)[0].load_state_dict(ck["model"], strict=True)


# =============================================================== infer
class InferTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        awemes = [str(7_690_000_000_000_000_000 + i) for i in range(12)]
        values = {name: ["GB", "US", "v1", "", None] for name, _ in D.CAT_FIELDS}
        values["ad_type"] = ["feed"]
        values["is_smb_advertiser"] = ["0", "1"]
        self.rows = random_rows(rng, 30, awemes, values)
        self.vocab = D.build_vocab(self.rows)
        self.awemes = awemes
        self.vision = {a: rng.normal(0, 1, (i % 6 + 2, 768)).astype(np.float16) for i, a in enumerate(awemes)}
        self.text = {"[FEED]": rng.normal(0, 1, 768).astype(np.float16),
                     **{f"Title {k}": rng.normal(0, 1, 768).astype(np.float16) for k in range(4)}}
        self.plan = {a: rng.normal(0, 1, (i % 6 + 3, 512)).astype(np.float16) for i, a in enumerate(awemes)}
        self.tmp = tempfile.mkdtemp(prefix="v4_infer_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _setup(self, cfg, with_config=True, tag=""):
        run = os.path.join(self.tmp, f"run{tag}")
        os.makedirs(run)
        torch.manual_seed(11)
        m = MD.CTRRewardModelV1(**cfg)
        ck = {"model": m.state_dict(), "vocab": self.vocab, "struct_dim": cfg["struct_dim"]}
        if with_config:
            ck["config"] = MD.model_config(m)
        torch.save(ck, os.path.join(run, "ckpt.pt"))
        cache = os.path.join(self.tmp, f"cache{tag}")
        os.makedirs(cache)
        vdim, tdim = int(cfg["vision_dim"]), int(cfg["text_dim"])
        np.savez(os.path.join(cache, "v.npz"), **{k: v[:, :vdim] for k, v in self.vision.items()})
        np.savez(os.path.join(cache, "t.npz"), **{k: v[:tdim] for k, v in self.text.items()})
        np.savez(os.path.join(cache, "p.npz"), **self.plan)
        csvp = os.path.join(self.tmp, f"pairs{tag}.csv")
        with open(csvp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            for r in self.rows:
                w.writerow({k: ("" if v is None else v) for k, v in r.items()})
        return run, cache, csvp

    def test_pair_row_matches_training_side(self):
        run, cache, csvp = self._setup(configs()[2])                 # I1：768 维 + plan 分支
        ctx = INF.load_run(run, cache, "v.npz", "t.npz", "p.npz")
        self.assertEqual(ctx["model"].vision_dim_in, 768)
        self.assertTrue(ctx["model"].use_ocr)
        r = D.load_rows(csvp)[4]
        for side in ("a", "b"):
            aw = r[f"aweme_{side}"]
            attrs = D.pair_side_attrs(r, side)
            attrs["age"] = D.age_days(r.get(f"date_{side}"), r.get(f"creative_create_date_{side}"))
            s = INF.score_one(ctx, aw, r.get(f"title_{side}", ""), r.get(f"query_{side}", ""), attrs)
            # 参照：改造前的训练侧构造 + 改造前的 forward 公式
            v = np.asarray(self.vision[aw], np.float32)[:D.MAX_IMAGES]
            vis = np.zeros((D.MAX_IMAGES, 768), np.float32)
            vis[:len(v)] = v
            mk = np.zeros(D.MAX_IMAGES, bool)
            mk[:len(v)] = True
            st_ref = legacy_side_struct(r, side, aw, self.vision[aw], self.vocab, None, None, None)
            n = min(len(self.plan[aw]), D.MAX_IMAGES)
            seq = np.zeros((D.MAX_IMAGES, 512), np.float32)
            seq[:n] = np.asarray(self.plan[aw], np.float32)[:n]
            pm = np.zeros(D.MAX_IMAGES, bool)
            pm[:n] = True
            m = ctx["model"]
            with torch.no_grad():
                vv = m.vision_enc(torch.from_numpy(vis[None]), torch.from_numpy(mk[None]))
                pp = torch.relu(m.ocr_enc(torch.from_numpy(seq[None]), torch.from_numpy(pm[None])))
                h = torch.cat([vv, torch.relu(m.title_proj(torch.from_numpy(self.text[r[f"title_{side}"]].astype(np.float32)[None]))),
                               torch.relu(m.query_proj(torch.from_numpy(self.text["[FEED]"].astype(np.float32)[None]))),
                               torch.relu(m.struct_proj(torch.from_numpy(st_ref[None]))), pp], dim=-1)
                ref = float(m.mlp(h)[0, 0])
            self.assertAlmostEqual(s, ref, places=4)
        # 同一 aweme 多次出现：只算一次分；不同 title/country → 不同分
        a0 = r["aweme_a"]
        two = INF.score_units(ctx, [a0, a0], ["Title 1", "Title 2"], ["", ""], [{"country": "GB"}, None])
        self.assertEqual(len(two), 2)
        self.assertNotEqual(two[0], two[1])

    def test_use_ocr_without_plan_raises(self):
        run, cache, csvp = self._setup(configs()[2])
        ctx = INF.load_run(run, cache, "v.npz", "t.npz")             # 没给 --ocr-seq-emb
        with self.assertRaises(KeyError):
            INF.score_one(ctx, self.awemes[0], "Title 0")
        ctx = INF.load_run(run, cache, "v.npz", "t.npz", "p.npz")
        self.assertEqual(len(ctx["seq_emb"]), len(self.plan))        # 相对文件名按 cache-dir 解析
        ctx["seq_emb"] = dict(list(ctx["seq_emb"].items())[:3])      # 该 aweme 没有 plan，且模型没有 [MISSING]_plan
        with self.assertRaises(KeyError):
            INF.score_one(ctx, self.awemes[-1], "Title 0")
        with self.assertRaises(FileNotFoundError):                   # 给了路径但文件不存在：如实报错
            INF.load_run(run, cache, "v.npz", "t.npz", "nope.npz")

    def test_missing_model_scores_without_plan(self):
        run, cache, csvp = self._setup(configs()[4])                 # I1 + [MISSING]
        ctx = INF.load_run(run, cache, "v.npz", "t.npz")             # 没给 plan → [MISSING]_plan
        s = INF.score_one(ctx, self.awemes[0], "Title 0")
        self.assertTrue(math.isfinite(s))
        ctxp = INF.load_run(run, cache, "v.npz", "t.npz", "p.npz")
        s2 = INF.score_one(ctxp, self.awemes[0], "Title 0")
        self.assertTrue(math.isfinite(s2))
        self.assertNotEqual(s, s2)

    def test_cli_pair_row_and_single(self):
        run, cache, csvp = self._setup(configs()[2])
        argv = ["infer.py", "--run", run, "--cache-dir", cache, "--vision-emb", "v.npz", "--text-emb", "t.npz",
                "--ocr-seq-emb", "p.npz", "--pairs-csv", csvp, "--pair-csv-row", "2"]
        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            INF.main()
        j = json.loads(out.getvalue())
        r = D.load_rows(csvp)[2]
        self.assertEqual(j["campaign_id"], r["campaign_id"])
        self.assertEqual(j["struct_a"]["country"], r["country_a"])
        self.assertEqual(j["struct_a"]["ad_type"], "feed")
        self.assertEqual(j["struct_a"]["n_img"], min(len(self.vision[r["aweme_a"]]), D.MAX_IMAGES))
        self.assertEqual(j["struct_a"]["age"], D.age_days(r["date_a"], r["creative_create_date_a"]))
        self.assertAlmostEqual(j["P(a 优于 b)"], 1 / (1 + math.exp(-(j["score_a"] - j["score_b"]))), places=3)
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["infer.py", "--run", run, "--cache-dir", cache, "--vision-emb", "v.npz",
                                             "--text-emb", "t.npz", "--ocr-seq-emb", "p.npz", "--aweme",
                                             self.awemes[0], "--country", "GB", "--l1-vertical-tag", "v1", "--age", "30"]), \
                contextlib.redirect_stdout(out):
            INF.main()
        j = json.loads(out.getvalue())
        self.assertEqual(j["aweme"], self.awemes[0])
        self.assertTrue(math.isfinite(j["score"]))

    def test_legacy_checkpoint_without_config(self):
        run, cache, _ = self._setup(configs()[0], with_config=False, tag="old")     # 512 / pool / concat 的老模型
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ctx = INF.load_run(run, cache, "v.npz", "t.npz")
        self.assertIn("没有 config", err.getvalue())
        self.assertEqual(ctx["model"].vision_dim_in, 512)
        self.assertTrue(math.isfinite(INF.score_one(ctx, self.awemes[0], "Title 0")))
        run768, cache768, _ = self._setup(configs()[1], with_config=False, tag="old768")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(RuntimeError):
            INF.load_run(run768, cache768, "v.npz", "t.npz")          # 768 维老 ckpt：默认值构造后 size mismatch（如实报错）


# =============================================================== 2b：分组 / 损失 / 采样
def tiny_arrays():
    """手搭的小数据集（10 个 unit、5 个 pair），每个期望值都能手算。

    unit: campaign / aweme / date / show / click
      0 A/10/0901/100/1     1 A/10/0905/500/5（与 0 同 aweme，show 更大 → 代表）
      2 A/11/0901/500/6     3 A/12/0901/300/9
      4 B/10/0901/100/1     5 B/13/0901/100/1   （B = test campaign）
      6 A/14/0901/300/2     7 A/14/0901/300/2   （show 并列 → 取 unit id 小的 6）
      8 A/10/1120/9000/90   （test 日期段，即使 show 最大也不进训练侧）
      9 C/20/0901/100/1     （只有一个 aweme 的 campaign）
    pair: 0 (0,2) A；1 (1,3) A；2 (0,4) A（一端在 test campaign → 丢）；3 (4,5) B（test）；
          4 (6,7) A（同 aweme → 丢）
    """
    u_camp = np.array(["A", "A", "A", "A", "B", "B", "A", "A", "A", "C"])
    u_aw = np.array([10, 10, 11, 12, 10, 13, 14, 14, 10, 20])
    u_date = np.array([20260901, 20260905, 20260901, 20260901, 20260901, 20260901, 20260901, 20260901, 20261120,
                       20260901])
    u_show = np.array([100, 500, 500, 300, 100, 100, 300, 300, 9000, 100], np.float64)
    u_click = np.array([1, 5, 6, 9, 1, 1, 2, 2, 90, 1], np.float64)
    p_ua, p_ub = np.array([0, 1, 0, 4, 6]), np.array([2, 3, 4, 5, 7])
    p_camp = u_camp[p_ua]
    p_btn = np.array([6.0, 14.0, 2.0, 2.0, 4.0])
    p_btt = np.array([1 / 7, 9 / 14, 0.5, 0.5, 0.5])
    p_lsr = np.array([math.log(100 / 500), math.log(500 / 300), 0.0, 0.0, 0.0])
    return dict(u_camp=u_camp, u_aw=u_aw, u_show=u_show, u_click=u_click, u_date=u_date, p_ua=p_ua, p_ub=p_ub,
                p_camp=p_camp, p_btn=p_btn, p_btt=p_btt, p_lsr=p_lsr, test_idx=np.array([3]),
                train_idx=np.array([0, 1, 2, 4]))


def build_tiny(**kw):
    t = tiny_arrays()
    return V4.build_groups_np(t["u_camp"], t["u_aw"], t["u_show"], t["u_click"], t["u_date"], t["train_idx"],
                              t["p_ua"], t["p_ub"], t["p_camp"], t["p_btn"], t["p_btt"], t["p_lsr"], t["test_idx"],
                              split=20261116, **kw)


class GroupsTest(unittest.TestCase):
    def test_reps_groups_and_dropped_pairs(self):
        g = build_tiny(rel_thr=0.2, bt_weight="log1p", isq=0.5, a0=1.0)
        self.assertEqual(g["reps"].tolist(), [1, 2, 3, 6, 9])          # (campaign, aweme) 排序；并列取小 id；test 日期不进
        self.assertEqual(g["camp_ids"].tolist(), ["A", "C"])
        self.assertEqual(g["group_size"].tolist(), [4, 1])
        self.assertEqual(g["rep_ix"][[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]].tolist(), [0, 0, 1, 2, -1, -1, 3, 3, -1, 4])
        st = g["stats"]
        self.assertEqual((st["n_train_units"], st["n_reps"], st["n_groups"], st["n_groups_ge2"], st["n_groups_eq1"]),
                         (7, 5, 2, 1, 1))
        self.assertEqual((st["n_bt_pairs"], st["n_bt_pairs_dropped"], st["n_train_pairs"]), (2, 2, 4))
        # BT pair 保留 0、1，两端是代表 unit 在 reps 里的下标：(0,2)→(0,1)，(1,3)→(0,2)
        bt = g["bt"]
        self.assertTrue(np.allclose(np.sort(np.stack([bt["ra"], bt["rb"]], 1), 1), np.array([[0, 1], [0, 2]])))
        self.assertTrue(np.allclose(sorted(bt["t"].tolist()), sorted([1 / 7, 9 / 14]), rtol=0, atol=1e-6))
        # 权重：w_rel · n_campaign^-isq · log1p(bt_n)
        ctr = tiny_arrays()["u_click"] / tiny_arrays()["u_show"]
        rel0 = abs(ctr[0] - ctr[2]) / max(ctr[0], ctr[2])             # 0.01 vs 0.012 → 1/6
        rel1 = abs(ctr[1] - ctr[3]) / max(ctr[1], ctr[3])             # 0.01 vs 0.03
        w_ref = sorted([min(1, rel0 / 0.2) * 2 ** -0.5 * math.log1p(6), min(1, rel1 / 0.2) * 2 ** -0.5 * math.log1p(14)])
        self.assertTrue(np.allclose(sorted(bt["w"].tolist()), w_ref, rtol=1e-6))
        self.assertLess(rel0 / 0.2, 1)                                 # pair 0 被 w_rel 降权（ctr20 硬过滤会直接删掉它）
        self.assertAlmostEqual(st["frac_w_rel_lt1"], 0.5)
        # 先验：训练侧 pooled CTR = 26 / 2100
        self.assertAlmostEqual(st["prior_ctr_m0"], 26 / 2100, places=12)
        a0, b0 = st["a0"], st["b0"]
        self.assertAlmostEqual(a0 / (a0 + b0), 26 / 2100, places=12)
        self.assertTrue(np.allclose(g["ctr_smooth"], (np.array([5, 6, 9, 2, 1]) + a0)
                                    / (np.array([500, 500, 300, 300, 100]) + a0 + b0), rtol=1e-6))
        # pair 按 campaign 排序存放，start / len 能切出每个 campaign 的 pair
        self.assertTrue((np.diff(bt["camp_ix"]) >= 0).all())
        self.assertEqual([int(bt["len"][c]) for c in range(len(g["camp_ids"]))], [2, 0])

    def test_knobs(self):
        base = build_tiny(rel_thr=0.2, bt_weight="log1p", isq=0.5)
        raw = build_tiny(rel_thr=0.0, bt_weight="raw", isq=0.0)
        self.assertTrue((raw["bt"]["w"] > base["bt"]["w"]).all())      # 不做软过滤 / 不做 isq / 原始点击数权重 → 权重更大
        nrm = build_tiny(rel_thr=0.0, bt_weight="norm", isq=0.0)
        self.assertAlmostEqual(float(nrm["bt"]["w"].sum()), 1.0, places=9)   # norm：每个 campaign 的权重和 = 1

    def test_listwise_ce_matches_naive(self):
        for sizes in ([3, 5, 2, 12], [2], [4] * 12):
            torch.manual_seed(0)
            z = torch.randn(sum(sizes), requires_grad=True)
            row = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
            w = torch.rand(sum(sizes)) + 0.01
            for tau in (1.0, 2.0):
                got = V4.listwise_ce(z, w, row, sizes, tau)
                ref, i = 0.0, 0
                for n in sizes:
                    p = w[i:i + n] ** (1 / tau)
                    p = (p / p.sum()).detach()
                    ref += float(-(p * torch.log_softmax(z[i:i + n].detach() / tau, 0)).sum())
                    i += n
                self.assertAlmostEqual(float(got), ref / len(sizes), places=5)
            V4.listwise_ce(z, w, row, sizes, 1.0).backward()
            self.assertTrue(torch.isfinite(z.grad).all() and float(z.grad.abs().sum()) > 0)

    def test_bt_bce(self):
        z = torch.tensor([0.3, -0.2, 1.0, 0.0])
        t = torch.tensor([0.8, 0.3, 0.5, 0.5])
        off = torch.tensor([0.1, -0.1, 0.0, 0.2])
        w = torch.tensor([1.0, 2.0, 0.5, 0.0])
        got = V4.bt_bce(z[:2], z[2:], t[:2], off[:2], w[:2])
        lg = np.array([0.3 - 1.0 + 0.1, -0.2 - 0.0 - 0.1])
        ref = float((np.array([1.0, 2.0]) * (np.logaddexp(0, lg) - np.array([0.8, 0.3]) * lg)).sum() / 3.0)
        self.assertAlmostEqual(float(got), ref, places=6)
        e = torch.zeros(0)
        self.assertEqual(float(V4.bt_bce(e, e, e, e, e)), 0.0)

    def test_make_list_step_reference(self):
        ld = V4.CTRListDataV4(build_tiny(), "cpu")
        fn = V4.make_list_step(ld, bt_coef=0.5, tau=1.0)

        def ref(units, z, pairs):
            ridx = [int(ld.rep_ix[u]) for u in units]                # batch 里每个代表 unit 的 rep 下标
            p = ld.ctr_smooth[ridx]
            p = p / p.sum()
            l_list = float(-(p * torch.log_softmax(z, 0)).sum())
            if not pairs:
                return l_list, 0.0
            num, den = 0.0, 0.0
            t = tiny_arrays()
            for k in pairs:
                ra, rb = int(ld.rep_ix[t["p_ua"][k]]), int(ld.rep_ix[t["p_ub"][k]])
                if ra not in ridx or rb not in ridx:
                    continue
                ia, ib = ridx.index(ra), ridx.index(rb)
                lg = float(z[ia] - z[ib] + t["p_lsr"][k])
                ww = float(ld.bt["w"][np.flatnonzero((ld.bt["ra"] == ra) & (ld.bt["rb"] == rb))[0]])
                num += ww * (math.log1p(math.exp(lg)) - t["p_btt"][k] * lg)
                den += ww
            return l_list, (num / den if den else 0.0)

        def ridx_of(units):
            return torch.tensor([int(ld.rep_ix[u]) for u in units])

        for units, pairs in (([1, 2, 3, 6], [0, 1]), ([1, 2], [0]), ([2, 3, 6], []), ([3, 6], [0, 1])):
            z = torch.tensor([0.1, 0.4, -0.2, 0.7][:len(units)], requires_grad=True)
            loss, l_list, l_bt = fn(z, ridx_of(units), [len(units)], torch.zeros(len(units), dtype=torch.long), [0])
            rl, rb = ref(units, z, pairs)
            self.assertAlmostEqual(float(l_list), rl, places=5)
            self.assertAlmostEqual(float(l_bt), rb, places=5)
            self.assertAlmostEqual(float(loss), rl + 0.5 * rb, places=5)
            loss.backward()
            self.assertTrue(torch.isfinite(z.grad).all() and float(z.grad.abs().sum()) > 0)
        # 同一个 campaign 在一个 batch 里占两片（大 campaign 分片）：pair 不能被重复拼接
        z = torch.tensor([0.1, 0.4, -0.2, 0.7], requires_grad=True)
        ridx4 = ridx_of([1, 2, 3, 6])
        one = fn(z, ridx4, [4], torch.zeros(4, dtype=torch.long), [0])
        two = fn(z, ridx4, [2, 2], torch.tensor([0, 0, 1, 1]), [0, 0])
        two_true = fn(z, ridx4, [2, 2], torch.tensor([0, 0, 1, 1]), [0])
        self.assertAlmostEqual(float(one[2]), float(two[2]), places=6)          # L_bt 不随片数重复计数
        rl_a, rb_a = ref([1, 2], z[:2], [0])
        rl_b, rb_b = ref([3, 6], z[2:], [])
        self.assertAlmostEqual(float(two_true[1]), (rl_a + rl_b) / 2, places=5)  # L_list = 各片交叉熵的均值
        self.assertTrue(math.isfinite(float(two[0])))

    def test_epoch_shards_and_batches(self):
        # 单个 n-aweme campaign 的分片规则：|组| ≤ cap 整组一片；否则随机均分成 ceil(|组|/cap) 片，每片 2..cap
        for n, want in ((13, [7, 6]), (25, [9, 8, 8]), (12, [12]), (2, [2]), (23, [12, 11]), (37, [10, 9, 9, 9])):
            reps = np.arange(100, 100 + n)
            ld = types.SimpleNamespace(group_size=np.array([n]), group_start=np.array([0]), reps_np=reps)
            sh = V4.epoch_shards(ld, np.random.default_rng(1), 12)
            self.assertEqual(sorted(len(x[1]) for x in sh), sorted(want))
            # shard 里是"代表 unit 在 reps 里的下标"（run_listwise 再经 ld.reps 映射到 unit id）
            self.assertEqual(sorted(np.concatenate([x[1] for x in sh]).tolist()), np.arange(n).tolist())
            self.assertTrue(all(x[0] == 0 for x in sh))
        # 只有一个 aweme 的 campaign 不出片
        ld = types.SimpleNamespace(group_size=np.array([1, 1]), group_start=np.array([0, 1]), reps_np=np.array([5, 6]))
        self.assertEqual(V4.epoch_shards(ld, np.random.default_rng(0), 12), [])
        self.assertEqual(V4.pack_batches([]), [])
        # 完整数据：每个代表每 epoch 恰好出现一次，片的大小在 [2, cap]，同 seed 可复现
        d = make_fake_data("I1", n_units=200, n_camp=10, n_aw=120, n_pairs=900, seed=9)
        ld = V4.CTRListDataV4(groups_of(d), "cpu")
        for cap in (4, 12):
            sh1 = V4.epoch_shards(ld, np.random.default_rng(1), cap)
            sh2 = V4.epoch_shards(ld, np.random.default_rng(1), cap)
            self.assertEqual([len(x[1]) for x in sh1], [len(x[1]) for x in sh2])
            self.assertEqual([list(x[1]) for x in sh1], [list(x[1]) for x in sh2])
            allu = np.concatenate([x[1] for x in sh1])
            self.assertEqual(len(allu), len(np.unique(allu)))
            self.assertEqual(len(allu), int(ld.group_size[ld.group_size >= 2].sum()))
            self.assertTrue(all(2 <= len(x[1]) <= cap for x in sh1))
            self.assertTrue(all(int(ld.group_size[x[0]]) >= 2 for x in sh1))
            self.assertEqual(len(sh1), ld.shards_per_epoch(cap))
            b = V4.pack_batches(sh1, 128)
            self.assertTrue(all(sum(len(x[1]) for x in bb) >= 128 for bb in b[:-1]))
            self.assertEqual(sum(len(x[1]) for bb in b for x in bb), len(allu))
            self.assertGreaterEqual(len(b), 2)

    def test_fake_data_groups(self):
        d = make_fake_data("I1", n_units=120, n_camp=10, n_aw=60, n_pairs=500)
        g = groups_of(d)
        test_camps = set(d.p_camp[d.test_idx])
        self.assertEqual(test_camps, {"c08", "c09"})
        self.assertFalse(np.isin(d.u_camp[g["reps"]], list(test_camps)).any())
        self.assertTrue((d.u_date[g["reps"]] < 20261116).all())
        seen = {}
        for u in np.flatnonzero((d.u_date < 20261116) & ~np.isin(d.u_camp, list(test_camps))):
            seen.setdefault((d.u_camp[u], int(d.u_aw_np[u])), []).append(u)
        self.assertEqual(len(g["reps"]), len(seen))
        for us in seen.values():
            best = max(us, key=lambda u: (d.u_show[u], -u))
            self.assertIn(best, g["reps"].tolist())
            self.assertEqual({int(g["rep_ix"][u]) for u in us}, {int(g["rep_ix"][best])})
        self.assertEqual(g["stats"]["n_bt_pairs"], len(d.train_idx))     # 训练 pair 两端都在训练侧且 aweme 不同
        self.assertEqual(int(g["group_size"].sum()), len(g["reps"]))

    def test_lr_schedule(self):
        total = 16000
        warm = V4.warmup_steps(total)
        self.assertEqual(warm, 800)
        self.assertAlmostEqual(V4.lr_scale(0, total, warm), 1 / 800)
        self.assertAlmostEqual(V4.lr_scale(warm - 1, total, warm), 1.0)
        self.assertAlmostEqual(V4.lr_scale(warm, total, warm), 1.0, places=6)
        self.assertAlmostEqual(V4.lr_scale(total - 1, total, warm), 0.0, places=6)
        self.assertEqual(V4.warmup_steps(1), 1)


# =============================================================== eval
class EvalTest(unittest.TestCase):
    def test_prepare_matches_legacy_evaluator(self):
        rng = np.random.default_rng(3)
        camp = np.array([f"c{k:03d}" for k in rng.integers(0, 30, 600)])            # 30 个大 campaign
        camp = np.concatenate([camp, np.repeat([f"c{k:03d}" for k in range(30, 40)], 3)])   # + 10 个只有 3 个 pair 的
        y = rng.random(len(camp)) > 0.5
        y[:40] = True
        y[40:80] = False
        B = 64
        new = R.Ev(B, seed=0).prepare(camp, y, outer=True)              # min_pairs 默认 5
        old = Evaluator(B, seed=0).prepare(camp, y, outer=True)
        self.assertEqual(new["camps"], old["camps"])
        self.assertTrue(np.array_equal(new["outer"], old["outer"]))
        for (ia, wa), (ib, wb) in zip(new["inner"], old["inner"]):
            self.assertTrue(np.array_equal(ia, ib) and np.array_equal(wa, wb))
        by = collections.defaultdict(list)
        for i, c in enumerate(camp):
            by[c].append(i)
        elig5 = sorted(c for c, ix in by.items() if len(ix) >= 5 and 0 < y[ix].sum() < len(ix))
        elig1 = sorted(c for c, ix in by.items() if len(ix) >= 1 and 0 < y[ix].sum() < len(ix))
        self.assertEqual(new["camps"], elig5)
        all1 = R.Ev(B, seed=0).prepare(camp, y, outer=True, min_pairs=1)
        self.assertEqual(all1["camps"], elig1)
        self.assertGreater(len(elig1), len(elig5))

    def test_score_to_diffs_delta_ticks(self):
        unit = np.array([3, 5, 9])
        score = np.array([0.5, -1.0, 2.0], np.float32)
        ua, ub = np.array([3, 5, 9]), np.array([5, 9, 3])
        is20 = np.array([True, False, True])
        d = R.score_to_diffs(unit, score, ua, ub, is20)              # s(3)−s(5)=1.5；s(9)−s(3)=1.5；中间那个不是 ctr20
        self.assertTrue(np.allclose(d, [1.5, 1.5]))
        g = np.vstack([np.zeros((1, 3)), np.tile([-1.0, 1.0, 2.0], (10, 1))])
        r = R.delta(g, np.zeros_like(g), 0.01, 0.005)
        self.assertAlmostEqual(r["delta"], 0.005)                     # 点 = 两侧点估计之差（第 0 行不进 CI）
        self.assertEqual(r["ci95"], [-1.0, 2.0])                      # CI = 逐 bootstrap 行差值的分位
        # p = 2·min(P(Δ≤0), P(Δ≥0))；这里平坦化后有 1/3 个 ≤0、2/3 个 ≥0
        self.assertAlmostEqual(r["p_two_sided"], 2 * min(1 / 3, 2 / 3))
        self.assertEqual(R._nice_step(0.0099), 0.01)
        self.assertEqual(R._nice_step(0.03), 0.05)
        self.assertEqual(R._nice_step(0.7), 1.0)
        ticks, step = R._ticks(0.5483, 0.6021, 5)                        # 需要 ≥6 格才够 0.01，5 格取 0.02
        self.assertEqual(step, 0.02)
        self.assertAlmostEqual(ticks[0], 0.54)
        self.assertAlmostEqual(ticks[-1], 0.60)
        self.assertEqual(R.mean_std([1.0, 2.0, 3.0]), (2.0, 1.0))
        self.assertEqual(R.mean_std([]), (None, None))
        self.assertEqual(R.pm(None, None), "—")
        self.assertEqual(R.pm(0.56714, 0.00123), "0.5671 ± 0.0012")

    def test_svg_lines_is_valid_xml(self):
        svg = R.svg_lines([("B1 s42", [0, 100, 200], [0.69, 0.65, 0.62], R.PALETTE[0], 2),
                           ("B1 s43", [0, 100, 200], [0.69, 0.66, 0.60], R.PALETTE[1], 2),
                           ("B1 s44", [0, 100, 200], [0.69, float("nan"), 0.61], R.PALETTE[2], 2)],
                          "训练步数", "training loss", "B1：training loss", note="3 个 seed 各一条线")
        root = ET.fromstring(svg)
        ns = "{http://www.w3.org/2000/svg}"
        self.assertEqual(root.tag, ns + "svg")
        self.assertEqual(len(root.findall(f"{ns}polyline")), 3)        # NaN 点被跳过，线仍然画出来
        texts = [t.text for t in root.findall(f"{ns}text")]
        self.assertTrue(any("B1 s44" in (t or "") for t in texts))     # 图例
        self.assertTrue(any((t or "").startswith("B1 s42 0.62") for t in texts))   # 线端直接标名
        self.assertIn("<desc", svg)
        one = R.svg_lines([("only", [1], [1.0], R.INK, 3)], "x", "y", "single point")
        ET.fromstring(one)
        esc = R.svg_lines([("a<b&c", [1, 2], [1.0, 2.0], R.INK, 2)], "x", "y", "t<itle>")
        ET.fromstring(esc)

    def test_group_cfg(self):
        a = types.SimpleNamespace(long_steps=16000, long_lr=3e-4, long_wd=0.05, long_dropout=0.15, plan_drop=0.1,
                                  cap=12, list_tau=1.0, bt_coef=0.5, rel_thr=0.2, bt_weight="log1p", isq=0.5, a0=1.0,
                                  steps_override=0)
        for g in ("B0", "B1", "B2"):
            c = R.group_cfg(a, g)
            self.assertEqual((c["steps"], c["lr"], c["wd"], c["dropout"], c["obj"]), (4000, 1e-4, 0.1, 0.3, "pairwise"))
            self.assertFalse(c["use_missing"])
        c = R.group_cfg(a, "B1long")
        self.assertEqual((c["steps"], c["lr"], c["wd"], c["dropout"], c["obj"]), (16000, 3e-4, 0.05, 0.15, "pairwise"))
        c = R.group_cfg(a, "B1list")
        self.assertEqual((c["obj"], c["use_missing"], c["plan_drop"], c["cap"], c["bt_coef"], c["rel_thr"]),
                         ("listwise", True, 0.1, 12, 0.5, 0.2))
        c = R.group_cfg(a, "B1list_nomiss")
        self.assertEqual((c["obj"], c["use_missing"], c["plan_drop"]), ("listwise", False, 0.0))
        self.assertEqual(R.group_cfg(a, "B1list")["model"], "I1")
        self.assertEqual(R.group_cfg(a, "B2")["model"], "P0")
        a.steps_override = 7
        self.assertEqual(R.group_cfg(a, "B1long")["steps"], 7)


# =============================================================== 训练循环 / 评估的端到端 dry-run
class LoopDryRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="v4_loop_")
        cls.out = os.path.join(cls.tmp, "out")
        cls.frozen = os.path.join(cls.tmp, "frozen")
        cls.seeds = [42, 43]
        data = {m: make_fake_data(m, seed=1) for m in ("I0", "I1", "P0")}
        cls.data = data
        write_fake_dataset(os.path.join(cls.tmp, "ds"), data["I1"])
        a = types.SimpleNamespace(
            out=cls.out, seeds=cls.seeds, batch=32, long_steps=10, long_lr=3e-4, long_wd=0.05, long_dropout=0.15,
            plan_drop=0.5, cap=4, list_tau=1.0, bt_coef=0.5, rel_thr=0.2, bt_weight="log1p", isq=0.5, a0=1.0,
            steps_override=12, curve_every=4, plan_emb=None, device=DEV, split=20261116,
            split_dir=os.path.join(cls.tmp, "ds", "train_val_test", "20261205_image_ctr_reward"),
            data_dir=os.path.join(cls.tmp, "ds"), groups=list(R.GROUPS))
        cls.a = a
        cls.cfgs = {}
        with noop_opt():
            for g in R.GROUPS:
                cfg = R.group_cfg(a, g)
                cls.cfgs[g] = cfg
                model = cfg["model"]
                d = data[model]
                for seed in cls.seeds:
                    rd = R.run_dir(cls.out, g, seed)
                    os.makedirs(rd, exist_ok=True)
                    ns = R.make_namespace(a, cfg, model, d, d.train_idx, d.test_idx, d.test_units)
                    curve = set(range(a.curve_every, cfg["steps"], a.curve_every))
                    if cfg["obj"] == "pairwise":
                        done = V4.run_pairwise(ns, d, d.train_idx, seed, rd, curve)
                    else:
                        ld = V4.CTRListDataV4(groups_of(d, rel_thr=ns.rel_thr, bt_weight=ns.bt_weight, isq=ns.isq,
                                                   a0=ns.a0), d.dev)
                        done = V4.run_listwise(ns, d, ld, seed, rd, curve)
                    assert g in R.GROUPS
                    assert done["steps"] == cfg["steps"], (g, done["steps"], cfg["steps"])
        # 冻结基线的替身：B0/B1/B2 的分数原样当 I0/I1/P0
        for m, g in (("I0", "B0"), ("I1", "B1"), ("P0", "B2")):
            for seed in cls.seeds:
                src, dst = R.run_dir(cls.out, g, seed), os.path.join(cls.frozen, "runs", f"{m}_ctr20_isq_s{seed}")
                os.makedirs(dst)
                shutil.copy(os.path.join(src, "scores.npz"), os.path.join(dst, "scores.npz"))
                shutil.copy(os.path.join(src, "settings.json"), os.path.join(dst, "settings.json"))
        test_idx, y_all, camp_all, is20 = R.load_test_labels(a)
        y, camp = y_all[is20], camp_all[is20]                    # 与 cmd_eval 一致：只在 ctr20 pair 上评估
        prep5 = R.Ev(40, seed=0).prepare(camp, y, outer=True)
        fe = {"models": {}}
        for m in ("I0", "I1", "P0"):
            fe["models"][m] = {"per_seed": {}}
            for seed in cls.seeds:
                dsc = R.load_score_file(os.path.join(cls.frozen, "runs", f"{m}_ctr20_isq_s{seed}", "scores.npz"),
                                        test_idx, is20)
                fe["models"][m]["per_seed"][str(seed)] = {"camp_eq": R.camp_eq_point(prep5, y, dsc)}
        json.dump(fe, open(os.path.join(cls.frozen, "eval.json"), "w"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_build_net_matches_frozen_baseline(self):
        for model in ("I0", "I1", "P0"):
            d = self.data[model]
            torch.manual_seed(42)
            n_old = R48.build_net(model, d, 0.3).to(d.dev).eval()   # eval：关 dropout，两次前向才可比
            torch.manual_seed(42)
            n_new = V4.build_net(model, d, 0.3).to(d.dev).eval()
            self.assertEqual(set(n_old.state_dict()), set(n_new.state_dict()))
            for k in n_old.state_dict():
                self.assertTrue(torch.equal(n_old.state_dict()[k], n_new.state_dict()[k]), (model, k))
            x = torch.randn(4, D.MAX_IMAGES, d.dim, device=d.dev)
            mask = torch.ones(4, D.MAX_IMAGES, dtype=torch.bool, device=d.dev)
            with torch.no_grad():
                if model == "I1":
                    aw = d.u_aw[:4]
                    kw = dict(ocr=d.plan[0][aw], ocr_mask=d.plan[1][aw])
                    self.assertTrue(torch.equal(n_old.score(d.V[aw], d.M[aw], d.title[:4], d.query.expand(4, -1),
                                                             d.struct[:4], **kw),
                                                n_new.score(d.V[aw], d.M[aw], d.title[:4], d.query.expand(4, -1),
                                                            d.struct[:4], **kw)))
                else:
                    self.assertTrue(torch.equal(n_old.score(x, mask, d.title[:4], d.query.expand(4, -1), d.struct[:4]),
                                                n_new.score(x, mask, d.title[:4], d.query.expand(4, -1), d.struct[:4])))

    def test_group_hyperparameters(self):
        # dry-run 里所有组都被 steps_override 改成 12 步；其余超参仍是组表里的
        for g, c in self.cfgs.items():
            self.assertEqual(c["steps"], 12, g)
        for g in ("B0", "B1", "B2"):
            self.assertEqual((self.cfgs[g]["lr"], self.cfgs[g]["wd"], self.cfgs[g]["dropout"], self.cfgs[g]["obj"]),
                             (1e-4, 0.1, 0.3, "pairwise"))
        for g in ("B1long", "B1list", "B1list_nomiss"):
            self.assertEqual((self.cfgs[g]["lr"], self.cfgs[g]["wd"], self.cfgs[g]["dropout"]),
                             (3e-4, 0.05, 0.15))
        self.assertEqual((self.cfgs["B1list"]["obj"], self.cfgs["B1list"]["use_missing"],
                          self.cfgs["B1list"]["plan_drop"]), ("listwise", True, 0.5))
        self.assertEqual((self.cfgs["B1list_nomiss"]["use_missing"], self.cfgs["B1list_nomiss"]["plan_drop"]),
                         (False, 0.0))
        a0 = types.SimpleNamespace(**{k: getattr(self.a, k) for k in (
            "long_steps", "long_lr", "long_wd", "long_dropout", "plan_drop", "cap", "list_tau", "bt_coef", "rel_thr",
            "bt_weight", "isq", "a0")})
        a0.steps_override = 0
        for g in ("B0", "B1", "B2"):
            c = R.group_cfg(a0, g)
            self.assertEqual((c["steps"], c["lr"], c["wd"], c["dropout"]), (4000, 1e-4, 0.1, 0.3))   # = 冻结基线
        self.assertEqual(R.group_cfg(a0, "B1long")["steps"], self.a.long_steps)

    def test_run_outputs(self):
        for g, cfg in self.cfgs.items():
            model = cfg["model"]
            d = self.data[model]
            for seed in self.seeds:
                rd = R.run_dir(self.out, g, seed)
                for fn in ("settings.json", "metrics.jsonl", "scores.npz", "curve_scores.npz", "ckpt.pt", "done.json"):
                    self.assertTrue(os.path.exists(os.path.join(rd, fn)), (g, fn))
                z = np.load(os.path.join(rd, "scores.npz"))
                self.assertTrue(np.array_equal(z["unit"], d.test_units))
                self.assertTrue(np.isfinite(z["score"]).all())
                self.assertTrue(np.array_equal(z["test_pair_idx"], d.test_idx))
                st = json.load(open(os.path.join(rd, "settings.json")))
                self.assertEqual(st["objective"], "pairwise" if cfg["obj"] == "pairwise" else "listwise+bt")
                self.assertEqual(st["total_steps"], cfg["steps"])
                self.assertEqual(st["use_missing"], cfg["use_missing"])
                self.assertEqual(st["select"], "final_step（固定步数，无 val，无早停；ckpt.pt = 最后一步）")
                self.assertFalse(st["early_stopping"])
                self.assertIn("vision_dim", st["config"])
                done = json.load(open(os.path.join(rd, "done.json")))
                self.assertEqual((done["steps"], done["selection"], done["early_stopping"]),
                                  (cfg["steps"], "final_step", False))
                rows = [json.loads(x) for x in open(os.path.join(rd, "metrics.jsonl")) if x.strip()]
                self.assertEqual(rows[-1]["step"], cfg["steps"])
                self.assertEqual(("l_list" in rows[0]), cfg["obj"] == "listwise")
                ck = torch.load(os.path.join(rd, "ckpt.pt"), map_location="cpu")
                net, used_cfg = MD.model_from_ckpt(ck)
                self.assertIsNotNone(used_cfg)
                self.assertEqual(used_cfg["vision_dim"], d.dim)
                self.assertEqual(used_cfg["use_missing"], cfg["use_missing"])
                net.load_state_dict(ck["model"], strict=True)
                net.to(d.dev).eval()
                self.assertEqual(ck["struct_dim"], D.STRUCT_DIM)
                self.assertEqual(ck["vocab_source"], "synthetic")
                sc = V4.score_units(net, d, model, d.test_units, d.plan)
                self.assertTrue(np.allclose(sc, z["score"], rtol=0, atol=1e-5))       # ckpt 就是最后一步
                img = os.path.join(rd, "scores_imgview.npz")
                if g == "B1list":
                    self.assertTrue(os.path.exists(img))
                    zi = np.load(img)
                    self.assertFalse(np.allclose(zi["score"], z["score"]))              # plan→[MISSING] 的分数不同
                else:
                    self.assertFalse(os.path.exists(img))
        self.assertFalse(any(os.path.exists(os.path.join(R.run_dir(self.out, g, s), "best.pt"))
                             for g in self.cfgs for s in self.seeds))                  # 无早停 → 不写 best.pt

    def test_cmd_eval_end_to_end(self):
        a = types.SimpleNamespace(out=self.out, frozen=self.frozen, B=40, groups=list(R.GROUPS), seeds=self.seeds,
                                  split=20261116, split_dir=self.a.split_dir, data_dir=self.a.data_dir)
        with contextlib.redirect_stdout(io.StringIO()):
            R.cmd_eval(a)
        res = json.load(open(os.path.join(self.out, "eval.json")))
        self.assertTrue(res["frozen_check"]["pass"])                                   # 同一评估器复算冻结基线
        self.assertEqual(res["frozen_check"]["max_abs_diff_camp_eq"], 0.0)
        self.assertTrue(all(v == 0.0 for v in res["score_identity_max_abs"].values()))  # B0/B1/B2 ≡ I0/I1/P0
        self.assertEqual(len(res["score_identity_max_abs"]), 3 * len(self.seeds))
        for k in list(R.GROUPS) + ["I0", "I1", "P0", "B1list[img]"]:
            self.assertIn(k, res["models"])
            self.assertTrue(math.isfinite(res["models"][k]["camp_eq_seed_mean"]))
            self.assertEqual(len(res["models"][k]["per_seed"]), len(self.seeds))
        self.assertEqual(res["step1_criterion"]["pass"], True)                          # Δ(B1−B0) = Δ(I1−I0)（逐位相同）
        self.assertEqual(res["step1_criterion"]["diff"], 0.0)
        self.assertIn("B1list-B1long", res["deltas_within"])
        self.assertIn("B1list-B1", res["deltas_within"])
        self.assertIn("B1list[img]-B0", res["deltas_within"])
        self.assertEqual(res["deltas_vs_frozen"]["B1long"]["vs"], "I1")
        for g in ("B1long", "B1list", "B1list_nomiss"):
            self.assertIn(g, res["checkpoint_curve"])
            self.assertIn(g, res["checkpoint_figs"])
        md = open(os.path.join(self.out, "report.md")).read()
        for needle in ("## 1. 主表", "## 3. vs 冻结基线", "## 5. 预先写死的判据", "## 6. 训练 loss 曲线",
                       "## 7. checkpoint 诊断曲线", "## 8. 等价性", "| B1list[img] |", "**PASS**"):
            self.assertIn(needle, md)
        svgs = [f for f in os.listdir(os.path.join(self.out, "curves")) if f.endswith(".svg")]
        self.assertGreaterEqual(len(svgs), 3 * 3)
        for f in svgs:
            ET.fromstring(open(os.path.join(self.out, "curves", f)).read())


if __name__ == "__main__":
    prog = unittest.main(verbosity=2, exit=False)
    ok = prog.result.wasSuccessful()
    print("V4_TESTS_OK" if ok else "V4_TESTS_FAILED",
          f"ran={prog.result.testsRun} failures={len(prog.result.failures)} errors={len(prog.result.errors)} "
          f"real_opt={REAL_OPT} device={DEV}", flush=True)
    sys.exit(0 if ok else 1)
